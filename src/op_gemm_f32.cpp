/* SPDX-License-Identifier: MIT */
#include "blas_internal.h"
#include "lggpu_blas.h"
#include "lggpu_rt_cache.h"
#include "lggpu_rt_cache.hpp"
#include "lggpu_rt_gemm.hpp"
#include "lggpu_rt_host.h"
#include "rt_internal.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct FGemm32State {
    std::mutex mu;
    lggpu_bo* a[2] = {};
    size_t a_bytes[2] = {};
    lggpu_bo* b[2] = {};
    size_t b_bytes[2] = {};
    lggpu_bo* c[2] = {};
    size_t c_bytes[2] = {};
    lggpu_bo* tickets[2] = {};
    size_t t_bytes[2] = {};
    lggpu::rt::cache::BTileF32Cache<lggpu_bo*> b_cache;
    bool hooks_registered = false;
} g_f32;

size_t f32_bcache_cap_bytes() {
    static const size_t cap = [] {
        const int64_t mb = lggpu_rt_env_i64("LGGPU_F32_BCACHE_MB", 10, 0, 1024, 128);
        return static_cast<size_t>(mb) << 20;
    }();
    return cap;
}

void drop_f32_bo(lggpu::rt::cache::BTileF32Entry<lggpu_bo*>& e) {
    if (e.bo) lggpu_rt_free(e.bo);
}

void f32_before_evict() {
    lggpu_rt_sync();
}

void f32_invalidate_range_cb(const void* lo, size_t size, void* /*user*/) {
    std::lock_guard<std::mutex> lk(g_f32.mu);
    if (g_f32.b_cache.entries.empty()) return;
    lggpu_rt_sync();
    if (lo == nullptr) {
        g_f32.b_cache.clear(drop_f32_bo);
        return;
    }
    const uintptr_t plo = reinterpret_cast<uintptr_t>(lo);
    g_f32.b_cache.invalidate_range(plo, plo + size, drop_f32_bo);
}

size_t f32_trim_cb(size_t target_bytes, void* /*user*/) {
    std::lock_guard<std::mutex> lk(g_f32.mu);
    return g_f32.b_cache.trim(target_bytes, drop_f32_bo, f32_before_evict);
}

void ensure_f32_cache_hooks_locked() {
    if (g_f32.hooks_registered) return;
    lggpu_rt_cache_register(&f32_invalidate_range_cb, nullptr);
    lggpu_rt_cache_register_trim(&f32_trim_cb, nullptr);
    g_f32.hooks_registered = true;
}

struct PendingFGemmTile {
    bool valid = false;
    int64_t m = 0;
    int64_t nc = 0;
    int64_t n_pad = 0;
    int64_t c_stride = 0;
    float* c_dst = nullptr;
    int64_t ldc = 0;
    bool accumulate = false;
};

bool ensure_bo(lggpu_bo** bo, size_t* have, size_t want) {
    const lggpu_bo* prev = *bo;
    const size_t prev_have = *have;
    if (!lggpu_blas_ensure_bo(bo, have, want, 0u, nullptr, nullptr)) return false;
    if (*bo != prev || *have > prev_have) {
        std::memset((*bo)->cpu, 0, *have);
    }
    return true;
}

void writeback_fgemm32_slot(unsigned slot, PendingFGemmTile* pending) {
    PendingFGemmTile& p = pending[slot];
    if (!p.valid) return;
    const float* csrc = static_cast<const float*>(g_f32.c[slot]->cpu);
    lggpu::rt::gemm::writeback_fgemm32_tile(
        csrc, p.m, p.nc, p.c_stride, p.c_dst, p.ldc, p.accumulate);
    p.valid = false;
}

bool launch_fgemm32_tile_async(
    unsigned slot,
    lggpu_rt_detail::AsyncRingGuard* ring,
    PendingFGemmTile* pending,
    int64_t m,
    int64_t nc,
    int64_t kc,
    const float* a,
    int64_t lda,
    const float* b_root,
    size_t b_sub_elems,
    const float* b,
    int64_t ldb,
    bool b_trans_nk,
    bool b_cache_ok,
    float* c_dst,
    int64_t ldc,
    bool accumulate) {
    const int64_t m_pad = ((m + 63) / 64) * 64;
    const int64_t n_pad = ((nc + 63) / 64) * 64;
    const int64_t kmax = lggpu::rt::gemm::pick_fgemm32_kmax(kc);
    if (kmax == 0) return false;

    const bool use_pad = lggpu::rt::gemm::fgemm32_use_padded_kernel(m_pad, n_pad, kmax);
    const int64_t pad_floats = use_pad ? lggpu::rt::gemm::kFgemm32PadFloats : 0;
    const int64_t rows_pad_a = m_pad + pad_floats;
    const int64_t n_pad_b = n_pad + pad_floats;

    char fname[64];
    std::snprintf(fname, sizeof(fname), "fgemm32_k%lld%s.lgb",
                  static_cast<long long>(kmax), use_pad ? "_pad" : "");
    const lggpu_kernel_image* img = lggpu_rt_load_kernel(fname);
    if (!img) return false;

    const uint32_t rows_real = static_cast<uint32_t>(m_pad / 64);
    const uint32_t cols = static_cast<uint32_t>(n_pad / 64);
    const uint32_t blocks = rows_real * cols;
    if (blocks == 0 || blocks > 1024) return false;
    const uint32_t items = blocks * 32u;

    const int64_t pad_rows = 64 * 16;
    const size_t a_bytes =
        static_cast<size_t>(rows_pad_a + pad_rows) * static_cast<size_t>(kmax) * 4u;
    const size_t b_bytes = static_cast<size_t>(kmax) * static_cast<size_t>(n_pad_b) * 4u;
    const size_t c_bytes =
        static_cast<size_t>(m_pad + pad_rows) * static_cast<size_t>(n_pad_b) * 4u;
    const size_t t_bytes = 64u << 10;

    const bool f32_trace = lggpu_rt_env_str("LGGPU_F32_TRACE") != nullptr;
    const auto t0 = f32_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (pending[slot].valid) {
        if (!ring->wait_slot(slot)) return false;
        writeback_fgemm32_slot(slot, pending);
    }
    const auto t1 = f32_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    if (!ensure_bo(&g_f32.a[slot], &g_f32.a_bytes[slot], a_bytes) ||
        !ensure_bo(&g_f32.c[slot], &g_f32.c_bytes[slot], c_bytes) ||
        !ensure_bo(&g_f32.tickets[slot], &g_f32.t_bytes[slot], t_bytes)) {
        return false;
    }

    lggpu_bo* b_bo = nullptr;
    const size_t b_cap = f32_bcache_cap_bytes();
    if (b_cache_ok && b_cap > 0) {
        ensure_f32_cache_hooks_locked();
        b_bo = g_f32.b_cache.get_or_insert(
            b_root, b_sub_elems, kc, nc, kmax, n_pad_b, ldb, b_trans_nk, b_cap,
            [](size_t want) -> lggpu_bo* { return lggpu_rt_alloc_gtt(want, false); },
            [&](lggpu_bo* bo, size_t /*want*/) {
                float* b_dst = static_cast<float*>(bo->cpu);
                lggpu::rt::gemm::pack_fgemm32_b(b, kc, nc, n_pad_b, ldb, b_trans_nk, b_dst);
                if (kmax > kc) {
                    std::memset(
                        b_dst + static_cast<size_t>(kc) * static_cast<size_t>(n_pad_b),
                        0,
                        static_cast<size_t>(kmax - kc) * static_cast<size_t>(n_pad_b) * 4u);
                }
            },
            drop_f32_bo,
            f32_before_evict);
    }
    if (!b_bo) {
        if (!ensure_bo(&g_f32.b[slot], &g_f32.b_bytes[slot], b_bytes)) return false;
        b_bo = g_f32.b[slot];
        float* b_dst = static_cast<float*>(b_bo->cpu);
        lggpu::rt::gemm::pack_fgemm32_b(b, kc, nc, n_pad_b, ldb, b_trans_nk, b_dst);
        if (kmax > kc) {
            std::memset(
                b_dst + static_cast<size_t>(kc) * static_cast<size_t>(n_pad_b),
                0,
                static_cast<size_t>(kmax - kc) * static_cast<size_t>(n_pad_b) * 4u);
        }
    }

    const auto t2 = f32_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::memset(g_f32.tickets[slot]->cpu, 0, t_bytes);

    float* a_dst = static_cast<float*>(g_f32.a[slot]->cpu);
    lggpu::rt::gemm::pack_fgemm32_a_k_major(a, m, rows_pad_a, kc, lda, a_dst);
    if (kmax > kc) {
        std::memset(
            a_dst + static_cast<size_t>(kc) * static_cast<size_t>(rows_pad_a),
            0,
            static_cast<size_t>(kmax - kc) * static_cast<size_t>(rows_pad_a) * 4u);
    }
    const auto t3 = f32_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const uint32_t ka_hdr = lggpu_rt_kernel_kernarg_bytes(img);
    std::vector<uint8_t> ka(ka_hdr + 16u, 0);
    const uint64_t ptrs[8] = {
        g_f32.a[slot]->va,
        b_bo->va,
        g_f32.c[slot]->va,
        static_cast<uint64_t>(n_pad) | (static_cast<uint64_t>(m_pad) << 16),
        g_f32.tickets[slot]->va,
        0, 0, 0};
    if (!lggpu_rt_kernel_build_kernarg(
            img, ptrs, 8u, ka.data(), ka.size(), items, 1u, 32u)) {
        return false;
    }

    if (!lggpu_blas_patch_ab_code(img, slot, g_f32.a[slot]->va, b_bo->va)) return false;

    lggpu_launch_params lp;
    lggpu_blas_init_launch_params(
        &lp, img, slot, 16384u, ka.data(), static_cast<uint32_t>(ka.size()), 32u * blocks, 32u, true);

    __sync_synchronize();
    if (!ring->submit_slot(slot, &lp)) return false;

    pending[slot] = PendingFGemmTile{true, m, nc, n_pad, n_pad_b, c_dst, ldc, accumulate};
    if (f32_trace) {
        const auto us = [](auto a, auto b) {
            return std::chrono::duration<double, std::micro>(b - a).count();
        };
        std::fprintf(stderr, "fgemm32 tile m=%lld nc=%lld kc=%lld kmax=%lld | wait_wb=%.0f us alloc_bpack=%.0f us apack=%.0f us submit=%.0f us\n",
                     static_cast<long long>(m), static_cast<long long>(nc),
                     static_cast<long long>(kc), static_cast<long long>(kmax),
                     us(t0, t1), us(t1, t2), us(t2, t3), us(t3, std::chrono::steady_clock::now()));
    }
    return true;
}

bool run_fgemm32_core(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a,
    int64_t lda,
    const float* b,
    int64_t ldb,
    bool b_trans_nk,
    float* c,
    int64_t ldc,
    bool b_cache_ok) {
    const int64_t m_pad = ((m + 63) / 64) * 64;
    const int64_t row_blocks64 = m_pad / 64;
    if (row_blocks64 > 1024) return false;
    const int64_t max_n_blocks = std::max<int64_t>(1, 1024 / row_blocks64);
    const int64_t n_tile_max = max_n_blocks * 64;

    std::lock_guard<std::mutex> lk(g_f32.mu);
    lggpu_rt_detail::AsyncRingGuard ring;
    if (!ring.acquire()) return false;

    PendingFGemmTile pending[2]{};
    unsigned tile_idx = 0u;
    for (int64_t n0 = 0; n0 < n; n0 += n_tile_max) {
        const int64_t nc = std::min(n_tile_max, n - n0);
        for (int64_t k0 = 0; k0 < k; k0 += 2048) {
            const int64_t kc = std::min<int64_t>(2048, k - k0);
            const size_t b_sub = b_trans_nk
                ? (static_cast<size_t>(n0) * static_cast<size_t>(ldb) + static_cast<size_t>(k0))
                : (static_cast<size_t>(k0) * static_cast<size_t>(ldb) + static_cast<size_t>(n0));
            const unsigned slot = tile_idx & 1u;
            if (!launch_fgemm32_tile_async(
                    slot, &ring, pending, m, nc, kc, a + k0, lda, b, b_sub, b + b_sub, ldb, b_trans_nk,
                    b_cache_ok, c + n0, ldc, k0 > 0)) {
                return false;
            }
            ++tile_idx;
        }
    }
    unsigned drain_slot = 0u;
    const bool f32_trace = lggpu_rt_env_str("LGGPU_F32_TRACE") != nullptr;
    while (ring.pop_oldest_armed(&drain_slot)) {
        const auto dw0 = f32_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (lggpu_rt_wait_slot(drain_slot) != 0) return false;
        const auto dw1 = f32_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        writeback_fgemm32_slot(drain_slot, pending);
        if (f32_trace) {
            const auto dw2 = std::chrono::steady_clock::now();
            std::fprintf(stderr, "fgemm32 drain slot=%u | gpu_wait=%.0f us wb=%.0f us\n",
                         drain_slot,
                         std::chrono::duration<double, std::micro>(dw1 - dw0).count(),
                         std::chrono::duration<double, std::micro>(dw2 - dw1).count());
        }
    }
    return true;
}

} // namespace

extern "C" {

bool lggpu_gemm_f32_preferred(int64_t m, int64_t k, int64_t n) {
    if (m < 32 || n < 32 || k <= 0) return false;
    const int64_t m_pad = ((m + 63) / 64) * 64;
    if ((m_pad / 64) > 1024) return false;
    return lggpu::rt::gemm::fp32_gemm_cost_preferred(m, k, n);
}

bool lggpu_gemm_f32_ex(
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    const float* a,
    int64_t lda,
    bool a_trans_km,
    const float* b,
    int64_t ldb,
    bool b_trans_nk,
    float beta,
    const float* c_in,
    int64_t ldc_in,
    bool c_in_trans,
    float* c_out,
    int64_t ldc_out,
    const float* bias,
    bool b_cache_ok) {
    if (!a || !b || !c_out || m <= 0 || n <= 0 || k <= 0) return false;
    if (lggpu_rt_init() != 0) return false;

    const int64_t a_stride_in = lda > 0 ? lda : (a_trans_km ? m : k);
    const int64_t b_stride = ldb > 0 ? ldb : (b_trans_nk ? k : n);
    const int64_t c_out_stride = ldc_out > 0 ? ldc_out : n;
    const bool has_c = (c_in != nullptr && beta != 0.0f);
    const int64_t c_in_stride = ldc_in > 0 ? ldc_in : (c_in_trans ? m : n);
    if (a_stride_in < (a_trans_km ? m : k)) return false;
    if (b_stride < (b_trans_nk ? k : n)) return false;
    if (c_out_stride < n) return false;
    if (has_c && c_in_stride < (c_in_trans ? m : n)) return false;

    thread_local std::vector<float> a_tmp;
    const float* a_ptr = a;
    int64_t a_stride = a_stride_in;
    if (a_trans_km) {
        a_tmp.resize(static_cast<size_t>(m) * static_cast<size_t>(k));
        for (int64_t kk = 0; kk < k; ++kk) {
            const float* srow = a + kk * a_stride_in;
            for (int64_t r = 0; r < m; ++r) {
                a_tmp[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(kk)] = srow[r];
            }
        }
        a_ptr = a_tmp.data();
        a_stride = k;
    }

    if (!has_c) {
        if (!run_fgemm32_core(m, n, k, a_ptr, a_stride, b, b_stride, b_trans_nk, c_out, c_out_stride, b_cache_ok)) {
            return false;
        }
        if (alpha != 1.0f) {
            for (int64_t r = 0; r < m; ++r) {
                float* drow = c_out + r * c_out_stride;
                for (int64_t j = 0; j < n; ++j) drow[j] *= alpha;
            }
        }
    } else {
        // Compute product into a scratch buffer so c_in == c_out aliasing and c_in_trans are both safe.
        thread_local std::vector<float> p_tmp;
        p_tmp.resize(static_cast<size_t>(m) * static_cast<size_t>(n));
        if (!run_fgemm32_core(m, n, k, a_ptr, a_stride, b, b_stride, b_trans_nk, p_tmp.data(), n, b_cache_ok)) {
            return false;
        }
        for (int64_t r = 0; r < m; ++r) {
            const float* prow = p_tmp.data() + static_cast<size_t>(r) * static_cast<size_t>(n);
            float* drow = c_out + r * c_out_stride;
            if (!c_in_trans) {
                const float* crow = c_in + r * c_in_stride;
                for (int64_t j = 0; j < n; ++j) drow[j] = alpha * prow[j] + beta * crow[j];
            } else {
                for (int64_t j = 0; j < n; ++j) drow[j] = alpha * prow[j] + beta * c_in[j * c_in_stride + r];
            }
        }
    }

    if (bias) {
        lggpu_add_bias_rows_strided_f32(c_out, c_out_stride, bias, m, n);
    }
    return true;
}

bool lggpu_gemm_f32(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a,
    int64_t lda,
    const float* b,
    bool b_trans_nk,
    float* c,
    const float* bias) {
    return lggpu_gemm_f32_ex(
        m, n, k, 1.0f, a, lda, false, b, 0, b_trans_nk,
        0.0f, nullptr, 0, false, c, n, bias, false);
}

bool lggpu_gemm_f32_batch(
    int64_t batch,
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    const float* a,
    const size_t* a_offsets,
    int64_t lda,
    bool a_trans_km,
    const float* b,
    const size_t* b_offsets,
    int64_t ldb,
    bool b_trans_nk,
    float beta,
    float* c,
    const size_t* c_offsets,
    int64_t ldc,
    bool b_cache_ok) {
    if (batch <= 0) return true;
    if (!a || !b || !c || !a_offsets || !b_offsets || !c_offsets) return false;
    for (int64_t i = 0; i < batch; ++i) {
        float* c_ptr = c + c_offsets[i];
        if (!lggpu_gemm_f32_ex(
                m, n, k, alpha, a + a_offsets[i], lda, a_trans_km,
                b + b_offsets[i], ldb, b_trans_nk,
                beta, c_ptr, ldc, false, c_ptr, ldc, nullptr, b_cache_ok)) {
            return false;
        }
    }
    return true;
}

} // extern "C"
