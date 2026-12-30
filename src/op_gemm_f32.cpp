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
    lggpu_bo* a128 = nullptr;
    size_t a128_bytes = 0;
    lggpu_bo* b128 = nullptr;
    size_t b128_bytes = 0;
    lggpu_bo* c128 = nullptr;
    size_t c128_bytes = 0;
    lggpu_bo* tickets[2] = {};
    size_t t_bytes[2] = {};
    lggpu::rt::cache::BTileF32Cache<lggpu_bo*> b_cache;
    lggpu::rt::cache::BTileF32Cache<lggpu_bo*> b128_cache;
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
    if (g_f32.b_cache.entries.empty() && g_f32.b128_cache.entries.empty()) return;
    lggpu_rt_sync();
    if (lo == nullptr) {
        g_f32.b_cache.clear(drop_f32_bo);
        g_f32.b128_cache.clear(drop_f32_bo);
        return;
    }
    const uintptr_t plo = reinterpret_cast<uintptr_t>(lo);
    g_f32.b_cache.invalidate_range(plo, plo + size, drop_f32_bo);
    g_f32.b128_cache.invalidate_range(plo, plo + size, drop_f32_bo);
}

size_t f32_trim_cb(size_t target_bytes, void* /*user*/) {
    std::lock_guard<std::mutex> lk(g_f32.mu);
    const size_t after_old = g_f32.b_cache.trim(target_bytes, drop_f32_bo, f32_before_evict);
    const size_t target_new = (after_old >= target_bytes) ? 0 : (target_bytes - after_old);
    return after_old + g_f32.b128_cache.trim(target_new, drop_f32_bo, f32_before_evict);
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
    const float* bias_row = nullptr;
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
        csrc, p.m, p.nc, p.c_stride, p.c_dst, p.ldc, p.accumulate, p.bias_row);
    p.valid = false;
}

struct BPackCallback {
    void (*fn)(void* ctx, float* dst, int64_t n_pad_b);
    void* ctx;
};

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
    bool accumulate,
    const float* bias_row = nullptr,
    const BPackCallback* b_pack_cb = nullptr) {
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

    /* For SM-staged kernels, patch the loop bound to k_eff (rounded up to 4,
     * min 16) so non-tier K values (e.g. 768, 1536, 513) skip wasted zero-padded
     * iterations.  Always write k_eff back to the slot to restore prior patches. */
    static const bool no_kpatch = lggpu_rt_env_str("LGGPU_F32_NO_KPATCH") != nullptr;
    int64_t k_eff = kmax;
    if (!no_kpatch) {
        const int64_t k_want =
            (kc >= 16 && kc < kmax) ? std::min<int64_t>(kmax, ((kc + 3) / 4) * 4) : kmax;
        if (lggpu_blas_patch_fgemm32_kmax(img, slot, static_cast<uint32_t>(k_want))) {
            k_eff = k_want;
        }
    }
    const int64_t k_zero_end = std::min<int64_t>(kmax, k_eff + 8);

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

    auto pack_b = [&](lggpu_bo* bo) {
        float* b_dst = static_cast<float*>(bo->cpu);
        if (b_pack_cb && b_pack_cb->fn) {
            b_pack_cb->fn(b_pack_cb->ctx, b_dst, n_pad_b);
        } else {
            lggpu::rt::gemm::pack_fgemm32_b(b, kc, nc, n_pad_b, ldb, b_trans_nk, b_dst);
        }
        if (k_zero_end > kc) {
            std::memset(
                b_dst + static_cast<size_t>(kc) * static_cast<size_t>(n_pad_b),
                0,
                static_cast<size_t>(k_zero_end - kc) * static_cast<size_t>(n_pad_b) * 4u);
        }
    };
    lggpu_bo* b_bo = nullptr;
    const size_t b_cap = f32_bcache_cap_bytes();
    if (!b_pack_cb && b_cache_ok && b_cap > 0) {
        ensure_f32_cache_hooks_locked();
        b_bo = g_f32.b_cache.get_or_insert(
            b_root, b_sub_elems, kc, nc, kmax, n_pad_b, ldb, b_trans_nk, b_cap,
            [](size_t want) -> lggpu_bo* { return lggpu_rt_alloc_gtt(want, false); },
            [&](lggpu_bo* bo, size_t /*want*/) { pack_b(bo); },
            drop_f32_bo,
            f32_before_evict);
    }
    if (!b_bo) {
        if (!ensure_bo(&g_f32.b[slot], &g_f32.b_bytes[slot], b_bytes)) return false;
        b_bo = g_f32.b[slot];
        pack_b(b_bo);
    }

    const auto t2 = f32_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::memset(g_f32.tickets[slot]->cpu, 0, t_bytes);

    float* a_dst = static_cast<float*>(g_f32.a[slot]->cpu);
    lggpu::rt::gemm::pack_fgemm32_a_k_major(a, m, rows_pad_a, kc, lda, a_dst);
    if (k_zero_end > kc) {
        std::memset(
            a_dst + static_cast<size_t>(kc) * static_cast<size_t>(rows_pad_a),
            0,
            static_cast<size_t>(k_zero_end - kc) * static_cast<size_t>(rows_pad_a) * 4u);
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

    pending[slot] = PendingFGemmTile{true, m, nc, n_pad, n_pad_b, c_dst, ldc, accumulate, bias_row};
    if (f32_trace) {
        const auto us = [](auto t_start, auto t_end) {
            return std::chrono::duration<double, std::micro>(t_end - t_start).count();
        };
        std::fprintf(
            stderr,
            "fgemm32 tile m=%lld nc=%lld kc=%lld kmax=%lld | "
            "wait_wb=%.0f us alloc_bpack=%.0f us apack=%.0f us submit=%.0f us\n",
            static_cast<long long>(m), static_cast<long long>(nc),
            static_cast<long long>(kc), static_cast<long long>(kmax),
            us(t0, t1), us(t1, t2), us(t2, t3), us(t3, std::chrono::steady_clock::now()));
    }
    return true;
}

bool fgemm32_128x128_shape_ok(
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t* out_nbr,
    int64_t* out_nbc,
    int64_t* out_nchunks,
    int64_t* out_log2nbc) {
    if (m <= 0 || n <= 0 || k <= 0) return false;
    const int64_t nbr = lggpu::rt::gemm::fgemm32_128x128_nbr(m);
    const int64_t nbc = lggpu::rt::gemm::fgemm32_128x128_nbc(n);
    const int64_t nchunks = lggpu::rt::gemm::fgemm32_128x128_nchunks(k);
    if (nbr <= 0 || nbc <= 0 || nchunks <= 0) return false;
    /* The kernel's block map is br = s11 >> log2nbc, bc = s11 & (nbc - 1);
     * only power-of-two column-block counts are supported.  Cap the grid to
     * the same 1024-block envelope as the v4 path. */
    if ((nbc & (nbc - 1)) != 0) return false;
    if (nbr * nbc > 1024) return false;
    if (nchunks > 256) return false; // K <= 4096 for the packed A/B buffers
    int64_t log2nbc = 0;
    while ((int64_t(1) << log2nbc) < nbc) ++log2nbc;
    if ((int64_t(1) << log2nbc) != nbc) return false;
    if (out_nbr) *out_nbr = nbr;
    if (out_nbc) *out_nbc = nbc;
    if (out_nchunks) *out_nchunks = nchunks;
    if (out_log2nbc) *out_log2nbc = log2nbc;
    return true;
}

bool run_fgemm32_128x128_core(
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
    using namespace lggpu::rt::gemm;
    int64_t nbr = 0, nbc = 0, nchunks = 0, log2nbc = 0;
    if (!fgemm32_128x128_shape_ok(m, n, k, &nbr, &nbc, &nchunks, &log2nbc)) return false;

    const lggpu_kernel_image* img = lggpu_rt_load_kernel("fgemm32_128x128.lgb");
    if (!img) return false;
    const uint32_t ka_bytes = lggpu_rt_kernel_kernarg_bytes(img);
    if (ka_bytes == 0) return false;

    const int64_t blocks = nbr * nbc;
    const uint32_t items = static_cast<uint32_t>(blocks * 256);
    const int64_t c_stride = nbc * 128;
    const int64_t a_pack_floats = nbr * nchunks * kFgemm32_128x128ChunkFloats;
    const int64_t b_pack_floats = nbc * nchunks * kFgemm32_128x128ChunkFloats;
    const size_t a_bytes =
        static_cast<size_t>(a_pack_floats + kFgemm32_128x128PadFloats) * sizeof(float);
    const size_t b_bytes =
        static_cast<size_t>(b_pack_floats + kFgemm32_128x128PadFloats) * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(nbr * 128) * static_cast<size_t>(nbc * 128) * sizeof(float);

    std::lock_guard<std::mutex> lk(g_f32.mu);
    lggpu_rt_detail::AsyncRingGuard ring;
    if (!ring.acquire()) return false;

    if (!ensure_bo(&g_f32.a128, &g_f32.a128_bytes, a_bytes) ||
        !ensure_bo(&g_f32.c128, &g_f32.c128_bytes, c_bytes)) {
        return false;
    }
    float* a_dst = static_cast<float*>(g_f32.a128->cpu);
    pack_fgemm32_128x128_a(a, m, k, lda, nbr, nchunks, a_dst);
    std::memset(a_dst + a_pack_floats, 0,
                static_cast<size_t>(kFgemm32_128x128PadFloats) * sizeof(float));

    constexpr size_t tail_bytes =
        static_cast<size_t>(kFgemm32_128x128PadFloats) * sizeof(float);
    auto pack_b128 = [&](lggpu_bo* bo, size_t data_floats) {
        float* b_dst = static_cast<float*>(bo->cpu);
        pack_fgemm32_128x128_b(b, k, n, ldb, b_trans_nk, nbc, nchunks, b_dst);
        /* The pipeline's last iteration reads two chunks beyond the pack. */
        std::memset(b_dst + data_floats, 0, tail_bytes);
    };
    lggpu_bo* b_bo = nullptr;
    const size_t b_cap = f32_bcache_cap_bytes();
    if (b_cache_ok && b_cap > 0) {
        ensure_f32_cache_hooks_locked();
        /* Encode the 128x128 pack dimensions in the F32 cache key so its
         * kmax*n_pad*4 want formula equals nbc*nchunks*8192 (the pack data),
         * and pass tail_bytes so cache byte accounting includes the 16 KiB
         * pipeline tail. */
        b_bo = g_f32.b128_cache.get_or_insert(
            b,
            static_cast<size_t>(n) * static_cast<size_t>(k),
            k,
            n,
            nchunks * 16,
            nbc * 128,
            ldb,
            b_trans_nk,
            b_cap,
            [](size_t want) -> lggpu_bo* {
                return lggpu_rt_alloc_gtt(want + tail_bytes, false);
            },
            [&](lggpu_bo* bo, size_t want) {
                pack_b128(bo, want / sizeof(float));
            },
            drop_f32_bo,
            f32_before_evict,
            tail_bytes);
    }
    if (!b_bo) {
        if (!ensure_bo(&g_f32.b128, &g_f32.b128_bytes, b_bytes)) return false;
        b_bo = g_f32.b128;
        pack_b128(b_bo, static_cast<size_t>(b_pack_floats));
    }

    std::vector<uint8_t> ka(ka_bytes, 0);
    const uint64_t args[7] = {
        g_f32.a128->va,
        b_bo->va,
        g_f32.c128->va,
        static_cast<uint64_t>(c_stride),
        static_cast<uint64_t>(nbc),
        static_cast<uint64_t>(log2nbc),
        static_cast<uint64_t>(nchunks)};
    if (!lggpu_rt_kernel_build_kernarg(
            img, args, 7u, ka.data(), ka.size(), items, 1u, 256u)) {
        return false;
    }

    if (lggpu_rt_env_str("LGGPU_F32_TRACE") != nullptr) {
        std::fprintf(stderr,
                     "fgemm32_128x128 m=%lld n=%lld k=%lld blocks=%lld nbr=%lld nbc=%lld nchunks=%lld\n",
                     static_cast<long long>(m),
                     static_cast<long long>(n),
                     static_cast<long long>(k),
                     static_cast<long long>(blocks),
                     static_cast<long long>(nbr),
                     static_cast<long long>(nbc),
                     static_cast<long long>(nchunks));
    }

    lggpu_launch_params lp;
    lggpu_blas_init_launch_params(
        &lp, img, 0u, 32768u, ka.data(), static_cast<uint32_t>(ka.size()), items, 256u, true);
    if (lggpu_rt_launch_run(&lp) != 0) return false;

    const float* c_src = static_cast<const float*>(g_f32.c128->cpu);
    writeback_fgemm32_128x128(c_src, m, n, c_stride, c, ldc);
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
    bool b_cache_ok,
    const float* bias = nullptr,
    const BPackCallback* b_pack_cb = nullptr) {
    if (m <= 0 || n <= 0 || k <= 0) return false;
    if (!b_pack_cb && lggpu_rt_env_i64("LGGPU_F32_128X128", 0, 0, 1, 0) != 0) {
        int64_t nbr = 0, nbc = 0, nchunks = 0, log2nbc = 0;
        if (fgemm32_128x128_shape_ok(m, n, k, &nbr, &nbc, &nchunks, &log2nbc)) {
            if (!run_fgemm32_128x128_core(
                    m, n, k, a, lda, b, ldb, b_trans_nk, c, ldc, b_cache_ok)) {
                return false;
            }
            if (bias) {
                lggpu_add_bias_rows_strided_f32(c, ldc, bias, m, n);
            }
            return true;
        }
    }
    const int64_t m_pad = ((m + 63) / 64) * 64;
    const int64_t row_blocks64 = m_pad / 64;
    if (row_blocks64 > 1024) return false;
    const int64_t max_n_blocks = std::max<int64_t>(1, 1024 / row_blocks64);
    const int64_t n_tile_max = std::min<int64_t>(max_n_blocks * 64, 2048);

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
            const bool is_last_k = (k0 + kc >= k);
            if (!launch_fgemm32_tile_async(
                    slot, &ring, pending, m, nc, kc, a + k0, lda, b, b_sub, b + b_sub, ldb, b_trans_nk,
                    b_cache_ok, c + n0, ldc, k0 > 0, (bias && is_last_k) ? (bias + n0) : nullptr,
                    b_pack_cb)) {
                return false;
            }
            ++tile_idx;
        }
    }
    unsigned drain_slot = 0u;
    const bool f32_trace = lggpu_rt_env_str("LGGPU_F32_TRACE") != nullptr;
    while (ring.peek_oldest_armed(&drain_slot)) {
        const auto dw0 = f32_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (lggpu_rt_wait_slot(drain_slot) != 0) return false;
        ring.mark_disarmed(drain_slot);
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
        float* const a_out = a_tmp.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * k >= 16384)
#endif
        for (int64_t r = 0; r < m; ++r) {
            float* drow = a_out + static_cast<size_t>(r) * static_cast<size_t>(k);
            for (int64_t kk = 0; kk < k; ++kk) {
                drow[kk] = a[kk * a_stride_in + r];
            }
        }
        a_ptr = a_out;
        a_stride = k;
    }

    if (!has_c) {
        const bool fuse_bias = (bias != nullptr && alpha == 1.0f);
        if (!run_fgemm32_core(
                m, n, k, a_ptr, a_stride, b, b_stride, b_trans_nk, c_out, c_out_stride,
                b_cache_ok, fuse_bias ? bias : nullptr)) {
            return false;
        }
        if (alpha != 1.0f) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * n >= 16384)
#endif
            for (int64_t r = 0; r < m; ++r) {
                float* drow = c_out + r * c_out_stride;
                for (int64_t j = 0; j < n; ++j) drow[j] *= alpha;
            }
        }
        if (bias && !fuse_bias) {
            lggpu_add_bias_rows_strided_f32(c_out, c_out_stride, bias, m, n);
        }
    } else {
        // Compute product into a scratch buffer so c_in == c_out aliasing and c_in_trans are both safe.
        thread_local std::vector<float> p_tmp;
        p_tmp.resize(static_cast<size_t>(m) * static_cast<size_t>(n));
        if (!run_fgemm32_core(m, n, k, a_ptr, a_stride, b, b_stride, b_trans_nk, p_tmp.data(), n, b_cache_ok)) {
            return false;
        }
        const float* const p_base = p_tmp.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * n >= 16384)
#endif
        for (int64_t r = 0; r < m; ++r) {
            const float* prow = p_base + static_cast<size_t>(r) * static_cast<size_t>(n);
            float* drow = c_out + r * c_out_stride;
            if (!c_in_trans) {
                const float* crow = c_in + r * c_in_stride;
                for (int64_t j = 0; j < n; ++j) drow[j] = alpha * prow[j] + beta * crow[j];
            } else {
                for (int64_t j = 0; j < n; ++j) drow[j] = alpha * prow[j] + beta * c_in[j * c_in_stride + r];
            }
        }
        if (bias) {
            lggpu_add_bias_rows_strided_f32(c_out, c_out_stride, bias, m, n);
        }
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
    // fgemm32_k64/k256 kernels have a 64-block row-decode loop (0x3e = 62);
    // strip M > 4096 so large spatial Conv shapes never exceed rows_real=64.
    constexpr int64_t kMaxFgemm32Rows = 4096;
    if (m > kMaxFgemm32Rows) {
        for (int64_t r0 = 0; r0 < m; r0 += kMaxFgemm32Rows) {
            const int64_t mb = std::min<int64_t>(kMaxFgemm32Rows, m - r0);
            if (!lggpu_gemm_f32_ex(
                    mb, n, k, 1.0f, a + r0 * lda, lda, false, b, 0, b_trans_nk,
                    0.0f, nullptr, 0, false, c + r0 * n, n, bias, false)) {
                return false;
            }
        }
        return true;
    }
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

bool lggpu_conv2d_gpu_f32(
    float* dst,
    const float* input,
    const float* weight,
    const float* bias,
    int64_t n,
    int64_t c_in,
    int64_t h_in,
    int64_t w_in,
    int64_t c_out,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w,
    int64_t groups) {
    if (!dst || !input || !weight) return false;
    if (n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0) {
        return false;
    }
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 || dil_h <= 0 || dil_w <= 0) {
        return false;
    }
    if (groups <= 0 || (c_in % groups) != 0 || (c_out % groups) != 0) return false;
    const int64_t eff_kh = (kh - 1) * dil_h + 1;
    const int64_t eff_kw = (kw - 1) * dil_w + 1;
    const int64_t h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int64_t w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return false;

    const int64_t cin_per_g = c_in / groups;
    const int64_t cout_per_g = c_out / groups;
    const int64_t k_gemm = cin_per_g * kh * kw;
    const int64_t spatial = h_out * w_out;
    const bool is_1x1_direct =
        (kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 && pad_h == 0 && pad_w == 0);
    // Use GPU im2col + fgemm32 when shape fits the cost envelope; for zero-copy
    // 1x1 pointwise conv, allow smaller shapes because there is no im2col cost.
    const bool use_gpu = is_1x1_direct
        ? (cout_per_g >= 32 && spatial >= 32 && k_gemm >= 32)
        : lggpu_gemm_f32_preferred(cout_per_g, k_gemm, spatial);
    if (!use_gpu) {
        return lggpu_conv2d_f32(
            dst, input, weight, bias, n, c_in, h_in, w_in, c_out,
            kh, kw, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups);
    }

    struct Im2ColCtx {
        const float* input;
        int64_t bi;
        int64_t g;
        int64_t c_in;
        int64_t cin_per_g;
        int64_t h_in;
        int64_t w_in;
        int64_t kh;
        int64_t kw;
        int64_t h_out;
        int64_t w_out;
        int64_t stride_h;
        int64_t stride_w;
        int64_t pad_h;
        int64_t pad_w;
        int64_t dil_h;
        int64_t dil_w;
        int64_t spatial;
    };
    auto im2col_into = [](void* raw_ctx, float* col_base, int64_t dst_stride) {
        const auto& cx = *static_cast<const Im2ColCtx*>(raw_ctx);
        const size_t tail_bytes = dst_stride > cx.spatial
            ? static_cast<size_t>(dst_stride - cx.spatial) * sizeof(float)
            : 0u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (cx.cin_per_g >= 8)
#endif
        for (int64_t ic_l = 0; ic_l < cx.cin_per_g; ++ic_l) {
            const int64_t ic = cx.g * cx.cin_per_g + ic_l;
            const float* in_plane = cx.input + (cx.bi * cx.c_in + ic) * cx.h_in * cx.w_in;
            for (int64_t r = 0; r < cx.kh; ++r) {
                for (int64_t s = 0; s < cx.kw; ++s) {
                    float* col_row = col_base +
                        static_cast<size_t>((ic_l * cx.kh + r) * cx.kw + s) *
                            static_cast<size_t>(dst_stride);
                    for (int64_t oh = 0; oh < cx.h_out; ++oh) {
                        const int64_t ih = oh * cx.stride_h - cx.pad_h + r * cx.dil_h;
                        float* dst_row = col_row + oh * cx.w_out;
                        if (ih < 0 || ih >= cx.h_in) {
                            std::memset(dst_row, 0, static_cast<size_t>(cx.w_out) * sizeof(float));
                            continue;
                        }
                        const float* in_row = in_plane + ih * cx.w_in;
                        if (cx.stride_w == 1 && cx.dil_w == 1) {
                            const int64_t ow_start = std::min<int64_t>(
                                cx.w_out, std::max<int64_t>(0, cx.pad_w - s));
                            const int64_t ow_end = std::min<int64_t>(
                                cx.w_out, std::max<int64_t>(0, cx.w_in + cx.pad_w - s));
                            if (ow_start > 0) {
                                std::memset(dst_row, 0, static_cast<size_t>(ow_start) * sizeof(float));
                            }
                            if (ow_end > ow_start) {
                                std::memcpy(
                                    dst_row + ow_start,
                                    in_row + (ow_start + s - cx.pad_w),
                                    static_cast<size_t>(ow_end - ow_start) * sizeof(float));
                            }
                            if (ow_end < cx.w_out) {
                                std::memset(
                                    dst_row + ow_end, 0,
                                    static_cast<size_t>(cx.w_out - ow_end) * sizeof(float));
                            }
                        } else {
                            for (int64_t ow = 0; ow < cx.w_out; ++ow) {
                                const int64_t iw = ow * cx.stride_w - cx.pad_w + s * cx.dil_w;
                                dst_row[ow] = (iw >= 0 && iw < cx.w_in) ? in_row[iw] : 0.0f;
                            }
                        }
                    }
                    if (tail_bytes > 0) {
                        std::memset(col_row + cx.spatial, 0, tail_bytes);
                    }
                }
            }
        }
    };

    const int64_t m_pad_g = ((cout_per_g + 63) / 64) * 64;
    const int64_t row_blocks_g = m_pad_g / 64;
    const int64_t n_tile_max_g =
        row_blocks_g > 0 ? std::max<int64_t>(1, 1024 / row_blocks_g) * 64 : 0;
    const bool direct_im2col_b =
        !is_1x1_direct && k_gemm <= 2048 && row_blocks_g <= 1024 && spatial <= n_tile_max_g &&
        lggpu_rt_init() == 0;

    thread_local std::vector<float> col_buf;
    if (!is_1x1_direct && !direct_im2col_b) {
        col_buf.resize(static_cast<size_t>(k_gemm) * static_cast<size_t>(spatial));
    }
    for (int64_t bi = 0; bi < n; ++bi) {
        for (int64_t g = 0; g < groups; ++g) {
            const float* w_g = weight + g * cout_per_g * k_gemm;
            float* out_g = dst + (bi * c_out + g * cout_per_g) * spatial;
            const float* b_g = bias ? (bias + g * cout_per_g) : nullptr;
            bool ok = false;
            if (direct_im2col_b) {
                Im2ColCtx cx{input, bi, g, c_in, cin_per_g, h_in, w_in, kh, kw, h_out, w_out,
                             stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, spatial};
                BPackCallback cb{im2col_into, &cx};
                ok = run_fgemm32_core(
                    cout_per_g, spatial, k_gemm, w_g, k_gemm, nullptr, 0, false,
                    out_g, spatial, false, nullptr, &cb);
            } else {
                const float* col_ptr = nullptr;
                if (is_1x1_direct) {
                    // Zero-copy fast path for 1x1 stride-1 unpadded pointwise conv.
                    col_ptr = input + (bi * c_in + g * cin_per_g) * spatial;
                } else {
                    Im2ColCtx cx{input, bi, g, c_in, cin_per_g, h_in, w_in, kh, kw, h_out, w_out,
                                 stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, spatial};
                    im2col_into(&cx, col_buf.data(), spatial);
                    col_ptr = col_buf.data();
                }
                ok = lggpu_gemm_f32_ex(
                    cout_per_g, spatial, k_gemm, 1.0f,
                    w_g, k_gemm, false,
                    col_ptr, spatial, false,
                    0.0f, nullptr, 0, false,
                    out_g, spatial, nullptr, false);
            }
            if (!ok) {
                return lggpu_conv2d_f32(
                    dst, input, weight, bias, n, c_in, h_in, w_in, c_out,
                    kh, kw, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups);
            }
            if (b_g) {
                lggpu_bias_add_f32(out_g, b_g, cout_per_g, spatial);
            }
        }
    }
    return true;
}

bool lggpu_conv2d_backward_input_gpu_f32(
    float* dinput,
    const float* doutput,
    const float* weight,
    int64_t n,
    int64_t c_in,
    int64_t h_in,
    int64_t w_in,
    int64_t c_out,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w) {
    if (!dinput || !doutput || !weight) return false;
    if (n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0) return false;
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 || dil_h <= 0 || dil_w <= 0) return false;
    const int64_t eff_kh = (kh - 1) * dil_h + 1;
    const int64_t eff_kw = (kw - 1) * dil_w + 1;
    const int64_t h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int64_t w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return false;

    const int64_t k_gemm = c_in * kh * kw;
    const int64_t out_hw = h_out * w_out;
    if (!lggpu_gemm_f32_preferred(k_gemm, c_out, out_hw)) {
        return lggpu_conv2d_backward_input_f32(
            dinput, doutput, weight, n, c_in, h_in, w_in, c_out,
            kh, kw, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w);
    }

    const int64_t in_chw = c_in * h_in * w_in;
    const int64_t out_chw = c_out * out_hw;
    thread_local std::vector<float> col_buf;
    col_buf.resize(static_cast<size_t>(k_gemm) * static_cast<size_t>(out_hw));

    for (int64_t bi = 0; bi < n; ++bi) {
        const float* dy = doutput + bi * out_chw;
        // col[k_gemm, out_hw] = weight^T[k_gemm, c_out] @ dy[c_out, out_hw]
        if (!lggpu_gemm_f32_ex(
                k_gemm, out_hw, c_out, 1.0f,
                weight, k_gemm, true,
                dy, out_hw, false,
                0.0f, nullptr, 0, false,
                col_buf.data(), out_hw, nullptr, false)) {
            return lggpu_conv2d_backward_input_f32(
                dinput, doutput, weight, n, c_in, h_in, w_in, c_out,
                kh, kw, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w);
        }
        if (!lggpu_col2im_f32(
                dinput + bi * in_chw, col_buf.data(), c_in, h_in, w_in, kh, kw,
                stride_h, stride_w, pad_h, pad_w, dil_h, dil_w)) {
            return false;
        }
    }
    return true;
}

bool lggpu_conv2d_backward_weight_gpu_f32(
    float* dweight,
    float* dbias,
    const float* doutput,
    const float* input,
    int64_t n,
    int64_t c_in,
    int64_t h_in,
    int64_t w_in,
    int64_t c_out,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w) {
    if (!dweight || !doutput || !input) return false;
    if (n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0) return false;
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 || dil_h <= 0 || dil_w <= 0) return false;
    const int64_t eff_kh = (kh - 1) * dil_h + 1;
    const int64_t eff_kw = (kw - 1) * dil_w + 1;
    const int64_t h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int64_t w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return false;

    const int64_t k_gemm = c_in * kh * kw;
    const int64_t out_hw = h_out * w_out;
    if (!lggpu_gemm_f32_preferred(c_out, out_hw, k_gemm)) {
        return lggpu_conv2d_backward_weight_f32(
            dweight, dbias, doutput, input, n, c_in, h_in, w_in, c_out,
            kh, kw, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w);
    }

    const int64_t in_chw = c_in * h_in * w_in;
    const int64_t out_chw = c_out * out_hw;
    if (dbias) std::memset(dbias, 0, static_cast<size_t>(c_out) * sizeof(float));

    struct Im2ColTransCtx {
        const float* in_b;
        int64_t c_in, h_in, w_in, kh, kw, h_out, w_out;
        int64_t stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, k_gemm;
    };
    auto im2col_trans_into = [](void* raw_ctx, float* b_dst, int64_t dst_stride) {
        const auto& cx = *static_cast<const Im2ColTransCtx*>(raw_ctx);
        const int64_t in_hw = cx.h_in * cx.w_in;
        const size_t tail_bytes = dst_stride > cx.k_gemm
            ? static_cast<size_t>(dst_stride - cx.k_gemm) * sizeof(float)
            : 0u;
        // Iterate spatial output rows in the outer loop so writes to WC B-slot are contiguous along cc.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (cx.h_out * cx.w_out * cx.k_gemm >= 16384)
#endif
        for (int64_t oh = 0; oh < cx.h_out; ++oh) {
            for (int64_t ow = 0; ow < cx.w_out; ++ow) {
                float* drow = b_dst + static_cast<size_t>(oh * cx.w_out + ow) * static_cast<size_t>(dst_stride);
                int64_t cc = 0;
                for (int64_t ic = 0; ic < cx.c_in; ++ic) {
                    const float* in_ch = cx.in_b + ic * in_hw;
                    for (int64_t r = 0; r < cx.kh; ++r) {
                        const int64_t ih = oh * cx.stride_h - cx.pad_h + r * cx.dil_h;
                        if (ih < 0 || ih >= cx.h_in) {
                            for (int64_t s = 0; s < cx.kw; ++s) drow[cc++] = 0.0f;
                            continue;
                        }
                        const float* in_row = in_ch + ih * cx.w_in;
                        for (int64_t s = 0; s < cx.kw; ++s) {
                            const int64_t iw = ow * cx.stride_w - cx.pad_w + s * cx.dil_w;
                            drow[cc++] = (iw >= 0 && iw < cx.w_in) ? in_row[iw] : 0.0f;
                        }
                    }
                }
                if (tail_bytes > 0) std::memset(drow + cx.k_gemm, 0, tail_bytes);
            }
        }
    };

    const int64_t m_pad_w = ((c_out + 63) / 64) * 64;
    const int64_t row_blocks_w = m_pad_w / 64;
    const int64_t n_tile_max_w =
        row_blocks_w > 0 ? std::max<int64_t>(1, 1024 / row_blocks_w) * 64 : 0;
    const bool direct_trans_b =
        (n == 1) && out_hw <= 2048 && row_blocks_w <= 1024 && k_gemm <= n_tile_max_w &&
        lggpu_rt_init() == 0;

    thread_local std::vector<float> col_buf;
    if (!direct_trans_b) {
        col_buf.resize(static_cast<size_t>(k_gemm) * static_cast<size_t>(out_hw));
    }

    for (int64_t bi = 0; bi < n; ++bi) {
        const float* dy = doutput + bi * out_chw;
        bool ok = false;
        if (direct_trans_b) {
            Im2ColTransCtx cx{input + bi * in_chw, c_in, h_in, w_in, kh, kw, h_out, w_out,
                              stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, k_gemm};
            BPackCallback cb{im2col_trans_into, &cx};
            ok = run_fgemm32_core(
                c_out, k_gemm, out_hw, dy, out_hw, nullptr, 0, false,
                dweight, k_gemm, false, nullptr, &cb);
        } else {
            if (!lggpu_im2col_f32(
                    col_buf.data(), input + bi * in_chw, c_in, h_in, w_in, kh, kw,
                    stride_h, stride_w, pad_h, pad_w, dil_h, dil_w)) {
                return false;
            }
            const float beta = (bi == 0) ? 0.0f : 1.0f;
            // dweight[c_out, k_gemm] = dy[c_out, out_hw] @ col^T[out_hw, k_gemm] + beta * dweight
            ok = lggpu_gemm_f32_ex(
                c_out, k_gemm, out_hw, 1.0f,
                dy, out_hw, false,
                col_buf.data(), out_hw, true,
                beta, (bi == 0) ? nullptr : dweight, k_gemm, false,
                dweight, k_gemm, nullptr, false);
        }
        if (!ok) {
            return lggpu_conv2d_backward_weight_f32(
                dweight, dbias, doutput, input, n, c_in, h_in, w_in, c_out,
                kh, kw, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w);
        }
        if (dbias) {
            for (int64_t co = 0; co < c_out; ++co) {
                const float* drow = dy + co * out_hw;
                float s = 0.0f;
                for (int64_t i = 0; i < out_hw; ++i) s += drow[i];
                dbias[co] += s;
            }
        }
    }
    return true;
}

} // extern "C"
