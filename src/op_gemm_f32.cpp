/* SPDX-License-Identifier: MIT */
#include "blas_internal.h"
#include "lggpu_blas.h"
#include "lggpu_rt_gemm.hpp"
#include "rt_internal.h"

#include <algorithm>
#include <cstdio>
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
} g_f32;

struct PendingFGemmTile {
    bool valid = false;
    int64_t m = 0;
    int64_t nc = 0;
    int64_t n_pad = 0;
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
        csrc, p.m, p.nc, p.n_pad, p.c_dst, p.ldc, p.accumulate);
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
    const float* b,
    int64_t ldb,
    bool b_trans_nk,
    float* c_dst,
    int64_t ldc,
    bool accumulate) {
    const int64_t m_pad = ((m + 63) / 64) * 64;
    const int64_t n_pad = ((nc + 63) / 64) * 64;
    const int64_t kmax = lggpu::rt::gemm::pick_fgemm32_kmax(kc);
    if (kmax == 0) return false;

    char fname[64];
    std::snprintf(fname, sizeof(fname), "fgemm32_k%lld.lgb", static_cast<long long>(kmax));
    const lggpu_kernel_image* img = lggpu_rt_load_kernel(fname);
    if (!img) return false;

    const uint32_t rows_real = static_cast<uint32_t>(m_pad / 32);
    const uint32_t cols = static_cast<uint32_t>(n_pad / 64);
    const uint32_t blocks = rows_real * cols;
    if (blocks == 0 || blocks > 1024) return false;
    const uint32_t items = blocks * 32u;

    const int64_t pad_rows = 64 * 16;
    const size_t a_bytes = static_cast<size_t>(m_pad + pad_rows) * static_cast<size_t>(kmax) * 4u;
    const size_t b_bytes = static_cast<size_t>(kmax) * static_cast<size_t>(n_pad) * 4u;
    const size_t c_bytes = static_cast<size_t>(m_pad + pad_rows) * static_cast<size_t>(n_pad) * 4u;
    const size_t t_bytes = 64u << 10;

    if (pending[slot].valid) {
        if (!ring->wait_slot(slot)) return false;
        writeback_fgemm32_slot(slot, pending);
    }

    if (!ensure_bo(&g_f32.a[slot], &g_f32.a_bytes[slot], a_bytes) ||
        !ensure_bo(&g_f32.b[slot], &g_f32.b_bytes[slot], b_bytes) ||
        !ensure_bo(&g_f32.c[slot], &g_f32.c_bytes[slot], c_bytes) ||
        !ensure_bo(&g_f32.tickets[slot], &g_f32.t_bytes[slot], t_bytes)) {
        return false;
    }

    std::memset(g_f32.tickets[slot]->cpu, 0, t_bytes);

    float* a_dst = static_cast<float*>(g_f32.a[slot]->cpu);
    float* b_dst = static_cast<float*>(g_f32.b[slot]->cpu);
    lggpu::rt::gemm::pack_fgemm32_a_k_major(
        a, m, m_pad, kc, lda, a_dst);
    if (kmax > kc) {
        std::memset(
            a_dst + static_cast<size_t>(kc) * static_cast<size_t>(m_pad),
            0,
            static_cast<size_t>(kmax - kc) * static_cast<size_t>(m_pad) * 4u);
    }
    lggpu::rt::gemm::pack_fgemm32_b(
        b, kc, nc, n_pad, ldb, b_trans_nk, b_dst);
    if (kmax > kc) {
        std::memset(
            b_dst + static_cast<size_t>(kc) * static_cast<size_t>(n_pad),
            0,
            static_cast<size_t>(kmax - kc) * static_cast<size_t>(n_pad) * 4u);
    }

    const uint32_t ka_hdr = lggpu_rt_kernel_kernarg_bytes(img);
    std::vector<uint8_t> ka(ka_hdr + 16u, 0);
    const uint64_t ptrs[8] = {
        g_f32.a[slot]->va,
        g_f32.b[slot]->va,
        g_f32.c[slot]->va,
        static_cast<uint64_t>(n_pad) | (static_cast<uint64_t>(m_pad) << 16),
        g_f32.tickets[slot]->va,
        0, 0, 0};
    if (!lggpu_rt_kernel_build_kernarg(
            img, ptrs, 8u, ka.data(), ka.size(), items, 1u, 32u)) {
        return false;
    }

    if (!lggpu_blas_patch_ab_code(img, slot, g_f32.a[slot]->va, g_f32.b[slot]->va)) return false;

    lggpu_launch_params lp;
    lggpu_blas_init_launch_params(
        &lp, img, slot, 16384u, ka.data(), static_cast<uint32_t>(ka.size()), 32u * blocks, 32u, true);

    __sync_synchronize();
    if (!ring->submit_slot(slot, &lp)) return false;

    pending[slot] = PendingFGemmTile{true, m, nc, n_pad, c_dst, ldc, accumulate};
    return true;
}

} // namespace

extern "C" {

bool lggpu_gemm_f32_preferred(int64_t m, int64_t k, int64_t n) {
    if (m < 32 || n < 32 || k <= 0) return false;
    const int64_t m_pad = ((m + 63) / 64) * 64;
    if ((m_pad / 32) > 1024) return false;
    return lggpu::rt::gemm::fp32_gemm_cost_preferred(m, k, n);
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
    if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0) return false;
    if (lggpu_rt_init() != 0) return false;

    const int64_t astride = lda > 0 ? lda : k;
    if (astride < k) return false;

    const int64_t m_pad = ((m + 63) / 64) * 64;
    const int64_t row_blocks32 = m_pad / 32;
    if (row_blocks32 > 1024) return false;
    const int64_t max_n_blocks = std::max<int64_t>(1, 1024 / row_blocks32);
    const int64_t n_tile_max = max_n_blocks * 64;
    const int64_t ldb = b_trans_nk ? k : n;

    std::lock_guard<std::mutex> lk(g_f32.mu);
    lggpu_rt_detail::AsyncRingGuard ring;
    if (!ring.acquire()) return false;

    PendingFGemmTile pending[2]{};
    unsigned tile_idx = 0u;
    for (int64_t n0 = 0; n0 < n; n0 += n_tile_max) {
        const int64_t nc = std::min(n_tile_max, n - n0);
        for (int64_t k0 = 0; k0 < k; k0 += 2048) {
            const int64_t kc = std::min<int64_t>(2048, k - k0);
            const float* b_ptr = b_trans_nk ? (b + n0 * k + k0) : (b + k0 * n + n0);
            const unsigned slot = tile_idx & 1u;
            if (!launch_fgemm32_tile_async(
                    slot, &ring, pending, m, nc, kc, a + k0, astride, b_ptr, ldb, b_trans_nk,
                    c + n0, n, k0 > 0)) {
                return false;
            }
            ++tile_idx;
        }
    }
    unsigned drain_slot = 0u;
    while (ring.pop_oldest_armed(&drain_slot)) {
        if (lggpu_rt_wait_slot(drain_slot) != 0) return false;
        writeback_fgemm32_slot(drain_slot, pending);
    }
    if (bias) {
        lggpu_add_bias_rows_strided_f32(c, n, bias, m, n);
    }
    return true;
}

} // extern "C"
