/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"
#include "rt_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct FGemm32State {
    std::mutex mu;
    lggpu_bo* a = nullptr;
    size_t a_bytes = 0;
    lggpu_bo* b = nullptr;
    size_t b_bytes = 0;
    lggpu_bo* c = nullptr;
    size_t c_bytes = 0;
    lggpu_bo* tickets = nullptr;
    size_t t_bytes = 0;
} g_f32;

bool ensure_bo(lggpu_bo** bo, size_t* have, size_t want) {
    if (*bo && *have >= want) return true;
    if (*bo) lggpu_rt_free_internal(*bo);
    *bo = lggpu_rt_alloc_gtt(want, false);
    if (!*bo) {
        *have = 0;
        return false;
    }
    *have = want;
    return true;
}

int64_t pick_fgemm32_kmax(int64_t kc) {
    if (kc <= 64) return 64;
    if (kc <= 256) return 256;
    static constexpr int64_t tiers[4] = {512, 1024, 1792, 2048};
    for (int64_t t : tiers) {
        if (kc <= t) return t;
    }
    return 0;
}

bool launch_fgemm32_tile(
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
    const int64_t kmax = pick_fgemm32_kmax(kc);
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

    if (!ensure_bo(&g_f32.a, &g_f32.a_bytes, a_bytes) ||
        !ensure_bo(&g_f32.b, &g_f32.b_bytes, b_bytes) ||
        !ensure_bo(&g_f32.c, &g_f32.c_bytes, c_bytes) ||
        !ensure_bo(&g_f32.tickets, &g_f32.t_bytes, t_bytes)) {
        return false;
    }

    std::memset(g_f32.a->cpu, 0, a_bytes);
    std::memset(g_f32.b->cpu, 0, b_bytes);
    std::memset(g_f32.c->cpu, 0, c_bytes);
    std::memset(g_f32.tickets->cpu, 0, t_bytes);

    /* Pack K-major A[kc][m_pad] */
    {
        float* dst = static_cast<float*>(g_f32.a->cpu);
        for (int64_t kk = 0; kk < kc; ++kk) {
            const float* src = a + kk;
            float* col = dst + kk * m_pad;
            for (int64_t i = 0; i < m; ++i) {
                col[i] = src[i * lda];
            }
        }
    }

    /* Pack B[kc][n_pad] */
    {
        float* bdst = static_cast<float*>(g_f32.b->cpu);
        if (!b_trans_nk) {
            for (int64_t kk = 0; kk < kc; ++kk) {
                std::memcpy(bdst + kk * n_pad, b + kk * ldb, static_cast<size_t>(nc) * 4u);
            }
        } else {
            /* b is [nc][k_full] with row stride ldb -> B_nk[col][kk] */
            for (int64_t kk = 0; kk < kc; ++kk) {
                float* row = bdst + kk * n_pad;
                for (int64_t col = 0; col < nc; ++col) {
                    row[col] = b[col * ldb + kk];
                }
            }
        }
    }

    const uint32_t ka_hdr = lggpu_rt_kernel_kernarg_bytes(img);
    std::vector<uint8_t> ka(ka_hdr + 16u, 0);
    const uint64_t ptrs[8] = {
        g_f32.a->va,
        g_f32.b->va,
        g_f32.c->va,
        static_cast<uint64_t>(n_pad) | (static_cast<uint64_t>(m_pad) << 16),
        g_f32.tickets->va,
        0, 0, 0};
    const uint32_t arg_cnt = std::min<uint32_t>(lggpu_rt_kernel_arg_count(img), 8u);
    for (uint32_t i = 0; i < arg_cnt; ++i) {
        lggpu_kernel_arg_desc ad{};
        if (!lggpu_rt_kernel_arg(img, i, &ad) || ad.off + ad.size > ka.size()) return false;
        if (ad.kind == 1) {
            std::memcpy(ka.data() + ad.off, &ptrs[i], 8);
        } else {
            uint32_t v = static_cast<uint32_t>(ptrs[i]);
            std::memcpy(ka.data() + ad.off, &v, ad.size);
        }
    }
    lggpu_rt_write_record(ka.data(), ka_hdr - 100u, items, 1u, 32u);

    if (lggpu_rt_kernel_version(img) < 6) {
        uint32_t* code = static_cast<uint32_t*>(lggpu_rt_kernel_code_cpu(img, 0));
        if (!code) return false;
        code[2] = static_cast<uint32_t>(g_f32.a->va);
        code[4] = static_cast<uint32_t>(g_f32.a->va >> 32);
        code[6] = static_cast<uint32_t>(g_f32.b->va);
        code[8] = static_cast<uint32_t>(g_f32.b->va >> 32);
    }

    lggpu_launch_params lp{};
    lp.prog_va = lggpu_rt_kernel_prog_va(img, 0);
    lp.sgpr = lggpu_rt_kernel_sgpr(img);
    lp.vgpr = lggpu_rt_kernel_vgpr(img);
    lp.lds = 16384u;
    lp.skip_sm_zero = true;
    lp.kernarg = ka.data();
    lp.kernarg_size = static_cast<uint32_t>(ka.size());
    lp.grid[0] = 32u * blocks;
    lp.grid[1] = 1;
    lp.grid[2] = 1;
    lp.wg[0] = 32;
    lp.wg[1] = 1;
    lp.wg[2] = 1;

    if (lggpu_rt_launch_run(&lp) != 0) return false;

    const float* csrc = static_cast<const float*>(g_f32.c->cpu);
    for (int64_t r = 0; r < m; ++r) {
        const float* sr = csrc + r * n_pad;
        float* dr = c_dst + r * ldc;
        if (!accumulate) {
            std::memcpy(dr, sr, static_cast<size_t>(nc) * 4u);
        } else {
            for (int64_t col = 0; col < nc; ++col) dr[col] += sr[col];
        }
    }
    return true;
}

} // namespace

extern "C" {

bool lggpu_gemm_f32_preferred(int64_t m, int64_t k, int64_t n) {
    if (m < 32 || n < 32 || k <= 0) return false;
    const int64_t m_pad = ((m + 63) / 64) * 64;
    if ((m_pad / 32) > 1024) return false;
    const double flops = 2.0 * static_cast<double>(m) * k * n;
    const double chunks = static_cast<double>((k + 2047) / 2048);
    const double dev_ms = 0.24 * chunks + flops * 0.021e-6;
    const double host_ms = flops * 0.145e-6;
    return dev_ms < host_ms * 0.9;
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
    for (int64_t n0 = 0; n0 < n; n0 += n_tile_max) {
        const int64_t nc = std::min(n_tile_max, n - n0);
        for (int64_t k0 = 0; k0 < k; k0 += 2048) {
            const int64_t kc = std::min<int64_t>(2048, k - k0);
            const float* b_ptr = b_trans_nk ? (b + n0 * k + k0) : (b + k0 * n + n0);
            if (!launch_fgemm32_tile(
                    m, nc, kc, a + k0, astride, b_ptr, ldb, b_trans_nk,
                    c + n0, n, k0 > 0)) {
                return false;
            }
        }
    }
    if (bias) {
        lggpu_add_bias_rows_strided_f32(c, n, bias, m, n);
    }
    return true;
}

} // extern "C"
