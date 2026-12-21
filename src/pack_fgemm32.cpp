/* SPDX-License-Identifier: MIT */
#include "lggpu_rt_pack.h"

#if defined(__loongarch_sx)
#include <lsxintrin.h>
#endif
#include <cstdint>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

void pack_fgemm32_k_major_transposed(
    const float* __restrict__ src,
    int64_t rows,
    int64_t rows_pad,
    int64_t kc,
    int64_t ld_src,
    float* __restrict__ dst) {
    const int64_t n_k4 = (kc + 3) / 4;
    const size_t tail_bytes = rows_pad > rows ? static_cast<size_t>(rows_pad - rows) * 4u : 0u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows * kc >= 8192)
#endif
    for (int64_t kb = 0; kb < n_k4; ++kb) {
        const int64_t kk0 = kb * 4;
        if (kk0 + 4 <= kc) {
            float* d0 = dst + (kk0 + 0) * rows_pad;
            float* d1 = dst + (kk0 + 1) * rows_pad;
            float* d2 = dst + (kk0 + 2) * rows_pad;
            float* d3 = dst + (kk0 + 3) * rows_pad;
            int64_t r = 0;
#if defined(__loongarch_sx)
            // Stage 64 floats per output row in L1 so writes to GTT/WC memory
            // are sequential 256-byte bursts instead of striping 4 pages apart.
            constexpr int64_t kChunk = 64;
            alignas(32) float buf[4][kChunk];
            for (; r + kChunk <= rows; r += kChunk) {
                for (int64_t off = 0; off < kChunk; off += 4) {
                    const int64_t rr = r + off;
                    const __m128i r0 = __lsx_vld(src + (rr + 0) * ld_src + kk0, 0);
                    const __m128i r1 = __lsx_vld(src + (rr + 1) * ld_src + kk0, 0);
                    const __m128i r2 = __lsx_vld(src + (rr + 2) * ld_src + kk0, 0);
                    const __m128i r3 = __lsx_vld(src + (rr + 3) * ld_src + kk0, 0);
                    const __m128i t0 = __lsx_vilvl_w(r1, r0);
                    const __m128i t1 = __lsx_vilvh_w(r1, r0);
                    const __m128i t2 = __lsx_vilvl_w(r3, r2);
                    const __m128i t3 = __lsx_vilvh_w(r3, r2);
                    __lsx_vst(__lsx_vilvl_d(t2, t0), &buf[0][off], 0);
                    __lsx_vst(__lsx_vilvh_d(t2, t0), &buf[1][off], 0);
                    __lsx_vst(__lsx_vilvl_d(t3, t1), &buf[2][off], 0);
                    __lsx_vst(__lsx_vilvh_d(t3, t1), &buf[3][off], 0);
                }
                std::memcpy(d0 + r, buf[0], sizeof(buf[0]));
                std::memcpy(d1 + r, buf[1], sizeof(buf[1]));
                std::memcpy(d2 + r, buf[2], sizeof(buf[2]));
                std::memcpy(d3 + r, buf[3], sizeof(buf[3]));
            }
#endif
            for (; r + 4 <= rows; r += 4) {
#if defined(__loongarch_sx)
                const float* s0 = src + (r + 0) * ld_src + kk0;
                const float* s1 = src + (r + 1) * ld_src + kk0;
                const float* s2 = src + (r + 2) * ld_src + kk0;
                const float* s3 = src + (r + 3) * ld_src + kk0;
                const __m128i r0 = __lsx_vld(s0, 0);
                const __m128i r1 = __lsx_vld(s1, 0);
                const __m128i r2 = __lsx_vld(s2, 0);
                const __m128i r3 = __lsx_vld(s3, 0);
                const __m128i t0 = __lsx_vilvl_w(r1, r0);
                const __m128i t1 = __lsx_vilvh_w(r1, r0);
                const __m128i t2 = __lsx_vilvl_w(r3, r2);
                const __m128i t3 = __lsx_vilvh_w(r3, r2);
                __lsx_vst(__lsx_vilvl_d(t2, t0), d0 + r, 0);
                __lsx_vst(__lsx_vilvh_d(t2, t0), d1 + r, 0);
                __lsx_vst(__lsx_vilvl_d(t3, t1), d2 + r, 0);
                __lsx_vst(__lsx_vilvh_d(t3, t1), d3 + r, 0);
#else
                for (int lane = 0; lane < 4; ++lane) {
                    const float* sr = src + (r + lane) * ld_src + kk0;
                    d0[r + lane] = sr[0];
                    d1[r + lane] = sr[1];
                    d2[r + lane] = sr[2];
                    d3[r + lane] = sr[3];
                }
#endif
            }
            for (; r < rows; ++r) {
                const float* sr = src + r * ld_src + kk0;
                d0[r] = sr[0];
                d1[r] = sr[1];
                d2[r] = sr[2];
                d3[r] = sr[3];
            }
            if (tail_bytes > 0) {
                std::memset(d0 + rows, 0, tail_bytes);
                std::memset(d1 + rows, 0, tail_bytes);
                std::memset(d2 + rows, 0, tail_bytes);
                std::memset(d3 + rows, 0, tail_bytes);
            }
        } else {
            for (int64_t kk = kk0; kk < kc; ++kk) {
                float* col = dst + kk * rows_pad;
                for (int64_t r = 0; r < rows; ++r) {
                    col[r] = src[r * ld_src + kk];
                }
                if (tail_bytes > 0) {
                    std::memset(col + rows, 0, tail_bytes);
                }
            }
        }
    }
}

} // namespace

extern "C" {

void lggpu_pack_fgemm32_a_k_major(
    const float* a,
    int64_t m,
    int64_t m_pad,
    int64_t kc,
    int64_t lda,
    float* dst) {
    pack_fgemm32_k_major_transposed(a, m, m_pad, kc, lda, dst);
}

void lggpu_pack_fgemm32_b(
    const float* b,
    int64_t kc,
    int64_t nc,
    int64_t n_pad,
    int64_t ldb,
    int b_trans_nk,
    float* dst) {
    if (b_trans_nk != 0) {
        pack_fgemm32_k_major_transposed(b, nc, n_pad, kc, ldb, dst);
        return;
    }
    const size_t tail_bytes = n_pad > nc ? static_cast<size_t>(n_pad - nc) * 4u : 0u;
    if (nc == n_pad && ldb == nc && kc * n_pad < 16384) {
        std::memcpy(dst, b, static_cast<size_t>(kc) * static_cast<size_t>(nc) * 4u);
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (kc * n_pad >= 16384)
#endif
    for (int64_t kk = 0; kk < kc; ++kk) {
        float* row = dst + kk * n_pad;
        std::memcpy(row, b + kk * ldb, static_cast<size_t>(nc) * 4u);
        if (tail_bytes > 0) std::memset(row + nc, 0, tail_bytes);
    }
}

void lggpu_writeback_fgemm32_tile(
    const float* c_src,
    int64_t m,
    int64_t nc,
    int64_t n_pad,
    float* c_dst,
    int64_t ldc,
    int accumulate,
    const float* bias_row) {
    if (accumulate == 0 && bias_row == nullptr && nc == n_pad && ldc == nc && m * nc < 32768) {
        std::memcpy(c_dst, c_src, static_cast<size_t>(m) * static_cast<size_t>(nc) * 4u);
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * nc >= 32768)
#endif
    for (int64_t r = 0; r < m; ++r) {
        const float* sr = c_src + r * n_pad;
        float* dr = c_dst + r * ldc;
        if (accumulate == 0) {
            if (bias_row == nullptr) {
                std::memcpy(dr, sr, static_cast<size_t>(nc) * 4u);
            } else {
                int64_t col = 0;
#if defined(__loongarch_sx)
                for (; col + 4 <= nc; col += 4) {
                    const __m128 vs = reinterpret_cast<__m128>(__lsx_vld(sr + col, 0));
                    const __m128 vb = reinterpret_cast<__m128>(__lsx_vld(bias_row + col, 0));
                    __lsx_vst(reinterpret_cast<__m128i>(__lsx_vfadd_s(vs, vb)), dr + col, 0);
                }
#endif
                for (; col < nc; ++col) dr[col] = sr[col] + bias_row[col];
            }
        } else {
            int64_t col = 0;
#if defined(__loongarch_sx)
            for (; col + 4 <= nc; col += 4) {
                const __m128 vd = reinterpret_cast<__m128>(__lsx_vld(dr + col, 0));
                const __m128 vs = reinterpret_cast<__m128>(__lsx_vld(sr + col, 0));
                __m128 sum = __lsx_vfadd_s(vd, vs);
                if (bias_row != nullptr) {
                    const __m128 vb = reinterpret_cast<__m128>(__lsx_vld(bias_row + col, 0));
                    sum = __lsx_vfadd_s(sum, vb);
                }
                __lsx_vst(reinterpret_cast<__m128i>(sum), dr + col, 0);
            }
#endif
            if (bias_row == nullptr) {
                for (; col < nc; ++col) dr[col] += sr[col];
            } else {
                for (; col < nc; ++col) dr[col] += sr[col] + bias_row[col];
            }
        }
    }
}

} // extern "C"
