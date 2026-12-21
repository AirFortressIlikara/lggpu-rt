/* SPDX-License-Identifier: MIT */
#include "lggpu_rt_pack.h"

#if defined(__loongarch_sx)
#include <lsxintrin.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using v4f = float __attribute__((vector_size(16)));
using v4i = int32_t __attribute__((vector_size(16)));

inline float hsum4(v4f v) {
    return (v[0] + v[1]) + (v[2] + v[3]);
}

inline v4f load_u4(const float* p) {
    v4f v;
    std::memcpy(&v, p, sizeof(v4f));
    return v;
}

inline void store_u4(float* p, v4f v) {
    std::memcpy(p, &v, sizeof(v4f));
}

inline void lsx_scan_row_amax_sabs(
    const float* __restrict__ xr,
    int64_t k,
    float* out_amax,
    float* out_sabs) {
#if defined(__loongarch_sx)
    constexpr v4i kAbsMask = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    v4f vmax0 = {0.f, 0.f, 0.f, 0.f};
    v4f vmax1 = {0.f, 0.f, 0.f, 0.f};
    v4f vsum0 = {0.f, 0.f, 0.f, 0.f};
    v4f vsum1 = {0.f, 0.f, 0.f, 0.f};
    int64_t j = 0;
    for (; j + 8 <= k; j += 8) {
        v4f v0 = load_u4(xr + j);
        v4f v1 = load_u4(xr + j + 4);
        v4f a0 = reinterpret_cast<v4f>(reinterpret_cast<v4i>(v0) & kAbsMask);
        v4f a1 = reinterpret_cast<v4f>(reinterpret_cast<v4i>(v1) & kAbsMask);
        vmax0 = reinterpret_cast<v4f>(__lsx_vfmax_s(
            reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(a0)));
        vmax1 = reinterpret_cast<v4f>(__lsx_vfmax_s(
            reinterpret_cast<__m128>(vmax1), reinterpret_cast<__m128>(a1)));
        vsum0 += a0;
        vsum1 += a1;
    }
    v4f vm = reinterpret_cast<v4f>(__lsx_vfmax_s(
        reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(vmax1)));
    float amax = std::max(std::max(vm[0], vm[1]), std::max(vm[2], vm[3]));
    float sabs = hsum4(vsum0 + vsum1);
#else
    float amax = 0.0f;
    float sabs = 0.0f;
    int64_t j = 0;
#endif
    for (; j < k; ++j) {
        float v = std::fabs(xr[j]);
        sabs += v;
        if (v > amax) amax = v;
    }
    *out_amax = amax;
    *out_sabs = sabs;
}

inline float lsx_quant_row_with_amax(
    const float* __restrict__ xr,
    int8_t* __restrict__ qr,
    int64_t k,
    float amax) {
    const float sc = (amax > 1e-8f ? amax : 1e-8f) / 127.0f;
    const float inv = 1.0f / sc;
    int64_t qj = 0;
#if defined(__loongarch_sx)
    const v4f inv_v = {inv, inv, inv, inv};
    constexpr v4i kMin127 = {-127, -127, -127, -127};
    constexpr v4i kMax127 = {127, 127, 127, 127};
    for (; qj + 16 <= k; qj += 16) {
        auto q4 = [&](int64_t off) -> __m128i {
            v4f v = load_u4(xr + off);
            __m128i qi = __lsx_vftint_w_s(reinterpret_cast<__m128>(v * inv_v));
            return __lsx_vmax_w(
                reinterpret_cast<__m128i>(kMin127),
                __lsx_vmin_w(reinterpret_cast<__m128i>(kMax127), qi));
        };
        __m128i i0 = q4(qj + 0);
        __m128i i1 = q4(qj + 4);
        __m128i i2 = q4(qj + 8);
        __m128i i3 = q4(qj + 12);
        __m128i h0 = __lsx_vpickev_h(i1, i0);
        __m128i h1 = __lsx_vpickev_h(i3, i2);
        __m128i b = __lsx_vpickev_b(h1, h0);
        __lsx_vst(b, qr + qj, 0);
    }
#endif
    for (; qj < k; ++qj) {
        int v = static_cast<int>(std::lrintf(xr[qj] * inv));
        if (v > 127) v = 127;
        else if (v < -127) v = -127;
        qr[qj] = static_cast<int8_t>(v);
    }
    return sc;
}

inline float lsx_quant_row_f32_i8(
    const float* __restrict__ xr,
    int8_t* __restrict__ qr,
    int64_t k) {
    float amax = 0.0f, sabs = 0.0f;
    lsx_scan_row_amax_sabs(xr, k, &amax, &sabs);
    (void)sabs;
    return lsx_quant_row_with_amax(xr, qr, k, amax);
}

inline void lsx_transpose_4x16_store(
    const void* src0,
    const void* src1,
    const void* src2,
    const void* src3,
    int32_t* dst) {
#if defined(__loongarch_sx)
    const __m128i r0 = __lsx_vld(src0, 0);
    const __m128i r1 = __lsx_vld(src1, 0);
    const __m128i r2 = __lsx_vld(src2, 0);
    const __m128i r3 = __lsx_vld(src3, 0);
    const __m128i t0 = __lsx_vilvl_w(r1, r0);
    const __m128i t1 = __lsx_vilvh_w(r1, r0);
    const __m128i t2 = __lsx_vilvl_w(r3, r2);
    const __m128i t3 = __lsx_vilvh_w(r3, r2);
    __lsx_vst(__lsx_vilvl_d(t2, t0), dst + 0, 0);
    __lsx_vst(__lsx_vilvh_d(t2, t0), dst + 4, 0);
    __lsx_vst(__lsx_vilvl_d(t3, t1), dst + 8, 0);
    __lsx_vst(__lsx_vilvh_d(t3, t1), dst + 12, 0);
#else
    int32_t r0[4], r1[4], r2[4], r3[4];
    std::memcpy(r0, src0, 16);
    std::memcpy(r1, src1, 16);
    std::memcpy(r2, src2, 16);
    std::memcpy(r3, src3, 16);
    for (int c = 0; c < 4; ++c) {
        dst[c * 4 + 0] = r0[c];
        dst[c * 4 + 1] = r1[c];
        dst[c * 4 + 2] = r2[c];
        dst[c * 4 + 3] = r3[c];
    }
#endif
}

inline void lsx_transpose_4x16_b_to_lanes(
    const uint8_t* r0,
    const uint8_t* r1,
    const uint8_t* r2,
    const uint8_t* r3,
    int32_t* out0,
    int32_t* out1,
    int32_t* out2,
    int32_t* out3) {
#if defined(__loongarch_sx)
    const __m128i v0 = __lsx_vld(r0, 0);
    const __m128i v1 = __lsx_vld(r1, 0);
    const __m128i v2 = __lsx_vld(r2, 0);
    const __m128i v3 = __lsx_vld(r3, 0);
    const __m128i lo01 = __lsx_vilvl_b(v1, v0);
    const __m128i hi01 = __lsx_vilvh_b(v1, v0);
    const __m128i lo23 = __lsx_vilvl_b(v3, v2);
    const __m128i hi23 = __lsx_vilvh_b(v3, v2);
    __lsx_vst(__lsx_vilvl_h(lo23, lo01), out0, 0);
    __lsx_vst(__lsx_vilvh_h(lo23, lo01), out1, 0);
    __lsx_vst(__lsx_vilvl_h(hi23, hi01), out2, 0);
    __lsx_vst(__lsx_vilvh_h(hi23, hi01), out3, 0);
#else
    int32_t* outs[4] = {out0, out1, out2, out3};
    for (int g = 0; g < 4; ++g) {
        const int c0 = g * 4;
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + j;
            const uint32_t w = static_cast<uint32_t>(r0[c]) |
                (static_cast<uint32_t>(r1[c]) << 8) |
                (static_cast<uint32_t>(r2[c]) << 16) |
                (static_cast<uint32_t>(r3[c]) << 24);
            outs[g][j] = static_cast<int32_t>(w);
        }
    }
#endif
}

inline void lsx_transpose_16x16_b_xor(
    const uint8_t* src,
    int64_t stride,
    uint8_t xor_val,
    int32_t* dst) {
#if defined(__loongarch_sx)
    __m128i r[16];
    if (xor_val != 0) {
        const __m128i xv = __lsx_vreplgr2vr_b(static_cast<int>(xor_val));
        for (int i = 0; i < 16; ++i) {
            r[i] = __lsx_vxor_v(__lsx_vld(src + static_cast<size_t>(i) * stride, 0), xv);
        }
    } else {
        for (int i = 0; i < 16; ++i) {
            r[i] = __lsx_vld(src + static_cast<size_t>(i) * stride, 0);
        }
    }
    __m128i s1[16];
    for (int i = 0; i < 8; ++i) {
        s1[2 * i + 0] = __lsx_vilvl_b(r[2 * i + 1], r[2 * i]);
        s1[2 * i + 1] = __lsx_vilvh_b(r[2 * i + 1], r[2 * i]);
    }
    __m128i s2[16];
    for (int j = 0; j < 4; ++j) {
        s2[4 * j + 0] = __lsx_vilvl_h(s1[4 * j + 2], s1[4 * j + 0]);
        s2[4 * j + 1] = __lsx_vilvh_h(s1[4 * j + 2], s1[4 * j + 0]);
        s2[4 * j + 2] = __lsx_vilvl_h(s1[4 * j + 3], s1[4 * j + 1]);
        s2[4 * j + 3] = __lsx_vilvh_h(s1[4 * j + 3], s1[4 * j + 1]);
    }
    __m128i s3[16];
    for (int k = 0; k < 2; ++k) {
        for (int q = 0; q < 4; ++q) {
            s3[8 * k + 2 * q + 0] = __lsx_vilvl_w(s2[8 * k + 4 + q], s2[8 * k + q]);
            s3[8 * k + 2 * q + 1] = __lsx_vilvh_w(s2[8 * k + 4 + q], s2[8 * k + q]);
        }
    }
    for (int p = 0; p < 8; ++p) {
        __lsx_vst(__lsx_vilvl_d(s3[8 + p], s3[p]), dst + static_cast<size_t>(2 * p + 0) * 4, 0);
        __lsx_vst(__lsx_vilvh_d(s3[8 + p], s3[p]), dst + static_cast<size_t>(2 * p + 1) * 4, 0);
    }
#else
    for (int cc = 0; cc < 16; ++cc) {
        int32_t* out = dst + static_cast<size_t>(cc) * 4;
        for (int q = 0; q < 4; ++q) {
            const int r0 = q * 4;
            const uint32_t w =
                static_cast<uint32_t>(static_cast<uint8_t>(src[(r0 + 0) * stride + cc] ^ xor_val)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(src[(r0 + 1) * stride + cc] ^ xor_val)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(src[(r0 + 2) * stride + cc] ^ xor_val)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(src[(r0 + 3) * stride + cc] ^ xor_val)) << 24);
            out[q] = static_cast<int32_t>(w);
        }
    }
#endif
}

inline void pack_b_kn_tile32_16_full(
    const uint8_t* tile_base,
    int64_t row_stride,
    int32_t* out) {
    for (int rr_grp = 0; rr_grp < 4; ++rr_grp) {
        const uint8_t* r0 = tile_base + static_cast<size_t>(rr_grp * 4 + 0) * row_stride;
        const uint8_t* r1 = tile_base + static_cast<size_t>(rr_grp * 4 + 1) * row_stride;
        const uint8_t* r2 = tile_base + static_cast<size_t>(rr_grp * 4 + 2) * row_stride;
        const uint8_t* r3 = tile_base + static_cast<size_t>(rr_grp * 4 + 3) * row_stride;
        lsx_transpose_4x16_b_to_lanes(
            r0, r1, r2, r3,
            out + (0 * 4 + rr_grp) * 4,
            out + (1 * 4 + rr_grp) * 4,
            out + (2 * 4 + rr_grp) * 4,
            out + (3 * 4 + rr_grp) * 4);
        lsx_transpose_4x16_b_to_lanes(
            r0 + 16, r1 + 16, r2 + 16, r3 + 16,
            out + (4 * 4 + rr_grp) * 4,
            out + (5 * 4 + rr_grp) * 4,
            out + (6 * 4 + rr_grp) * 4,
            out + (7 * 4 + rr_grp) * 4);
    }
}

} // namespace

extern "C" {

float lggpu_lsx_sum_f32(const float* x, int64_t n) {
    v4f acc0 = {0.f, 0.f, 0.f, 0.f};
    v4f acc1 = {0.f, 0.f, 0.f, 0.f};
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 += load_u4(x + i);
        acc1 += load_u4(x + i + 4);
    }
    float s = hsum4(acc0 + acc1);
    for (; i < n; ++i) s += x[i];
    return s;
}

void lggpu_quant_rowwise_f32_i8(
    const float* x,
    int8_t* q_out,
    float* a_scale,
    int64_t m,
    int64_t k) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 8)
#endif
    for (int64_t r = 0; r < m; ++r) {
        a_scale[r] = lsx_quant_row_f32_i8(x + r * k, q_out + r * k, k);
    }
}

void lggpu_quant_rowwise_f32_i8_stats(
    const float* x,
    int8_t* q_out,
    float* a_scale,
    float* row_amax,
    float* row_sabs,
    int64_t m,
    int64_t k) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 8)
#endif
    for (int64_t r = 0; r < m; ++r) {
        float amax = 0.0f, sabs = 0.0f;
        lsx_scan_row_amax_sabs(x + r * k, k, &amax, &sabs);
        row_amax[r] = amax;
        row_sabs[r] = sabs;
        a_scale[r] = lsx_quant_row_with_amax(x + r * k, q_out + r * k, k, amax);
    }
}

float lggpu_quant_row_f32_i8_clamped(
    const float* x_row,
    int8_t* q_row,
    int64_t k,
    float clamp_amax) {
    return lsx_quant_row_with_amax(x_row, q_row, k, clamp_amax);
}

void lggpu_quant_rowwise_slice_f32_i8(
    const float* x,
    int8_t* q_out,
    float* a_scale,
    int64_t m,
    int64_t k_src,
    int64_t k_off,
    int64_t kc) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 8)
#endif
    for (int64_t r = 0; r < m; ++r) {
        a_scale[r] = lsx_quant_row_f32_i8(x + r * k_src + k_off, q_out + r * kc, kc);
    }
}

void lggpu_pack_a_i8(
    const int8_t* a,
    int64_t m_real,
    int64_t m_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed) {
    const int kb_count = static_cast<int>((kc + 15) / 16);
    const int tr_end = static_cast<int>(m_pad / 32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tr_end >= 2)
#endif
    for (int tr = 0; tr < tr_end; ++tr) {
        for (int kb = 0; kb < kb_count; ++kb) {
            int32_t* out = packed + (static_cast<size_t>(tr) * kb_stride + kb) * 128;
            const int col = kb * 16;
            const int rem_k = static_cast<int>(kc) - col;
            for (int g = 0; g < 8; ++g) {
                const int row0 = tr * 32 + 4 * g;
                if (row0 + 3 < m_real && rem_k >= 16) {
                    const int8_t* base = a + static_cast<size_t>(row0) * k_src + k_off + col;
                    lsx_transpose_4x16_store(
                        base + 0 * k_src, base + 1 * k_src, base + 2 * k_src, base + 3 * k_src,
                        out + 16 * g);
                    continue;
                }
                int32_t group[16];
                for (int j = 0; j < 4; ++j) {
                    const int row = row0 + j;
                    uint64_t p0 = 0, p1 = 0;
                    if (row < m_real && rem_k > 0) {
                        const int8_t* src = a + static_cast<size_t>(row) * k_src + k_off + col;
                        if (rem_k >= 16) {
                            std::memcpy(&p0, src, 8);
                            std::memcpy(&p1, src + 8, 8);
                        } else {
                            uint8_t tmp[16] = {0};
                            std::memcpy(tmp, src, static_cast<size_t>(rem_k));
                            std::memcpy(&p0, tmp, 8);
                            std::memcpy(&p1, tmp + 8, 8);
                        }
                    }
                    group[0 * 4 + j] = static_cast<int32_t>(static_cast<uint32_t>(p0));
                    group[1 * 4 + j] = static_cast<int32_t>(static_cast<uint32_t>(p0 >> 32));
                    group[2 * 4 + j] = static_cast<int32_t>(static_cast<uint32_t>(p1));
                    group[3 * 4 + j] = static_cast<int32_t>(static_cast<uint32_t>(p1 >> 32));
                }
                std::memcpy(out + 16 * g, group, sizeof(group));
            }
        }
        if (kb_count < kb_stride) {
            int32_t* tail = packed + (static_cast<size_t>(tr) * kb_stride + kb_count) * 128;
            std::memset(tail, 0, static_cast<size_t>(kb_stride - kb_count) * 128 * sizeof(int32_t));
        }
    }
}

void lggpu_pack_b_nk_i8(
    const int8_t* w_nk,
    int64_t n_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed) {
    const int kb_count = static_cast<int>((kc + 15) / 16);
    const int tc_end = static_cast<int>(nc_pad / 32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tc_end >= 2)
#endif
    for (int tc = 0; tc < tc_end; ++tc) {
        int32_t stage[128];
        for (int kb = 0; kb < kb_count; ++kb) {
            int32_t* out = packed + (static_cast<size_t>(tc) * kb_stride + kb) * 128;
            const int k_blk = kb * 16;
            const int rem_blk = static_cast<int>(kc) - k_blk;
            for (int g = 0; g < 8; ++g) {
                const int col0 = tc * 32 + 4 * g;
                if (col0 + 3 < nc_real && rem_blk >= 16) {
                    const int8_t* base = w_nk + static_cast<size_t>(n_off + col0) * k_src + k_off + k_blk;
                    lsx_transpose_4x16_store(
                        base + 0 * k_src, base + 1 * k_src, base + 2 * k_src, base + 3 * k_src,
                        stage + 16 * g);
                } else {
                    for (int w = 0; w < 4; ++w) {
                        const int k_rel = k_blk + 4 * w;
                        const int rem_k = static_cast<int>(kc) - k_rel;
                        for (int j = 0; j < 4; ++j) {
                            const int col = col0 + j;
                            uint32_t word = 0;
                            if (col < nc_real && rem_k > 0) {
                                const int8_t* src = w_nk + static_cast<size_t>(n_off + col) * k_src + k_off + k_rel;
                                if (rem_k >= 4) {
                                    std::memcpy(&word, src, 4);
                                } else {
                                    std::memcpy(&word, src, static_cast<size_t>(rem_k));
                                }
                            }
                            stage[(g * 4 + w) * 4 + j] = static_cast<int32_t>(word);
                        }
                    }
                }
            }
            std::memcpy(out, stage, sizeof(stage));
        }
        if (kb_count < kb_stride) {
            int32_t* tail = packed + (static_cast<size_t>(tc) * kb_stride + kb_count) * 128;
            std::memset(tail, 0, static_cast<size_t>(kb_stride - kb_count) * 128 * sizeof(int32_t));
        }
    }
}

void lggpu_pack_b_nk_i4_to_i8(
    const uint8_t* w_packed,
    const float* scales,
    int64_t group_size,
    int64_t n_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed,
    float* w_chunk_scale) {
    const int kb_count = static_cast<int>((kc + 15) / 16);
    const int tc_end = static_cast<int>(nc_pad / 32);
    const int64_t k_bytes = k_src / 2;
    const int64_t n_groups = k_src / group_size;
    const int64_t g_start = k_off / group_size;
    const int64_t g_end = (k_off + kc - 1) / group_size;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tc_end >= 4)
#endif
    for (int tc = 0; tc < tc_end; ++tc) {
        float inv_w_sc[32];
        const uint8_t* wr32[32];
        uint8_t lut[32][16];
        const int col_base = tc * 32;
        for (int cl = 0; cl < 32; ++cl) {
            const int col = col_base + cl;
            if (col < nc_real) {
                wr32[cl] = w_packed + static_cast<size_t>(n_off + col) * k_bytes;
                const float* sr = scales + static_cast<size_t>(n_off + col) * n_groups;
                float s_max = 0.0f;
                for (int64_t g = g_start; g <= g_end; ++g) {
                    float sv = std::fabs(sr[g]);
                    if (sv > s_max) s_max = sv;
                }
                float w_sc = (s_max > 1e-12f) ? (8.0f * s_max / 127.0f) : 1e-12f;
                w_chunk_scale[col] = w_sc;
                inv_w_sc[cl] = (s_max > 1e-12f) ? (1.0f / w_sc) : 0.0f;
            } else {
                wr32[cl] = nullptr;
                inv_w_sc[cl] = 0.0f;
            }
        }
        int64_t prev_g = -1;
        for (int kb = 0; kb < kb_count; ++kb) {
            const int64_t cur_g = (k_off + static_cast<int64_t>(kb) * 16) / group_size;
            if (cur_g != prev_g) {
                prev_g = cur_g;
                for (int cl = 0; cl < 32; ++cl) {
                    const int col = col_base + cl;
                    if (col < nc_real) {
                        const float sr_g = scales[static_cast<size_t>(n_off + col) * n_groups + cur_g];
                        const float mult = sr_g * inv_w_sc[cl];
                        uint8_t* L = lut[cl];
                        for (int u = 0; u < 16; ++u) {
                            const int q = (u < 8) ? u : (u - 16);
                            int v = static_cast<int>(std::lrintf(static_cast<float>(q) * mult));
                            if (v > 127) v = 127;
                            else if (v < -127) v = -127;
                            L[u] = static_cast<uint8_t>(static_cast<int8_t>(v));
                        }
                    }
                }
            }
            int32_t* out = packed + (static_cast<size_t>(tc) * kb_stride + kb) * 128;
            for (int lane = 0; lane < 32; ++lane) {
                const int k_rel = kb * 16 + 4 * (lane & 3);
                const int cl0 = 4 * (lane >> 2);
                const int rem_k = static_cast<int>(kc) - k_rel;
                const int64_t byte_off = (k_off + k_rel) / 2;
                for (int j = 0; j < 4; ++j) {
                    const int cl = cl0 + j;
                    uint32_t word = 0;
                    if (wr32[cl] != nullptr && rem_k > 0) {
                        const uint8_t* wr = wr32[cl] + byte_off;
                        const uint8_t* L = lut[cl];
                        const uint8_t b0 = wr[0];
                        word = static_cast<uint32_t>(L[b0 & 0x0fu]);
                        if (rem_k >= 2) word |= static_cast<uint32_t>(L[b0 >> 4]) << 8;
                        if (rem_k >= 3) {
                            const uint8_t b1 = wr[1];
                            word |= static_cast<uint32_t>(L[b1 & 0x0fu]) << 16;
                            if (rem_k >= 4) word |= static_cast<uint32_t>(L[b1 >> 4]) << 24;
                        }
                    }
                    out[lane * 4 + j] = static_cast<int32_t>(word);
                }
            }
        }
        if (kb_count < kb_stride) {
            int32_t* tail = packed + (static_cast<size_t>(tc) * kb_stride + kb_count) * 128;
            std::memset(tail, 0, static_cast<size_t>(kb_stride - kb_count) * 128 * sizeof(int32_t));
        }
    }
}

void lggpu_dequant_c_i32_f32(
    const int32_t* acc,
    const float* a_scale,
    const float* w_scale,
    float* out,
    int64_t m,
    int64_t n_total,
    int64_t n_off,
    int64_t nc) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 8)
#endif
    for (int64_t r = 0; r < m; ++r) {
        const int32_t* ar = acc + r * nc;
        float* yr = out + r * n_total + n_off;
        const float as = a_scale[r];
        const float* ws = w_scale + n_off;
        for (int64_t c = 0; c < nc; ++c) {
            yr[c] = static_cast<float>(ar[c]) * as * ws[c];
        }
    }
}

void lggpu_dequant_c_i32_f32_strided(
    const int32_t* acc,
    int64_t acc_stride,
    const float* a_scale,
    const float* w_scale_slice,
    float* out,
    int64_t m,
    int64_t n_total,
    int64_t n_off,
    int64_t nc) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 8)
#endif
    for (int64_t r = 0; r < m; ++r) {
        const int32_t* ar = acc + r * acc_stride;
        float* yr = out + r * n_total + n_off;
        const float as = a_scale[r];
        for (int64_t c = 0; c < nc; ++c) {
            yr[c] = static_cast<float>(ar[c]) * as * w_scale_slice[c];
        }
    }
}

void lggpu_add_i32_strided(
    int32_t* dst,
    const int32_t* src,
    int64_t m,
    int64_t nc_real,
    int64_t src_stride) {
    const int64_t c4 = nc_real & ~3ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * nc_real >= 8192)
#endif
    for (int64_t r = 0; r < m; ++r) {
        int32_t* ar = dst + r * nc_real;
        const int32_t* cr = src + r * src_stride;
        for (int64_t c = 0; c < c4; c += 4) {
            v4i va, vc;
            std::memcpy(&va, ar + c, sizeof(v4i));
            std::memcpy(&vc, cr + c, sizeof(v4i));
            va += vc;
            std::memcpy(ar + c, &va, sizeof(v4i));
        }
        for (int64_t c = c4; c < nc_real; ++c) ar[c] += cr[c];
    }
}

void lggpu_add_bias_rows_strided_f32(
    float* out,
    int64_t ldc,
    const float* bias,
    int64_t m,
    int64_t nc) {
    if (!bias || m <= 0 || nc <= 0) return;
    const int64_t c4 = nc & ~3ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * nc >= 8192)
#endif
    for (int64_t r = 0; r < m; ++r) {
        float* yr = out + r * ldc;
        for (int64_t c = 0; c < c4; c += 4) {
            store_u4(yr + c, load_u4(yr + c) + load_u4(bias + c));
        }
        for (int64_t c = c4; c < nc; ++c) yr[c] += bias[c];
    }
}

void lggpu_pack_gemv_i8_u4(
    const int8_t* w_nk,
    int64_t n,
    int64_t np,
    int64_t k,
    int64_t k_tier,
    uint8_t* dst) {
    const int64_t blocks = k_tier / 32;
#if defined(__loongarch_sx)
    const __m128i xor80 = __lsx_vreplgr2vr_b(static_cast<int>(0x80u));
#endif
#ifdef _OPENMP
#pragma omp parallel if (blocks >= 16 && n >= 256)
#endif
    {
        std::vector<uint8_t> stage(static_cast<size_t>(np) * 16u, 0x80u);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t kb = 0; kb < blocks; ++kb) {
            for (int64_t h = 0; h < 2; ++h) {
                const int64_t k_off = kb * 32 + h * 16;
                if (k_off + 16 <= k) {
                    for (int64_t col = 0; col < n; ++col) {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(w_nk + col * k + k_off);
                        uint8_t* d = stage.data() + static_cast<size_t>(col) * 16u;
#if defined(__loongarch_sx)
                        const __m128i v = __lsx_vld(src, 0);
                        __lsx_vst(__lsx_vxor_v(v, xor80), d, 0);
#else
                        uint64_t lo, hi;
                        std::memcpy(&lo, src, 8);
                        std::memcpy(&hi, src + 8, 8);
                        lo ^= 0x8080808080808080ull;
                        hi ^= 0x8080808080808080ull;
                        std::memcpy(d, &lo, 8);
                        std::memcpy(d + 8, &hi, 8);
#endif
                    }
                } else if (k_off < k) {
                    const size_t rem = static_cast<size_t>(k - k_off);
                    std::memset(stage.data(), 0x80, static_cast<size_t>(n) * 16u);
                    for (int64_t col = 0; col < n; ++col) {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(w_nk + col * k + k_off);
                        uint8_t* d = stage.data() + static_cast<size_t>(col) * 16u;
                        for (size_t bi = 0; bi < rem; ++bi) {
                            d[bi] = static_cast<uint8_t>(src[bi] ^ 0x80u);
                        }
                    }
                } else {
                    std::memset(stage.data(), 0x80, static_cast<size_t>(n) * 16u);
                }
                uint8_t* plane = dst + static_cast<size_t>(kb * 2 + h) * static_cast<size_t>(np) * 16u;
                std::memcpy(plane, stage.data(), static_cast<size_t>(np) * 16u);
            }
        }
    }
}

void lggpu_unpack_gemv_i8_u4(
    const uint8_t* packed,
    int64_t n,
    int64_t k,
    int8_t* dst) {
    const int64_t blocks = k / 32;
    for (int64_t kb = 0; kb < blocks; ++kb) {
        for (int64_t h = 0; h < 2; ++h) {
            const int64_t k_off = kb * 32 + h * 16;
            const uint8_t* plane = packed + static_cast<size_t>(kb * 2 + h) * static_cast<size_t>(n) * 16u;
            for (int64_t col = 0; col < n; ++col) {
                uint64_t lo, hi;
                std::memcpy(&lo, plane + static_cast<size_t>(col) * 16u, 8);
                std::memcpy(&hi, plane + static_cast<size_t>(col) * 16u + 8, 8);
                lo ^= 0x8080808080808080ull;
                hi ^= 0x8080808080808080ull;
                uint8_t* d = reinterpret_cast<uint8_t*>(dst + col * k + k_off);
                std::memcpy(d, &lo, 8);
                std::memcpy(d + 8, &hi, 8);
            }
        }
    }
}

void lggpu_pack_gemv_i4_q4(
    const uint8_t* w_q4,
    const float* s,
    int64_t n,
    int64_t np,
    int64_t k,
    int64_t k_tier,
    uint8_t* w_dst,
    float* s_dst) {
    const int64_t blocks = k_tier / 32;
    const int64_t row_bytes = k / 2;
#if defined(__loongarch_sx)
    const __m128i xor88 = __lsx_vreplgr2vr_b(static_cast<int>(0x88u));
#endif
#ifdef _OPENMP
#pragma omp parallel if (blocks >= 16 && n >= 256)
#endif
    {
        std::vector<uint8_t> w_stage(static_cast<size_t>(np) * 16u, 0x88u);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t kb = 0; kb < blocks; ++kb) {
            const int64_t byte_off = kb * 16;
            if (byte_off + 16 <= row_bytes) {
                for (int64_t col = 0; col < n; ++col) {
                    const uint8_t* src = w_q4 + col * row_bytes + byte_off;
                    uint8_t* d = w_stage.data() + static_cast<size_t>(col) * 16u;
#if defined(__loongarch_sx)
                    const __m128i v = __lsx_vld(src, 0);
                    __lsx_vst(__lsx_vxor_v(v, xor88), d, 0);
#else
                    uint64_t lo, hi;
                    std::memcpy(&lo, src, 8);
                    std::memcpy(&hi, src + 8, 8);
                    lo ^= 0x8888888888888888ull;
                    hi ^= 0x8888888888888888ull;
                    std::memcpy(d, &lo, 8);
                    std::memcpy(d + 8, &hi, 8);
#endif
                }
            } else if (byte_off < row_bytes) {
                const size_t rem = static_cast<size_t>(row_bytes - byte_off);
                std::memset(w_stage.data(), 0x88, static_cast<size_t>(n) * 16u);
                for (int64_t col = 0; col < n; ++col) {
                    const uint8_t* src = w_q4 + col * row_bytes + byte_off;
                    uint8_t* d = w_stage.data() + static_cast<size_t>(col) * 16u;
                    for (size_t bi = 0; bi < rem; ++bi) d[bi] = static_cast<uint8_t>(src[bi] ^ 0x88u);
                }
            } else {
                std::memset(w_stage.data(), 0x88, static_cast<size_t>(n) * 16u);
            }
            uint8_t* plane = w_dst + static_cast<size_t>(kb) * static_cast<size_t>(np) * 16u;
            std::memcpy(plane, w_stage.data(), static_cast<size_t>(np) * 16u);
        }
    }

    const int64_t groups_tier = k_tier / 128;
    const int64_t groups_real = k / 128;
    std::vector<float> s_stage(static_cast<size_t>(np), 0.0f);
    for (int64_t grp = 0; grp < groups_tier; ++grp) {
        if (grp < groups_real) {
            for (int64_t col = 0; col < n; ++col) {
                s_stage[static_cast<size_t>(col)] = s[col * groups_real + grp];
            }
        } else {
            std::fill(s_stage.begin(), s_stage.begin() + static_cast<long>(n), 0.0f);
        }
        float* splane = s_dst + static_cast<size_t>(grp) * static_cast<size_t>(np);
        std::memcpy(splane, s_stage.data(), static_cast<size_t>(np) * sizeof(float));
    }
}

void lggpu_prepare_gemv_i4_x(
    int64_t k,
    int64_t k_tier,
    const float* x,
    float* x_dev) {
    const v4f kOddScale = {1.0f, 0.0625f, 1.0f, 0.0625f};
    const int64_t groups_real = k / 128;
    const int64_t groups_tier = k_tier / 128;
    float* x_sums = x_dev + k_tier;
    for (int64_t grp = 0; grp < groups_real; ++grp) {
        const float* xg = x + grp * 128;
        float* xd = x_dev + grp * 128;
        v4f s0 = {0.f, 0.f, 0.f, 0.f};
        v4f s1 = {0.f, 0.f, 0.f, 0.f};
        for (int64_t j = 0; j < 128; j += 8) {
            const v4f v0 = load_u4(xg + j);
            const v4f v1 = load_u4(xg + j + 4);
            s0 += v0;
            s1 += v1;
            store_u4(xd + j, v0 * kOddScale);
            store_u4(xd + j + 4, v1 * kOddScale);
        }
        x_sums[grp] = -8.0f * hsum4(s0 + s1);
    }
    if (k_tier > k) {
        std::memset(x_dev + k, 0, static_cast<size_t>(k_tier - k) * 4u);
    }
    for (int64_t grp = groups_real; grp < groups_tier; ++grp) x_sums[grp] = 0.0f;
}

void lggpu_dequant_tp_i8_f32(
    const int8_t* __restrict__ w,
    const float* __restrict__ scale,
    float* __restrict__ b_dst,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int64_t n_off,
    int64_t nc) {
    constexpr int64_t kBlk = 32;
    const int64_t n_tiles = (nc + kBlk - 1) / kBlk;
    const int64_t k_tiles = (kc + kBlk - 1) / kBlk;
    const int64_t total_tiles = n_tiles * k_tiles;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_tiles >= 8)
#endif
    for (int64_t t = 0; t < total_tiles; ++t) {
        const int64_t nt = t / k_tiles;
        const int64_t kt = t % k_tiles;
        const int64_t c0 = nt * kBlk;
        const int64_t k0 = kt * kBlk;
        const int64_t c1 = std::min(c0 + kBlk, nc);
        const int64_t k1 = std::min(k0 + kBlk, kc);
        for (int64_t c = c0; c < c1; ++c) {
            const int8_t* wr = w + (n_off + c) * k_src + k_off;
            const float sc = scale[n_off + c];
            for (int64_t ki = k0; ki < k1; ++ki) {
                b_dst[ki * nc + c] = static_cast<float>(wr[ki]) * sc;
            }
        }
    }
}

void lggpu_dequant_tp_i4_f32(
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ scales,
    float* __restrict__ b_dst,
    int64_t k_src,
    int64_t group_size,
    int64_t k_off,
    int64_t kc,
    int64_t n_off,
    int64_t nc) {
    const int64_t k_bytes = k_src / 2;
    const int64_t n_groups = k_src / group_size;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nc >= 64)
#endif
    for (int64_t c = 0; c < nc; ++c) {
        const uint8_t* wr = w_packed + (n_off + c) * k_bytes;
        const float* sr = scales + (n_off + c) * n_groups;
        for (int64_t ki = 0; ki < kc; ki += 2) {
            const int64_t kg = k_off + ki;
            const float sc = sr[kg / group_size];
            const uint8_t b = wr[kg / 2];
            const int8_t q0 = static_cast<int8_t>(static_cast<uint8_t>(b << 4)) >> 4;
            const int8_t q1 = static_cast<int8_t>(b) >> 4;
            b_dst[ki * nc + c] = static_cast<float>(q0) * sc;
            if (ki + 1 < kc) {
                b_dst[(ki + 1) * nc + c] = static_cast<float>(q1) * sc;
            }
        }
    }
}

void lggpu_w4_column_f32(
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ scales,
    int64_t n,
    int64_t k_src,
    int64_t group_size,
    int64_t k_col,
    float* __restrict__ out) {
    const int64_t k_bytes = k_src / 2;
    const int64_t n_groups = k_src / group_size;
    const int64_t g = k_col / group_size;
    const bool high = (k_col & 1) != 0;
    const size_t byte_off = static_cast<size_t>(k_col / 2);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 1024)
#endif
    for (int64_t r = 0; r < n; ++r) {
        const uint8_t b = w_packed[static_cast<size_t>(r) * k_bytes + byte_off];
        const int q = high ? (b >> 4) : (b & 0x0f);
        const int sv = (q > 7) ? (q - 16) : q;
        out[r] = static_cast<float>(sv) * scales[static_cast<size_t>(r) * n_groups + g];
    }
}

void lggpu_dequant_c_i32_f32_acc(
    const int32_t* __restrict__ c_dev,
    int64_t c_stride,
    const float* __restrict__ a_scale,
    const float* __restrict__ w_scale,
    float* __restrict__ out,
    int64_t m,
    int64_t n_total,
    int64_t n_off,
    int64_t nc,
    int accumulate) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 8)
#endif
    for (int64_t r = 0; r < m; ++r) {
        const int32_t* cr = c_dev + r * c_stride;
        float* yr = out + r * n_total + n_off;
        const float as = a_scale[r];
        if (accumulate) {
            for (int64_t c = 0; c < nc; ++c) {
                yr[c] += static_cast<float>(cr[c]) * as * w_scale[c];
            }
        } else {
            for (int64_t c = 0; c < nc; ++c) {
                yr[c] = static_cast<float>(cr[c]) * as * w_scale[c];
            }
        }
    }
}

void lggpu_col_to_nchw_bias_f32(
    const float* __restrict__ gemm_out,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t oc,
    int64_t ohw,
    int64_t row_start,
    int64_t row_count) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (oc >= 16 && row_count >= 16)
#endif
    for (int64_t c = 0; c < oc; ++c) {
        const float b = (bias != nullptr) ? bias[c] : 0.0f;
        for (int64_t r = 0; r < row_count; ++r) {
            const int64_t gidx = row_start + r;
            const int64_t n = gidx / ohw;
            const int64_t sp = gidx % ohw;
            out[(n * oc + c) * ohw + sp] = gemm_out[r * oc + c] + b;
        }
    }
}

void lggpu_pack_b_kn_i4_to_i8(
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ scales,
    int64_t group_size,
    int64_t col_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t row_off,
    int64_t kc,
    int kb_stride,
    int32_t* __restrict__ packed,
    float* __restrict__ w_chunk_scale) {
    const int kb_count = static_cast<int>((kc + 15) / 16);
    const int tc_end = static_cast<int>(nc_pad / 32);
    const int64_t k_bytes = k_src / 2;
    const int64_t n_groups = k_src / group_size;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tc_end >= 4)
#endif
    for (int tc = 0; tc < tc_end; ++tc) {
        const int col_base_local = tc * 32;
        const int64_t col_base = col_off + col_base_local;
        const int64_t g = col_base / group_size;
        float s_max = 0.0f;
        if (col_base_local < nc_real) {
            for (int64_t rr = 0; rr < kc; ++rr) {
                const float sv = std::fabs(scales[(row_off + rr) * n_groups + g]);
                if (sv > s_max) s_max = sv;
            }
        }
        const float w_sc = (s_max > 1e-12f) ? (8.0f * s_max / 127.0f) : 1e-12f;
        const float inv_w_sc = (s_max > 1e-12f) ? (1.0f / w_sc) : 0.0f;
        const int col_lim = std::min<int>(32, static_cast<int>(nc_real) - col_base_local);
        for (int cl = 0; cl < col_lim; ++cl) {
            w_chunk_scale[col_base_local + cl] = w_sc;
        }

        uint8_t tile[16][32];
        const int64_t byte_off = col_base / 2;
        for (int kb = 0; kb < kb_count; ++kb) {
            for (int rr = 0; rr < 16; ++rr) {
                const int64_t r_rel = static_cast<int64_t>(kb) * 16 + rr;
                if (r_rel < kc && col_lim > 0) {
                    const float mult = scales[(row_off + r_rel) * n_groups + g] * inv_w_sc;
                    uint8_t lut[16];
                    for (int u = 0; u < 16; ++u) {
                        const int q = (u < 8) ? u : (u - 16);
                        int v = static_cast<int>(std::lrintf(static_cast<float>(q) * mult));
                        if (v > 127) v = 127;
                        else if (v < -127) v = -127;
                        lut[u] = static_cast<uint8_t>(static_cast<int8_t>(v));
                    }
                    const uint8_t* wr = w_packed + (row_off + r_rel) * k_bytes + byte_off;
                    if (col_lim == 32) {
                        uint64_t w0, w1;
                        std::memcpy(&w0, wr, 8);
                        std::memcpy(&w1, wr + 8, 8);
                        for (int k8 = 0; k8 < 8; ++k8) {
                            const uint8_t b0 = static_cast<uint8_t>((w0 >> (k8 * 8)) & 0xffu);
                            tile[rr][k8 * 2] = lut[b0 & 0x0fu];
                            tile[rr][k8 * 2 + 1] = lut[b0 >> 4];
                            const uint8_t b1 = static_cast<uint8_t>((w1 >> (k8 * 8)) & 0xffu);
                            tile[rr][16 + k8 * 2] = lut[b1 & 0x0fu];
                            tile[rr][16 + k8 * 2 + 1] = lut[b1 >> 4];
                        }
                    } else {
                        for (int cc = 0; cc < 32; ++cc) {
                            if (cc < col_lim) {
                                const uint8_t b = wr[cc >> 1];
                                const int u = (cc & 1) ? (b >> 4) : (b & 0x0fu);
                                tile[rr][cc] = lut[u];
                            } else {
                                tile[rr][cc] = 0;
                            }
                        }
                    }
                } else {
                    std::memset(tile[rr], 0, 32);
                }
            }
            int32_t* out = packed + (static_cast<size_t>(tc) * kb_stride + kb) * 128;
            for (int lane = 0; lane < 32; ++lane) {
                const int rr0 = 4 * (lane & 3);
                const int cc0 = 4 * (lane >> 2);
                for (int j = 0; j < 4; ++j) {
                    const int cc = cc0 + j;
                    const uint32_t word = static_cast<uint32_t>(tile[rr0][cc]) |
                        (static_cast<uint32_t>(tile[rr0 + 1][cc]) << 8) |
                        (static_cast<uint32_t>(tile[rr0 + 2][cc]) << 16) |
                        (static_cast<uint32_t>(tile[rr0 + 3][cc]) << 24);
                    out[lane * 4 + j] = static_cast<int32_t>(word);
                }
            }
        }
        if (kb_count < kb_stride) {
            int32_t* tail = packed + (static_cast<size_t>(tc) * kb_stride + kb_count) * 128;
            std::memset(tail, 0, static_cast<size_t>(kb_stride - kb_count) * 128 * sizeof(int32_t));
        }
    }
}

void lggpu_pack_b_kn_i8(
    const int8_t* __restrict__ w_i8,
    int64_t col_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t row_off,
    int64_t kc,
    int kb_stride,
    int32_t* __restrict__ packed) {
    const int kb_count = static_cast<int>((kc + 15) / 16);
    const int tc_end = static_cast<int>(nc_pad / 32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tc_end >= 4)
#endif
    for (int tc = 0; tc < tc_end; ++tc) {
        const int col_base_local = tc * 32;
        const int64_t col_base = col_off + col_base_local;
        const int col_lim = std::min<int>(32, static_cast<int>(nc_real) - col_base_local);
        uint8_t tile[16][32];
        for (int kb = 0; kb < kb_count; ++kb) {
            const int64_t r_base = row_off + static_cast<int64_t>(kb) * 16;
            int32_t* out = packed + (static_cast<size_t>(tc) * kb_stride + kb) * 128;
            if (col_lim == 32 && r_base + 16 <= row_off + kc) {
                pack_b_kn_tile32_16_full(
                    reinterpret_cast<const uint8_t*>(w_i8) + r_base * k_src + col_base,
                    k_src,
                    out);
                continue;
            }
            for (int rr = 0; rr < 16; ++rr) {
                const int64_t r_rel = static_cast<int64_t>(kb) * 16 + rr;
                if (r_rel < kc && col_lim > 0) {
                    const uint8_t* wr = reinterpret_cast<const uint8_t*>(
                        w_i8 + (row_off + r_rel) * k_src + col_base);
                    if (col_lim == 32) {
                        std::memcpy(tile[rr], wr, 32);
                    } else {
                        std::memcpy(tile[rr], wr, static_cast<size_t>(col_lim));
                        std::memset(tile[rr] + col_lim, 0, static_cast<size_t>(32 - col_lim));
                    }
                } else {
                    std::memset(tile[rr], 0, 32);
                }
            }
            pack_b_kn_tile32_16_full(tile[0], 32, out);
        }
        if (kb_count < kb_stride) {
            int32_t* tail = packed + (static_cast<size_t>(tc) * kb_stride + kb_count) * 128;
            std::memset(tail, 0, static_cast<size_t>(kb_stride - kb_count) * 128 * sizeof(int32_t));
        }
    }
}

void lggpu_quant_rowwise_scaled_slice_f32_i8(
    const float* __restrict__ dy,
    const float* __restrict__ w_scale,
    int8_t* __restrict__ q_out,
    float* __restrict__ a_scale,
    int64_t m,
    int64_t n_src,
    int64_t n_off,
    int64_t nc) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 8)
#endif
    for (int64_t r = 0; r < m; ++r) {
        const float* xr = dy + r * n_src + n_off;
        const float* ws = w_scale + n_off;
        int8_t* qr = q_out + r * nc;
        float amax = 0.0f;
        for (int64_t j = 0; j < nc; ++j) {
            const float v = std::fabs(xr[j] * ws[j]);
            if (v > amax) amax = v;
        }
        const float sc = (amax > 1e-8f ? amax : 1e-8f) / 127.0f;
        const float inv = 1.0f / sc;
        a_scale[r] = sc;
        for (int64_t j = 0; j < nc; ++j) {
            int v = static_cast<int>(std::lrintf((xr[j] * ws[j]) * inv));
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            qr[j] = static_cast<int8_t>(v);
        }
    }
}

void lggpu_im2col_quant_2d_dil_i8(
    const float* __restrict__ in,
    int8_t* __restrict__ q_out,
    float* __restrict__ a_scale,
    int64_t ic,
    int64_t H,
    int64_t W,
    int64_t kh,
    int64_t kw,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t oh,
    int64_t ow,
    int64_t row_start,
    int64_t row_count) {
    const int64_t k_total = ic * kh * kw;
    const int64_t hw = H * W;
    const int64_t ohw = oh * ow;
    const int64_t khw = kh * kw;
    if (kh == 1 && kw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0 && dh == 1 && dw == 1) {
#ifdef _OPENMP
#pragma omp parallel if (row_count >= 16)
#endif
        {
            std::vector<float> row_buf(static_cast<size_t>(k_total));
            float* rb = row_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t r = 0; r < row_count; ++r) {
                const int64_t gidx = row_start + r;
                const int64_t n = gidx / ohw;
                const int64_t sp = gidx % ohw;
                const float* in_n = in + n * ic * hw + sp;
                for (int64_t c = 0; c < ic; ++c) rb[c] = in_n[c * hw];
                a_scale[r] = lsx_quant_row_f32_i8(rb, q_out + r * k_total, k_total);
            }
        }
        return;
    }
#ifdef _OPENMP
#pragma omp parallel if (row_count >= 16)
#endif
    {
        std::vector<float> row_buf(static_cast<size_t>(k_total));
        float* rb = row_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t r = 0; r < row_count; ++r) {
            const int64_t gidx = row_start + r;
            const int64_t n = gidx / ohw;
            const int64_t sp = gidx % ohw;
            const int64_t oy = sp / ow;
            const int64_t ox = sp % ow;
            const int64_t iy0 = oy * sh - ph;
            const int64_t ix0 = ox * sw - pw;
            const int64_t max_iy = iy0 + (kh - 1) * dh;
            const int64_t max_ix = ix0 + (kw - 1) * dw;
            const float* in_n = in + n * ic * hw;
            if (dh == 1 && dw == 1 && iy0 >= 0 && iy0 + kh <= H && ix0 >= 0 && ix0 + kw <= W) {
                if (kw == 3) {
                    for (int64_t c = 0; c < ic; ++c) {
                        const float* inc = in_n + c * hw;
                        float* dc = rb + c * khw;
                        for (int64_t fy = 0; fy < kh; ++fy) {
                            const float* src_row = inc + (iy0 + fy) * W + ix0;
                            dc[fy * 3 + 0] = src_row[0];
                            dc[fy * 3 + 1] = src_row[1];
                            dc[fy * 3 + 2] = src_row[2];
                        }
                    }
                } else {
                    for (int64_t c = 0; c < ic; ++c) {
                        const float* inc = in_n + c * hw;
                        float* dc = rb + c * khw;
                        for (int64_t fy = 0; fy < kh; ++fy) {
                            std::memcpy(dc + fy * kw, inc + (iy0 + fy) * W + ix0,
                                        static_cast<size_t>(kw) * sizeof(float));
                        }
                    }
                }
            } else if (iy0 >= 0 && max_iy < H && ix0 >= 0 && max_ix < W) {
                for (int64_t c = 0; c < ic; ++c) {
                    const float* inc = in_n + c * hw;
                    float* dc = rb + c * khw;
                    for (int64_t fy = 0; fy < kh; ++fy) {
                        const float* src_row = inc + (iy0 + fy * dh) * W + ix0;
                        for (int64_t fx = 0; fx < kw; ++fx) dc[fy * kw + fx] = src_row[fx * dw];
                    }
                }
            } else {
                for (int64_t c = 0; c < ic; ++c) {
                    const float* inc = in_n + c * hw;
                    float* dc = rb + c * khw;
                    for (int64_t fy = 0; fy < kh; ++fy) {
                        const int64_t iy = iy0 + fy * dh;
                        if (iy < 0 || iy >= H) {
                            std::memset(dc + fy * kw, 0, static_cast<size_t>(kw) * sizeof(float));
                        } else {
                            const float* src_row = inc + iy * W;
                            for (int64_t fx = 0; fx < kw; ++fx) {
                                const int64_t ix = ix0 + fx * dw;
                                dc[fy * kw + fx] = (ix >= 0 && ix < W) ? src_row[ix] : 0.0f;
                            }
                        }
                    }
                }
            }
            a_scale[r] = lsx_quant_row_f32_i8(rb, q_out + r * k_total, k_total);
        }
    }
}

void lggpu_dequant_c_i32_to_nchw_bias_f32(
    const int32_t* __restrict__ acc,
    const int32_t* __restrict__ c_dev,
    int64_t c_stride,
    const float* __restrict__ a_scale,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t oc,
    int64_t ohw,
    int64_t row_start,
    int64_t row_count,
    int add_acc) {
    constexpr int64_t kRBlk = 64;
    constexpr int64_t kCBlk = 16;
    const int64_t r_tiles = (row_count + kRBlk - 1) / kRBlk;
#ifdef _OPENMP
#pragma omp parallel if (row_count * oc >= 4096)
#endif
    {
        float tile_buf[kCBlk * kRBlk];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t rt = 0; rt < r_tiles; ++rt) {
            const int64_t r0 = rt * kRBlk;
            const int64_t rlen = std::min(kRBlk, row_count - r0);
            const int64_t g0 = row_start + r0;
            const bool single_n = ((g0 / ohw) == ((g0 + rlen - 1) / ohw));
            const int64_t n0 = g0 / ohw;
            const int64_t sp0 = g0 % ohw;
            for (int64_t c0 = 0; c0 < oc; c0 += kCBlk) {
                const int64_t clen = std::min(kCBlk, oc - c0);
                for (int64_t rr = 0; rr < rlen; ++rr) {
                    const int64_t r = r0 + rr;
                    const float as = a_scale[r];
                    const int32_t* cr = c_dev + r * c_stride + c0;
                    if (add_acc && acc != nullptr) {
                        const int32_t* ar = acc + r * oc + c0;
                        for (int64_t cc = 0; cc < clen; ++cc) {
                            const float b = (bias != nullptr) ? bias[c0 + cc] : 0.0f;
                            tile_buf[cc * kRBlk + rr] =
                                static_cast<float>(ar[cc] + cr[cc]) * as * w_scale[c0 + cc] + b;
                        }
                    } else {
                        for (int64_t cc = 0; cc < clen; ++cc) {
                            const float b = (bias != nullptr) ? bias[c0 + cc] : 0.0f;
                            tile_buf[cc * kRBlk + rr] =
                                static_cast<float>(cr[cc]) * as * w_scale[c0 + cc] + b;
                        }
                    }
                }
                if (single_n) {
                    for (int64_t cc = 0; cc < clen; ++cc) {
                        std::memcpy(out + (n0 * oc + c0 + cc) * ohw + sp0,
                                    tile_buf + cc * kRBlk,
                                    static_cast<size_t>(rlen) * sizeof(float));
                    }
                } else {
                    for (int64_t cc = 0; cc < clen; ++cc) {
                        const float* src = tile_buf + cc * kRBlk;
                        for (int64_t rr = 0; rr < rlen; ++rr) {
                            const int64_t gidx = g0 + rr;
                            const int64_t nn = gidx / ohw;
                            const int64_t sp = gidx % ohw;
                            out[(nn * oc + c0 + cc) * ohw + sp] = src[rr];
                        }
                    }
                }
            }
        }
    }
}

void lggpu_f32_to_nchw_f32(
    const float* __restrict__ src,
    float* __restrict__ out,
    int64_t c_stride,
    int64_t oc,
    int64_t ohw,
    int64_t row_start,
    int64_t row_count) {
    constexpr int64_t kRBlk = 64;
    constexpr int64_t kCBlk = 16;
    const int64_t r_tiles = (row_count + kRBlk - 1) / kRBlk;
#ifdef _OPENMP
#pragma omp parallel if (row_count * oc >= 4096)
#endif
    {
        float tile_buf[kCBlk * kRBlk];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t rt = 0; rt < r_tiles; ++rt) {
            const int64_t r0 = rt * kRBlk;
            const int64_t rlen = std::min(kRBlk, row_count - r0);
            const int64_t g0 = row_start + r0;
            const bool single_n = ((g0 / ohw) == ((g0 + rlen - 1) / ohw));
            const int64_t n0 = g0 / ohw;
            const int64_t sp0 = g0 % ohw;
            for (int64_t c0 = 0; c0 < oc; c0 += kCBlk) {
                const int64_t clen = std::min(kCBlk, oc - c0);
                for (int64_t rr = 0; rr < rlen; ++rr) {
                    const float* sr = src + (r0 + rr) * c_stride + c0;
                    for (int64_t cc = 0; cc < clen; ++cc) {
                        tile_buf[cc * kRBlk + rr] = sr[cc];
                    }
                }
                if (single_n) {
                    for (int64_t cc = 0; cc < clen; ++cc) {
                        std::memcpy(out + (n0 * oc + c0 + cc) * ohw + sp0,
                                    tile_buf + cc * kRBlk,
                                    static_cast<size_t>(rlen) * sizeof(float));
                    }
                } else {
                    for (int64_t cc = 0; cc < clen; ++cc) {
                        const float* sb = tile_buf + cc * kRBlk;
                        for (int64_t rr = 0; rr < rlen; ++rr) {
                            const int64_t gidx = g0 + rr;
                            const int64_t nn = gidx / ohw;
                            const int64_t sp = gidx % ohw;
                            out[(nn * oc + c0 + cc) * ohw + sp] = sb[rr];
                        }
                    }
                }
            }
        }
    }
}

void lggpu_pack_a_i8_range(
    const int8_t* a,
    int64_t k_src,
    int kb_stride,
    int kb_begin,
    int kb_count,
    int tr_begin,
    int tr_end,
    int32_t* packed) {
    for (int tr = tr_begin; tr < tr_end; ++tr) {
        for (int kb = kb_begin; kb < kb_begin + kb_count; ++kb) {
            int32_t* out = packed + (static_cast<size_t>(tr) * kb_stride + kb) * 128;
            const int col = kb * 16;
            for (int g = 0; g < 8; ++g) {
                const int row0 = tr * 32 + 4 * g;
                const int8_t* base = a + static_cast<size_t>(row0) * k_src + col;
                lsx_transpose_4x16_store(
                    base + 0 * k_src, base + 1 * k_src, base + 2 * k_src, base + 3 * k_src,
                    out + 16 * g);
            }
        }
    }
}

void lggpu_pack_b_kn_i8_range(
    const int8_t* b_kn,
    int64_t n_stride,
    int kb_stride,
    int kb_begin,
    int kb_count,
    int tc_begin,
    int tc_end,
    int32_t* packed) {
    const uint8_t* base_u8 = reinterpret_cast<const uint8_t*>(b_kn);
    for (int tc = tc_begin; tc < tc_end; ++tc) {
        for (int kb = kb_begin; kb < kb_begin + kb_count; ++kb) {
            int32_t* out = packed + (static_cast<size_t>(tc) * kb_stride + kb) * 128;
            const int64_t row = static_cast<int64_t>(kb) * 16;
            const int64_t col = static_cast<int64_t>(tc) * 32;
            pack_b_kn_tile32_16_full(base_u8 + row * n_stride + col, n_stride, out);
        }
    }
}

void lggpu_pack_gemv_i8(
    const int8_t* w_nk,
    int64_t n,
    int64_t np,
    int64_t k,
    int64_t k_tier,
    uint8_t* dst) {
    uint32_t* out = reinterpret_cast<uint32_t*>(dst);
    const int64_t blocks = k_tier / 32;
#ifdef _OPENMP
#pragma omp parallel if (blocks >= 16 && n >= 256)
#endif
    {
        std::vector<uint32_t> stage(static_cast<size_t>(np), 0u);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t kb = 0; kb < blocks; ++kb) {
            for (int64_t q = 0; q < 8; ++q) {
                const int64_t k_off = kb * 32 + q * 4;
                if (k_off + 4 <= k) {
                    for (int64_t col = 0; col < n; ++col) {
                        std::memcpy(&stage[static_cast<size_t>(col)], w_nk + col * k + k_off, 4);
                    }
                } else if (k_off < k) {
                    const size_t rem = static_cast<size_t>(k - k_off);
                    for (int64_t col = 0; col < n; ++col) {
                        uint32_t word = 0;
                        std::memcpy(&word, w_nk + col * k + k_off, rem);
                        stage[static_cast<size_t>(col)] = word;
                    }
                } else {
                    std::fill(stage.begin(), stage.begin() + static_cast<ptrdiff_t>(n), 0u);
                }
                uint32_t* plane = out + static_cast<size_t>(kb * 8 + q) * static_cast<size_t>(np);
                std::memcpy(plane, stage.data(), static_cast<size_t>(np) * 4u);
            }
        }
    }
}

void lggpu_unpack_gemv_i8(
    const uint8_t* packed,
    int64_t n,
    int64_t k,
    int8_t* dst) {
    const uint32_t* in = reinterpret_cast<const uint32_t*>(packed);
    const int64_t blocks = k / 32;
    for (int64_t kb = 0; kb < blocks; ++kb) {
        for (int64_t q = 0; q < 8; ++q) {
            const int64_t k_off = kb * 32 + q * 4;
            const uint32_t* plane = in + static_cast<size_t>(kb * 8 + q) * static_cast<size_t>(n);
            for (int64_t col = 0; col < n; ++col) {
                std::memcpy(dst + col * k + k_off, &plane[col], 4u);
            }
        }
    }
}

void lggpu_pack_gemv_kn_i8(
    const int8_t* w_kn,
    int64_t n,
    int64_t layout_n,
    int64_t k,
    int64_t pad_blocks,
    int flip_sign,
    int32_t* dst) {
    const int64_t blocks = (pad_blocks > 0) ? pad_blocks : (k / 32);
    const int64_t chunk_cols = (layout_n > 0) ? layout_n : n;
    const int64_t n_chunks = (n + chunk_cols - 1) / chunk_cols;
    const size_t chunk_words = static_cast<size_t>(blocks) * 2u * static_cast<size_t>(chunk_cols) * 4u;
    const uint8_t x0 = (flip_sign != 0) ? static_cast<uint8_t>(0x80u) : 0u;
    const uint8_t* src_u8 = reinterpret_cast<const uint8_t*>(w_kn);
    const int64_t total_hb = blocks * 2;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (blocks >= 16 && n >= 256)
#endif
    for (int64_t hb = 0; hb < total_hb; ++hb) {
        const int64_t kb = hb >> 1;
        const int64_t h = hb & 1;
        const int64_t base = kb * 32 + h * 16;
        for (int64_t c = 0; c < n_chunks; ++c) {
            int32_t* rowc = dst + static_cast<size_t>(c) * chunk_words +
                static_cast<size_t>(hb) * static_cast<size_t>(chunk_cols) * 4u;
            const int64_t col_begin = c * chunk_cols;
            const int64_t cols = std::min(chunk_cols, n - col_begin);
            if (cols < chunk_cols) {
                std::memset(
                    rowc + static_cast<size_t>(cols) * 4u,
                    0,
                    static_cast<size_t>(chunk_cols - cols) * 16u);
            }
            for (int64_t j0 = 0; j0 < cols; j0 += 16) {
                const int64_t tw = std::min<int64_t>(16, cols - j0);
                if (tw == 16 && base + 16 <= k) {
                    lsx_transpose_16x16_b_xor(
                        src_u8 + static_cast<size_t>(base) * static_cast<size_t>(n) + col_begin + j0,
                        n,
                        x0,
                        rowc + static_cast<size_t>(j0) * 4u);
                    continue;
                }
                uint8_t tile[16][16];
                bool padded_row[16];
                for (int r = 0; r < 16; ++r) {
                    padded_row[r] = (base + r) >= k;
                    if (padded_row[r]) {
                        std::memset(tile[r], 0, sizeof(tile[r]));
                    } else {
                        std::memcpy(
                            tile[r],
                            src_u8 + static_cast<size_t>(base + r) * static_cast<size_t>(n) + col_begin + j0,
                            static_cast<size_t>(tw));
                    }
                }
                for (int64_t cc = 0; cc < tw; ++cc) {
                    int32_t* out = rowc + static_cast<size_t>(j0 + cc) * 4u;
                    const auto byte_at = [&](int rr) -> uint32_t {
                        return padded_row[rr] ? 0u : static_cast<uint32_t>(static_cast<uint8_t>(tile[rr][cc] ^ x0));
                    };
                    for (uint32_t q = 0; q < 4u; ++q) {
                        const uint32_t w = byte_at(static_cast<int>(q * 4u)) |
                            (byte_at(static_cast<int>(q * 4u + 1u)) << 8) |
                            (byte_at(static_cast<int>(q * 4u + 2u)) << 16) |
                            (byte_at(static_cast<int>(q * 4u + 3u)) << 24);
                        out[q] = static_cast<int32_t>(w);
                    }
                }
            }
        }
    }
}

void lggpu_pack_nbits_chunk(
    const uint8_t* packed,
    const float* scales,
    const uint8_t* zero_points,
    int zp_packed,
    int bits,
    int blocks,
    int chunk,
    int n,
    int col_base,
    uint8_t* w_plane,
    float* s_plane,
    uint8_t* z_plane) {
    const int elem = 32 * bits / 8;
    const int zp_per_col = (blocks * bits + 7) / 8;
    const uint32_t mask = (1u << bits) - 1u;
    for (int kb = 0; kb < blocks; ++kb) {
        for (int j = 0; j < chunk; ++j) {
            const int col = col_base + j;
            const int64_t at = static_cast<int64_t>(kb) * chunk + j;
            if (col >= n) {
                std::memset(w_plane + at * elem, 0, static_cast<size_t>(elem));
                s_plane[at] = 0.0f;
                z_plane[at] = 0u;
                continue;
            }
            const int64_t src = static_cast<int64_t>(col) * blocks + kb;
            std::memcpy(w_plane + at * elem, packed + src * elem, static_cast<size_t>(elem));
            s_plane[at] = scales[src];
            if (zero_points == nullptr) {
                z_plane[at] = 8u;
            } else if (zp_packed != 0) {
                const unsigned bit = static_cast<unsigned>(kb) * static_cast<unsigned>(bits);
                const int64_t byte_off = static_cast<int64_t>(bit >> 3);
                const int64_t base = static_cast<int64_t>(col) * zp_per_col + byte_off;
                unsigned window = zero_points[base];
                if (((bit & 7u) + static_cast<unsigned>(bits) > 8u) && (byte_off + 1 < zp_per_col)) {
                    window |= static_cast<unsigned>(zero_points[base + 1]) << 8;
                }
                z_plane[at] = static_cast<uint8_t>((window >> (bit & 7u)) & mask);
            } else {
                z_plane[at] = zero_points[src];
            }
        }
    }
}

void lggpu_dequant_nbits_strip_f32(
    const uint8_t* packed,
    const float* scales,
    const uint8_t* zero_points,
    int zp_packed,
    int64_t k_blocks,
    int64_t bits,
    int64_t block_size,
    int64_t col0,
    int64_t strip_n,
    float* out_kn) {
    const int64_t blob = block_size * bits / 8;
    const uint32_t mask = (uint32_t{1} << bits) - 1u;
    const int64_t zp_row_bytes = (k_blocks * bits + 7) / 8;
    const float default_zp = static_cast<float>(int64_t{1} << (bits - 1));
    for (int64_t j = 0; j < strip_n; ++j) {
        const int64_t ni = col0 + j;
        const uint8_t* row = packed + ni * k_blocks * blob;
        for (int64_t kb = 0; kb < k_blocks; ++kb) {
            const uint8_t* blk = row + kb * blob;
            const float s = scales[ni * k_blocks + kb];
            float zp = default_zp;
            if (zero_points != nullptr) {
                if (zp_packed != 0) {
                    const int64_t bit = kb * bits;
                    const int64_t byte = bit >> 3;
                    const uint32_t shift = static_cast<uint32_t>(bit & 7);
                    const uint32_t w = static_cast<uint32_t>(zero_points[ni * zp_row_bytes + byte]) |
                        (static_cast<uint32_t>(
                             byte + 1 < zp_row_bytes ? zero_points[ni * zp_row_bytes + byte + 1] : 0) <<
                         8);
                    zp = static_cast<float>((w >> shift) & mask);
                } else {
                    zp = static_cast<float>(zero_points[ni * k_blocks + kb]);
                }
            }
            for (int64_t v = 0; v < block_size; ++v) {
                const int64_t bit = v * bits;
                const int64_t byte = bit >> 3;
                const uint32_t shift = static_cast<uint32_t>(bit & 7);
                const uint32_t window =
                    static_cast<uint32_t>(blk[byte]) |
                    (static_cast<uint32_t>(byte + 1 < blob ? blk[byte + 1] : 0) << 8);
                const uint32_t value = (window >> shift) & mask;
                out_kn[(kb * block_size + v) * strip_n + j] =
                    (static_cast<float>(value) - zp) * s;
            }
        }
    }
}

void lggpu_dequant_nbits_f32(
    const uint8_t* packed,
    const float* scales,
    const uint8_t* zero_points,
    int64_t n,
    int64_t k_blocks,
    int64_t bits,
    int64_t block_size,
    float* out_kn) {
    lggpu_dequant_nbits_strip_f32(
        packed, scales, zero_points, 0, k_blocks, bits, block_size, 0, n, out_kn);
}

void lggpu_unpack_gemv_i4_q4(
    const uint8_t* packed,
    int64_t n,
    int64_t k,
    uint8_t* dst) {
    const int64_t row_bytes = k / 2;
    const int64_t blocks = k / 32;
    for (int64_t kb = 0; kb < blocks; ++kb) {
        const uint8_t* plane =
            packed + static_cast<size_t>(kb) * static_cast<size_t>(n) * 16u;
        for (int64_t col = 0; col < n; ++col) {
            uint64_t lo, hi;
            std::memcpy(&lo, plane + static_cast<size_t>(col) * 16u, 8);
            std::memcpy(&hi, plane + static_cast<size_t>(col) * 16u + 8, 8);
            lo ^= 0x8888888888888888ull;
            hi ^= 0x8888888888888888ull;
            uint8_t* d = dst + col * row_bytes + kb * 16;
            std::memcpy(d, &lo, 8);
            std::memcpy(d + 8, &hi, 8);
        }
    }
}

void lggpu_unpack_gemv_scales_f32(
    const float* packed,
    int64_t n,
    int64_t groups,
    float* dst) {
    for (int64_t g = 0; g < groups; ++g) {
        const float* plane = packed + static_cast<size_t>(g) * static_cast<size_t>(n);
        for (int64_t col = 0; col < n; ++col) {
            dst[col * groups + g] = plane[col];
        }
    }
}

} // extern "C"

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

void lggpu_quant_nbits_a_i32(
    const float* a,
    int blocks,
    int32_t* a32_out,
    float* scales_out,
    float* sum_out,
    int dp4a,
    uint8_t* dp4a_out) {
#if defined(__loongarch_sx)
    constexpr v4i kAbsMask = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    constexpr v4i kSignMask = {static_cast<int32_t>(0x80000000u), static_cast<int32_t>(0x80000000u),
                               static_cast<int32_t>(0x80000000u), static_cast<int32_t>(0x80000000u)};
    constexpr v4i kHalfBits = {0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000};
    const __m128i v127 = __lsx_vreplgr2vr_w(127);
    const __m128i vm127 = __lsx_vreplgr2vr_w(-127);
#endif
    for (int kb = 0; kb < blocks; ++kb) {
        const float* row = a + static_cast<size_t>(kb) * 32u;
        int32_t* dst32 = a32_out + static_cast<size_t>(kb) * 32u;
#if defined(__loongarch_sx)
        v4f vmax0 = {0.f, 0.f, 0.f, 0.f};
        v4f vmax1 = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < 32; i += 8) {
            const v4f v0 = load_u4(row + i);
            const v4f v1 = load_u4(row + i + 4);
            const v4f a0 = reinterpret_cast<v4f>(reinterpret_cast<v4i>(v0) & kAbsMask);
            const v4f a1 = reinterpret_cast<v4f>(reinterpret_cast<v4i>(v1) & kAbsMask);
            vmax0 = reinterpret_cast<v4f>(__lsx_vfmax_s(
                reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(a0)));
            vmax1 = reinterpret_cast<v4f>(__lsx_vfmax_s(
                reinterpret_cast<__m128>(vmax1), reinterpret_cast<__m128>(a1)));
        }
        const v4f vm = reinterpret_cast<v4f>(__lsx_vfmax_s(
            reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(vmax1)));
        const float mx = std::max(std::max(vm[0], vm[1]), std::max(vm[2], vm[3]));
        const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
        const float inv = mx > 0.0f ? 127.0f / mx : 1.0f;
        const v4f vinv = {inv, inv, inv, inv};
        __m128i vsum0 = __lsx_vreplgr2vr_w(0);
        __m128i vsum1 = __lsx_vreplgr2vr_w(0);
        for (int i = 0; i < 32; i += 8) {
            const v4f t0 = load_u4(row + i) * vinv;
            const v4f t1 = load_u4(row + i + 4) * vinv;
            const v4f h0 = reinterpret_cast<v4f>((reinterpret_cast<v4i>(t0) & kSignMask) | kHalfBits);
            const v4f h1 = reinterpret_cast<v4f>((reinterpret_cast<v4i>(t1) & kSignMask) | kHalfBits);
            const __m128 r0 = reinterpret_cast<__m128>(t0 + h0);
            const __m128 r1 = reinterpret_cast<__m128>(t1 + h1);
            __m128i q0 = __lsx_vftintrz_w_s(r0);
            __m128i q1 = __lsx_vftintrz_w_s(r1);
            q0 = __lsx_vmax_w(__lsx_vmin_w(q0, v127), vm127);
            q1 = __lsx_vmax_w(__lsx_vmin_w(q1, v127), vm127);
            __lsx_vst(q0, dst32 + i, 0);
            __lsx_vst(q1, dst32 + i + 4, 0);
            vsum0 = __lsx_vadd_w(vsum0, q0);
            vsum1 = __lsx_vadd_w(vsum1, q1);
        }
        const v4i vsum = reinterpret_cast<v4i>(__lsx_vadd_w(vsum0, vsum1));
        const int sum = (vsum[0] + vsum[1]) + (vsum[2] + vsum[3]);
#else
        float mx = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float v = row[i] < 0.0f ? -row[i] : row[i];
            if (v > mx) mx = v;
        }
        const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
        const float inv = mx > 0.0f ? 127.0f / mx : 1.0f;
        int sum = 0;
        for (int i = 0; i < 32; ++i) {
            const float t = row[i] * inv;
            const int q = static_cast<int>(t + (t >= 0.0f ? 0.5f : -0.5f));
            dst32[i] = q > 127 ? 127 : (q < -127 ? -127 : q);
        }
        for (int i = 0; i < 32; ++i) sum += dst32[i];
#endif
        if (dp4a != 0 && dp4a_out != nullptr) {
            uint8_t* dst = dp4a_out + static_cast<size_t>(kb) * 32u;
            for (int j = 0; j < 4; ++j) {
                uint32_t even = 0, odd = 0;
                for (int b = 0; b < 4; ++b) {
                    const uint8_t ev = static_cast<uint8_t>(static_cast<int8_t>(dst32[8 * j + 2 * b]));
                    const uint8_t od = static_cast<uint8_t>(static_cast<int8_t>(dst32[8 * j + 2 * b + 1]));
                    even |= static_cast<uint32_t>(ev) << (8 * b);
                    odd |= static_cast<uint32_t>(od) << (8 * b);
                }
                std::memcpy(dst + (2 * j) * 4, &even, 4);
                std::memcpy(dst + (2 * j + 1) * 4, &odd, 4);
            }
        }
        scales_out[kb] = scale;
        sum_out[kb] = static_cast<float>(sum);
    }
}

void lggpu_xor_u8_to_i8(
    const uint8_t* src,
    size_t count,
    int8_t* dst) {
    if (count == 0 || src == nullptr || dst == nullptr) return;
#if defined(__loongarch_sx)
    const size_t vec_n = count / 16u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= (1u << 20))
#endif
    for (size_t v = 0; v < vec_n; ++v) {
        const __m128i x = __lsx_vld(src + v * 16u, 0);
        __lsx_vst(__lsx_vxori_b(x, 0x80u), dst + v * 16u, 0);
    }
    for (size_t i = vec_n * 16u; i < count; ++i) {
        dst[i] = static_cast<int8_t>(src[i] ^ 0x80u);
    }
#else
    const size_t u64_n = count / 8u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count >= (1u << 20))
#endif
    for (size_t v = 0; v < u64_n; ++v) {
        uint64_t val = 0;
        std::memcpy(&val, src + v * 8u, 8);
        val ^= 0x8080808080808080ULL;
        std::memcpy(dst + v * 8u, &val, 8);
    }
    for (size_t i = u64_n * 8u; i < count; ++i) {
        dst[i] = static_cast<int8_t>(src[i] ^ 0x80u);
    }
#endif
}

void lggpu_col_sum_i8(
    const int8_t* b,
    int64_t k,
    int64_t n,
    int64_t* sum_b) {
    if (n <= 0 || sum_b == nullptr) return;
    if (k <= 0 || b == nullptr) {
        std::memset(sum_b, 0, static_cast<size_t>(n) * sizeof(int64_t));
        return;
    }
#ifdef _OPENMP
#pragma omp parallel if (k * n >= (1LL << 20) && n >= 1024)
#endif
    {
        int tid = 0, nthr = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nthr = omp_get_num_threads();
#endif
        const int64_t vec_n = n / 16;
        const int64_t c0 = ((vec_n * tid) / nthr) * 16;
        const int64_t c1 = ((vec_n * (tid + 1)) / nthr) * 16;
        const int64_t tail_start = vec_n * 16;
        for (int64_t j = c0; j < c1; ++j) sum_b[j] = 0;
        if (tid == nthr - 1) {
            for (int64_t j = tail_start; j < n; ++j) sum_b[j] = 0;
        }
#if defined(__loongarch_sx)
        auto acc16_h_to_i64 = [sum_b](int64_t j, __m128i s_lo, __m128i s_hi) {
            const __m128i w0 = __lsx_vsrai_w(__lsx_vilvl_h(s_lo, s_lo), 16);
            const __m128i w1 = __lsx_vsrai_w(__lsx_vilvh_h(s_lo, s_lo), 16);
            const __m128i w2 = __lsx_vsrai_w(__lsx_vilvl_h(s_hi, s_hi), 16);
            const __m128i w3 = __lsx_vsrai_w(__lsx_vilvh_h(s_hi, s_hi), 16);
            const __m128i d0 = __lsx_vsrai_d(__lsx_vilvl_w(w0, w0), 32);
            const __m128i d1 = __lsx_vsrai_d(__lsx_vilvh_w(w0, w0), 32);
            const __m128i d2 = __lsx_vsrai_d(__lsx_vilvl_w(w1, w1), 32);
            const __m128i d3 = __lsx_vsrai_d(__lsx_vilvh_w(w1, w1), 32);
            const __m128i d4 = __lsx_vsrai_d(__lsx_vilvl_w(w2, w2), 32);
            const __m128i d5 = __lsx_vsrai_d(__lsx_vilvh_w(w2, w2), 32);
            const __m128i d6 = __lsx_vsrai_d(__lsx_vilvl_w(w3, w3), 32);
            const __m128i d7 = __lsx_vsrai_d(__lsx_vilvh_w(w3, w3), 32);
            __lsx_vst(__lsx_vadd_d(__lsx_vld(sum_b + j + 0, 0), d0), sum_b + j + 0, 0);
            __lsx_vst(__lsx_vadd_d(__lsx_vld(sum_b + j + 2, 0), d1), sum_b + j + 2, 0);
            __lsx_vst(__lsx_vadd_d(__lsx_vld(sum_b + j + 4, 0), d2), sum_b + j + 4, 0);
            __lsx_vst(__lsx_vadd_d(__lsx_vld(sum_b + j + 6, 0), d3), sum_b + j + 6, 0);
            __lsx_vst(__lsx_vadd_d(__lsx_vld(sum_b + j + 8, 0), d4), sum_b + j + 8, 0);
            __lsx_vst(__lsx_vadd_d(__lsx_vld(sum_b + j + 10, 0), d5), sum_b + j + 10, 0);
            __lsx_vst(__lsx_vadd_d(__lsx_vld(sum_b + j + 12, 0), d6), sum_b + j + 12, 0);
            __lsx_vst(__lsx_vadd_d(__lsx_vld(sum_b + j + 14, 0), d7), sum_b + j + 14, 0);
        };
        int64_t t = 0;
        for (; t + 4 <= k; t += 4) {
            const int8_t* r0 = b + static_cast<size_t>(t + 0) * static_cast<size_t>(n);
            const int8_t* r1 = b + static_cast<size_t>(t + 1) * static_cast<size_t>(n);
            const int8_t* r2 = b + static_cast<size_t>(t + 2) * static_cast<size_t>(n);
            const int8_t* r3 = b + static_cast<size_t>(t + 3) * static_cast<size_t>(n);
            for (int64_t j = c0; j < c1; j += 16) {
                const __m128i b0 = __lsx_vld(r0 + j, 0);
                const __m128i b1 = __lsx_vld(r1 + j, 0);
                const __m128i b2 = __lsx_vld(r2 + j, 0);
                const __m128i b3 = __lsx_vld(r3 + j, 0);
                const __m128i lo0 = __lsx_vsrai_h(__lsx_vilvl_b(b0, b0), 8);
                const __m128i hi0 = __lsx_vsrai_h(__lsx_vilvh_b(b0, b0), 8);
                const __m128i lo1 = __lsx_vsrai_h(__lsx_vilvl_b(b1, b1), 8);
                const __m128i hi1 = __lsx_vsrai_h(__lsx_vilvh_b(b1, b1), 8);
                const __m128i lo2 = __lsx_vsrai_h(__lsx_vilvl_b(b2, b2), 8);
                const __m128i hi2 = __lsx_vsrai_h(__lsx_vilvh_b(b2, b2), 8);
                const __m128i lo3 = __lsx_vsrai_h(__lsx_vilvl_b(b3, b3), 8);
                const __m128i hi3 = __lsx_vsrai_h(__lsx_vilvh_b(b3, b3), 8);
                const __m128i s_lo = __lsx_vadd_h(__lsx_vadd_h(lo0, lo1), __lsx_vadd_h(lo2, lo3));
                const __m128i s_hi = __lsx_vadd_h(__lsx_vadd_h(hi0, hi1), __lsx_vadd_h(hi2, hi3));
                acc16_h_to_i64(j, s_lo, s_hi);
            }
            if (tid == nthr - 1) {
                for (int64_t j = tail_start; j < n; ++j) {
                    sum_b[j] += static_cast<int64_t>(r0[j]) + r1[j] + r2[j] + r3[j];
                }
            }
        }
        for (; t < k; ++t) {
            const int8_t* row = b + static_cast<size_t>(t) * static_cast<size_t>(n);
            for (int64_t j = c0; j < c1; j += 16) {
                const __m128i bv = __lsx_vld(row + j, 0);
                acc16_h_to_i64(
                    j,
                    __lsx_vsrai_h(__lsx_vilvl_b(bv, bv), 8),
                    __lsx_vsrai_h(__lsx_vilvh_b(bv, bv), 8));
            }
            if (tid == nthr - 1) {
                for (int64_t j = tail_start; j < n; ++j) sum_b[j] += row[j];
            }
        }
#else
        for (int64_t t = 0; t < k; ++t) {
            const int8_t* row = b + static_cast<size_t>(t) * static_cast<size_t>(n);
            for (int64_t j = c0; j < c1; ++j) sum_b[j] += row[j];
            if (tid == nthr - 1) {
                for (int64_t j = tail_start; j < n; ++j) sum_b[j] += row[j];
            }
        }
#endif
    }
}

void lggpu_add_i32_zp_bias_row(
    int32_t* y_row,
    const int64_t* sum_b,
    int64_t n,
    int64_t za0,
    int64_t zbk,
    int32_t rb) {
    if (n <= 0 || y_row == nullptr) return;
    if (sum_b == nullptr) {
        const int32_t flat = static_cast<int32_t>(zbk) + rb;
        if (flat == 0) return;
#if defined(__loongarch_sx)
        const __m128i vf = __lsx_vreplgr2vr_w(flat);
        const int64_t v4_n = n / 4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 32768)
#endif
        for (int64_t blk = 0; blk < v4_n; ++blk) {
            const int64_t j = blk * 4;
            __lsx_vst(__lsx_vadd_w(__lsx_vld(y_row + j, 0), vf), y_row + j, 0);
        }
        for (int64_t j = v4_n * 4; j < n; ++j) y_row[j] += flat;
#else
        for (int64_t j = 0; j < n; ++j) y_row[j] += flat;
#endif
        return;
    }
#if defined(__loongarch_sx)
    using v2d = int64_t __attribute__((vector_size(16)));
    const v2d vneg_za = {-za0, -za0};
    const v2d vzbk = {zbk, zbk};
    const __m128i vrb = __lsx_vreplgr2vr_w(rb);
    const int64_t v4_n = n / 4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 32768)
#endif
    for (int64_t blk = 0; blk < v4_n; ++blk) {
        const int64_t j = blk * 4;
        v2d sb0, sb1;
        std::memcpy(&sb0, sum_b + j, 16);
        std::memcpy(&sb1, sum_b + j + 2, 16);
        const v2d c0 = vneg_za * sb0 + vzbk;
        const v2d c1 = vneg_za * sb1 + vzbk;
        const __m128i cb = __lsx_vpickev_w(
            reinterpret_cast<__m128i>(c1), reinterpret_cast<__m128i>(c0));
        const __m128i vy = __lsx_vld(y_row + j, 0);
        __lsx_vst(__lsx_vadd_w(__lsx_vadd_w(vy, cb), vrb), y_row + j, 0);
    }
    for (int64_t j = v4_n * 4; j < n; ++j) {
        y_row[j] += static_cast<int32_t>(-za0 * sum_b[j] + zbk) + rb;
    }
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 32768)
#endif
    for (int64_t j = 0; j < n; ++j) {
        y_row[j] += static_cast<int32_t>(-za0 * sum_b[j] + zbk) + rb;
    }
#endif
}

} // extern "C"
