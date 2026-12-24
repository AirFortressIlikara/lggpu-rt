/* SPDX-License-Identifier: MIT */
#include "lggpu_rt_pack.h"

#if defined(__loongarch_sx)
#include <lsxintrin.h>
#endif
#include <algorithm>
#include <cstdint>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using v4f = float __attribute__((vector_size(16)));
using v4i = int32_t __attribute__((vector_size(16)));

inline v4f load_u4(const float* p) {
    v4f v;
    std::memcpy(&v, p, sizeof(v4f));
    return v;
}

} // namespace

extern "C" {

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
            if (bits == 4 && (block_size & 7) == 0) {
#if defined(__loongarch_sx)
                const v4f vzp = {zp, zp, zp, zp};
                const v4f vs = {s, s, s, s};
                const int64_t k_base = kb * block_size;
                for (int64_t v = 0; v < block_size; v += 8) {
                    uint32_t w = 0;
                    std::memcpy(&w, blk + (v >> 1), 4);
                    const v4i lo_i = {
                        static_cast<int32_t>(w & 0xfu),
                        static_cast<int32_t>((w >> 4) & 0xfu),
                        static_cast<int32_t>((w >> 8) & 0xfu),
                        static_cast<int32_t>((w >> 12) & 0xfu)};
                    const v4i hi_i = {
                        static_cast<int32_t>((w >> 16) & 0xfu),
                        static_cast<int32_t>((w >> 20) & 0xfu),
                        static_cast<int32_t>((w >> 24) & 0xfu),
                        static_cast<int32_t>((w >> 28) & 0xfu)};
                    const v4f lo_f =
                        (reinterpret_cast<v4f>(__lsx_vffint_s_w(reinterpret_cast<__m128i>(lo_i))) - vzp) * vs;
                    const v4f hi_f =
                        (reinterpret_cast<v4f>(__lsx_vffint_s_w(reinterpret_cast<__m128i>(hi_i))) - vzp) * vs;
                    float* dst = out_kn + (k_base + v) * strip_n + j;
                    dst[0 * strip_n] = lo_f[0];
                    dst[1 * strip_n] = lo_f[1];
                    dst[2 * strip_n] = lo_f[2];
                    dst[3 * strip_n] = lo_f[3];
                    dst[4 * strip_n] = hi_f[0];
                    dst[5 * strip_n] = hi_f[1];
                    dst[6 * strip_n] = hi_f[2];
                    dst[7 * strip_n] = hi_f[3];
                }
                continue;
#else
                const int64_t k_base = kb * block_size;
                for (int64_t v = 0; v < block_size; v += 2) {
                    const uint8_t packed_byte = blk[v >> 1];
                    float* dst = out_kn + (k_base + v) * strip_n + j;
                    dst[0] = (static_cast<float>(packed_byte & 0xfu) - zp) * s;
                    dst[strip_n] = (static_cast<float>(packed_byte >> 4) - zp) * s;
                }
                continue;
#endif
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
