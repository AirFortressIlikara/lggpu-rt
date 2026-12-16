/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"
#include "op_gemv_q_common.h"

#include <lsxintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {

using lggpu_rt_detail::QGemvEngine;
using lggpu_rt_detail::QGemvSegment;
using lggpu_rt_detail::kQGemvMaxTiles;
using lggpu_rt_detail::resolve_qgemv_row;

constexpr size_t kRawBlockBytes = 144u; // sizeof(block_q4_K)

#pragma pack(push, 1)
struct RawBlockQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ4K) == kRawBlockBytes, "RawBlockQ4K size mismatch");

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void pack_q4k_weights(
    const QGemvSegment* segs,
    int count,
    int64_t n_total,
    int64_t np,
    int64_t sbs,
    uint8_t* w_dst) {
    const int64_t tiles = np / 32;
    const int64_t work_items = sbs * tiles;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (work_items >= 64)
#endif
    for (int64_t item = 0; item < work_items; ++item) {
        const int64_t sbk = item / tiles;
        const int64_t tile = item % tiles;

        const size_t tile_byte_off = (static_cast<size_t>(sbk) * static_cast<size_t>(tiles) + static_cast<size_t>(tile)) * 304u * 16u;
        uint8_t* tile_ptr = w_dst + tile_byte_off;
        uint32_t* scm_tile = reinterpret_cast<uint32_t*>(tile_ptr + 256u * 16u);
        float* dmf_tile = reinterpret_cast<float*>(tile_ptr + 288u * 16u);

        // Pack ScM and DmF for the 32 columns of this tile
        for (int c = 0; c < 32; ++c) {
            const int64_t col = tile * 32 + c;
            const RawBlockQ4K* row = nullptr;
            if (col < n_total && resolve_qgemv_row(segs, count, col, &row, sbs)) {
                const RawBlockQ4K& blk = row[sbk];
                uint8_t sc[8], m[8];
                for (int s = 0; s < 8; ++s) {
                    get_scale_min_k4(s, blk.scales, &sc[s], &m[s]);
                }
                uint32_t sc0 = 0, sc1 = 0, m0 = 0, m1 = 0;
                for (int j = 0; j < 4; ++j) {
                    sc0 |= static_cast<uint32_t>(sc[j]) << (j * 8);
                    sc1 |= static_cast<uint32_t>(sc[4 + j]) << (j * 8);
                    m0 |= static_cast<uint32_t>(m[j]) << (j * 8);
                    m1 |= static_cast<uint32_t>(m[4 + j]) << (j * 8);
                }
                scm_tile[c * 4 + 0] = sc0;
                scm_tile[c * 4 + 1] = sc1;
                scm_tile[c * 4 + 2] = m0;
                scm_tile[c * 4 + 3] = m1;
                dmf_tile[c * 2 + 0] = lggpu_blas_fp16_to_f32(blk.d);
                dmf_tile[c * 2 + 1] = -lggpu_blas_fp16_to_f32(blk.dmin);
            } else {
                scm_tile[c * 4 + 0] = 0;
                scm_tile[c * 4 + 1] = 0;
                scm_tile[c * 4 + 2] = 0;
                scm_tile[c * 4 + 3] = 0;
                dmf_tile[c * 2 + 0] = 0.0f;
                dmf_tile[c * 2 + 1] = 0.0f;
            }
        }

        // Unpack nibbles of the 32 columns for this (sbk, tile) into tile_ptr[0..255] uint4
        const RawBlockQ4K* blk_col[32];
        for (int c = 0; c < 32; ++c) {
            const int64_t col = tile * 32 + c;
            const RawBlockQ4K* row = nullptr;
            if (col < n_total && resolve_qgemv_row(segs, count, col, &row, sbs)) {
                blk_col[c] = &row[sbk];
            } else {
                blk_col[c] = nullptr;
            }
        }

        for (int p = 0; p < 4; ++p) {
            for (int lane = 0; lane < 32; ++lane) {
                const int row8 = lane >> 2;
                const int k4 = lane & 3;
                const size_t base_lo = (static_cast<size_t>(p * 2) * 32u + static_cast<size_t>(lane)) * 16u;
                const size_t base_hi = base_lo + 32u * 16u;

                for (int cg = 0; cg < 4; ++cg) {
                    const RawBlockQ4K* blk = blk_col[cg * 8 + row8];
                    if (blk) {
                        const uint8_t* q = blk->qs + p * 32 + k4 * 4;
                        uint32_t w_lo = 0, w_hi = 0;
                        for (int j = 0; j < 4; ++j) {
                            const uint8_t b0 = q[j];
                            const uint8_t b1 = q[16 + j];
                            const uint8_t p_lo = static_cast<uint8_t>((b0 & 0x0fu) | ((b1 & 0x0fu) << 4));
                            const uint8_t p_hi = static_cast<uint8_t>((b0 >> 4) | (b1 & 0xf0u));
                            w_lo |= static_cast<uint32_t>(p_lo) << (j * 8);
                            w_hi |= static_cast<uint32_t>(p_hi) << (j * 8);
                        }
                        std::memcpy(tile_ptr + base_lo + cg * 4, &w_lo, 4);
                        std::memcpy(tile_ptr + base_hi + cg * 4, &w_hi, 4);
                    } else {
                        std::memset(tile_ptr + base_lo + cg * 4, 0, 4);
                        std::memset(tile_ptr + base_hi + cg * 4, 0, 4);
                    }
                }
            }
        }
    }
}

using v4f = float __attribute__((vector_size(16)));
using v4i = int32_t __attribute__((vector_size(16)));

inline v4f load_v4f(const float* p) {
    v4f v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline int32_t hsum_v4i(__m128i v) {
    v4i x;
    std::memcpy(&x, &v, sizeof(x));
    return (x[0] + x[1]) + (x[2] + x[3]);
}

void quantize_x_q8k_q4k(
    const float* __restrict__ x,
    int64_t sbs,
    uint64_t* __restrict__ xq64,
    int32_t* __restrict__ xsum,
    float* __restrict__ xd) {
    constexpr v4i kAbsMask = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    constexpr v4i kMin127 = {-127, -127, -127, -127};
    constexpr v4i kMax127 = {127, 127, 127, 127};

    for (int64_t sbk = 0; sbk < sbs; ++sbk) {
        const float* xp = x + sbk * 256;
        v4f vmax0 = {0.f, 0.f, 0.f, 0.f};
        v4f vmax1 = {0.f, 0.f, 0.f, 0.f};
        for (int j = 0; j < 256; j += 8) {
            v4f v0 = reinterpret_cast<v4f>(reinterpret_cast<v4i>(load_v4f(xp + j)) & kAbsMask);
            v4f v1 = reinterpret_cast<v4f>(reinterpret_cast<v4i>(load_v4f(xp + j + 4)) & kAbsMask);
            vmax0 = reinterpret_cast<v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(v0)));
            vmax1 = reinterpret_cast<v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax1), reinterpret_cast<__m128>(v1)));
        }
        v4f vm = reinterpret_cast<v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(vmax1)));
        const float amax = std::max(std::max(vm[0], vm[1]), std::max(vm[2], vm[3]));
        const float dx = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / dx;
        xd[sbk] = dx;
        const v4f inv_v = {inv, inv, inv, inv};

        auto q16 = [&](const float* p, int32_t* out_sum) -> __m128i {
            auto q4 = [&](int off) -> __m128i {
                __m128i qi = __lsx_vftint_w_s(reinterpret_cast<__m128>(load_v4f(p + off) * inv_v));
                return __lsx_vmax_w(reinterpret_cast<__m128i>(kMin127), __lsx_vmin_w(reinterpret_cast<__m128i>(kMax127), qi));
            };
            __m128i i0 = q4(0), i1 = q4(4), i2 = q4(8), i3 = q4(12);
            __m128i sum_w = __lsx_vadd_w(__lsx_vadd_w(i0, i1), __lsx_vadd_w(i2, i3));
            *out_sum = hsum_v4i(sum_w);
            __m128i h0 = __lsx_vpickev_h(i1, i0);
            __m128i h1 = __lsx_vpickev_h(i3, i2);
            return __lsx_vpickev_b(h1, h0);
        };

        for (int s = 0; s < 8; ++s) {
            const float* sp = xp + s * 32;
            int32_t sum_lo = 0, sum_hi = 0;
            __m128i blo = q16(sp, &sum_lo);
            __m128i bhi = q16(sp + 16, &sum_hi);
            xsum[sbk * 8 + s] = sum_lo + sum_hi;

            // Interleave 32-bit words of blo (k4=0..3 lo) and bhi (k4=0..3 hi) into ulong[4]
            __m128i p01 = __lsx_vilvl_w(bhi, blo);
            __m128i p23 = __lsx_vilvh_w(bhi, blo);
            std::memcpy(&xq64[sbk * 32 + s * 4 + 0], &p01, 16);
            std::memcpy(&xq64[sbk * 32 + s * 4 + 2], &p23, 16);
        }
    }
}

struct Q4KTraits {
    static constexpr const char* kKernel = "gemv_q4k_8816.lgb";
    static constexpr const char* kKernelSk = "gemv_q4k_8816_sk.lgb";
    static constexpr const char* kLogName = "gemv_q4k";
    static constexpr size_t kRawBlockBytes = ::kRawBlockBytes;
    static constexpr size_t kArg1Off = 256u * 16u;
    static constexpr size_t kArg2Off = 288u * 16u;

    static size_t packed_bytes(int64_t tiles, int64_t sbs) {
        return lggpu_blas_align64(static_cast<size_t>(tiles) * static_cast<size_t>(sbs) * 304u * 16u);
    }

    static size_t xsum_bytes(int64_t sbs) {
        return lggpu_blas_align64(static_cast<size_t>(sbs) * 8u * 4u);
    }

    static void pack_weights(
        const QGemvSegment* segs,
        int count,
        int64_t n_total,
        int64_t np,
        int64_t sbs,
        uint8_t* dst) {
        pack_q4k_weights(segs, count, n_total, np, sbs, dst);
    }

    static void quantize_x(
        const float* x,
        int64_t sbs,
        uint64_t* xq64,
        int32_t* xsum,
        float* xd) {
        quantize_x_q8k_q4k(x, sbs, xq64, xsum, xd);
    }
};

QGemvEngine<Q4KTraits> g_q4k;

} // namespace

void lggpu_internal_clear_gemv_q4k(void) {
    g_q4k.clear();
}

extern "C" {

bool lggpu_gemv_q4k_preferred(int64_t n, int64_t k) {
    return QGemvEngine<Q4KTraits>::preferred(n, k);
}

bool lggpu_gemv_q4k_multi(
    int count,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_q4k_list,
    const float* x,
    float* const* y_list,
    const float* const* bias_list) {
    // Q4_K requires cache lookups/pack updates only on the owning engine.
    return g_q4k.run_multi(count, n_list, k, w_q4k_list, x, y_list, bias_list);
}

bool lggpu_gemv_q4k(
    int64_t n,
    int64_t k,
    const void* w_q4k,
    const float* x,
    float* y,
    const float* bias,
    uint64_t y_va) {
    (void)y_va;
    return lggpu_gemv_q4k_multi(1, &n, k, &w_q4k, x, &y, bias ? &bias : nullptr);
}

} // extern "C"
