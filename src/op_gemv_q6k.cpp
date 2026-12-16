/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"
#include "op_gemv_q_common.h"
#include "op_gemv_q_lsx.h"

#include <lsxintrin.h>
#include <cstdint>
#include <cstring>

namespace {

using lggpu_rt_detail::QGemvEngine;
using lggpu_rt_detail::QGemvSegment;
using lggpu_rt_detail::resolve_qgemv_row;

constexpr size_t kRawBlockBytes = 210u; // sizeof(block_q6_K)

#pragma pack(push, 1)
struct RawBlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ6K) == kRawBlockBytes, "RawBlockQ6K size mismatch");

void pack_q6k_weights(
    const QGemvSegment* segs,
    int count,
    int64_t n_total,
    int64_t np,
    int64_t sbs,
    uint32_t* w_dst) {
    const int64_t tiles = np / 32;
    const int64_t work_items = sbs * tiles;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (work_items >= 64)
#endif
    for (int64_t item = 0; item < work_items; ++item) {
        const int64_t sbk = item / tiles;
        const int64_t tile = item % tiles;

        const size_t tile_byte_off = (static_cast<size_t>(sbk) * static_cast<size_t>(tiles) + static_cast<size_t>(tile)) * 424u * 16u;
        uint8_t* tile_ptr = reinterpret_cast<uint8_t*>(w_dst) + tile_byte_off;
        uint32_t* w_tile = reinterpret_cast<uint32_t*>(tile_ptr);
        uint8_t* sc_h0 = tile_ptr + 384u * 16u;
        uint8_t* sc_h1 = tile_ptr + 400u * 16u;
        float* d_tile = reinterpret_cast<float*>(tile_ptr + 416u * 16u);

        const RawBlockQ6K* blk_col[32];
        for (int c = 0; c < 32; ++c) {
            const int64_t col = tile * 32 + c;
            const RawBlockQ6K* row = nullptr;
            if (col < n_total && resolve_qgemv_row(segs, count, col, &row, sbs)) {
                const RawBlockQ6K& blk = row[sbk];
                blk_col[c] = &blk;
                std::memcpy(sc_h0 + static_cast<size_t>(c) * 8u, blk.scales + 0, 8);
                std::memcpy(sc_h1 + static_cast<size_t>(c) * 8u, blk.scales + 8, 8);
                d_tile[c] = lggpu_blas_fp16_to_f32(blk.d);
            } else {
                blk_col[c] = nullptr;
                std::memset(sc_h0 + static_cast<size_t>(c) * 8u, 0, 8);
                std::memset(sc_h1 + static_cast<size_t>(c) * 8u, 0, 8);
                d_tile[c] = 0.0f;
            }
        }

        // Unpack raw Q6_K ql/qh into Wp4 [sbs][tiles][4][3*32] uint4
        // For half h=0,1 (n=0, 128), ql_h = blk.ql + h*64, qh_h = blk.qh + h*32:
        //   g = 2*h + 0 (weights 0..63 in half):
        //     b0 (0..15):  ql_h[0..15]&0xF,  (qh_h[0..15]>>0)&3
        //     b1 (16..31): ql_h[16..31]&0xF, (qh_h[16..31]>>0)&3
        //     b2 (32..47): ql_h[32..47]&0xF, (qh_h[0..15]>>2)&3
        //     b3 (48..63): ql_h[48..63]&0xF, (qh_h[16..31]>>2)&3
        //   g = 2*h + 1 (weights 64..127 in half):
        //     b0 (0..15):  ql_h[0..15]>>4,   (qh_h[0..15]>>4)&3
        //     b1 (16..31): ql_h[16..31]>>4,  (qh_h[16..31]>>4)&3
        //     b2 (32..47): ql_h[32..47]>>4,  (qh_h[0..15]>>6)&3
        //     b3 (48..63): ql_h[48..63]>>4,  (qh_h[16..31]>>6)&3
        for (int g = 0; g < 4; ++g) {
            const int h = g >> 1;
            const int upper_nib = g & 1;
            const int ql_shift = upper_nib ? 4 : 0;
            const int qh_shift0 = upper_nib ? 4 : 0;
            const int qh_shift2 = upper_nib ? 6 : 2;
            for (int lane = 0; lane < 32; ++lane) {
                const int row8 = lane >> 2;
                const int k4 = lane & 3;
                const size_t base_q = (static_cast<size_t>(g) * 3u * 32u + static_cast<size_t>(lane)) * 4u;
                for (int cg = 0; cg < 4; ++cg) {
                    const RawBlockQ6K* blk = blk_col[cg * 8 + row8];
                    uint32_t w01 = 0, w23 = 0, wh = 0;
                    if (blk) {
                        const uint8_t* ql_h = blk->ql + h * 64 + k4 * 4;
                        const uint8_t* qh_h = blk->qh + h * 32 + k4 * 4;
                        for (int j = 0; j < 4; ++j) {
                            const uint8_t l0 = (ql_h[0 + j] >> ql_shift) & 0x0fu;
                            const uint8_t l1 = (ql_h[16 + j] >> ql_shift) & 0x0fu;
                            const uint8_t l2 = (ql_h[32 + j] >> ql_shift) & 0x0fu;
                            const uint8_t l3 = (ql_h[48 + j] >> ql_shift) & 0x0fu;
                            const uint8_t h0 = (qh_h[0 + j] >> qh_shift0) & 3u;
                            const uint8_t h1 = (qh_h[16 + j] >> qh_shift0) & 3u;
                            const uint8_t h2 = (qh_h[0 + j] >> qh_shift2) & 3u;
                            const uint8_t h3 = (qh_h[16 + j] >> qh_shift2) & 3u;
                            w01 |= static_cast<uint32_t>(l0 | (l1 << 4)) << (j * 8);
                            w23 |= static_cast<uint32_t>(l2 | (l3 << 4)) << (j * 8);
                            wh |= static_cast<uint32_t>(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6)) << (j * 8);
                        }
                    }
                    w_tile[base_q + cg] = w01;
                    w_tile[base_q + 32u * 4u + cg] = w23;
                    w_tile[base_q + 64u * 4u + cg] = wh;
                }
            }
        }
    }
}

void quantize_x_q8k_q6k(
    const float* __restrict__ x,
    int64_t sbs,
    uint64_t* __restrict__ xq64,
    int32_t* __restrict__ xsum16,
    float* __restrict__ xd) {
    for (int64_t sbk = 0; sbk < sbs; ++sbk) {
        const float* xp = x + sbk * 256;
        const lggpu_rt_detail::lsx_v4f inv_v = lggpu_rt_detail::lsx_q8k_absmax_inv(xp, &xd[sbk]);

        auto q16 = [&](const float* p, int32_t* out_sum32) -> __m128i {
            int32_t s = 0;
            __m128i out = lggpu_rt_detail::lsx_q8k_q16(p, inv_v, &s);
            *out_sum32 = -32 * s;
            return out;
        };

        for (int g = 0; g < 4; ++g) {
            const float* gp = xp + g * 64;
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            __m128i b0 = q16(gp + 0, &s0);
            __m128i b1 = q16(gp + 16, &s1);
            __m128i b2 = q16(gp + 32, &s2);
            __m128i b3 = q16(gp + 48, &s3);

            int32_t* xs = xsum16 + sbk * 16 + g * 4;
            xs[0] = s0; xs[1] = s1; xs[2] = s2; xs[3] = s3;

            const size_t bi = static_cast<size_t>(sbk) * 32u + static_cast<size_t>(g) * 8u;
            __m128i p01_lo = __lsx_vilvl_w(b1, b0);
            __m128i p01_hi = __lsx_vilvh_w(b1, b0);
            __m128i p23_lo = __lsx_vilvl_w(b3, b2);
            __m128i p23_hi = __lsx_vilvh_w(b3, b2);
            std::memcpy(&xq64[bi + 0], &p01_lo, 16);
            std::memcpy(&xq64[bi + 2], &p01_hi, 16);
            std::memcpy(&xq64[bi + 4], &p23_lo, 16);
            std::memcpy(&xq64[bi + 6], &p23_hi, 16);
        }
    }
}

struct Q6KTraits {
    static constexpr const char* kKernel = "gemv_q6k_8816.lgb";
    static constexpr const char* kKernelSk = "gemv_q6k_8816_sk.lgb";
    static constexpr const char* kLogName = "gemv_q6k";
    static constexpr size_t kRawBlockBytes = ::kRawBlockBytes;
    static constexpr size_t kArg1Off = 0u;
    static constexpr size_t kArg2Off = 0u;

    static size_t packed_bytes(int64_t tiles, int64_t sbs) {
        return lggpu_blas_align64(static_cast<size_t>(sbs) * static_cast<size_t>(tiles) * 424u * 16u);
    }

    static size_t xsum_bytes(int64_t sbs) {
        return lggpu_blas_align64(static_cast<size_t>(sbs) * 16u * 4u);
    }

    static void pack_weights(
        const QGemvSegment* segs,
        int count,
        int64_t n_total,
        int64_t np,
        int64_t sbs,
        uint8_t* dst) {
        pack_q6k_weights(segs, count, n_total, np, sbs, reinterpret_cast<uint32_t*>(dst));
    }

    static void quantize_x(
        const float* x,
        int64_t sbs,
        uint64_t* xq64,
        int32_t* xsum,
        float* xd) {
        quantize_x_q8k_q6k(x, sbs, xq64, xsum, xd);
    }
};

QGemvEngine<Q6KTraits> g_q6k;

} // namespace

void lggpu_internal_clear_gemv_q6k(void) {
    g_q6k.clear();
}

extern "C" {

bool lggpu_gemv_q6k_preferred(int64_t n, int64_t k) {
    return QGemvEngine<Q6KTraits>::preferred(n, k);
}

bool lggpu_gemv_q6k_multi(
    int count,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_q6k_list,
    const float* x,
    float* const* y_list,
    const float* const* bias_list) {
    return g_q6k.run_multi(count, n_list, k, w_q6k_list, x, y_list, bias_list);
}

bool lggpu_gemv_q6k_batch(
    int64_t m,
    int64_t n,
    int64_t k,
    const void* w_q6k,
    const float* x,
    int64_t x_stride,
    float* y,
    int64_t y_stride,
    const float* bias) {
    const int64_t ys = (y_stride > 0) ? y_stride : n;
    return lggpu_gemv_q6k_multi_batch(
        1, m, &n, k, &w_q6k, x, x_stride, &y, &ys, bias ? &bias : nullptr);
}

bool lggpu_gemv_q6k_multi_batch(
    int count,
    int64_t m,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_q6k_list,
    const float* x,
    int64_t x_stride,
    float* const* y_list,
    const int64_t* y_stride_list,
    const float* const* bias_list) {
    return g_q6k.run_multi_batch(
        count, m, n_list, k, w_q6k_list, x, x_stride, y_list, y_stride_list, bias_list);
}

bool lggpu_gemv_q6k(
    int64_t n,
    int64_t k,
    const void* w_q6k,
    const float* x,
    float* y,
    const float* bias,
    uint64_t y_va) {
    (void)y_va;
    return lggpu_gemv_q6k_multi(1, &n, k, &w_q6k, x, &y, bias ? &bias : nullptr);
}

} // extern "C"
