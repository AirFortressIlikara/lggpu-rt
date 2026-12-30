/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"
#include "op_gemv_q_common.h"
#include "op_gemv_q_lsx.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

using lggpu_rt_detail::QGemvEngine;
using lggpu_rt_detail::QGemvSegment;
using lggpu_rt_detail::resolve_qgemv_row;

constexpr size_t kRawBlockBytes = 262u; // Strata S8_K: 2B fp16 d + 4B uint8 sc + 256B int8 q

#pragma pack(push, 1)
struct RawBlockS8K {
    uint16_t d;
    uint8_t scales[4];
    int8_t q[256];
};
#pragma pack(pop)
static_assert(sizeof(RawBlockS8K) == kRawBlockBytes, "RawBlockS8K size mismatch");

void pack_s8k_weights(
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

        const size_t tile_byte_off =
            (static_cast<size_t>(sbk) * static_cast<size_t>(tiles) + static_cast<size_t>(tile)) *
            528u * 16u;
        uint8_t* tile_ptr = reinterpret_cast<uint8_t*>(w_dst) + tile_byte_off;
        uint32_t* w_tile = reinterpret_cast<uint32_t*>(tile_ptr);
        uint32_t* sc_tile = reinterpret_cast<uint32_t*>(tile_ptr + 512u * 16u);
        float* d_tile = reinterpret_cast<float*>(tile_ptr + 520u * 16u);

        const RawBlockS8K* blk_col[32];
        for (int c = 0; c < 32; ++c) {
            const int64_t col = tile * 32 + c;
            const RawBlockS8K* row = nullptr;
            if (col < n_total && resolve_qgemv_row(segs, count, col, &row, sbs)) {
                const RawBlockS8K& blk = row[sbk];
                blk_col[c] = &blk;
                uint32_t sc_pack = 0u;
                std::memcpy(&sc_pack, blk.scales, 4);
                sc_tile[c] = sc_pack;
                d_tile[c] = lggpu_blas_fp16_to_f32(blk.d) * (1.0f / 255.0f);
            } else {
                blk_col[c] = nullptr;
                sc_tile[c] = 0u;
                d_tile[c] = 0.0f;
            }
        }

        // Shift signed int8 q -> uint8 u = q ^ 0x80 (== q + 128) for v_mma_8816_u8_i8_zero.
        // Stored linearly in Wp4 [4 groups][4 words][32 lanes] uint4.
        for (int g = 0; g < 4; ++g) {
            for (int lane = 0; lane < 32; ++lane) {
                const int row8 = lane >> 2;
                const int k4 = lane & 3;
                const size_t base_q = (static_cast<size_t>(g) * 4u * 32u + static_cast<size_t>(lane)) * 4u;
                for (int cg = 0; cg < 4; ++cg) {
                    const RawBlockS8K* blk = blk_col[cg * 8 + row8];
                    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                    if (blk) {
                        const uint8_t* qp = reinterpret_cast<const uint8_t*>(blk->q + g * 64);
                        std::memcpy(&w0, qp + k4 * 4, 4);
                        std::memcpy(&w1, qp + 16 + k4 * 4, 4);
                        std::memcpy(&w2, qp + 32 + k4 * 4, 4);
                        std::memcpy(&w3, qp + 48 + k4 * 4, 4);
                    }
                    w_tile[base_q + cg] = w0;
                    w_tile[base_q + 32u * 4u + cg] = w1;
                    w_tile[base_q + 64u * 4u + cg] = w2;
                    w_tile[base_q + 96u * 4u + cg] = w3;
                }
            }
        }
    }
}

void quantize_x_g64_s8k(
    const float* __restrict__ x,
    int64_t sbs,
    uint64_t* __restrict__ xq64,
    int32_t* __restrict__ xsd_raw,
    float* __restrict__ xd_unused) {
    (void)xd_unused;
    float* xsd = reinterpret_cast<float*>(xsd_raw); // float2[sbs * 4]: (-128.0f * sum_g, xd_g)

    for (int64_t sbk = 0; sbk < sbs; ++sbk) {
        const float* xp = x + sbk * 256;
        for (int g = 0; g < 4; ++g) {
            const float* gp = xp + g * 64;
            int32_t sum_q = 0;
            float xd = 0.0f;
            const size_t si = (static_cast<size_t>(sbk) * 4u + static_cast<size_t>(g)) * 2u;
            uint64_t* dst = xq64 + static_cast<size_t>(sbk) * 32u + static_cast<size_t>(g) * 8u;
#if defined(__loongarch_sx)
            using lggpu_rt_detail::lsx_load_v4f;
            using lggpu_rt_detail::lsx_v4f;
            using lggpu_rt_detail::lsx_v4i;
            constexpr lsx_v4i kAbsMask = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
            lsx_v4f vmax0 = {0.f, 0.f, 0.f, 0.f};
            lsx_v4f vmax1 = {0.f, 0.f, 0.f, 0.f};
            for (int j = 0; j < 64; j += 8) {
                lsx_v4f v0 = reinterpret_cast<lsx_v4f>(reinterpret_cast<lsx_v4i>(lsx_load_v4f(gp + j)) & kAbsMask);
                lsx_v4f v1 = reinterpret_cast<lsx_v4f>(reinterpret_cast<lsx_v4i>(lsx_load_v4f(gp + j + 4)) & kAbsMask);
                vmax0 = reinterpret_cast<lsx_v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(v0)));
                vmax1 = reinterpret_cast<lsx_v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax1), reinterpret_cast<__m128>(v1)));
            }
            lsx_v4f vm = reinterpret_cast<lsx_v4f>(
                __lsx_vfmax_s(reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(vmax1)));
            const float amax = std::max(std::max(vm[0], vm[1]), std::max(vm[2], vm[3]));
            xd = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const lsx_v4f inv_v = {inv, inv, inv, inv};
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            const lggpu_rt_detail::q8k_16 b0 = lggpu_rt_detail::q8k_quant16(gp + 0, inv_v, &s0);
            const lggpu_rt_detail::q8k_16 b1 = lggpu_rt_detail::q8k_quant16(gp + 16, inv_v, &s1);
            const lggpu_rt_detail::q8k_16 b2 = lggpu_rt_detail::q8k_quant16(gp + 32, inv_v, &s2);
            const lggpu_rt_detail::q8k_16 b3 = lggpu_rt_detail::q8k_quant16(gp + 48, inv_v, &s3);
            sum_q = (s0 + s1) + (s2 + s3);
            xsd[si + 0] = -128.0f * (static_cast<float>(sum_q) * xd);
            xsd[si + 1] = xd;
            for (int k4 = 0; k4 < 4; ++k4) {
                dst[k4] = static_cast<uint64_t>(b0.w[k4]) | (static_cast<uint64_t>(b1.w[k4]) << 32);
                dst[4 + k4] = static_cast<uint64_t>(b2.w[k4]) | (static_cast<uint64_t>(b3.w[k4]) << 32);
            }
#else
            int8_t q[64];
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) {
                const float v = std::fabs(gp[i]);
                if (v > amax) amax = v;
            }
            xd = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (int i = 0; i < 64; ++i) {
                long qi = std::lrintf(gp[i] * inv);
                if (qi > 127) qi = 127;
                else if (qi < -127) qi = -127;
                const int8_t q8 = static_cast<int8_t>(qi);
                q[i] = q8;
                sum_q += q8;
            }
            xsd[si + 0] = -128.0f * (static_cast<float>(sum_q) * xd);
            xsd[si + 1] = xd;
            for (int k4 = 0; k4 < 4; ++k4) {
                uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                std::memcpy(&q0, q + k4 * 4, 4);
                std::memcpy(&q1, q + 16 + k4 * 4, 4);
                std::memcpy(&q2, q + 32 + k4 * 4, 4);
                std::memcpy(&q3, q + 48 + k4 * 4, 4);
                dst[k4] = static_cast<uint64_t>(q0) | (static_cast<uint64_t>(q1) << 32);
                dst[4 + k4] = static_cast<uint64_t>(q2) | (static_cast<uint64_t>(q3) << 32);
            }
#endif
        }
    }
}

struct S8KTraits {
    static constexpr const char* kKernel = "gemv_s8k_8816.lgb";
    static constexpr const char* kKernelSk = "gemv_s8k_8816_sk.lgb";
    static constexpr const char* kLogName = "gemv_s8k";
    static constexpr size_t kRawBlockBytes = ::kRawBlockBytes;
    static constexpr size_t kArg1Off = 0u;
    static constexpr size_t kArg2Off = 0u;

    static size_t packed_bytes(int64_t tiles, int64_t sbs) {
        return lggpu_blas_align64(static_cast<size_t>(sbs) * static_cast<size_t>(tiles) * 528u * 16u);
    }

    static size_t xsum_bytes(int64_t sbs) {
        return lggpu_blas_align64(static_cast<size_t>(sbs) * 4u * 8u);
    }

    static void pack_weights(
        const QGemvSegment* segs,
        int count,
        int64_t n_total,
        int64_t np,
        int64_t sbs,
        uint8_t* dst) {
        pack_s8k_weights(segs, count, n_total, np, sbs, reinterpret_cast<uint32_t*>(dst));
    }

    static void quantize_x(
        const float* x,
        int64_t sbs,
        uint64_t* xq64,
        int32_t* xsum,
        float* xd) {
        quantize_x_g64_s8k(x, sbs, xq64, xsum, xd);
    }
};

QGemvEngine<S8KTraits> g_s8k;

} // namespace

void lggpu_internal_clear_gemv_s8k(void) {
    g_s8k.clear();
}

extern "C" {

bool lggpu_gemv_s8k_preferred(int64_t n, int64_t k) {
    return QGemvEngine<S8KTraits>::preferred(n, k);
}

bool lggpu_gemv_s8k_multi(
    int count,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_s8k_list,
    const float* x,
    float* const* y_list,
    const float* const* bias_list) {
    return g_s8k.run_multi(count, n_list, k, w_s8k_list, x, y_list, bias_list);
}

bool lggpu_gemv_s8k_batch(
    int64_t m,
    int64_t n,
    int64_t k,
    const void* w_s8k,
    const float* x,
    int64_t x_stride,
    float* y,
    int64_t y_stride,
    const float* bias) {
    const int64_t ys = (y_stride > 0) ? y_stride : n;
    return lggpu_gemv_s8k_multi_batch(
        1, m, &n, k, &w_s8k, x, x_stride, &y, &ys, bias ? &bias : nullptr);
}

bool lggpu_gemv_s8k_multi_batch(
    int count,
    int64_t m,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_s8k_list,
    const float* x,
    int64_t x_stride,
    float* const* y_list,
    const int64_t* y_stride_list,
    const float* const* bias_list) {
    return g_s8k.run_multi_batch(
        count, m, n_list, k, w_s8k_list, x, x_stride, y_list, y_stride_list, bias_list);
}

bool lggpu_gemv_s8k(
    int64_t n,
    int64_t k,
    const void* w_s8k,
    const float* x,
    float* y,
    const float* bias,
    uint64_t y_va) {
    return g_s8k.run_multi(1, &n, k, &w_s8k, x, &y, bias ? &bias : nullptr, y_va);
}

} // extern "C"
