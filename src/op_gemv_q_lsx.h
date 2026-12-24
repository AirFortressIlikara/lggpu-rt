/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_OP_GEMV_Q_LSX_H
#define LGGPU_RT_OP_GEMV_Q_LSX_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__loongarch_sx)
#include <lsxintrin.h>
#endif

namespace lggpu_rt_detail {

struct alignas(16) q8k_16 {
    uint32_t w[4];
};

#if defined(__loongarch_sx)

using lsx_v4f = float __attribute__((vector_size(16)));
using lsx_v4i = int32_t __attribute__((vector_size(16)));
using q8k_scale_t = lsx_v4f;

inline lsx_v4f lsx_load_v4f(const float* p) {
    lsx_v4f v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline int32_t lsx_hsum_v4i(__m128i v) {
    lsx_v4i x;
    std::memcpy(&x, &v, sizeof(x));
    return (x[0] + x[1]) + (x[2] + x[3]);
}

inline q8k_scale_t q8k_absmax_inv(const float* __restrict__ xp, float* out_dx) {
    constexpr lsx_v4i kAbsMask = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    lsx_v4f vmax0 = {0.f, 0.f, 0.f, 0.f};
    lsx_v4f vmax1 = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < 256; j += 8) {
        lsx_v4f v0 = reinterpret_cast<lsx_v4f>(reinterpret_cast<lsx_v4i>(lsx_load_v4f(xp + j)) & kAbsMask);
        lsx_v4f v1 = reinterpret_cast<lsx_v4f>(reinterpret_cast<lsx_v4i>(lsx_load_v4f(xp + j + 4)) & kAbsMask);
        vmax0 = reinterpret_cast<lsx_v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(v0)));
        vmax1 = reinterpret_cast<lsx_v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax1), reinterpret_cast<__m128>(v1)));
    }
    lsx_v4f vm = reinterpret_cast<lsx_v4f>(
        __lsx_vfmax_s(reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(vmax1)));
    const float amax = std::max(std::max(vm[0], vm[1]), std::max(vm[2], vm[3]));
    const float dx = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = 1.0f / dx;
    *out_dx = dx;
    return lsx_v4f{inv, inv, inv, inv};
}

inline q8k_16 q8k_quant16(const float* p, q8k_scale_t inv_v, int32_t* out_sum) {
    constexpr lsx_v4i kMin127 = {-127, -127, -127, -127};
    constexpr lsx_v4i kMax127 = {127, 127, 127, 127};
    auto q4 = [&](int off) -> __m128i {
        __m128i qi = __lsx_vftint_w_s(reinterpret_cast<__m128>(lsx_load_v4f(p + off) * inv_v));
        return __lsx_vmax_w(
            reinterpret_cast<__m128i>(kMin127),
            __lsx_vmin_w(reinterpret_cast<__m128i>(kMax127), qi));
    };
    __m128i i0 = q4(0), i1 = q4(4), i2 = q4(8), i3 = q4(12);
    __m128i sum_w = __lsx_vadd_w(__lsx_vadd_w(i0, i1), __lsx_vadd_w(i2, i3));
    *out_sum = lsx_hsum_v4i(sum_w);
    __m128i h0 = __lsx_vpickev_h(i1, i0);
    __m128i h1 = __lsx_vpickev_h(i3, i2);
    __m128i b = __lsx_vpickev_b(h1, h0);
    q8k_16 out;
    std::memcpy(&out, &b, sizeof(out));
    return out;
}

inline void q8k_pack_interleaved_pair(q8k_16 blo, q8k_16 bhi, uint64_t* dst4) {
    __m128i vlo, vhi;
    std::memcpy(&vlo, &blo, sizeof(vlo));
    std::memcpy(&vhi, &bhi, sizeof(vhi));
    __m128i p01 = __lsx_vilvl_w(vhi, vlo);
    __m128i p23 = __lsx_vilvh_w(vhi, vlo);
    std::memcpy(dst4 + 0, &p01, 16);
    std::memcpy(dst4 + 2, &p23, 16);
}

#else

using q8k_scale_t = float;

inline q8k_scale_t q8k_absmax_inv(const float* __restrict__ xp, float* out_dx) {
    float amax = 0.0f;
    for (int j = 0; j < 256; ++j) {
        const float v = std::fabs(xp[j]);
        if (v > amax) amax = v;
    }
    const float dx = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    *out_dx = dx;
    return 1.0f / dx;
}

inline q8k_16 q8k_quant16(const float* p, q8k_scale_t inv, int32_t* out_sum) {
    int8_t b[16];
    int32_t sum = 0;
    for (int j = 0; j < 16; ++j) {
        long qi = std::lrintf(p[j] * inv);
        if (qi > 127) qi = 127;
        else if (qi < -127) qi = -127;
        const int8_t q8 = static_cast<int8_t>(qi);
        b[j] = q8;
        sum += q8;
    }
    *out_sum = sum;
    q8k_16 out;
    std::memcpy(&out, b, sizeof(out));
    return out;
}

inline void q8k_pack_interleaved_pair(q8k_16 blo, q8k_16 bhi, uint64_t* dst4) {
    const uint32_t pairs[8] = {
        blo.w[0], bhi.w[0], blo.w[1], bhi.w[1],
        blo.w[2], bhi.w[2], blo.w[3], bhi.w[3],
    };
    std::memcpy(dst4, pairs, sizeof(pairs));
}

#endif

} // namespace lggpu_rt_detail

#endif /* LGGPU_RT_OP_GEMV_Q_LSX_H */
