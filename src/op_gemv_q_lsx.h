/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_OP_GEMV_Q_LSX_H
#define LGGPU_RT_OP_GEMV_Q_LSX_H

#include <lsxintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace lggpu_rt_detail {

using lsx_v4f = float __attribute__((vector_size(16)));
using lsx_v4i = int32_t __attribute__((vector_size(16)));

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

inline lsx_v4f lsx_q8k_absmax_inv(const float* __restrict__ xp, float* out_dx) {
    constexpr lsx_v4i kAbsMask = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    lsx_v4f vmax0 = {0.f, 0.f, 0.f, 0.f};
    lsx_v4f vmax1 = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < 256; j += 8) {
        lsx_v4f v0 = reinterpret_cast<lsx_v4f>(reinterpret_cast<lsx_v4i>(lsx_load_v4f(xp + j)) & kAbsMask);
        lsx_v4f v1 = reinterpret_cast<lsx_v4f>(reinterpret_cast<lsx_v4i>(lsx_load_v4f(xp + j + 4)) & kAbsMask);
        vmax0 = reinterpret_cast<lsx_v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(v0)));
        vmax1 = reinterpret_cast<lsx_v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax1), reinterpret_cast<__m128>(v1)));
    }
    lsx_v4f vm = reinterpret_cast<lsx_v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(vmax1)));
    const float amax = std::max(std::max(vm[0], vm[1]), std::max(vm[2], vm[3]));
    const float dx = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = 1.0f / dx;
    *out_dx = dx;
    return lsx_v4f{inv, inv, inv, inv};
}

inline __m128i lsx_q8k_q16(const float* p, lsx_v4f inv_v, int32_t* out_sum) {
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
    return __lsx_vpickev_b(h1, h0);
}

} // namespace lggpu_rt_detail

#endif /* LGGPU_RT_OP_GEMV_Q_LSX_H */
