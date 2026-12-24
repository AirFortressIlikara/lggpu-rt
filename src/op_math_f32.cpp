/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__loongarch_sx)
#include <lsxintrin.h>

inline __m128 lsx_ld_f32(const float* p) {
    return reinterpret_cast<__m128>(__lsx_vld(p, 0));
}

inline __m128 lsx_splat_f32(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return reinterpret_cast<__m128>(__lsx_vreplgr2vr_w(static_cast<int>(bits)));
}
#endif

namespace {

inline float hsum_f32(const float* src, int64_t n) {
    float acc = 0.0f;
#if defined(__loongarch_sx)
    int64_t i = 0;
    __m128 vacc0 = lsx_splat_f32(0.0f);
    __m128 vacc1 = lsx_splat_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        vacc0 = __lsx_vfadd_s(vacc0, lsx_ld_f32(src + i));
        vacc1 = __lsx_vfadd_s(vacc1, lsx_ld_f32(src + i + 4));
    }
    __m128 vacc = __lsx_vfadd_s(vacc0, vacc1);
    for (; i + 4 <= n; i += 4) {
        vacc = __lsx_vfadd_s(vacc, lsx_ld_f32(src + i));
    }
    float tmp[4];
    __lsx_vst(vacc, tmp, 0);
    acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) acc += src[i];
#else
    for (int64_t i = 0; i < n; ++i) acc += src[i];
#endif
    return acc;
}

inline float hsum_sq_f32(const float* src, int64_t n) {
    float acc = 0.0f;
#if defined(__loongarch_sx)
    int64_t i = 0;
    __m128 vacc0 = lsx_splat_f32(0.0f);
    __m128 vacc1 = lsx_splat_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        const __m128 v0 = lsx_ld_f32(src + i);
        const __m128 v1 = lsx_ld_f32(src + i + 4);
        vacc0 = __lsx_vfmadd_s(v0, v0, vacc0);
        vacc1 = __lsx_vfmadd_s(v1, v1, vacc1);
    }
    __m128 vacc = __lsx_vfadd_s(vacc0, vacc1);
    for (; i + 4 <= n; i += 4) {
        const __m128 v = lsx_ld_f32(src + i);
        vacc = __lsx_vfmadd_s(v, v, vacc);
    }
    float tmp[4];
    __lsx_vst(vacc, tmp, 0);
    acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) acc += src[i] * src[i];
#else
    for (int64_t i = 0; i < n; ++i) acc += src[i] * src[i];
#endif
    return acc;
}

inline float silu_scalar(float x) {
    return x / (1.0f + std::exp(-x));
}

#if defined(__loongarch_sx)
inline __m128 lsx_exp_neg_f32(__m128 vx) {
    const __m128 v_one = lsx_splat_f32(1.0f);
    const __m128 v_minz = lsx_splat_f32(-87.3f);
    const __m128 v_maxz = lsx_splat_f32(88.0f);
    const __m128 v_log2e = lsx_splat_f32(1.4426950408889634f);
    const __m128 v_ln2hi = lsx_splat_f32(-0.693359375f);
    const __m128 v_ln2lo = lsx_splat_f32(2.12194440e-4f);
    const __m128 v_c5 = lsx_splat_f32(0.008333334f);
    const __m128 v_c4 = lsx_splat_f32(0.041666668f);
    const __m128 v_c3 = lsx_splat_f32(0.16666667f);
    const __m128 v_c2 = lsx_splat_f32(0.5f);
    const __m128i v_127 = __lsx_vreplgr2vr_w(127);
    const __m128 v_zero = lsx_splat_f32(0.0f);
    __m128 vz = __lsx_vfsub_s(v_zero, vx);
    vz = __lsx_vfmax_s(v_minz, __lsx_vfmin_s(v_maxz, vz));
    __m128 vn = __lsx_vfrint_s(__lsx_vfmul_s(vz, v_log2e));
    __m128 vf = __lsx_vfmadd_s(vn, v_ln2hi, vz);
    vf = __lsx_vfmadd_s(vn, v_ln2lo, vf);
    __m128 vp = __lsx_vfmadd_s(vf, v_c5, v_c4);
    vp = __lsx_vfmadd_s(vf, vp, v_c3);
    vp = __lsx_vfmadd_s(vf, vp, v_c2);
    vp = __lsx_vfmadd_s(vf, vp, v_one);
    vp = __lsx_vfmadd_s(vf, vp, v_one);
    __m128i ni = __lsx_vadd_w(__lsx_vftint_w_s(vn), v_127);
    __m128 pow2 = reinterpret_cast<__m128>(__lsx_vslli_w(ni, 23));
    return __lsx_vfmul_s(vp, pow2);
}
#endif

inline float gelu_scalar(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float u = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(u));
}

} // namespace

extern "C" {

bool lggpu_add_f32(float* dst, const float* a, const float* b, int64_t n) {
    if (n < 0) return false;
    if (n == 0) return true;
    if (!dst || !a || !b) return false;
    int64_t i = 0;
#if defined(__loongarch_sx)
    for (; i + 4 <= n; i += 4) {
        __lsx_vst(__lsx_vfadd_s(lsx_ld_f32(a + i), lsx_ld_f32(b + i)), dst + i, 0);
    }
#endif
    for (; i < n; ++i) dst[i] = a[i] + b[i];
    return true;
}

bool lggpu_mul_f32(float* dst, const float* a, const float* b, int64_t n) {
    if (n < 0) return false;
    if (n == 0) return true;
    if (!dst || !a || !b) return false;
    int64_t i = 0;
#if defined(__loongarch_sx)
    for (; i + 4 <= n; i += 4) {
        __lsx_vst(__lsx_vfmul_s(lsx_ld_f32(a + i), lsx_ld_f32(b + i)), dst + i, 0);
    }
#endif
    for (; i < n; ++i) dst[i] = a[i] * b[i];
    return true;
}

bool lggpu_axpy_f32(float* y, const float* x, float alpha, int64_t n) {
    if (n < 0) return false;
    if (n == 0) return true;
    if (!y || !x) return false;
    int64_t i = 0;
#if defined(__loongarch_sx)
    const __m128 va = lsx_splat_f32(alpha);
    for (; i + 8 <= n; i += 8) {
        __lsx_vst(__lsx_vfmadd_s(va, lsx_ld_f32(x + i), lsx_ld_f32(y + i)), y + i, 0);
        __lsx_vst(__lsx_vfmadd_s(va, lsx_ld_f32(x + i + 4), lsx_ld_f32(y + i + 4)), y + i + 4, 0);
    }
    for (; i + 4 <= n; i += 4) {
        __lsx_vst(__lsx_vfmadd_s(va, lsx_ld_f32(x + i), lsx_ld_f32(y + i)), y + i, 0);
    }
#endif
    for (; i < n; ++i) y[i] += alpha * x[i];
    return true;
}

bool lggpu_dot_f32(float* out, const float* a, const float* b, int64_t n) {
    if (!out || n < 0) return false;
    if (n == 0) {
        *out = 0.0f;
        return true;
    }
    if (!a || !b) return false;
    float acc = 0.0f;
    int64_t i = 0;
#if defined(__loongarch_sx)
    __m128 vacc0 = lsx_splat_f32(0.0f);
    __m128 vacc1 = lsx_splat_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        vacc0 = __lsx_vfmadd_s(lsx_ld_f32(a + i), lsx_ld_f32(b + i), vacc0);
        vacc1 = __lsx_vfmadd_s(lsx_ld_f32(a + i + 4), lsx_ld_f32(b + i + 4), vacc1);
    }
    __m128 vacc = __lsx_vfadd_s(vacc0, vacc1);
    for (; i + 4 <= n; i += 4) {
        vacc = __lsx_vfmadd_s(lsx_ld_f32(a + i), lsx_ld_f32(b + i), vacc);
    }
    float tmp[4];
    __lsx_vst(vacc, tmp, 0);
    acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#endif
    for (; i < n; ++i) acc += a[i] * b[i];
    *out = acc;
    return true;
}

bool lggpu_scale_f32(float* dst, const float* src, float alpha, int64_t n) {
    if (n < 0) return false;
    if (n == 0) return true;
    if (!dst || !src) return false;
    int64_t i = 0;
#if defined(__loongarch_sx)
    const __m128 va = lsx_splat_f32(alpha);
    for (; i + 4 <= n; i += 4) {
        __lsx_vst(__lsx_vfmul_s(lsx_ld_f32(src + i), va), dst + i, 0);
    }
#endif
    for (; i < n; ++i) dst[i] = src[i] * alpha;
    return true;
}

bool lggpu_bias_add_f32(float* dst, const float* bias, int64_t rows, int64_t cols) {
    if (rows < 0 || cols < 0) return false;
    if (rows == 0 || cols == 0) return true;
    if (!dst || !bias) return false;
    for (int64_t r = 0; r < rows; ++r) {
        float* row = dst + r * cols;
        const float bv = bias[r];
        int64_t c = 0;
#if defined(__loongarch_sx)
        const __m128 vb = lsx_splat_f32(bv);
        for (; c + 4 <= cols; c += 4) {
            __lsx_vst(__lsx_vfadd_s(lsx_ld_f32(row + c), vb), row + c, 0);
        }
#endif
        for (; c < cols; ++c) row[c] += bv;
    }
    return true;
}

bool lggpu_relu_f32(float* dst, const float* src, int64_t n) {
    if (n < 0) return false;
    if (n == 0) return true;
    if (!dst || !src) return false;
    int64_t i = 0;
#if defined(__loongarch_sx)
    const __m128 vzero = lsx_splat_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        __lsx_vst(__lsx_vfmax_s(lsx_ld_f32(src + i), vzero), dst + i, 0);
    }
#endif
    for (; i < n; ++i) dst[i] = src[i] > 0.0f ? src[i] : 0.0f;
    return true;
}

bool lggpu_sigmoid_f32(float* dst, const float* src, int64_t n) {
    if (n < 0) return false;
    if (n == 0) return true;
    if (!dst || !src) return false;
    int64_t i = 0;
#if defined(__loongarch_sx)
    const __m128 v_one = lsx_splat_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        const __m128 vx = lsx_ld_f32(src + i);
        const __m128 vy = __lsx_vfdiv_s(v_one, __lsx_vfadd_s(v_one, lsx_exp_neg_f32(vx)));
        __lsx_vst(vy, dst + i, 0);
    }
#endif
    for (; i < n; ++i) dst[i] = 1.0f / (1.0f + std::exp(-src[i]));
    return true;
}

bool lggpu_tanh_f32(float* dst, const float* src, int64_t n) {
    if (n < 0) return false;
    if (n == 0) return true;
    if (!dst || !src) return false;
    int64_t i = 0;
#if defined(__loongarch_sx)
    const __m128 v_one = lsx_splat_f32(1.0f);
    const __m128 v_neg_one = lsx_splat_f32(-1.0f);
    const __m128 v_two = lsx_splat_f32(2.0f);
    const __m128 v_hi = lsx_splat_f32(10.0f);
    const __m128 v_lo = lsx_splat_f32(-10.0f);
    for (; i + 4 <= n; i += 4) {
        const __m128 vx = lsx_ld_f32(src + i);
        const __m128 vc = __lsx_vfmax_s(v_lo, __lsx_vfmin_s(v_hi, vx));
        const __m128 ve = lsx_exp_neg_f32(__lsx_vfmul_s(v_two, vc));
        const __m128 num = __lsx_vfsub_s(v_one, ve);
        const __m128 den = __lsx_vfadd_s(v_one, ve);
        __m128 vy = __lsx_vfdiv_s(num, den);
        vy = __lsx_vfmax_s(v_neg_one, __lsx_vfmin_s(v_one, vy));
        __lsx_vst(vy, dst + i, 0);
    }
#endif
    for (; i < n; ++i) dst[i] = std::tanh(src[i]);
    return true;
}

bool lggpu_silu_f32(float* dst, const float* src, int64_t n) {
    if (n < 0) return false;
    if (n == 0) return true;
    if (!dst || !src) return false;
    int64_t i = 0;
#if defined(__loongarch_sx)
    const __m128 v_one = lsx_splat_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        __m128 vx = lsx_ld_f32(src + i);
        __m128 vy = __lsx_vfdiv_s(vx, __lsx_vfadd_s(v_one, lsx_exp_neg_f32(vx)));
        __lsx_vst(vy, dst + i, 0);
    }
#endif
    for (; i < n; ++i) dst[i] = silu_scalar(src[i]);
    return true;
}

bool lggpu_gelu_f32(float* dst, const float* src, int64_t n) {
    if (n < 0) return false;
    if (n == 0) return true;
    if (!dst || !src) return false;
    int64_t i = 0;
#if defined(__loongarch_sx)
    const __m128 v_one = lsx_splat_f32(1.0f);
    const __m128 v_two = lsx_splat_f32(2.0f);
    const __m128 v_k = lsx_splat_f32(0.7978845608028654f);
    const __m128 v_c = lsx_splat_f32(0.044715f);
    for (; i + 4 <= n; i += 4) {
        const __m128 vx = lsx_ld_f32(src + i);
        const __m128 vx2 = __lsx_vfmul_s(vx, vx);
        const __m128 vx3 = __lsx_vfmul_s(vx2, vx);
        const __m128 vu = __lsx_vfmul_s(v_k, __lsx_vfmadd_s(v_c, vx3, vx));
        const __m128 ve = lsx_exp_neg_f32(__lsx_vfmul_s(v_two, vu));
        // 0.5 * x * (1 + (1 - e) / (1 + e)) == x / (1 + e)
        const __m128 vy = __lsx_vfdiv_s(vx, __lsx_vfadd_s(v_one, ve));
        __lsx_vst(vy, dst + i, 0);
    }
#endif
    for (; i < n; ++i) dst[i] = gelu_scalar(src[i]);
    return true;
}

bool lggpu_swiglu_f32(float* dst, const float* gate, const float* up, int64_t n) {
    if (n < 0) return false;
    if (n == 0) return true;
    if (!dst || !gate || !up) return false;
    int64_t i = 0;
#if defined(__loongarch_sx)
    const __m128 v_one = lsx_splat_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        __m128 vx = lsx_ld_f32(gate + i);
        __m128 vu = lsx_ld_f32(up + i);
        __m128 silu = __lsx_vfdiv_s(vx, __lsx_vfadd_s(v_one, lsx_exp_neg_f32(vx)));
        __lsx_vst(__lsx_vfmul_s(silu, vu), dst + i, 0);
    }
#endif
    for (; i < n; ++i) dst[i] = silu_scalar(gate[i]) * up[i];
    return true;
}

bool lggpu_softmax_f32(float* dst, const float* src, int64_t rows, int64_t cols) {
    if (rows < 0 || cols < 0) return false;
    if (rows == 0 || cols == 0) return true;
    if (!dst || !src) return false;
    for (int64_t r = 0; r < rows; ++r) {
        const float* srow = src + r * cols;
        float* drow = dst + r * cols;
        float vmax = srow[0];
        int64_t c = 0;
#if defined(__loongarch_sx)
        if (cols >= 4) {
            __m128 vm = lsx_ld_f32(srow);
            for (c = 4; c + 4 <= cols; c += 4) {
                vm = __lsx_vfmax_s(vm, lsx_ld_f32(srow + c));
            }
            float mtmp[4];
            __lsx_vst(vm, mtmp, 0);
            vmax = mtmp[0];
            for (int k = 1; k < 4; ++k) {
                if (mtmp[k] > vmax) vmax = mtmp[k];
            }
        }
#endif
        for (; c < cols; ++c) {
            if (srow[c] > vmax) vmax = srow[c];
        }
        float sum = 0.0f;
        c = 0;
#if defined(__loongarch_sx)
        const __m128 v_max = lsx_splat_f32(vmax);
        __m128 v_sum = lsx_splat_f32(0.0f);
        for (; c + 4 <= cols; c += 4) {
            const __m128 ve = lsx_exp_neg_f32(__lsx_vfsub_s(v_max, lsx_ld_f32(srow + c)));
            __lsx_vst(ve, drow + c, 0);
            v_sum = __lsx_vfadd_s(v_sum, ve);
        }
        float stmp[4];
        __lsx_vst(v_sum, stmp, 0);
        sum = (stmp[0] + stmp[1]) + (stmp[2] + stmp[3]);
#endif
        for (; c < cols; ++c) {
            const float e = std::exp(srow[c] - vmax);
            drow[c] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        c = 0;
#if defined(__loongarch_sx)
        __m128 vinv = lsx_splat_f32(inv);
        for (; c + 4 <= cols; c += 4) {
            __lsx_vst(__lsx_vfmul_s(lsx_ld_f32(drow + c), vinv), drow + c, 0);
        }
#endif
        for (; c < cols; ++c) drow[c] *= inv;
    }
    return true;
}

bool lggpu_rmsnorm_f32(
    float* dst,
    const float* src,
    const float* weight,
    int64_t rows,
    int64_t cols,
    float eps) {
    if (rows < 0 || cols < 0) return false;
    if (rows == 0 || cols == 0) return true;
    if (!dst || !src) return false;
    const float inv_cols = 1.0f / static_cast<float>(cols);
    for (int64_t r = 0; r < rows; ++r) {
        const float* srow = src + r * cols;
        float* drow = dst + r * cols;
        const float mean_sq = hsum_sq_f32(srow, cols) * inv_cols;
        const float inv_rms = 1.0f / std::sqrt(mean_sq + eps);
        int64_t c = 0;
#if defined(__loongarch_sx)
        __m128 vscale = lsx_splat_f32(inv_rms);
        if (weight) {
            for (; c + 4 <= cols; c += 4) {
                __m128 vs = lsx_ld_f32(srow + c);
                __m128 vw = lsx_ld_f32(weight + c);
                __lsx_vst(__lsx_vfmul_s(__lsx_vfmul_s(vs, vscale), vw), drow + c, 0);
            }
        } else {
            for (; c + 4 <= cols; c += 4) {
                __lsx_vst(__lsx_vfmul_s(lsx_ld_f32(srow + c), vscale), drow + c, 0);
            }
        }
#endif
        if (weight) {
            for (; c < cols; ++c) drow[c] = (srow[c] * inv_rms) * weight[c];
        } else {
            for (; c < cols; ++c) drow[c] = srow[c] * inv_rms;
        }
    }
    return true;
}

bool lggpu_layernorm_f32(
    float* dst,
    const float* src,
    const float* weight,
    const float* bias,
    int64_t rows,
    int64_t cols,
    float eps) {
    if (rows < 0 || cols < 0) return false;
    if (rows == 0 || cols == 0) return true;
    if (!dst || !src) return false;
    const float inv_cols = 1.0f / static_cast<float>(cols);
    for (int64_t r = 0; r < rows; ++r) {
        const float* srow = src + r * cols;
        float* drow = dst + r * cols;
        const float mean = hsum_f32(srow, cols) * inv_cols;
        float var = 0.0f;
        int64_t c = 0;
#if defined(__loongarch_sx)
        const __m128 vmean = lsx_splat_f32(mean);
        __m128 vvar = lsx_splat_f32(0.0f);
        for (; c + 4 <= cols; c += 4) {
            const __m128 vd = __lsx_vfsub_s(lsx_ld_f32(srow + c), vmean);
            vvar = __lsx_vfmadd_s(vd, vd, vvar);
        }
        float vtmp[4];
        __lsx_vst(vvar, vtmp, 0);
        var = (vtmp[0] + vtmp[1]) + (vtmp[2] + vtmp[3]);
#endif
        for (; c < cols; ++c) {
            const float d = srow[c] - mean;
            var += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(var * inv_cols + eps);
        c = 0;
#if defined(__loongarch_sx)
        const __m128 vinv = lsx_splat_f32(inv_std);
        for (; c + 4 <= cols; c += 4) {
            __m128 vv = __lsx_vfmul_s(__lsx_vfsub_s(lsx_ld_f32(srow + c), vmean), vinv);
            if (weight) vv = __lsx_vfmul_s(vv, lsx_ld_f32(weight + c));
            if (bias) vv = __lsx_vfadd_s(vv, lsx_ld_f32(bias + c));
            __lsx_vst(vv, drow + c, 0);
        }
#endif
        for (; c < cols; ++c) {
            float v = (srow[c] - mean) * inv_std;
            if (weight) v *= weight[c];
            if (bias) v += bias[c];
            drow[c] = v;
        }
    }
    return true;
}

bool lggpu_rope_f32(
    float* x,
    int64_t pos,
    int64_t n_heads,
    int64_t head_dim,
    int64_t rope_dim,
    float freq_base) {
    if (!x || n_heads < 0 || head_dim < 0 || rope_dim < 0) return false;
    if (n_heads == 0 || rope_dim == 0) return true;
    if (rope_dim > head_dim || (rope_dim & 1) != 0 || freq_base <= 0.0f) return false;
    const int64_t half = rope_dim / 2;
    const double inv_rope_dim = 1.0 / static_cast<double>(rope_dim);
    for (int64_t i = 0; i < half; ++i) {
        const double inv_freq =
            std::pow(static_cast<double>(freq_base), -static_cast<double>(2 * i) * inv_rope_dim);
        const double theta = static_cast<double>(pos) * inv_freq;
        const float cos_t = static_cast<float>(std::cos(theta));
        const float sin_t = static_cast<float>(std::sin(theta));
        for (int64_t h = 0; h < n_heads; ++h) {
            float* hp = x + h * head_dim;
            const float x0 = hp[i];
            const float x1 = hp[i + half];
            hp[i] = x0 * cos_t - x1 * sin_t;
            hp[i + half] = x0 * sin_t + x1 * cos_t;
        }
    }
    return true;
}

bool lggpu_conv2d_f32(
    float* dst,
    const float* input,
    const float* weight,
    const float* bias,
    int64_t n,
    int64_t c_in,
    int64_t h_in,
    int64_t w_in,
    int64_t c_out,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w,
    int64_t groups) {
    if (!dst || !input || !weight) return false;
    if (n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0) {
        return false;
    }
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 || dil_h <= 0 || dil_w <= 0) {
        return false;
    }
    if (groups <= 0 || (c_in % groups) != 0 || (c_out % groups) != 0) return false;
    const int64_t eff_kh = (kh - 1) * dil_h + 1;
    const int64_t eff_kw = (kw - 1) * dil_w + 1;
    const int64_t h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int64_t w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return false;

    const int64_t cin_per_g = c_in / groups;
    const int64_t cout_per_g = c_out / groups;
    if (kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 && pad_h == 0 && pad_w == 0) {
        const int64_t spatial = h_out * w_out;
        for (int64_t bi = 0; bi < n; ++bi) {
            for (int64_t g = 0; g < groups; ++g) {
                for (int64_t oc_l = 0; oc_l < cout_per_g; ++oc_l) {
                    const int64_t oc = g * cout_per_g + oc_l;
                    const float bval = bias ? bias[oc] : 0.0f;
                    float* out_plane = dst + (bi * c_out + oc) * spatial;
                    for (int64_t j = 0; j < spatial; ++j) out_plane[j] = bval;
                    const float* w_oc = weight + oc * cin_per_g;
                    for (int64_t ic_l = 0; ic_l < cin_per_g; ++ic_l) {
                        const int64_t ic = g * cin_per_g + ic_l;
                        const float* in_plane = input + (bi * c_in + ic) * spatial;
                        lggpu_axpy_f32(out_plane, in_plane, w_oc[ic_l], spatial);
                    }
                }
            }
        }
        return true;
    }
    for (int64_t bi = 0; bi < n; ++bi) {
        for (int64_t g = 0; g < groups; ++g) {
            for (int64_t oc_l = 0; oc_l < cout_per_g; ++oc_l) {
                const int64_t oc = g * cout_per_g + oc_l;
                const float bval = bias ? bias[oc] : 0.0f;
                float* out_plane = dst + (bi * c_out + oc) * h_out * w_out;
                const float* w_oc = weight + oc * cin_per_g * kh * kw;
                for (int64_t oh = 0; oh < h_out; ++oh) {
                    const int64_t ih_base = oh * stride_h - pad_h;
                    for (int64_t ow = 0; ow < w_out; ++ow) {
                        const int64_t iw_base = ow * stride_w - pad_w;
                        float acc = bval;
                        for (int64_t ic_l = 0; ic_l < cin_per_g; ++ic_l) {
                            const int64_t ic = g * cin_per_g + ic_l;
                            const float* in_plane = input + (bi * c_in + ic) * h_in * w_in;
                            const float* w_ic = w_oc + ic_l * kh * kw;
                            for (int64_t r = 0; r < kh; ++r) {
                                const int64_t ih = ih_base + r * dil_h;
                                if (ih < 0 || ih >= h_in) continue;
                                const float* in_row = in_plane + ih * w_in;
                                const float* w_row = w_ic + r * kw;
                                for (int64_t s = 0; s < kw; ++s) {
                                    const int64_t iw = iw_base + s * dil_w;
                                    if (iw < 0 || iw >= w_in) continue;
                                    acc += in_row[iw] * w_row[s];
                                }
                            }
                        }
                        out_plane[oh * w_out + ow] = acc;
                    }
                }
            }
        }
    }
    return true;
}

bool lggpu_maxpool2d_f32(
    float* dst,
    const float* input,
    int64_t n,
    int64_t c,
    int64_t h_in,
    int64_t w_in,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w) {
    if (!dst || !input) return false;
    if (n <= 0 || c <= 0 || h_in <= 0 || w_in <= 0 || kh <= 0 || kw <= 0) return false;
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0) return false;
    const int64_t h_out = (h_in + 2 * pad_h - kh) / stride_h + 1;
    const int64_t w_out = (w_in + 2 * pad_w - kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return false;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int64_t bi = 0; bi < n; ++bi) {
        for (int64_t ch = 0; ch < c; ++ch) {
            const float* in_plane = input + (bi * c + ch) * h_in * w_in;
            float* out_plane = dst + (bi * c + ch) * h_out * w_out;
            for (int64_t oh = 0; oh < h_out; ++oh) {
                const int64_t ih_base = oh * stride_h - pad_h;
                for (int64_t ow = 0; ow < w_out; ++ow) {
                    const int64_t iw_base = ow * stride_w - pad_w;
                    float vmax = neg_inf;
                    for (int64_t r = 0; r < kh; ++r) {
                        const int64_t ih = ih_base + r;
                        if (ih < 0 || ih >= h_in) continue;
                        const float* in_row = in_plane + ih * w_in;
                        for (int64_t s = 0; s < kw; ++s) {
                            const int64_t iw = iw_base + s;
                            if (iw < 0 || iw >= w_in) continue;
                            if (in_row[iw] > vmax) vmax = in_row[iw];
                        }
                    }
                    out_plane[oh * w_out + ow] = vmax;
                }
            }
        }
    }
    return true;
}

bool lggpu_avgpool2d_f32(
    float* dst,
    const float* input,
    int64_t n,
    int64_t c,
    int64_t h_in,
    int64_t w_in,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w) {
    if (!dst || !input) return false;
    if (n <= 0 || c <= 0 || h_in <= 0 || w_in <= 0 || kh <= 0 || kw <= 0) return false;
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0) return false;
    const int64_t h_out = (h_in + 2 * pad_h - kh) / stride_h + 1;
    const int64_t w_out = (w_in + 2 * pad_w - kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return false;

    for (int64_t bi = 0; bi < n; ++bi) {
        for (int64_t ch = 0; ch < c; ++ch) {
            const float* in_plane = input + (bi * c + ch) * h_in * w_in;
            float* out_plane = dst + (bi * c + ch) * h_out * w_out;
            for (int64_t oh = 0; oh < h_out; ++oh) {
                const int64_t ih_base = oh * stride_h - pad_h;
                for (int64_t ow = 0; ow < w_out; ++ow) {
                    const int64_t iw_base = ow * stride_w - pad_w;
                    float sum = 0.0f;
                    int64_t cnt = 0;
                    for (int64_t r = 0; r < kh; ++r) {
                        const int64_t ih = ih_base + r;
                        if (ih < 0 || ih >= h_in) continue;
                        const float* in_row = in_plane + ih * w_in;
                        for (int64_t s = 0; s < kw; ++s) {
                            const int64_t iw = iw_base + s;
                            if (iw < 0 || iw >= w_in) continue;
                            sum += in_row[iw];
                            ++cnt;
                        }
                    }
                    out_plane[oh * w_out + ow] = cnt > 0 ? (sum / static_cast<float>(cnt)) : 0.0f;
                }
            }
        }
    }
    return true;
}

bool lggpu_batchnorm2d_f32(
    float* dst,
    const float* input,
    const float* mean,
    const float* var,
    const float* gamma,
    const float* beta,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w,
    float eps) {
    if (!dst || !input || !mean || !var) return false;
    if (n <= 0 || c <= 0 || h <= 0 || w <= 0) return false;
    const int64_t spatial = h * w;
    for (int64_t ch = 0; ch < c; ++ch) {
        const float m = mean[ch];
        const float inv_std = 1.0f / std::sqrt(var[ch] + eps);
        const float g = gamma ? gamma[ch] : 1.0f;
        const float b = beta ? beta[ch] : 0.0f;
        // Fold affine parameters: y = x * scale + shift
        const float scale = g * inv_std;
        const float shift = b - m * scale;
#if defined(__loongarch_sx)
        const __m128 vscale = lsx_splat_f32(scale);
        const __m128 vshift = lsx_splat_f32(shift);
#endif
        for (int64_t bi = 0; bi < n; ++bi) {
            const float* src = input + (bi * c + ch) * spatial;
            float* out = dst + (bi * c + ch) * spatial;
            int64_t i = 0;
#if defined(__loongarch_sx)
            for (; i + 4 <= spatial; i += 4) {
                __lsx_vst(__lsx_vfmadd_s(lsx_ld_f32(src + i), vscale, vshift), out + i, 0);
            }
#endif
            for (; i < spatial; ++i) out[i] = src[i] * scale + shift;
        }
    }
    return true;
}

} // extern "C"
