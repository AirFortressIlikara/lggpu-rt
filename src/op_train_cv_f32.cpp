/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__loongarch_sx)
#include <lsxintrin.h>
#endif

namespace {

inline float tv_dot_f32(const float* __restrict__ a, const float* __restrict__ b, int64_t n) {
    int64_t i = 0;
#if defined(__loongarch_sx)
    __m128 s0 = reinterpret_cast<__m128>(__lsx_vreplgr2vr_w(0));
    __m128 s1 = reinterpret_cast<__m128>(__lsx_vreplgr2vr_w(0));
    for (; i + 8 <= n; i += 8) {
        s0 = __lsx_vfmadd_s(
            reinterpret_cast<__m128>(__lsx_vld(a + i, 0)),
            reinterpret_cast<__m128>(__lsx_vld(b + i, 0)), s0);
        s1 = __lsx_vfmadd_s(
            reinterpret_cast<__m128>(__lsx_vld(a + i + 4, 0)),
            reinterpret_cast<__m128>(__lsx_vld(b + i + 4, 0)), s1);
    }
    __m128 s = __lsx_vfadd_s(s0, s1);
    for (; i + 4 <= n; i += 4) {
        s = __lsx_vfmadd_s(
            reinterpret_cast<__m128>(__lsx_vld(a + i, 0)),
            reinterpret_cast<__m128>(__lsx_vld(b + i, 0)), s);
    }
    float tmp[4];
    __lsx_vst(s, tmp, 0);
    float acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
#else
    float acc = 0.0f;
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

inline float tv_sum_f32(const float* __restrict__ a, int64_t n) {
    int64_t i = 0;
#if defined(__loongarch_sx)
    __m128 s0 = reinterpret_cast<__m128>(__lsx_vreplgr2vr_w(0));
    __m128 s1 = reinterpret_cast<__m128>(__lsx_vreplgr2vr_w(0));
    for (; i + 8 <= n; i += 8) {
        s0 = __lsx_vfadd_s(s0, reinterpret_cast<__m128>(__lsx_vld(a + i, 0)));
        s1 = __lsx_vfadd_s(s1, reinterpret_cast<__m128>(__lsx_vld(a + i + 4, 0)));
    }
    __m128 s = __lsx_vfadd_s(s0, s1);
    for (; i + 4 <= n; i += 4) {
        s = __lsx_vfadd_s(s, reinterpret_cast<__m128>(__lsx_vld(a + i, 0)));
    }
    float tmp[4];
    __lsx_vst(s, tmp, 0);
    float acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) acc += a[i];
    return acc;
#else
    float acc = 0.0f;
    for (; i < n; ++i) acc += a[i];
    return acc;
#endif
}

} // namespace

extern "C" {

bool lggpu_cross_entropy_f32(
    float* out_loss,
    float* grad_logits,
    const float* logits,
    const int32_t* targets,
    int64_t rows,
    int64_t cols,
    int32_t ignore_index) {
    if (!logits || !targets || rows <= 0 || cols <= 0) return false;

    int64_t valid = 0;
    for (int64_t r = 0; r < rows; ++r) {
        const int32_t t = targets[r];
        if (t == ignore_index) continue;
        if (t < 0 || t >= cols) return false;
        ++valid;
    }
    if (valid == 0) {
        if (out_loss) *out_loss = 0.0f;
        if (grad_logits) std::memset(grad_logits, 0, static_cast<size_t>(rows * cols) * sizeof(float));
        return true;
    }

    const float inv_valid = 1.0f / static_cast<float>(valid);
    double loss_sum = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : loss_sum) if (rows * cols >= 4096)
#endif
    for (int64_t r = 0; r < rows; ++r) {
        const int32_t t = targets[r];
        const float* lr = logits + r * cols;
        float* gr = grad_logits ? (grad_logits + r * cols) : nullptr;
        if (t == ignore_index) {
            if (gr) std::memset(gr, 0, static_cast<size_t>(cols) * sizeof(float));
            continue;
        }
        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t c = 0; c < cols; ++c) mx = std::max(mx, lr[c]);
        double s = 0.0;
        if (gr) {
            for (int64_t c = 0; c < cols; ++c) {
                const float e = std::exp(lr[c] - mx);
                gr[c] = e;
                s += static_cast<double>(e);
            }
            const float inv_s = static_cast<float>(1.0 / s);
            const float scale = inv_s * inv_valid;
            for (int64_t c = 0; c < cols; ++c) gr[c] *= scale;
            gr[t] -= inv_valid;
        } else {
            for (int64_t c = 0; c < cols; ++c) s += static_cast<double>(std::exp(lr[c] - mx));
        }
        loss_sum += std::log(s) - static_cast<double>(lr[t] - mx);
    }
    if (out_loss) *out_loss = static_cast<float>(loss_sum / static_cast<double>(valid));
    return true;
}

bool lggpu_silu_backward_f32(float* dx, const float* dy, const float* x, int64_t n) {
    if (!dx || !dy || !x || n < 0) return false;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const float xi = x[i];
        const float sig = 1.0f / (1.0f + std::exp(-xi));
        dx[i] = dy[i] * sig * (1.0f + xi * (1.0f - sig));
    }
    return true;
}

bool lggpu_gelu_backward_f32(float* dx, const float* dy, const float* x, int64_t n) {
    if (!dx || !dy || !x || n < 0) return false;
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kC = 0.044715f;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const float xi = x[i];
        const float x2 = xi * xi;
        const float u = kSqrt2OverPi * (xi + kC * x2 * xi);
        const float t = std::tanh(u);
        const float du = kSqrt2OverPi * (1.0f + 3.0f * kC * x2);
        dx[i] = dy[i] * (0.5f * (1.0f + t) + 0.5f * xi * (1.0f - t * t) * du);
    }
    return true;
}

bool lggpu_rmsnorm_backward_f32(
    float* dx,
    float* dw,
    const float* dy,
    const float* x,
    const float* weight,
    int64_t rows,
    int64_t cols,
    float eps) {
    if (!dx || !dy || !x || rows <= 0 || cols <= 0) return false;
    const float inv_cols = 1.0f / static_cast<float>(cols);
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        const float* dyr = dy + r * cols;
        float* dxr = dx + r * cols;
        const float ss = tv_dot_f32(xr, xr, cols);
        const float inv = 1.0f / std::sqrt(ss * inv_cols + eps);
        const float inv3_n = (inv * inv * inv) * inv_cols;

        float dot_dywx = 0.0f;
        if (weight) {
            for (int64_t c = 0; c < cols; ++c) dot_dywx += dyr[c] * weight[c] * xr[c];
        } else {
            dot_dywx = tv_dot_f32(dyr, xr, cols);
        }
        const float coeff = dot_dywx * inv3_n;
        for (int64_t c = 0; c < cols; ++c) {
            const float w = weight ? weight[c] : 1.0f;
            dxr[c] = dyr[c] * w * inv - xr[c] * coeff;
            if (dw) dw[c] += dyr[c] * xr[c] * inv;
        }
    }
    return true;
}

bool lggpu_adamw_step_f32(
    float* param,
    float* m,
    float* v,
    const float* grad,
    int64_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int64_t step) {
    if (!param || !m || !v || !grad || n < 0 || step <= 0) return false;
    const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
    const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
    if (bc1 == 0.0f || bc2 <= 0.0f) return false;
    const float step_size = lr / bc1;
    const float sqrt_bc2 = std::sqrt(bc2);
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const float decay = 1.0f - lr * weight_decay;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const float g = grad[i];
        const float mi = beta1 * m[i] + one_m_b1 * g;
        const float vi = beta2 * v[i] + one_m_b2 * g * g;
        m[i] = mi;
        v[i] = vi;
        const float denom = std::sqrt(vi) / sqrt_bc2 + eps;
        param[i] = param[i] * decay - step_size * (mi / denom);
    }
    return true;
}

bool lggpu_resize_bilinear_f32(
    float* dst,
    const float* src,
    int64_t n,
    int64_t c,
    int64_t h_in,
    int64_t w_in,
    int64_t h_out,
    int64_t w_out,
    bool align_corners) {
    if (!dst || !src) return false;
    if (n <= 0 || c <= 0 || h_in <= 0 || w_in <= 0 || h_out <= 0 || w_out <= 0) return false;

    const float scale_h = align_corners
        ? (h_out > 1 ? static_cast<float>(h_in - 1) / static_cast<float>(h_out - 1) : 0.0f)
        : (static_cast<float>(h_in) / static_cast<float>(h_out));
    const float scale_w = align_corners
        ? (w_out > 1 ? static_cast<float>(w_in - 1) / static_cast<float>(w_out - 1) : 0.0f)
        : (static_cast<float>(w_in) / static_cast<float>(w_out));

    std::vector<int64_t> x0_tab(static_cast<size_t>(w_out)), x1_tab(static_cast<size_t>(w_out));
    std::vector<float> wx_tab(static_cast<size_t>(w_out));
    for (int64_t ox = 0; ox < w_out; ++ox) {
        float ix = align_corners
            ? (static_cast<float>(ox) * scale_w)
            : ((static_cast<float>(ox) + 0.5f) * scale_w - 0.5f);
        ix = std::max(0.0f, std::min(ix, static_cast<float>(w_in - 1)));
        const int64_t x0 = static_cast<int64_t>(std::floor(ix));
        const int64_t x1 = std::min<int64_t>(x0 + 1, w_in - 1);
        x0_tab[static_cast<size_t>(ox)] = x0;
        x1_tab[static_cast<size_t>(ox)] = x1;
        wx_tab[static_cast<size_t>(ox)] = ix - static_cast<float>(x0);
    }

    const int64_t nc = n * c;
    const int64_t in_plane = h_in * w_in;
    const int64_t out_plane = h_out * w_out;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nc * out_plane >= 16384)
#endif
    for (int64_t p = 0; p < nc; ++p) {
        const float* sp = src + p * in_plane;
        float* dp = dst + p * out_plane;
        for (int64_t oy = 0; oy < h_out; ++oy) {
            float iy = align_corners
                ? (static_cast<float>(oy) * scale_h)
                : ((static_cast<float>(oy) + 0.5f) * scale_h - 0.5f);
            iy = std::max(0.0f, std::min(iy, static_cast<float>(h_in - 1)));
            const int64_t y0 = static_cast<int64_t>(std::floor(iy));
            const int64_t y1 = std::min<int64_t>(y0 + 1, h_in - 1);
            const float wy = iy - static_cast<float>(y0);
            const float wy0 = 1.0f - wy;
            const float* r0 = sp + y0 * w_in;
            const float* r1 = sp + y1 * w_in;
            float* out_row = dp + oy * w_out;
            for (int64_t ox = 0; ox < w_out; ++ox) {
                const int64_t x0 = x0_tab[static_cast<size_t>(ox)];
                const int64_t x1 = x1_tab[static_cast<size_t>(ox)];
                const float wx = wx_tab[static_cast<size_t>(ox)];
                const float wx0 = 1.0f - wx;
                const float top = r0[x0] * wx0 + r0[x1] * wx;
                const float bot = r1[x0] * wx0 + r1[x1] * wx;
                out_row[ox] = top * wy0 + bot * wy;
            }
        }
    }
    return true;
}

bool lggpu_depthwise_conv2d_f32(
    float* dst,
    const float* input,
    const float* weight,
    const float* bias,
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
    if (!dst || !input || !weight) return false;
    if (n <= 0 || c <= 0 || h_in <= 0 || w_in <= 0 || kh <= 0 || kw <= 0) return false;
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0) return false;
    const int64_t h_out = (h_in + 2 * pad_h - kh) / stride_h + 1;
    const int64_t w_out = (w_in + 2 * pad_w - kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return false;

    const int64_t nc = n * c;
    const int64_t in_plane = h_in * w_in;
    const int64_t out_plane = h_out * w_out;
    const int64_t k_plane = kh * kw;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nc * out_plane >= 4096)
#endif
    for (int64_t idx = 0; idx < nc; ++idx) {
        const int64_t ch = idx % c;
        const float* sp = input + idx * in_plane;
        const float* wp = weight + ch * k_plane;
        float* dp = dst + idx * out_plane;
        const float b = bias ? bias[ch] : 0.0f;
        for (int64_t oh = 0; oh < h_out; ++oh) {
            const int64_t ih0 = oh * stride_h - pad_h;
            for (int64_t ow = 0; ow < w_out; ++ow) {
                const int64_t iw0 = ow * stride_w - pad_w;
                float acc = b;
                for (int64_t r = 0; r < kh; ++r) {
                    const int64_t ih = ih0 + r;
                    if (ih < 0 || ih >= h_in) continue;
                    const float* srow = sp + ih * w_in;
                    const float* wrow = wp + r * kw;
                    for (int64_t s = 0; s < kw; ++s) {
                        const int64_t iw = iw0 + s;
                        if (iw >= 0 && iw < w_in) acc += srow[iw] * wrow[s];
                    }
                }
                dp[oh * w_out + ow] = acc;
            }
        }
    }
    return true;
}

bool lggpu_global_avgpool2d_f32(
    float* dst,
    const float* input,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w) {
    if (!dst || !input || n <= 0 || c <= 0 || h <= 0 || w <= 0) return false;
    const int64_t nc = n * c;
    const int64_t spatial = h * w;
    const float inv = 1.0f / static_cast<float>(spatial);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nc * spatial >= 16384)
#endif
    for (int64_t idx = 0; idx < nc; ++idx) {
        dst[idx] = tv_sum_f32(input + idx * spatial, spatial) * inv;
    }
    return true;
}

bool lggpu_layernorm_backward_f32(
    float* dx,
    float* dw,
    float* db,
    const float* dy,
    const float* x,
    const float* weight,
    int64_t rows,
    int64_t cols,
    float eps) {
    if (!dx || !dy || !x || rows <= 0 || cols <= 0) return false;
    const float inv_cols = 1.0f / static_cast<float>(cols);
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        const float* dyr = dy + r * cols;
        float* dxr = dx + r * cols;

        const float mean = tv_sum_f32(xr, cols) * inv_cols;
        double var_acc = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            const float d = xr[c] - mean;
            var_acc += static_cast<double>(d) * static_cast<double>(d);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var_acc * static_cast<double>(inv_cols)) + eps);

        double sum_dxh = 0.0;
        double sum_dxh_xh = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            const float xh = (xr[c] - mean) * inv;
            const float w = weight ? weight[c] : 1.0f;
            const float dxh = dyr[c] * w;
            sum_dxh += static_cast<double>(dxh);
            sum_dxh_xh += static_cast<double>(dxh) * static_cast<double>(xh);
            if (dw) dw[c] += dyr[c] * xh;
            if (db) db[c] += dyr[c];
        }
        const float mean_dxh = static_cast<float>(sum_dxh * static_cast<double>(inv_cols));
        const float mean_dxh_xh = static_cast<float>(sum_dxh_xh * static_cast<double>(inv_cols));
        for (int64_t c = 0; c < cols; ++c) {
            const float xh = (xr[c] - mean) * inv;
            const float w = weight ? weight[c] : 1.0f;
            dxr[c] = inv * (dyr[c] * w - mean_dxh - xh * mean_dxh_xh);
        }
    }
    return true;
}

bool lggpu_softmax_backward_f32(
    float* dx,
    const float* dy,
    const float* y,
    int64_t rows,
    int64_t cols) {
    if (!dx || !dy || !y || rows <= 0 || cols <= 0) return false;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows * cols >= 4096)
#endif
    for (int64_t r = 0; r < rows; ++r) {
        const float* dyr = dy + r * cols;
        const float* yr = y + r * cols;
        float* dxr = dx + r * cols;
        const float dot = tv_dot_f32(dyr, yr, cols);
        for (int64_t c = 0; c < cols; ++c) {
            dxr[c] = yr[c] * (dyr[c] - dot);
        }
    }
    return true;
}

bool lggpu_swiglu_backward_f32(
    float* dgate,
    float* dup,
    const float* dy,
    const float* gate,
    const float* up,
    int64_t n) {
    if (!dgate || !dup || !dy || !gate || !up || n < 0) return false;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const float g = gate[i];
        const float u = up[i];
        const float dyi = dy[i];
        const float sig = 1.0f / (1.0f + std::exp(-g));
        const float silu_g = g * sig;
        const float dsilu_g = sig * (1.0f + g * (1.0f - sig));
        dup[i] = dyi * silu_g;
        dgate[i] = dyi * u * dsilu_g;
    }
    return true;
}

bool lggpu_geglu_backward_f32(
    float* dgate,
    float* dup,
    const float* dy,
    const float* gate,
    const float* up,
    int64_t n) {
    if (!dgate || !dup || !dy || !gate || !up || n < 0) return false;
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kC = 0.044715f;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const float g = gate[i];
        const float g2 = g * g;
        const float u = kSqrt2OverPi * (g + kC * g2 * g);
        const float t = std::tanh(u);
        const float du = kSqrt2OverPi * (1.0f + 3.0f * kC * g2);
        const float gelu_g = 0.5f * g * (1.0f + t);
        const float dgelu_g = 0.5f * (1.0f + t) + 0.5f * g * (1.0f - t * t) * du;
        const float dyi = dy[i];
        dup[i] = dyi * gelu_g;
        dgate[i] = dyi * up[i] * dgelu_g;
    }
    return true;
}

bool lggpu_embedding_backward_f32(
    float* dtable,
    const float* dy,
    const int32_t* ids,
    int64_t seq_len,
    int64_t vocab,
    int64_t dim) {
    if (!dtable || !dy || !ids || seq_len < 0 || vocab <= 0 || dim <= 0) return false;
    for (int64_t t = 0; t < seq_len; ++t) {
        if (ids[t] < 0 || ids[t] >= vocab) return false;
    }
    for (int64_t t = 0; t < seq_len; ++t) {
        float* dst = dtable + static_cast<int64_t>(ids[t]) * dim;
        const float* src = dy + t * dim;
        int64_t d = 0;
#if defined(__loongarch_sx)
        for (; d + 4 <= dim; d += 4) {
            __m128 vdst = reinterpret_cast<__m128>(__lsx_vld(dst + d, 0));
            __m128 vsrc = reinterpret_cast<__m128>(__lsx_vld(src + d, 0));
            __lsx_vst(__lsx_vfadd_s(vdst, vsrc), dst + d, 0);
        }
#endif
        for (; d < dim; ++d) dst[d] += src[d];
    }
    return true;
}

bool lggpu_sgd_step_f32(
    float* param,
    float* momentum_buf,
    const float* grad,
    int64_t n,
    float lr,
    float momentum,
    float dampening,
    float weight_decay,
    bool nesterov) {
    if (!param || !grad || n < 0) return false;
    if (nesterov && (momentum <= 0.0f || dampening != 0.0f)) return false;
    if (momentum != 0.0f && !momentum_buf) return false;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n; ++i) {
        float g = grad[i];
        if (weight_decay != 0.0f) g += weight_decay * param[i];
        if (momentum != 0.0f) {
            const float buf = momentum * momentum_buf[i] + (1.0f - dampening) * g;
            momentum_buf[i] = buf;
            g = nesterov ? (g + momentum * buf) : buf;
        }
        param[i] -= lr * g;
    }
    return true;
}

bool lggpu_resize_nearest_f32(
    float* dst,
    const float* src,
    int64_t n,
    int64_t c,
    int64_t h_in,
    int64_t w_in,
    int64_t h_out,
    int64_t w_out) {
    if (!dst || !src) return false;
    if (n <= 0 || c <= 0 || h_in <= 0 || w_in <= 0 || h_out <= 0 || w_out <= 0) return false;
    const float scale_h = static_cast<float>(h_in) / static_cast<float>(h_out);
    const float scale_w = static_cast<float>(w_in) / static_cast<float>(w_out);
    std::vector<int64_t> ix_tab(static_cast<size_t>(w_out));
    for (int64_t ox = 0; ox < w_out; ++ox) {
        int64_t ix = static_cast<int64_t>(std::floor(static_cast<float>(ox) * scale_w));
        if (ix >= w_in) ix = w_in - 1;
        ix_tab[static_cast<size_t>(ox)] = ix;
    }
    const int64_t nc = n * c;
    const int64_t in_plane = h_in * w_in;
    const int64_t out_plane = h_out * w_out;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nc * out_plane >= 16384)
#endif
    for (int64_t p = 0; p < nc; ++p) {
        const float* sp = src + p * in_plane;
        float* dp = dst + p * out_plane;
        for (int64_t oy = 0; oy < h_out; ++oy) {
            int64_t iy = static_cast<int64_t>(std::floor(static_cast<float>(oy) * scale_h));
            if (iy >= h_in) iy = h_in - 1;
            const float* srow = sp + iy * w_in;
            float* drow = dp + oy * w_out;
            for (int64_t ox = 0; ox < w_out; ++ox) {
                drow[ox] = srow[ix_tab[static_cast<size_t>(ox)]];
            }
        }
    }
    return true;
}

bool lggpu_transpose_nchw_nhwc_f32(
    float* dst,
    const float* src,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w) {
    if (!dst || !src || n <= 0 || c <= 0 || h <= 0 || w <= 0) return false;
    const int64_t hw = h * w;
    const int64_t chw = c * hw;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n * chw >= 16384)
#endif
    for (int64_t bi = 0; bi < n; ++bi) {
        const float* sb = src + bi * chw;
        float* db = dst + bi * chw;
        for (int64_t s = 0; s < hw; ++s) {
            float* ds = db + s * c;
            for (int64_t ch = 0; ch < c; ++ch) {
                ds[ch] = sb[ch * hw + s];
            }
        }
    }
    return true;
}

bool lggpu_transpose_nhwc_nchw_f32(
    float* dst,
    const float* src,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w) {
    if (!dst || !src || n <= 0 || c <= 0 || h <= 0 || w <= 0) return false;
    const int64_t hw = h * w;
    const int64_t chw = c * hw;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n * chw >= 16384)
#endif
    for (int64_t bi = 0; bi < n; ++bi) {
        const float* sb = src + bi * chw;
        float* db = dst + bi * chw;
        for (int64_t ch = 0; ch < c; ++ch) {
            float* dc = db + ch * hw;
            for (int64_t s = 0; s < hw; ++s) {
                dc[s] = sb[s * c + ch];
            }
        }
    }
    return true;
}

bool lggpu_im2col_f32(
    float* col,
    const float* im,
    int64_t c,
    int64_t h,
    int64_t w,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w) {
    if (!col || !im || c <= 0 || h <= 0 || w <= 0 || kh <= 0 || kw <= 0) return false;
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 || dil_h <= 0 || dil_w <= 0) return false;
    const int64_t eff_kh = (kh - 1) * dil_h + 1;
    const int64_t eff_kw = (kw - 1) * dil_w + 1;
    const int64_t h_out = (h + 2 * pad_h - eff_kh) / stride_h + 1;
    const int64_t w_out = (w + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return false;

    const int64_t col_channels = c * kh * kw;
    const int64_t out_hw = h_out * w_out;
    const int64_t in_hw = h * w;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (col_channels * out_hw >= 16384)
#endif
    for (int64_t cc = 0; cc < col_channels; ++cc) {
        const int64_t kw_i = cc % kw;
        const int64_t kh_i = (cc / kw) % kh;
        const int64_t ch = cc / (kh * kw);
        const float* src_ch = im + ch * in_hw;
        float* dst_row = col + cc * out_hw;
        for (int64_t oh = 0; oh < h_out; ++oh) {
            const int64_t ih = oh * stride_h - pad_h + kh_i * dil_h;
            float* drow = dst_row + oh * w_out;
            if (ih < 0 || ih >= h) {
                std::memset(drow, 0, static_cast<size_t>(w_out) * sizeof(float));
                continue;
            }
            const float* srow = src_ch + ih * w;
            if (stride_w == 1) {
                const int64_t iw_off = -pad_w + kw_i * dil_w;
                const int64_t ow0 = std::max<int64_t>(0, -iw_off);
                const int64_t ow1 = std::min<int64_t>(w_out, w - iw_off);
                if (ow0 > 0) std::memset(drow, 0, static_cast<size_t>(ow0) * sizeof(float));
                if (ow1 > ow0) {
                    std::memcpy(drow + ow0, srow + iw_off + ow0,
                                static_cast<size_t>(ow1 - ow0) * sizeof(float));
                }
                if (ow1 < w_out) {
                    std::memset(drow + std::max<int64_t>(ow0, ow1), 0,
                                static_cast<size_t>(w_out - std::max<int64_t>(ow0, ow1)) * sizeof(float));
                }
            } else {
                for (int64_t ow = 0; ow < w_out; ++ow) {
                    const int64_t iw = ow * stride_w - pad_w + kw_i * dil_w;
                    drow[ow] = (iw >= 0 && iw < w) ? srow[iw] : 0.0f;
                }
            }
        }
    }
    return true;
}

bool lggpu_col2im_f32(
    float* im,
    const float* col,
    int64_t c,
    int64_t h,
    int64_t w,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w) {
    if (!im || !col || c <= 0 || h <= 0 || w <= 0 || kh <= 0 || kw <= 0) return false;
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 || dil_h <= 0 || dil_w <= 0) return false;
    const int64_t eff_kh = (kh - 1) * dil_h + 1;
    const int64_t eff_kw = (kw - 1) * dil_w + 1;
    const int64_t h_out = (h + 2 * pad_h - eff_kh) / stride_h + 1;
    const int64_t w_out = (w + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return false;

    const int64_t out_hw = h_out * w_out;
    const int64_t in_hw = h * w;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (c * kh * kw * out_hw >= 16384)
#endif
    for (int64_t ch = 0; ch < c; ++ch) {
        float* dst_ch = im + ch * in_hw;
        std::memset(dst_ch, 0, static_cast<size_t>(in_hw) * sizeof(float));
        for (int64_t kh_i = 0; kh_i < kh; ++kh_i) {
            for (int64_t kw_i = 0; kw_i < kw; ++kw_i) {
                const int64_t cc = (ch * kh + kh_i) * kw + kw_i;
                const float* src_row = col + cc * out_hw;
                if (stride_w == 1) {
                    const int64_t iw_off = -pad_w + kw_i * dil_w;
                    const int64_t ow0 = std::max<int64_t>(0, -iw_off);
                    const int64_t ow1 = std::min<int64_t>(w_out, w - iw_off);
                    if (ow1 <= ow0) continue;
                    const int64_t len = ow1 - ow0;
                    for (int64_t oh = 0; oh < h_out; ++oh) {
                        const int64_t ih = oh * stride_h - pad_h + kh_i * dil_h;
                        if (ih < 0 || ih >= h) continue;
                        float* dptr = dst_ch + ih * w + iw_off + ow0;
                        const float* sptr = src_row + oh * w_out + ow0;
                        int64_t i = 0;
#if defined(__loongarch_sx)
                        for (; i + 4 <= len; i += 4) {
                            const __m128 vd = reinterpret_cast<__m128>(__lsx_vld(dptr + i, 0));
                            const __m128 vs = reinterpret_cast<__m128>(__lsx_vld(sptr + i, 0));
                            __lsx_vst(__lsx_vfadd_s(vd, vs), dptr + i, 0);
                        }
#endif
                        for (; i < len; ++i) dptr[i] += sptr[i];
                    }
                } else {
                    for (int64_t oh = 0; oh < h_out; ++oh) {
                        const int64_t ih = oh * stride_h - pad_h + kh_i * dil_h;
                        if (ih < 0 || ih >= h) continue;
                        float* drow = dst_ch + ih * w;
                        const float* srow = src_row + oh * w_out;
                        for (int64_t ow = 0; ow < w_out; ++ow) {
                            const int64_t iw = ow * stride_w - pad_w + kw_i * dil_w;
                            if (iw >= 0 && iw < w) drow[iw] += srow[ow];
                        }
                    }
                }
            }
        }
    }
    return true;
}

bool lggpu_groupnorm_f32(
    float* dst,
    const float* src,
    const float* weight,
    const float* bias,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w,
    int64_t num_groups,
    float eps) {
    if (!dst || !src || n <= 0 || c <= 0 || h <= 0 || w <= 0 || num_groups <= 0) return false;
    if ((c % num_groups) != 0) return false;
    const int64_t cpg = c / num_groups;
    const int64_t spatial = h * w;
    const int64_t group_size = cpg * spatial;
    const float inv_g = 1.0f / static_cast<float>(group_size);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n * c * spatial >= 16384)
#endif
    for (int64_t ng = 0; ng < n * num_groups; ++ng) {
        const int64_t bi = ng / num_groups;
        const int64_t g = ng % num_groups;
        const int64_t c0 = g * cpg;
        const float* sbase = src + (bi * c + c0) * spatial;
        float* dbase = dst + (bi * c + c0) * spatial;
        const float mean = tv_sum_f32(sbase, group_size) * inv_g;
        double var_acc = 0.0;
        for (int64_t i = 0; i < group_size; ++i) {
            const float d = sbase[i] - mean;
            var_acc += static_cast<double>(d) * static_cast<double>(d);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var_acc * static_cast<double>(inv_g)) + eps);
        for (int64_t ci = 0; ci < cpg; ++ci) {
            const int64_t ch = c0 + ci;
            const float scale = weight ? (weight[ch] * inv) : inv;
            const float shift = (bias ? bias[ch] : 0.0f) - mean * scale;
            const float* sc = sbase + ci * spatial;
            float* dc = dbase + ci * spatial;
            for (int64_t s = 0; s < spatial; ++s) {
                dc[s] = sc[s] * scale + shift;
            }
        }
    }
    return true;
}

bool lggpu_mse_loss_f32(
    float* out_loss,
    float* grad_pred,
    const float* pred,
    const float* target,
    int64_t n) {
    if (!pred || !target || n <= 0) return false;
    const float inv_n = 1.0f / static_cast<float>(n);
    const float g_scale = 2.0f * inv_n;
    double sum = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : sum) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const float d = pred[i] - target[i];
        sum += static_cast<double>(d) * static_cast<double>(d);
        if (grad_pred) grad_pred[i] = d * g_scale;
    }
    if (out_loss) *out_loss = static_cast<float>(sum * static_cast<double>(inv_n));
    return true;
}

bool lggpu_bce_with_logits_f32(
    float* out_loss,
    float* grad_logits,
    const float* logits,
    const float* target,
    int64_t n) {
    if (!logits || !target || n <= 0) return false;
    const float inv_n = 1.0f / static_cast<float>(n);
    double sum = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : sum) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const float x = logits[i];
        const float t = target[i];
        const float m = std::max(x, 0.0f);
        const float e = std::exp(-std::abs(x));
        sum += static_cast<double>(m - x * t + std::log1p(e));
        if (grad_logits) {
            const float sig = (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
            grad_logits[i] = (sig - t) * inv_n;
        }
    }
    if (out_loss) *out_loss = static_cast<float>(sum * static_cast<double>(inv_n));
    return true;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

bool lggpu_dropout_f32(
    float* dst,
    float* mask,
    const float* src,
    int64_t n,
    float p,
    uint64_t seed) {
    if (!dst || !src || n < 0 || p < 0.0f || p >= 1.0f) return false;
    if (p == 0.0f) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
        if (mask) {
            for (int64_t i = 0; i < n; ++i) mask[i] = 1.0f;
        }
        return true;
    }
    const float scale = 1.0f / (1.0f - p);
    const uint64_t thresh = static_cast<uint64_t>(static_cast<double>(p) * 18446744073709551616.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const uint64_t r = splitmix64(seed ^ static_cast<uint64_t>(i));
        const float m = (r >= thresh) ? 1.0f : 0.0f;
        if (mask) mask[i] = m;
        dst[i] = src[i] * m * scale;
    }
    return true;
}

bool lggpu_dropout_backward_f32(
    float* dx,
    const float* dy,
    const float* mask,
    int64_t n,
    float p) {
    if (!dx || !dy || !mask || n < 0 || p < 0.0f || p >= 1.0f) return false;
    const float scale = 1.0f / (1.0f - p);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n; ++i) {
        dx[i] = dy[i] * mask[i] * scale;
    }
    return true;
}

bool lggpu_maxpool2d_backward_f32(
    float* dx,
    const float* dy,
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
    if (!dx || !dy || !input) return false;
    if (n <= 0 || c <= 0 || h_in <= 0 || w_in <= 0 || kh <= 0 || kw <= 0) return false;
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0) return false;
    const int64_t h_out = (h_in + 2 * pad_h - kh) / stride_h + 1;
    const int64_t w_out = (w_in + 2 * pad_w - kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return false;

    const int64_t nc = n * c;
    const int64_t in_plane = h_in * w_in;
    const int64_t out_plane = h_out * w_out;
    std::memset(dx, 0, static_cast<size_t>(nc * in_plane) * sizeof(float));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nc * out_plane >= 4096)
#endif
    for (int64_t idx = 0; idx < nc; ++idx) {
        const float* sp = input + idx * in_plane;
        const float* dyp = dy + idx * out_plane;
        float* dxp = dx + idx * in_plane;
        for (int64_t oh = 0; oh < h_out; ++oh) {
            const int64_t ih0 = oh * stride_h - pad_h;
            for (int64_t ow = 0; ow < w_out; ++ow) {
                const int64_t iw0 = ow * stride_w - pad_w;
                float best = -std::numeric_limits<float>::infinity();
                int64_t best_pos = -1;
                for (int64_t r = 0; r < kh; ++r) {
                    const int64_t ih = ih0 + r;
                    if (ih < 0 || ih >= h_in) continue;
                    for (int64_t s = 0; s < kw; ++s) {
                        const int64_t iw = iw0 + s;
                        if (iw < 0 || iw >= w_in) continue;
                        const int64_t pos = ih * w_in + iw;
                        if (sp[pos] > best) {
                            best = sp[pos];
                            best_pos = pos;
                        }
                    }
                }
                if (best_pos >= 0) dxp[best_pos] += dyp[oh * w_out + ow];
            }
        }
    }
    return true;
}

bool lggpu_global_avgpool2d_backward_f32(
    float* dx,
    const float* dy,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w) {
    if (!dx || !dy || n <= 0 || c <= 0 || h <= 0 || w <= 0) return false;
    const int64_t nc = n * c;
    const int64_t spatial = h * w;
    const float inv = 1.0f / static_cast<float>(spatial);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nc * spatial >= 16384)
#endif
    for (int64_t idx = 0; idx < nc; ++idx) {
        const float v = dy[idx] * inv;
        float* dxp = dx + idx * spatial;
        for (int64_t s = 0; s < spatial; ++s) dxp[s] = v;
    }
    return true;
}

bool lggpu_conv2d_backward_input_f32(
    float* dinput,
    const float* doutput,
    const float* weight,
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
    int64_t dil_w) {
    if (!dinput || !doutput || !weight) return false;
    if (n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0) return false;
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 || dil_h <= 0 || dil_w <= 0) return false;
    const int64_t eff_kh = (kh - 1) * dil_h + 1;
    const int64_t eff_kw = (kw - 1) * dil_w + 1;
    const int64_t h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int64_t w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return false;

    const int64_t k = c_in * kh * kw;
    const int64_t out_hw = h_out * w_out;
    const int64_t in_chw = c_in * h_in * w_in;
    const int64_t out_chw = c_out * out_hw;
    std::vector<float> col(static_cast<size_t>(k * out_hw));

    for (int64_t bi = 0; bi < n; ++bi) {
        const float* dy = doutput + bi * out_chw;
        // col[k, out_hw] = weight^T[k, c_out] @ dy[c_out, out_hw]
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k * out_hw >= 16384)
#endif
        for (int64_t ki = 0; ki < k; ++ki) {
            float* crow = col.data() + ki * out_hw;
            std::memset(crow, 0, static_cast<size_t>(out_hw) * sizeof(float));
            for (int64_t co = 0; co < c_out; ++co) {
                const float wv = weight[co * k + ki];
                if (wv == 0.0f) continue;
                const float* drow = dy + co * out_hw;
                int64_t s = 0;
#if defined(__loongarch_sx)
                uint32_t wbits = 0;
                std::memcpy(&wbits, &wv, sizeof(wbits));
                const __m128 vw = reinterpret_cast<__m128>(__lsx_vreplgr2vr_w(static_cast<int>(wbits)));
                for (; s + 4 <= out_hw; s += 4) {
                    const __m128 vc = reinterpret_cast<__m128>(__lsx_vld(crow + s, 0));
                    const __m128 vd = reinterpret_cast<__m128>(__lsx_vld(drow + s, 0));
                    __lsx_vst(__lsx_vfmadd_s(vd, vw, vc), crow + s, 0);
                }
#endif
                for (; s < out_hw; ++s) crow[s] += wv * drow[s];
            }
        }
        if (!lggpu_col2im_f32(
                dinput + bi * in_chw, col.data(), c_in, h_in, w_in, kh, kw,
                stride_h, stride_w, pad_h, pad_w, dil_h, dil_w)) {
            return false;
        }
    }
    return true;
}

bool lggpu_conv2d_backward_weight_f32(
    float* dweight,
    float* dbias,
    const float* doutput,
    const float* input,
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
    int64_t dil_w) {
    if (!dweight || !doutput || !input) return false;
    if (n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0) return false;
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 || dil_h <= 0 || dil_w <= 0) return false;
    const int64_t eff_kh = (kh - 1) * dil_h + 1;
    const int64_t eff_kw = (kw - 1) * dil_w + 1;
    const int64_t h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int64_t w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) return false;

    const int64_t k = c_in * kh * kw;
    const int64_t out_hw = h_out * w_out;
    const int64_t in_chw = c_in * h_in * w_in;
    const int64_t out_chw = c_out * out_hw;
    std::memset(dweight, 0, static_cast<size_t>(c_out * k) * sizeof(float));
    if (dbias) std::memset(dbias, 0, static_cast<size_t>(c_out) * sizeof(float));
    std::vector<float> col(static_cast<size_t>(k * out_hw));

    for (int64_t bi = 0; bi < n; ++bi) {
        if (!lggpu_im2col_f32(
                col.data(), input + bi * in_chw, c_in, h_in, w_in, kh, kw,
                stride_h, stride_w, pad_h, pad_w, dil_h, dil_w)) {
            return false;
        }
        const float* dy = doutput + bi * out_chw;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (c_out * k * out_hw >= 16384)
#endif
        for (int64_t co = 0; co < c_out; ++co) {
            const float* drow = dy + co * out_hw;
            if (dbias) dbias[co] += tv_sum_f32(drow, out_hw);
            float* dwrow = dweight + co * k;
            for (int64_t ki = 0; ki < k; ++ki) {
                dwrow[ki] += tv_dot_f32(drow, col.data() + ki * out_hw, out_hw);
            }
        }
    }
    return true;
}

static inline int64_t pad_reflect_idx(int64_t i, int64_t len) {
    if (len <= 1) return 0;
    while (i < 0 || i >= len) {
        if (i < 0) i = -i;
        if (i >= len) i = 2 * len - 2 - i;
    }
    return i;
}

bool lggpu_pad2d_f32(
    float* dst,
    const float* src,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w,
    int64_t pad_top,
    int64_t pad_bottom,
    int64_t pad_left,
    int64_t pad_right,
    int mode,
    float value) {
    if (!dst || !src || n <= 0 || c <= 0 || h <= 0 || w <= 0) return false;
    if (pad_top < 0 || pad_bottom < 0 || pad_left < 0 || pad_right < 0) return false;
    if (mode < 0 || mode > 2) return false;
    const int64_t h_out = h + pad_top + pad_bottom;
    const int64_t w_out = w + pad_left + pad_right;
    const int64_t nc = n * c;
    const int64_t in_plane = h * w;
    const int64_t out_plane = h_out * w_out;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nc * out_plane >= 16384)
#endif
    for (int64_t idx = 0; idx < nc; ++idx) {
        const float* sp = src + idx * in_plane;
        float* dp = dst + idx * out_plane;
        for (int64_t oh = 0; oh < h_out; ++oh) {
            const int64_t raw_h = oh - pad_top;
            float* drow = dp + oh * w_out;
            if (mode == 0 && (raw_h < 0 || raw_h >= h)) {
                for (int64_t ow = 0; ow < w_out; ++ow) drow[ow] = value;
                continue;
            }
            const int64_t ih = (mode == 0) ? raw_h
                : (mode == 1) ? pad_reflect_idx(raw_h, h)
                : std::max<int64_t>(0, std::min<int64_t>(raw_h, h - 1));
            const float* srow = sp + ih * w;
            for (int64_t ow = 0; ow < w_out; ++ow) {
                const int64_t raw_w = ow - pad_left;
                if (mode == 0 && (raw_w < 0 || raw_w >= w)) {
                    drow[ow] = value;
                } else {
                    const int64_t iw = (mode == 0) ? raw_w
                        : (mode == 1) ? pad_reflect_idx(raw_w, w)
                        : std::max<int64_t>(0, std::min<int64_t>(raw_w, w - 1));
                    drow[ow] = srow[iw];
                }
            }
        }
    }
    return true;
}

} // extern "C"
