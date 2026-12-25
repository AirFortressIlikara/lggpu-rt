/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void test_cross_entropy() {
    const int64_t R = 3, C = 5;
    const float logits[R * C] = {
        1.0f, 2.0f, 3.0f, 0.5f, -1.0f,
        9.0f, 8.0f, 7.0f, 6.0f,  5.0f, // ignored
       -0.5f, 0.2f, 1.1f, 2.2f,  0.0f,
    };
    const int32_t targets[R] = {2, -100, 3};
    float loss = 0.0f;
    float grad[R * C]{};
    check(lggpu_cross_entropy_f32(&loss, grad, logits, targets, R, C, -100), "ce ok");
    check(loss > 0.3f && loss < 0.7f, "ce loss range");
    // Row 1 ignored -> grad == 0
    for (int64_t c = 0; c < C; ++c) check(grad[C + c] == 0.0f, "ce ignored grad zero");
    // Finite-difference check for row 0, col 1
    const float eps = 1e-3f;
    float l_p[R * C], l_m[R * C];
    for (int i = 0; i < R * C; ++i) l_p[i] = l_m[i] = logits[i];
    l_p[1] += eps;
    l_m[1] -= eps;
    float lp = 0.0f, lm = 0.0f;
    check(lggpu_cross_entropy_f32(&lp, nullptr, l_p, targets, R, C, -100), "ce fd +");
    check(lggpu_cross_entropy_f32(&lm, nullptr, l_m, targets, R, C, -100), "ce fd -");
    const float fd = (lp - lm) / (2.0f * eps);
    check(std::abs(grad[1] - fd) < 1e-3f, "ce grad fd match");
}

void test_act_backwards() {
    const int64_t N = 5;
    const float x[N] = {-2.0f, -0.5f, 0.0f, 0.7f, 1.8f};
    const float dy[N] = {1.0f, -0.5f, 2.0f, 0.3f, -1.2f};
    float dx_s[N]{}, dx_g[N]{};
    check(lggpu_silu_backward_f32(dx_s, dy, x, N), "silu_bwd ok");
    check(lggpu_gelu_backward_f32(dx_g, dy, x, N), "gelu_bwd ok");
    const float eps = 1e-3f;
    for (int64_t i = 0; i < N; ++i) {
        float xp = x[i] + eps, xm = x[i] - eps, sp = 0, sm = 0, gp = 0, gm = 0;
        lggpu_silu_f32(&sp, &xp, 1);
        lggpu_silu_f32(&sm, &xm, 1);
        lggpu_gelu_f32(&gp, &xp, 1);
        lggpu_gelu_f32(&gm, &xm, 1);
        check(std::abs(dx_s[i] - dy[i] * (sp - sm) / (2.0f * eps)) < 2e-3f, "silu_bwd fd");
        check(std::abs(dx_g[i] - dy[i] * (gp - gm) / (2.0f * eps)) < 2e-3f, "gelu_bwd fd");
    }
}

void test_rmsnorm_backward() {
    const int64_t R = 2, C = 8;
    std::vector<float> x(R * C), dy(R * C), w(C), dx(R * C, 0.0f), dw(C, 0.0f);
    for (int64_t i = 0; i < R * C; ++i) {
        x[i] = 0.5f * std::sin(0.3f * float(i + 1));
        dy[i] = 0.4f * std::cos(0.2f * float(i + 1));
    }
    for (int64_t i = 0; i < C; ++i) w[i] = 0.5f + 0.1f * float(i);
    check(lggpu_rmsnorm_backward_f32(dx.data(), dw.data(), dy.data(), x.data(), w.data(), R, C, 1e-5f),
          "rmsnorm_bwd ok");
    // Finite difference on x[3]
    const float eps = 1e-3f;
    std::vector<float> xp = x, xm = x, yp(R * C), ym(R * C);
    xp[3] += eps;
    xm[3] -= eps;
    lggpu_rmsnorm_f32(yp.data(), xp.data(), w.data(), R, C, 1e-5f);
    lggpu_rmsnorm_f32(ym.data(), xm.data(), w.data(), R, C, 1e-5f);
    double fd = 0.0;
    for (int64_t i = 0; i < R * C; ++i) fd += double(dy[i]) * double(yp[i] - ym[i]) / (2.0 * eps);
    check(std::abs(double(dx[3]) - fd) < 2e-3, "rmsnorm_bwd dx fd");
}

void test_adamw() {
    float p[4] = {1.0f, -2.0f, 0.5f, 3.0f};
    float m[4]{}, v[4]{};
    const float g[4] = {0.1f, -0.2f, 0.3f, -0.4f};
    check(lggpu_adamw_step_f32(p, m, v, g, 4, 0.01f, 0.9f, 0.999f, 1e-8f, 0.01f, 1), "adamw ok");
    // Step 1 with zero m,v: m_hat = g, v_hat = g^2 -> update ≈ -lr * sign(g) - lr*wd*p
    check(std::abs(p[0] - (1.0f * (1.0f - 0.0001f) - 0.01f)) < 1e-5f, "adamw p0");
    check(std::abs(p[1] - (-2.0f * (1.0f - 0.0001f) + 0.01f)) < 1e-5f, "adamw p1");
    check(!lggpu_adamw_step_f32(p, m, v, g, 4, 0.01f, 0.9f, 0.999f, 1e-8f, 0.01f, 0), "adamw step=0 rejected");
}

void test_cv_ops() {
    // 1. Bilinear resize (align_corners=true): 2x2 -> 3x3
    const float img[4] = {0.0f, 2.0f, 4.0f, 6.0f};
    float resized[9]{};
    check(lggpu_resize_bilinear_f32(resized, img, 1, 1, 2, 2, 3, 3, true), "resize ok");
    check(std::abs(resized[0] - 0.0f) < 1e-6f && std::abs(resized[1] - 1.0f) < 1e-6f &&
          std::abs(resized[4] - 3.0f) < 1e-6f && std::abs(resized[8] - 6.0f) < 1e-6f, "resize vals");

    // 2. Depthwise conv2d matches general conv2d with groups==c
    const int64_t N = 1, C = 4, H = 6, W = 6, KH = 3, KW = 3;
    std::vector<float> in(N * C * H * W), w(C * KH * KW), b(C, 0.2f);
    for (size_t i = 0; i < in.size(); ++i) in[i] = std::sin(0.13f * float(i));
    for (size_t i = 0; i < w.size(); ++i) w[i] = std::cos(0.17f * float(i));
    std::vector<float> dw_out(N * C * H * W, 0.0f), ref_out(N * C * H * W, 0.0f);
    check(lggpu_depthwise_conv2d_f32(dw_out.data(), in.data(), w.data(), b.data(), N, C, H, W, KH, KW, 1, 1, 1, 1),
          "dw_conv ok");
    check(lggpu_conv2d_f32(ref_out.data(), in.data(), w.data(), b.data(), N, C, H, W, C, KH, KW, 1, 1, 1, 1, 1, 1, C),
          "dw_conv ref ok");
    float max_err = 0.0f;
    for (size_t i = 0; i < dw_out.size(); ++i) max_err = std::max(max_err, std::abs(dw_out[i] - ref_out[i]));
    check(max_err < 1e-5f, "dw_conv matches conv2d(groups=C)");

    // 3. Global avgpool2d
    float gap[2]{};
    const float g_in[8] = {1, 2, 3, 4, 10, 20, 30, 40};
    check(lggpu_global_avgpool2d_f32(gap, g_in, 1, 2, 2, 2), "gap ok");
    check(std::abs(gap[0] - 2.5f) < 1e-6f && std::abs(gap[1] - 25.0f) < 1e-6f, "gap vals");
}

} // namespace

int main() {
    test_cross_entropy();
    test_act_backwards();
    test_rmsnorm_backward();
    test_adamw();
    test_cv_ops();
    if (g_failures > 0) {
        std::fprintf(stderr, "lggpu_train_cv_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("lggpu_train_cv_test: PASS\n");
    return 0;
}
