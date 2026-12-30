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

void test_more_training_ops() {
    // 1. LayerNorm backward finite difference
    const int64_t R = 2, C = 8;
    std::vector<float> x(R * C), dy(R * C), w(C), dx(R * C, 0.0f), dw(C, 0.0f), db(C, 0.0f);
    for (int64_t i = 0; i < R * C; ++i) {
        x[i] = 0.5f * std::sin(0.37f * float(i + 1));
        dy[i] = 0.4f * std::cos(0.29f * float(i + 1));
    }
    for (int64_t i = 0; i < C; ++i) w[i] = 0.8f + 0.05f * float(i);
    check(lggpu_layernorm_backward_f32(dx.data(), dw.data(), db.data(), dy.data(), x.data(), w.data(), R, C, 1e-5f),
          "layernorm_bwd ok");
    const float eps = 1e-3f;
    std::vector<float> xp = x, xm = x, yp(R * C), ym(R * C);
    xp[2] += eps;
    xm[2] -= eps;
    lggpu_layernorm_f32(yp.data(), xp.data(), w.data(), nullptr, R, C, 1e-5f);
    lggpu_layernorm_f32(ym.data(), xm.data(), w.data(), nullptr, R, C, 1e-5f);
    double fd = 0.0;
    for (int64_t i = 0; i < R * C; ++i) fd += double(dy[i]) * double(yp[i] - ym[i]) / (2.0 * eps);
    check(std::abs(double(dx[2]) - fd) < 2e-3, "layernorm_bwd dx fd");
    // db[0] should equal dy[0] + dy[C]
    check(std::abs(db[0] - (dy[0] + dy[C])) < 1e-5f, "layernorm_bwd db");

    // 2. Softmax backward finite difference
    const int64_t SR = 2, SC = 5;
    std::vector<float> sx(SR * SC), sy(SR * SC), sdy(SR * SC), sdx(SR * SC);
    for (int64_t i = 0; i < SR * SC; ++i) {
        sx[i] = 0.3f * std::sin(0.5f * float(i + 1));
        sdy[i] = 0.7f * std::cos(0.4f * float(i + 2));
    }
    lggpu_softmax_f32(sy.data(), sx.data(), SR, SC);
    check(lggpu_softmax_backward_f32(sdx.data(), sdy.data(), sy.data(), SR, SC), "softmax_bwd ok");
    std::vector<float> sxp = sx, sxm = sx, syp(SR * SC), sym(SR * SC);
    sxp[1] += eps;
    sxm[1] -= eps;
    lggpu_softmax_f32(syp.data(), sxp.data(), SR, SC);
    lggpu_softmax_f32(sym.data(), sxm.data(), SR, SC);
    double sfd = 0.0;
    for (int64_t i = 0; i < SR * SC; ++i) sfd += double(sdy[i]) * double(syp[i] - sym[i]) / (2.0 * eps);
    check(std::abs(double(sdx[1]) - sfd) < 2e-3, "softmax_bwd fd");

    // 3. SwiGLU & GeGLU backward finite difference
    const int64_t GN = 4;
    const float gate[GN] = {-1.2f, -0.3f, 0.5f, 1.4f};
    const float up[GN] = {0.7f, -0.8f, 1.1f, -0.4f};
    const float gdy[GN] = {1.0f, -0.6f, 0.9f, 0.3f};
    float dg_s[GN]{}, du_s[GN]{}, dg_g[GN]{}, du_g[GN]{};
    check(lggpu_swiglu_backward_f32(dg_s, du_s, gdy, gate, up, GN), "swiglu_bwd ok");
    check(lggpu_geglu_backward_f32(dg_g, du_g, gdy, gate, up, GN), "geglu_bwd ok");
    for (int64_t i = 0; i < GN; ++i) {
        float gp = gate[i] + eps, gm = gate[i] - eps;
        float yp_s = 0, ym_s = 0, yp_g = 0, ym_g = 0;
        lggpu_swiglu_f32(&yp_s, &gp, &up[i], 1);
        lggpu_swiglu_f32(&ym_s, &gm, &up[i], 1);
        lggpu_geglu_f32(&yp_g, &gp, &up[i], 1);
        lggpu_geglu_f32(&ym_g, &gm, &up[i], 1);
        check(std::abs(dg_s[i] - gdy[i] * (yp_s - ym_s) / (2.0f * eps)) < 2e-3f, "swiglu_bwd dgate fd");
        check(std::abs(dg_g[i] - gdy[i] * (yp_g - ym_g) / (2.0f * eps)) < 2e-3f, "geglu_bwd dgate fd");
    }

    // 4. Embedding backward (duplicate index accumulates)
    const int64_t V = 4, D = 6, T = 3;
    std::vector<float> dtable(V * D, 0.0f), edy(T * D, 1.0f);
    for (int64_t i = 0; i < D; ++i) {
        edy[0 * D + i] = float(i + 1);
        edy[1 * D + i] = 10.0f;
        edy[2 * D + i] = float(i + 2);
    }
    const int32_t ids[T] = {2, 0, 2};
    check(lggpu_embedding_backward_f32(dtable.data(), edy.data(), ids, T, V, D), "embed_bwd ok");
    check(std::abs(dtable[2 * D + 0] - 3.0f) < 1e-6f && std::abs(dtable[0 * D + 3] - 10.0f) < 1e-6f,
          "embed_bwd accum");
    const int32_t bad_ids[1] = {4};
    check(!lggpu_embedding_backward_f32(dtable.data(), edy.data(), bad_ids, 1, V, D), "embed_bwd oob rejected");

    // 5. SGD step (with momentum, weight decay, and nesterov)
    float p[2] = {1.0f, -2.0f}, buf[2] = {0.5f, -0.5f};
    const float g[2] = {0.2f, 0.4f};
    check(lggpu_sgd_step_f32(p, buf, g, 2, 0.1f, 0.9f, 0.0f, 0.01f, true), "sgd nesterov ok");
    const float g0 = 0.2f + 0.01f * 1.0f;
    const float b0 = 0.9f * 0.5f + g0;
    const float exp_p0 = 1.0f - 0.1f * (g0 + 0.9f * b0);
    check(std::abs(p[0] - exp_p0) < 1e-5f, "sgd nesterov p0");
    check(!lggpu_sgd_step_f32(p, nullptr, g, 2, 0.1f, 0.9f, 0.0f, 0.0f, false), "sgd missing buf rejected");
}

void test_more_cv_ops() {
    // 1. Nearest resize 2x2 -> 4x4
    const float src[4] = {1, 2, 3, 4};
    float dst[16]{};
    check(lggpu_resize_nearest_f32(dst, src, 1, 1, 2, 2, 4, 4), "resize_nearest ok");
    check(dst[0] == 1 && dst[1] == 1 && dst[2] == 2 && dst[8] == 3 && dst[15] == 4, "resize_nearest vals");

    // 2. NCHW <-> NHWC round-trip
    const int64_t N = 2, C = 3, H = 4, W = 5;
    std::vector<float> a(N * C * H * W), nhwc(N * C * H * W), back(N * C * H * W);
    for (size_t i = 0; i < a.size(); ++i) a[i] = float(i);
    check(lggpu_transpose_nchw_nhwc_f32(nhwc.data(), a.data(), N, C, H, W), "nchw->nhwc ok");
    check(lggpu_transpose_nhwc_nchw_f32(back.data(), nhwc.data(), N, C, H, W), "nhwc->nchw ok");
    check(back == a, "nchw<->nhwc roundtrip");
    check(nhwc[0 * C + 1] == a[1 * H * W + 0], "nchw->nhwc layout");

    // 3. im2col & col2im adjoint identity: <im2col(x), y> == <x, col2im(y)>
    const int64_t IC = 2, IH = 5, IW = 5, KH = 3, KW = 3;
    const int64_t OH = 5, OW = 5;
    std::vector<float> im(IC * IH * IW), col(IC * KH * KW * OH * OW), col_y(col.size()), im_out(im.size());
    for (size_t i = 0; i < im.size(); ++i) im[i] = std::sin(0.23f * float(i + 1));
    for (size_t i = 0; i < col_y.size(); ++i) col_y[i] = std::cos(0.19f * float(i + 1));
    check(lggpu_im2col_f32(col.data(), im.data(), IC, IH, IW, KH, KW, 1, 1, 1, 1, 1, 1), "im2col ok");
    check(lggpu_col2im_f32(im_out.data(), col_y.data(), IC, IH, IW, KH, KW, 1, 1, 1, 1, 1, 1), "col2im ok");
    double lhs = 0.0, rhs = 0.0;
    for (size_t i = 0; i < col.size(); ++i) lhs += double(col[i]) * double(col_y[i]);
    for (size_t i = 0; i < im.size(); ++i) rhs += double(im[i]) * double(im_out[i]);
    check(std::abs(lhs - rhs) < 1e-4, "im2col/col2im adjoint");

    // 4. GroupNorm zero-mean unit-var per group
    const int64_t GN = 2, GC = 4, GH = 2, GW = 3, G = 2;
    std::vector<float> gx(GN * GC * GH * GW), gy(gx.size());
    for (size_t i = 0; i < gx.size(); ++i) gx[i] = float(i) * 0.3f - 2.0f;
    check(lggpu_groupnorm_f32(gy.data(), gx.data(), nullptr, nullptr, GN, GC, GH, GW, G, 1e-5f), "groupnorm ok");
    const int64_t gsz = (GC / G) * GH * GW;
    double mean = 0.0, var = 0.0;
    for (int64_t i = 0; i < gsz; ++i) mean += gy[i];
    mean /= double(gsz);
    for (int64_t i = 0; i < gsz; ++i) var += (gy[i] - mean) * (gy[i] - mean);
    var /= double(gsz);
    check(std::abs(mean) < 1e-5 && std::abs(var - 1.0) < 1e-3, "groupnorm stats");
    check(!lggpu_groupnorm_f32(gy.data(), gx.data(), nullptr, nullptr, GN, GC, GH, GW, 3, 1e-5f),
          "groupnorm bad groups rejected");
}

void test_batch3_ops() {
    // 1. MSE loss + grad
    const float pred[4] = {1.0f, 3.0f, -1.0f, 2.0f};
    const float tgt[4] = {0.0f, 1.0f, 1.0f, 2.0f};
    float mse = 0.0f, g_mse[4]{};
    check(lggpu_mse_loss_f32(&mse, g_mse, pred, tgt, 4), "mse ok");
    check(std::abs(mse - 2.25f) < 1e-5f, "mse val");
    check(std::abs(g_mse[1] - 1.0f) < 1e-5f && std::abs(g_mse[3]) < 1e-5f, "mse grad");

    // 2. BCEWithLogits finite difference
    const float logits[4] = {-2.0f, -0.5f, 0.5f, 3.0f};
    const float btgt[4] = {0.0f, 1.0f, 0.0f, 1.0f};
    float bce = 0.0f, g_bce[4]{};
    check(lggpu_bce_with_logits_f32(&bce, g_bce, logits, btgt, 4), "bce ok");
    const float eps = 1e-3f;
    float lp[4] = {-2.0f, -0.5f + eps, 0.5f, 3.0f}, lm[4] = {-2.0f, -0.5f - eps, 0.5f, 3.0f};
    float bp = 0.0f, bm = 0.0f;
    lggpu_bce_with_logits_f32(&bp, nullptr, lp, btgt, 4);
    lggpu_bce_with_logits_f32(&bm, nullptr, lm, btgt, 4);
    check(std::abs(g_bce[1] - (bp - bm) / (2.0f * eps)) < 1e-3f, "bce grad fd");

    // 3. Dropout forward + backward
    std::vector<float> dsrc(64, 1.0f), ddst(64), dmask(64), ddx(64);
    check(lggpu_dropout_f32(ddst.data(), dmask.data(), dsrc.data(), 64, 0.5f, 42), "dropout ok");
    check(lggpu_dropout_backward_f32(ddx.data(), dsrc.data(), dmask.data(), 64, 0.5f), "dropout_bwd ok");
    int kept = 0;
    for (int i = 0; i < 64; ++i) {
        if (dmask[i] > 0.0f) {
            ++kept;
            check(std::abs(ddst[i] - 2.0f) < 1e-5f && std::abs(ddx[i] - 2.0f) < 1e-5f, "dropout scale");
        } else {
            check(ddst[i] == 0.0f && ddx[i] == 0.0f, "dropout zero");
        }
    }
    check(kept > 10 && kept < 54, "dropout ratio sane");

    // 4. MaxPool2d backward
    const float mp_in[16] = {
        1, 3, 2, 0,
        4, 2, 5, 1,
        0, 7, 3, 2,
        1, 2, 8, 6,
    };
    const float mp_dy[4] = {10, 20, 30, 40};
    float mp_dx[16]{};
    check(lggpu_maxpool2d_backward_f32(mp_dx, mp_dy, mp_in, 1, 1, 4, 4, 2, 2, 2, 2, 0, 0), "maxpool_bwd ok");
    check(mp_dx[4] == 10 && mp_dx[6] == 20 && mp_dx[9] == 30 && mp_dx[14] == 40, "maxpool_bwd routing");

    // 5. Global AvgPool2d backward
    float gap_dx[8]{};
    const float gap_dy[2] = {4.0f, 8.0f};
    check(lggpu_global_avgpool2d_backward_f32(gap_dx, gap_dy, 1, 2, 2, 2), "gap_bwd ok");
    check(std::abs(gap_dx[0] - 1.0f) < 1e-6f && std::abs(gap_dx[4] - 2.0f) < 1e-6f, "gap_bwd vals");

    // 6. Conv2d backward input & weight adjoint check
    const int64_t N = 2, CIN = 2, H = 4, W = 4, COUT = 3, KH = 3, KW = 3;
    std::vector<float> cin(N * CIN * H * W), cw(COUT * CIN * KH * KW), cb(COUT, 0.1f);
    std::vector<float> cout(N * COUT * H * W), cdy(cout.size());
    std::vector<float> cdin(cin.size()), cdw(cw.size()), cdb(COUT);
    for (size_t i = 0; i < cin.size(); ++i) cin[i] = std::sin(0.21f * float(i + 1));
    for (size_t i = 0; i < cw.size(); ++i) cw[i] = std::cos(0.17f * float(i + 1));
    for (size_t i = 0; i < cdy.size(); ++i) cdy[i] = std::sin(0.31f * float(i + 2));
    check(lggpu_conv2d_f32(cout.data(), cin.data(), cw.data(), nullptr, N, CIN, H, W, COUT, KH, KW, 1, 1, 1, 1, 1, 1, 1),
          "conv_fwd ok");
    check(lggpu_conv2d_backward_input_f32(cdin.data(), cdy.data(), cw.data(), N, CIN, H, W, COUT, KH, KW, 1, 1, 1, 1, 1, 1),
          "conv_bwd_in ok");
    check(lggpu_conv2d_backward_weight_f32(cdw.data(), cdb.data(), cdy.data(), cin.data(), N, CIN, H, W, COUT, KH, KW, 1, 1, 1, 1, 1, 1),
          "conv_bwd_w ok");
    double lhs = 0.0, rhs_in = 0.0, rhs_w = 0.0;
    for (size_t i = 0; i < cout.size(); ++i) lhs += double(cout[i]) * double(cdy[i]);
    for (size_t i = 0; i < cin.size(); ++i) rhs_in += double(cin[i]) * double(cdin[i]);
    for (size_t i = 0; i < cw.size(); ++i) rhs_w += double(cw[i]) * double(cdw[i]);
    check(std::abs(lhs - rhs_in) < 1e-4 && std::abs(lhs - rhs_w) < 1e-4, "conv_bwd adjoint");

    // 7. Pad2d (constant, reflect, replicate)
    const float p_in[4] = {1, 2, 3, 4};
    float p_c[16]{}, p_r[16]{}, p_e[16]{};
    check(lggpu_pad2d_f32(p_c, p_in, 1, 1, 2, 2, 1, 1, 1, 1, 0, -1.0f), "pad const ok");
    check(lggpu_pad2d_f32(p_r, p_in, 1, 1, 2, 2, 1, 1, 1, 1, 1, 0.0f), "pad reflect ok");
    check(lggpu_pad2d_f32(p_e, p_in, 1, 1, 2, 2, 1, 1, 1, 1, 2, 0.0f), "pad replicate ok");
    check(p_c[0] == -1.0f && p_c[5] == 1.0f && p_r[0] == 4.0f && p_e[0] == 1.0f && p_e[15] == 4.0f, "pad vals");
}

void test_im2col_stride1_overflow() {
    /* w=2, pad_w=2, kw=6, stride=1 gives w_out=1.  The old fast path zeroed
     * ow0=2 floats into a single-float row and walked past the buffer. */
    const int64_t C = 1, H = 2, W = 2, KH = 1, KW = 6;
    const int64_t PAD_H = 0, PAD_W = 2;
    const int64_t col_elems = C * KH * KW * H;
    std::vector<float> col(static_cast<size_t>(col_elems + 4), 12345.0f);
    const float im[H * W] = {1.0f, 2.0f, 3.0f, 4.0f};
    check(lggpu_im2col_f32(col.data(), im, C, H, W, KH, KW, 1, 1, PAD_H, PAD_W, 1, 1),
          "im2col stride1 overflow case ok");
    bool canary_ok = true;
    for (int64_t i = 0; i < 4; ++i) {
        if (col[static_cast<size_t>(col_elems + i)] != 12345.0f) canary_ok = false;
    }
    check(canary_ok, "im2col stride1 did not write past col buffer");
    /* Only kw_i=2 and kw_i=3 overlap the 2-pixel input row. */
    for (int64_t oh = 0; oh < H; ++oh) {
        for (int64_t kw_i = 0; kw_i < KW; ++kw_i) {
            const float expected =
                (kw_i == 2) ? im[oh * W + 0] : ((kw_i == 3) ? im[oh * W + 1] : 0.0f);
            const float got = col[static_cast<size_t>(kw_i * H + oh)];
            if (got != expected) check(false, "im2col stride1 value mismatch");
        }
    }
}

} // namespace

int main() {
    test_cross_entropy();
    test_act_backwards();
    test_rmsnorm_backward();
    test_adamw();
    test_cv_ops();
    test_more_training_ops();
    test_more_cv_ops();
    test_batch3_ops();
    test_im2col_stride1_overflow();
    if (g_failures > 0) {
        std::fprintf(stderr, "lggpu_train_cv_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("lggpu_train_cv_test: PASS\n");
    return 0;
}
