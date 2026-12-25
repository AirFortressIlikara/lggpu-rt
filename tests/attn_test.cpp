/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

uint16_t f32_to_fp16(float x) {
    uint32_t f = 0;
    std::memcpy(&f, &x, sizeof(f));
    const uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = f & 0x7fffffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

void ref_sdpa(
    std::vector<float>& out,
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const float* mask,
    int64_t batch,
    int64_t nqh,
    int64_t nkvh,
    int64_t ql,
    int64_t kvl,
    int64_t d,
    float scale,
    bool causal) {
    out.assign(static_cast<size_t>(batch * nqh * ql * d), 0.0f);
    const int64_t group = nqh / nkvh;
    const double eff_scale = scale > 0.0f ? scale : (1.0 / std::sqrt(double(d)));
    for (int64_t bi = 0; bi < batch; ++bi) {
        for (int64_t qh = 0; qh < nqh; ++qh) {
            const int64_t kvh = qh / group;
            for (int64_t qp = 0; qp < ql; ++qp) {
                const int64_t max_kp = causal ? std::min<int64_t>(kvl, (kvl - ql) + qp + 1) : kvl;
                std::vector<double> scores(static_cast<size_t>(max_kp));
                double mx = -std::numeric_limits<double>::infinity();
                for (int64_t kp = 0; kp < max_kp; ++kp) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < d; ++i) {
                        acc += double(q[((bi * nqh + qh) * ql + qp) * d + i]) *
                               double(k[((bi * nkvh + kvh) * kvl + kp) * d + i]);
                    }
                    double sc = acc * eff_scale;
                    if (mask) sc += mask[qp * kvl + kp];
                    scores[static_cast<size_t>(kp)] = sc;
                    mx = std::max(mx, sc);
                }
                double sum = 0.0;
                for (double& sc : scores) {
                    sc = std::exp(sc - mx);
                    sum += sc;
                }
                for (int64_t i = 0; i < d; ++i) {
                    double acc = 0.0;
                    for (int64_t kp = 0; kp < max_kp; ++kp) {
                        acc += (scores[static_cast<size_t>(kp)] / sum) *
                               double(v[((bi * nkvh + kvh) * kvl + kp) * d + i]);
                    }
                    out[static_cast<size_t>(((bi * nqh + qh) * ql + qp) * d + i)] = float(acc);
                }
            }
        }
    }
}

void test_sdpa() {
    const int64_t B = 2, NQH = 8, NKVH = 2, QL = 7, KVL = 13, D = 37;
    std::vector<float> q(B * NQH * QL * D), k(B * NKVH * KVL * D), v(B * NKVH * KVL * D);
    std::vector<float> mask(QL * KVL, 0.0f);
    for (size_t i = 0; i < q.size(); ++i) q[i] = 0.3f * std::sin(0.11f * float(i));
    for (size_t i = 0; i < k.size(); ++i) k[i] = 0.3f * std::cos(0.07f * float(i));
    for (size_t i = 0; i < v.size(); ++i) v[i] = 0.4f * std::sin(0.13f * float(i));
    for (size_t i = 0; i < mask.size(); ++i) mask[i] = (i % 5 == 0) ? -1.5f : 0.0f;

    std::vector<float> ref, got(q.size(), 0.0f);
    // 1. Causal GQA
    check(lggpu_sdpa_f32(got.data(), q.data(), k.data(), v.data(), nullptr,
                         B, NQH, NKVH, QL, KVL, D, 0.0f, true), "sdpa causal ok");
    ref_sdpa(ref, q, k, v, nullptr, B, NQH, NKVH, QL, KVL, D, 0.0f, true);
    float max_err = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) max_err = std::max(max_err, std::abs(got[i] - ref[i]));
    check(max_err < 1e-5f, "sdpa causal max_err < 1e-5");

    // 2. Non-causal GQA with additive mask
    check(lggpu_sdpa_f32(got.data(), q.data(), k.data(), v.data(), mask.data(),
                         B, NQH, NKVH, QL, KVL, D, 0.2f, false), "sdpa masked ok");
    ref_sdpa(ref, q, k, v, mask.data(), B, NQH, NKVH, QL, KVL, D, 0.2f, false);
    max_err = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) max_err = std::max(max_err, std::abs(got[i] - ref[i]));
    check(max_err < 1e-5f, "sdpa masked max_err < 1e-5");
}

void test_gqa_decode() {
    const int64_t NQH = 8, NKVH = 2, KVL = 29, MAX_KVL = 40, D = 64, WIN = 11;
    std::vector<float> q(NQH * D), kc(NKVH * MAX_KVL * D), vc(NKVH * MAX_KVL * D);
    std::vector<uint16_t> kc16(kc.size()), vc16(vc.size());
    for (size_t i = 0; i < q.size(); ++i) q[i] = 0.25f * std::sin(0.17f * float(i));
    for (size_t i = 0; i < kc.size(); ++i) {
        kc[i] = 0.25f * std::cos(0.09f * float(i));
        vc[i] = 0.35f * std::sin(0.05f * float(i));
        kc16[i] = f32_to_fp16(kc[i]);
        vc16[i] = f32_to_fp16(vc[i]);
    }
    // Extract tight [1, NKVH, KVL, D] slice for SDPA reference
    std::vector<float> kt(NKVH * KVL * D), vt(NKVH * KVL * D);
    for (int64_t h = 0; h < NKVH; ++h) {
        std::memcpy(&kt[h * KVL * D], &kc[h * MAX_KVL * D], size_t(KVL * D) * sizeof(float));
        std::memcpy(&vt[h * KVL * D], &vc[h * MAX_KVL * D], size_t(KVL * D) * sizeof(float));
    }
    std::vector<float> ref, got(NQH * D, 0.0f), got16(NQH * D, 0.0f);
    ref_sdpa(ref, q, kt, vt, nullptr, 1, NQH, NKVH, 1, KVL, D, 0.0f, false);

    check(lggpu_gqa_decode_f32(got.data(), q.data(), kc.data(), vc.data(),
                               NQH, NKVH, KVL, MAX_KVL * D, D, 0.0f, 0), "gqa_decode f32 ok");
    float max_err = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) max_err = std::max(max_err, std::abs(got[i] - ref[i]));
    check(max_err < 1e-5f, "gqa_decode f32 max_err < 1e-5");

    check(lggpu_gqa_decode_f16kv_f32(got16.data(), q.data(), kc16.data(), vc16.data(),
                                     NQH, NKVH, KVL, MAX_KVL * D, D, 0.0f, 0), "gqa_decode f16kv ok");
    float max_err16 = 0.0f;
    for (size_t i = 0; i < got16.size(); ++i) max_err16 = std::max(max_err16, std::abs(got16[i] - ref[i]));
    check(max_err16 < 1e-3f, "gqa_decode f16kv max_err < 1e-3");

    // Sliding window check
    std::vector<float> kw(NKVH * WIN * D), vw(NKVH * WIN * D), refw, gotw(NQH * D, 0.0f);
    for (int64_t h = 0; h < NKVH; ++h) {
        std::memcpy(&kw[h * WIN * D], &kc[(h * MAX_KVL + (KVL - WIN)) * D], size_t(WIN * D) * sizeof(float));
        std::memcpy(&vw[h * WIN * D], &vc[(h * MAX_KVL + (KVL - WIN)) * D], size_t(WIN * D) * sizeof(float));
    }
    ref_sdpa(refw, q, kw, vw, nullptr, 1, NQH, NKVH, 1, WIN, D, 0.0f, false);
    check(lggpu_gqa_decode_f32(gotw.data(), q.data(), kc.data(), vc.data(),
                               NQH, NKVH, KVL, MAX_KVL * D, D, 0.0f, WIN), "gqa_decode window ok");
    float errw = 0.0f;
    for (size_t i = 0; i < gotw.size(); ++i) errw = std::max(errw, std::abs(gotw[i] - refw[i]));
    check(errw < 1e-5f, "gqa_decode window max_err < 1e-5");
}

void test_rope_interleaved() {
    const int64_t H = 4, D = 16, RD = 12, POS = 7;
    std::vector<float> x(H * D), ref(H * D);
    for (size_t i = 0; i < x.size(); ++i) x[i] = ref[i] = 0.2f * float(i + 1);
    check(lggpu_rope_interleaved_f32(x.data(), POS, H, D, RD, 10000.0f), "rope_interleaved ok");
    for (int64_t h = 0; h < H; ++h) {
        for (int64_t i = 0; i < RD / 2; ++i) {
            const float ang = float(POS) * std::pow(10000.0f, -2.0f * float(i) / float(RD));
            const float c = std::cos(ang), s = std::sin(ang);
            const float a = ref[h * D + 2 * i], b = ref[h * D + 2 * i + 1];
            check(std::abs(x[h * D + 2 * i] - (a * c - b * s)) < 1e-5f, "rope even");
            check(std::abs(x[h * D + 2 * i + 1] - (a * s + b * c)) < 1e-5f, "rope odd");
        }
        for (int64_t i = RD; i < D; ++i) {
            check(x[h * D + i] == ref[h * D + i], "rope tail untouched");
        }
    }
}

void test_kv_append() {
    const int64_t NKVH = 2, MAX_LEN = 12, D = 8, SEQ = 3, OFF = 4;
    std::vector<float> kc(NKVH * MAX_LEN * D, -1.0f), vc(NKVH * MAX_LEN * D, -2.0f);
    std::vector<uint16_t> kc16(kc.size(), 0), vc16(vc.size(), 0);
    std::vector<float> kn(NKVH * SEQ * D), vn(NKVH * SEQ * D);
    for (size_t i = 0; i < kn.size(); ++i) {
        kn[i] = 0.25f * float(i + 1);
        vn[i] = -0.125f * float(i + 1);
    }
    check(lggpu_kv_append_f32(kc.data(), vc.data(), kn.data(), vn.data(), NKVH, SEQ, OFF, MAX_LEN, D),
          "kv_append_f32 ok");
    check(lggpu_kv_append_f16_from_f32(kc16.data(), vc16.data(), kn.data(), vn.data(), NKVH, SEQ, OFF, MAX_LEN, D),
          "kv_append_f16 ok");
    for (int64_t h = 0; h < NKVH; ++h) {
        for (int64_t i = 0; i < SEQ * D; ++i) {
            check(kc[(h * MAX_LEN + OFF) * D + i] == kn[h * SEQ * D + i], "kv_append k exact");
            check(vc[(h * MAX_LEN + OFF) * D + i] == vn[h * SEQ * D + i], "kv_append v exact");
            check(kc16[(h * MAX_LEN + OFF) * D + i] == f32_to_fp16(kn[h * SEQ * D + i]), "kv_append k16");
            check(vc16[(h * MAX_LEN + OFF) * D + i] == f32_to_fp16(vn[h * SEQ * D + i]), "kv_append v16");
        }
    }
    // End-to-end check: append into f16 cache and decode from it matches f32 reference within fp16 tol
    std::vector<float> q(4 * D, 0.1f), o32(4 * D, 0.0f), o16(4 * D, 0.0f);
    check(lggpu_gqa_decode_f32(o32.data(), q.data(), kc.data() + OFF * D, vc.data() + OFF * D,
                               4, NKVH, SEQ, MAX_LEN * D, D, 0.0f, 0), "decode after append f32");
    check(lggpu_gqa_decode_f16kv_f32(o16.data(), q.data(), kc16.data() + OFF * D, vc16.data() + OFF * D,
                                     4, NKVH, SEQ, MAX_LEN * D, D, 0.0f, 0), "decode after append f16");
    float max_err = 0.0f;
    for (size_t i = 0; i < o32.size(); ++i) max_err = std::max(max_err, std::abs(o32[i] - o16[i]));
    check(max_err < 1e-2f, "decode after append f16 matches f32");
    check(!lggpu_kv_append_f32(kc.data(), vc.data(), kn.data(), vn.data(), NKVH, SEQ, MAX_LEN, MAX_LEN, D),
          "kv_append overflow rejected");
}

void test_new_transformer_ops() {
    // 1. lggpu_sdpa_f16kv_f32 matches lggpu_sdpa_f32
    const int64_t B = 1, NQH = 4, NKVH = 2, QL = 5, KVL = 9, D = 32;
    std::vector<float> q(B * NQH * QL * D), k(B * NKVH * KVL * D), v(B * NKVH * KVL * D);
    std::vector<uint16_t> k16(k.size()), v16(v.size());
    for (size_t i = 0; i < q.size(); ++i) q[i] = 0.2f * std::sin(0.11f * float(i));
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = 0.2f * std::cos(0.07f * float(i));
        v[i] = 0.3f * std::sin(0.13f * float(i));
        k16[i] = f32_to_fp16(k[i]);
        v16[i] = f32_to_fp16(v[i]);
    }
    std::vector<float> o32(q.size(), 0.0f), o16(q.size(), 0.0f);
    check(lggpu_sdpa_f32(o32.data(), q.data(), k.data(), v.data(), nullptr, B, NQH, NKVH, QL, KVL, D, 0.0f, true),
          "sdpa f32 ref ok");
    check(lggpu_sdpa_f16kv_f32(o16.data(), q.data(), k16.data(), v16.data(), nullptr, B, NQH, NKVH, QL, KVL, D, 0.0f, true),
          "sdpa f16kv ok");
    float max_err = 0.0f;
    for (size_t i = 0; i < o32.size(); ++i) max_err = std::max(max_err, std::abs(o32[i] - o16[i]));
    check(max_err < 1e-3f, "sdpa f16kv max_err < 1e-3");

    // 2. lggpu_qk_norm_f32 (both w and 1+w contracts)
    const int64_t NH = 3, HD = 16;
    std::vector<float> x(NH * HD), xr(NH * HD), w(HD);
    for (int64_t i = 0; i < HD; ++i) w[i] = 0.1f * float(i + 1);
    for (int64_t i = 0; i < NH * HD; ++i) x[i] = xr[i] = 0.25f * std::sin(0.3f * float(i + 1));
    check(lggpu_qk_norm_f32(x.data(), w.data(), NH, HD, 1e-6f, true), "qk_norm add_one ok");
    for (int64_t h = 0; h < NH; ++h) {
        double ss = 0.0;
        for (int64_t i = 0; i < HD; ++i) ss += double(xr[h * HD + i]) * double(xr[h * HD + i]);
        double inv = 1.0 / std::sqrt(ss / double(HD) + 1e-6);
        for (int64_t i = 0; i < HD; ++i) {
            double ref = double(xr[h * HD + i]) * inv * (1.0 + double(w[i]));
            check(std::abs(double(x[h * HD + i]) - ref) < 1e-5, "qk_norm add_one val");
        }
    }
}

void test_invalid() {
    float buf[16]{};
    check(!lggpu_sdpa_f32(buf, buf, buf, buf, nullptr, 1, 5, 2, 1, 1, 4, 0.0f, false), "bad gqa ratio");
    check(!lggpu_gqa_decode_f32(buf, buf, buf, buf, 4, 3, 2, 0, 4, 0.0f, 0), "bad decode gqa");
    check(!lggpu_rope_interleaved_f32(buf, 0, 1, 8, 5, 10000.0f), "odd rope_dim");
    check(!lggpu_qk_norm_f32(buf, buf, 0, 8, 1e-6f, false), "bad qk_norm");
}

} // namespace

int main() {
    test_sdpa();
    test_gqa_decode();
    test_rope_interleaved();
    test_kv_append();
    test_new_transformer_ops();
    test_invalid();
    if (g_failures > 0) {
        std::fprintf(stderr, "lggpu_attn_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("lggpu_attn_test: PASS\n");
    return 0;
}
