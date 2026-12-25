/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"
#include "lggpu_rt.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void test_math_ops() {
    const int64_t n = 37;
    std::vector<float> a(n), b(n), out(n);
    for (int64_t i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i - 18) * 0.15f;
        b[i] = static_cast<float>((i % 7) - 3) * 0.25f;
    }

    check(lggpu_add_f32(out.data(), a.data(), b.data(), n), "add ok");
    for (int64_t i = 0; i < n; ++i) {
        check(std::fabs(out[i] - (a[i] + b[i])) < 1e-6f, "add value");
    }

    check(lggpu_mul_f32(out.data(), a.data(), b.data(), n), "mul ok");
    for (int64_t i = 0; i < n; ++i) {
        check(std::fabs(out[i] - (a[i] * b[i])) < 1e-6f, "mul value");
    }

    std::vector<float> y = b;
    check(lggpu_axpy_f32(y.data(), a.data(), 2.5f, n), "axpy ok");
    for (int64_t i = 0; i < n; ++i) {
        check(std::fabs(y[i] - (b[i] + 2.5f * a[i])) < 1e-5f, "axpy value");
    }

    float dot_got = 0.0f;
    double dot_ref = 0.0;
    for (int64_t i = 0; i < n; ++i) dot_ref += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    check(lggpu_dot_f32(&dot_got, a.data(), b.data(), n), "dot ok");
    check(std::fabs(dot_got - static_cast<float>(dot_ref)) < 1e-4f, "dot value");

    check(lggpu_scale_f32(out.data(), a.data(), -1.5f, n), "scale ok");
    for (int64_t i = 0; i < n; ++i) {
        check(std::fabs(out[i] - (-1.5f * a[i])) < 1e-5f, "scale value");
    }

    std::vector<float> bm(3 * 7, 1.0f);
    const std::vector<float> bvec = {0.5f, -1.0f, 2.5f};
    check(lggpu_bias_add_f32(bm.data(), bvec.data(), 3, 7), "bias_add ok");
    for (int64_t r = 0; r < 3; ++r) {
        for (int64_t c = 0; c < 7; ++c) {
            check(std::fabs(bm[r * 7 + c] - (1.0f + bvec[r])) < 1e-6f, "bias_add value");
        }
    }

    check(lggpu_relu_f32(out.data(), a.data(), n), "relu ok");
    for (int64_t i = 0; i < n; ++i) {
        const float ref = a[i] > 0.0f ? a[i] : 0.0f;
        check(std::fabs(out[i] - ref) < 1e-6f, "relu value");
    }

    check(lggpu_sigmoid_f32(out.data(), a.data(), n), "sigmoid ok");
    for (int64_t i = 0; i < n; ++i) {
        const float ref = 1.0f / (1.0f + std::exp(-a[i]));
        check(std::fabs(out[i] - ref) < 1e-5f, "sigmoid value");
    }

    check(lggpu_tanh_f32(out.data(), a.data(), n), "tanh ok");
    for (int64_t i = 0; i < n; ++i) {
        const float ref = std::tanh(a[i]);
        check(std::fabs(out[i] - ref) < 1e-5f, "tanh value");
    }

    check(lggpu_silu_f32(out.data(), a.data(), n), "silu ok");
    for (int64_t i = 0; i < n; ++i) {
        const float ref = a[i] / (1.0f + std::exp(-a[i]));
        check(std::fabs(out[i] - ref) < 1e-5f, "silu value");
    }

    check(lggpu_gelu_f32(out.data(), a.data(), n), "gelu ok");
    for (int64_t i = 0; i < n; ++i) {
        const float x = a[i];
        const float ref =
            0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        check(std::fabs(out[i] - ref) < 1e-5f, "gelu value");
    }

    check(lggpu_swiglu_f32(out.data(), a.data(), b.data(), n), "swiglu ok");
    for (int64_t i = 0; i < n; ++i) {
        const float ref = (a[i] / (1.0f + std::exp(-a[i]))) * b[i];
        check(std::fabs(out[i] - ref) < 1e-5f, "swiglu value");
    }

    // Edge cases
    check(lggpu_add_f32(nullptr, nullptr, nullptr, 0), "add n=0");
    check(!lggpu_add_f32(nullptr, a.data(), b.data(), 4), "add null dst");
    check(!lggpu_rmsnorm_f32(out.data(), a.data(), nullptr, -1, 4, 1e-5f), "rmsnorm neg rows");

    // Softmax
    const int64_t rows = 3, cols = 13;
    std::vector<float> s_in(rows * cols), s_out(rows * cols);
    for (int64_t i = 0; i < rows * cols; ++i) s_in[i] = static_cast<float>(i % 11) - 5.0f;
    check(lggpu_softmax_f32(s_out.data(), s_in.data(), rows, cols), "softmax ok");
    for (int64_t r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (int64_t c = 0; c < cols; ++c) {
            check(s_out[r * cols + c] > 0.0f, "softmax pos");
            sum += s_out[r * cols + c];
        }
        check(std::fabs(sum - 1.0f) < 1e-5f, "softmax sum=1");
    }

    // RMSNorm with and without weight
    std::vector<float> w(cols), bias(cols), rn(rows * cols);
    for (int64_t c = 0; c < cols; ++c) {
        w[c] = 0.5f + 0.1f * static_cast<float>(c);
        bias[c] = -0.2f + 0.05f * static_cast<float>(c);
    }
    const float eps = 1e-5f;
    check(lggpu_rmsnorm_f32(rn.data(), s_in.data(), w.data(), rows, cols, eps), "rmsnorm ok");
    for (int64_t r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            const double v = s_in[r * cols + c];
            sq += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(sq / cols + eps));
        for (int64_t c = 0; c < cols; ++c) {
            check(std::fabs(rn[r * cols + c] - s_in[r * cols + c] * inv * w[c]) < 1e-5f, "rmsnorm val");
        }
    }

    // LayerNorm
    check(lggpu_layernorm_f32(rn.data(), s_in.data(), w.data(), bias.data(), rows, cols, eps), "layernorm ok");
    for (int64_t r = 0; r < rows; ++r) {
        double mean = 0.0;
        for (int64_t c = 0; c < cols; ++c) mean += s_in[r * cols + c];
        mean /= cols;
        double var = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            const double d = s_in[r * cols + c] - mean;
            var += d * d;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(var / cols + eps));
        for (int64_t c = 0; c < cols; ++c) {
            const float ref = static_cast<float>(s_in[r * cols + c] - mean) * inv * w[c] + bias[c];
            check(std::fabs(rn[r * cols + c] - ref) < 1e-5f, "layernorm val");
        }
    }

    // RoPE (pos=0 is identity; pos>0 preserves pair norm)
    std::vector<float> q(2 * 8, 0.0f);
    for (int64_t i = 0; i < 16; ++i) q[i] = static_cast<float>(i + 1) * 0.2f;
    std::vector<float> q0 = q;
    check(lggpu_rope_f32(q0.data(), 0, 2, 8, 8, 10000.0f), "rope pos=0 ok");
    for (int64_t i = 0; i < 16; ++i) check(std::fabs(q0[i] - q[i]) < 1e-6f, "rope pos=0 identity");

    std::vector<float> q1 = q;
    check(lggpu_rope_f32(q1.data(), 7, 2, 8, 8, 10000.0f), "rope pos=7 ok");
    for (int64_t h = 0; h < 2; ++h) {
        for (int64_t i = 0; i < 4; ++i) {
            const float r0 = q[h * 8 + i] * q[h * 8 + i] + q[h * 8 + i + 4] * q[h * 8 + i + 4];
            const float r1 = q1[h * 8 + i] * q1[h * 8 + i] + q1[h * 8 + i + 4] * q1[h * 8 + i + 4];
            check(std::fabs(r0 - r1) < 1e-5f, "rope preserves norm");
        }
    }
    check(!lggpu_rope_f32(q1.data(), 1, 2, 8, 7, 10000.0f), "rope odd dim rejected");

    // Conv2d (1x1x3x3 with 3x3 all-ones kernel, pad=1, stride=1, bias=2)
    std::vector<float> cin(9), cw(9, 1.0f), cout(9, 0.0f);
    for (int i = 0; i < 9; ++i) cin[i] = static_cast<float>(i + 1);
    const float cb = 2.0f;
    check(
        lggpu_conv2d_f32(
            cout.data(), cin.data(), cw.data(), &cb,
            1, 1, 3, 3, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1),
        "conv2d ok");
    // Center element sums all 1..9 (=45) + bias 2 = 47
    check(std::fabs(cout[4] - 47.0f) < 1e-5f, "conv2d center value");
    // Top-left sums {1,2,4,5} (=12) + bias 2 = 14
    check(std::fabs(cout[0] - 14.0f) < 1e-5f, "conv2d corner value");
    check(
        !lggpu_conv2d_f32(
            cout.data(), cin.data(), cw.data(), nullptr,
            1, 3, 3, 3, 2, 3, 3, 1, 1, 1, 1, 1, 1, 2),
        "conv2d rejects bad groups");

    // MaxPool2d (1x1x4x4 -> 1x1x2x2, 2x2 stride 2, including all-negative window)
    const std::vector<float> pin = {
        -5.0f, -2.0f, 1.0f, 3.0f,
        -8.0f, -3.0f, 0.0f, 2.0f,
        4.0f, 1.0f, 7.0f, 6.0f,
        -1.0f, 2.0f, 5.0f, 8.0f};
    std::vector<float> pout(4, 0.0f);
    check(lggpu_maxpool2d_f32(pout.data(), pin.data(), 1, 1, 4, 4, 2, 2, 2, 2, 0, 0), "maxpool2d ok");
    check(
        pout[0] == -2.0f && pout[1] == 3.0f && pout[2] == 4.0f && pout[3] == 8.0f,
        "maxpool2d values (incl. all-negative)");

    std::vector<float> apout(4, 0.0f);
    check(lggpu_avgpool2d_f32(apout.data(), pin.data(), 1, 1, 4, 4, 2, 2, 2, 2, 0, 0), "avgpool2d ok");
    check(
        std::fabs(apout[0] - (-4.5f)) < 1e-5f && std::fabs(apout[1] - 1.5f) < 1e-5f &&
            std::fabs(apout[2] - 1.5f) < 1e-5f && std::fabs(apout[3] - 6.5f) < 1e-5f,
        "avgpool2d values");

    // BatchNorm2d (1x2x2x3)
    const std::vector<float> bn_in = {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
        -2.0f, 0.0f, 2.0f, 4.0f, 6.0f, 8.0f};
    const std::vector<float> bn_mean = {3.5f, 3.0f};
    const std::vector<float> bn_var = {2.25f, 4.0f};
    const std::vector<float> bn_gamma = {2.0f, 0.5f};
    const std::vector<float> bn_beta = {1.0f, -1.0f};
    std::vector<float> bn_out(bn_in.size(), 0.0f);
    check(
        lggpu_batchnorm2d_f32(
            bn_out.data(), bn_in.data(), bn_mean.data(), bn_var.data(),
            bn_gamma.data(), bn_beta.data(), 1, 2, 2, 3, 1e-5f),
        "batchnorm2d ok");
    for (int ch = 0; ch < 2; ++ch) {
        const float inv = 1.0f / std::sqrt(bn_var[ch] + 1e-5f);
        for (int j = 0; j < 6; ++j) {
            const float ref =
                (bn_in[ch * 6 + j] - bn_mean[ch]) * inv * bn_gamma[ch] + bn_beta[ch];
            check(std::fabs(bn_out[ch * 6 + j] - ref) < 1e-5f, "batchnorm2d val");
        }
    }
}

void test_jit_cache_and_mock() {
    const uint64_t k0 = lggpu_rt_jit_cache_key("kernel a(){}", "a", "", 5);
    const uint64_t k1 = lggpu_rt_jit_cache_key("kernel a(){}", "a", "", 5);
    const uint64_t k2 = lggpu_rt_jit_cache_key("kernel a(){}", "a", "-D X=1", 5);
    const uint64_t k3 = lggpu_rt_jit_cache_key("kernel a(){}", "a", "", 6);
    check(k0 == k1, "jit cache key deterministic");
    check(k0 != k2, "jit cache key tracks options");
    check(k0 != k3, "jit cache key tracks abi");

    setenv("LGGPU_JIT_COMPILER", "", 1);
    check(!lggpu_rt_jit_available(), "jit unavailable when empty");

    char dir_tmpl[] = "/tmp/lggpu_jit_test_XXXXXX";
    char* dir = ::mkdtemp(dir_tmpl);
    check(dir != nullptr, "mkdtemp ok");
    if (!dir) return;

    char path_buf[512] = {};
    char err_buf[256] = {};
    size_t sz = 0;
    check(
        !lggpu_rt_jit_compile_opencl(
            "src", "kern", "", 5, dir, path_buf, sizeof(path_buf), &sz, err_buf, sizeof(err_buf)),
        "jit fails cleanly when compiler unset");
    check(err_buf[0] != '\0', "jit error message non-empty");

    // Mock compiler that writes a valid magic + 64 bytes to stdout
    const std::string mock = std::string(dir) + "/mock_cc.py";
    FILE* mf = std::fopen(mock.c_str(), "wb");
    check(mf != nullptr, "create mock compiler");
    if (mf) {
        std::fputs(
            "#!/usr/bin/env python3\n"
            "import struct, sys\n"
            "_ = sys.stdin.read()\n"
            "sys.stdout.buffer.write(struct.pack('<I', 0x4c47434c) + b'\\x00' * 92)\n",
            mf);
        std::fclose(mf);
        ::chmod(mock.c_str(), 0755);
    }

    setenv("LGGPU_JIT_COMPILER", mock.c_str(), 1);
    check(lggpu_rt_jit_available(), "jit available with mock compiler");
    check(
        lggpu_rt_jit_compile_opencl(
            "__kernel void k(__global float* x){}", "k", "", 5,
            dir, path_buf, sizeof(path_buf), &sz, err_buf, sizeof(err_buf)),
        "jit compile via mock succeeds");
    check(sz == 96, "jit output size matches mock");

    // Concurrent compile of a fresh key by 4 threads (verifies g_jit_mu serialization)
    std::atomic<int> conc_ok{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&]() {
            char tpath[512] = {};
            char terr[256] = {};
            size_t tsz = 0;
            if (lggpu_rt_jit_compile_opencl(
                    "__kernel void k2(__global float* y){}", "k2", "", 5,
                    dir, tpath, sizeof(tpath), &tsz, terr, sizeof(terr)) &&
                tsz == 96) {
                conc_ok.fetch_add(1);
            }
        });
    }
    for (auto& th : threads) th.join();
    check(conc_ok.load() == 4, "jit 4-thread concurrent compile ok");

    // Second call must hit cache even after removing the mock compiler
    ::unlink(mock.c_str());
    check(
        lggpu_rt_jit_compile_opencl(
            "__kernel void k(__global float* x){}", "k", "", 5,
            dir, path_buf, sizeof(path_buf), &sz, err_buf, sizeof(err_buf)),
        "jit second call hits disk cache");
    check(sz == 96, "jit cache size matches");

    char k2_path[512] = {};
    const uint64_t k2_key =
        lggpu_rt_jit_cache_key("__kernel void k2(__global float* y){}", "k2", "", 5);
    std::snprintf(k2_path, sizeof(k2_path), "%s/%016llx.lgb", dir,
                  static_cast<unsigned long long>(k2_key));
    ::unlink(k2_path);
    ::unlink(path_buf);
    ::rmdir(dir);
    unsetenv("LGGPU_JIT_COMPILER");
}

} // namespace

int main() {
    test_math_ops();
    test_jit_cache_and_mock();
    {
        const float table[12] = {0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23};
        const int32_t ids[3] = {2, 0, 1};
        float out[12]{};
        check(lggpu_embedding_f32(out, table, ids, 3, 3, 4), "embedding ok");
        check(out[0] == 20.0f && out[4] == 0.0f && out[8] == 10.0f, "embedding vals");
        const int32_t bad_id[1] = {3};
        check(!lggpu_embedding_f32(out, table, bad_id, 1, 3, 4), "embedding oob rejected");

        const float gate[3] = {0.0f, 1.0f, -1.0f};
        const float up[3] = {2.0f, 3.0f, 4.0f};
        float gg[3]{};
        check(lggpu_geglu_f32(gg, gate, up, 3), "geglu ok");
        check(std::abs(gg[0]) < 1e-6f && gg[1] > 2.5f && gg[2] < -0.6f, "geglu vals");
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "math_jit_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("math_jit_test: PASS\n");
    return 0;
}
