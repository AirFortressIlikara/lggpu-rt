/* SPDX-License-Identifier: MIT */
/* Unit test for shared host quant/pack/dequant/nchw primitives in lggpu_rt_pack.h.
 * Exercises portable scalar + OpenMP behavior on x86_64 host as well as LSX on LoongArch64
 * (only compiled with -mlsx when targeting LoongArch64; on x86_64 host we skip or keep portable). */
#include "lggpu_rt_pack.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, what)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", what, __LINE__);   \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

void test_quant_and_dequant() {
    const float x[16] = {
        1.0f, -2.0f, 0.5f, 4.0f, -4.0f, 0.0f, 3.0f, -1.5f,
        2.0f, -3.5f, 1.25f, -0.75f, 3.25f, -2.5f, 0.25f, -3.0f};
    int8_t q[16]{};
    float a_sc = 0.0f;
    lggpu_quant_rowwise_f32_i8(x, q, &a_sc, 1, 16);
    CHECK(std::fabs(a_sc - (4.0f / 127.0f)) < 1e-6f, "quant scale");
    CHECK(q[3] == 127 && q[4] == -127, "quant +/- max");

    const float w_sc[4] = {1.0f, 2.0f, 0.5f, -1.0f};
    const int32_t acc[4] = {10, -20, 40, 8};
    float out[4]{};
    lggpu_dequant_c_i32_f32_acc(acc, 4, &a_sc, w_sc, out, 1, 4, 0, 4, 0);
    for (int i = 0; i < 4; ++i) {
        const float want = static_cast<float>(acc[i]) * a_sc * w_sc[i];
        CHECK(std::fabs(out[i] - want) < 1e-5f, "dequant acc=0");
    }
    lggpu_dequant_c_i32_f32_acc(acc, 4, &a_sc, w_sc, out, 1, 4, 0, 4, 1);
    for (int i = 0; i < 4; ++i) {
        const float want = 2.0f * static_cast<float>(acc[i]) * a_sc * w_sc[i];
        CHECK(std::fabs(out[i] - want) < 1e-5f, "dequant acc=1");
    }
}

void test_pack_b_and_gemv_u4() {
    std::vector<int8_t> w_nk(32 * 32, 0);
    for (int col = 0; col < 32; ++col) {
        for (int row = 0; row < 32; ++row) {
            w_nk[col * 32 + row] = static_cast<int8_t>((col + row) % 7 - 3);
        }
    }
    std::vector<uint8_t> u4_packed(32 * 32);
    lggpu_pack_gemv_i8_u4(w_nk.data(), 32, 32, 32, 32, u4_packed.data());
    std::vector<int8_t> roundtrip(32 * 32, 0);
    lggpu_unpack_gemv_i8_u4(u4_packed.data(), 32, 32, roundtrip.data());
    CHECK(roundtrip == w_nk, "pack/unpack gemv_i8_u4 roundtrip");

    std::vector<int32_t> packed_b_nk(2 * 128, -1);
    std::vector<int32_t> packed_b_kn(2 * 128, -1);
    lggpu_pack_b_nk_i8(w_nk.data(), 0, 32, 32, 32, 0, 32, 2, packed_b_nk.data());
    std::vector<int8_t> w_kn(32 * 32);
    for (int r = 0; r < 32; ++r) {
        for (int c = 0; c < 32; ++c) {
            w_kn[r * 32 + c] = w_nk[c * 32 + r];
        }
    }
    lggpu_pack_b_kn_i8(w_kn.data(), 0, 32, 32, 32, 0, 32, 2, packed_b_kn.data());
    CHECK(packed_b_nk == packed_b_kn, "pack_b_nk_i8 == pack_b_kn_i8 on transpose");

    std::vector<int8_t> a_mk(32 * 32, 0);
    for (int r = 0; r < 32; ++r) {
        for (int c = 0; c < 32; ++c) {
            a_mk[r * 32 + c] = static_cast<int8_t>((r * 3 + c) % 11 - 5);
        }
    }
    std::vector<int32_t> packed_a(2 * 128, -1);
    lggpu_pack_a_i8(a_mk.data(), 32, 32, 32, 0, 32, 2, packed_a.data());
    /* Transpose property: pack_a(A) == pack_b_nk(A_T) when A is MxK and W is NxK with M=N=32 */
    std::vector<int32_t> packed_b_of_a(2 * 128, -1);
    lggpu_pack_b_nk_i8(a_mk.data(), 0, 32, 32, 32, 0, 32, 2, packed_b_of_a.data());
    CHECK(packed_a == packed_b_of_a, "pack_a_i8 matches pack_b_nk_i8 on transpose-4x16");

    std::vector<uint8_t> q4_in(32 * 16);
    for (size_t i = 0; i < q4_in.size(); ++i) q4_in[i] = static_cast<uint8_t>((i * 29 + 7) & 0xffu);
    std::vector<float> q4_sc(32, 0.25f);
    std::vector<uint8_t> q4_packed(32 * 16, 0);
    std::vector<float> q4_sc_out(32, 0.0f);
    lggpu_pack_gemv_i4_q4(q4_in.data(), q4_sc.data(), 32, 32, 32, 32, q4_packed.data(), q4_sc_out.data());
    CHECK(q4_packed[0] == static_cast<uint8_t>(q4_in[0] ^ 0x88u) &&
          q4_packed[16 * 32 - 1] == static_cast<uint8_t>(q4_in[16 * 32 - 1] ^ 0x88u),
          "pack_gemv_i4_q4 xor 0x88");
}

void test_nchw_and_w4_helpers() {
    /* Verify W4 column dequant + col_to_nchw_bias + dequant_c_to_nchw + f32_to_nchw */
    const uint8_t wp[2] = {0x31u, 0xf2u};  // row0: [1, 3], row1: [2, -1]
    const float sp[2] = {0.5f, 2.0f};
    float col_out[2]{};
    lggpu_w4_column_f32(wp, sp, 2, 2, 2, 1, col_out);
    CHECK(std::fabs(col_out[0] - 1.5f) < 1e-6f, "w4_column row0");
    CHECK(std::fabs(col_out[1] - (-2.0f)) < 1e-6f, "w4_column row1");

    const float gemm_in[2 * 3] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float bias[3] = {0.5f, -0.5f, 1.0f};
    float nchw_bias[3 * 2]{};
    float nchw_plain[3 * 2]{};
    lggpu_col_to_nchw_bias_f32(gemm_in, bias, nchw_bias, 3, 2, 0, 2);
    lggpu_f32_to_nchw_f32(gemm_in, nchw_plain, 3, 3, 2, 0, 2);
    CHECK(std::fabs(nchw_bias[0] - 1.5f) < 1e-6f && std::fabs(nchw_bias[1] - 4.5f) < 1e-6f, "col_to_nchw_bias");
    CHECK(std::fabs(nchw_plain[2] - 2.0f) < 1e-6f && std::fabs(nchw_plain[5] - 6.0f) < 1e-6f, "f32_to_nchw");

    const int32_t c_dev[2 * 3] = {2, 4, 6, 8, 10, 12};
    const float a_sc[2] = {0.5f, 1.0f};
    const float w_sc[3] = {1.0f, 0.5f, 0.25f};
    float nchw_q[3 * 2]{};
    lggpu_dequant_c_i32_to_nchw_bias_f32(
        nullptr, c_dev, 3, a_sc, w_sc, bias, nchw_q, 3, 2, 0, 2, 0);
    CHECK(std::fabs(nchw_q[0] - 1.5f) < 1e-6f && std::fabs(nchw_q[1] - 8.5f) < 1e-6f, "dequant_c_to_nchw");
}

} // namespace

int main(void) {
    test_quant_and_dequant();
    test_pack_b_and_gemv_u4();
    test_nchw_and_w4_helpers();
    if (g_failures != 0) {
        std::fprintf(stderr, "pack_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("pack_test: PASS\n");
    return 0;
}
