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

void test_ort_and_gemv_pack_extensions() {
    /* 1. pack_a_i8_range & pack_b_kn_i8_range match full pack_a_i8 / pack_b_kn_i8 */
    std::vector<int8_t> a_mk(64 * 32, 0);
    std::vector<int8_t> b_kn(32 * 64, 0);
    for (int r = 0; r < 64; ++r) {
        for (int c = 0; c < 32; ++c) {
            a_mk[r * 32 + c] = static_cast<int8_t>((r * 7 + c * 3) % 23 - 11);
        }
    }
    for (int r = 0; r < 32; ++r) {
        for (int c = 0; c < 64; ++c) {
            b_kn[r * 64 + c] = static_cast<int8_t>((r * 5 + c * 11) % 19 - 9);
        }
    }
    std::vector<int32_t> a_full(2 * 2 * 128, -1), a_rng(2 * 2 * 128, -1);
    lggpu_pack_a_i8(a_mk.data(), 64, 64, 32, 0, 32, 2, a_full.data());
    lggpu_pack_a_i8_range(a_mk.data(), 32, 2, 0, 2, 0, 2, a_rng.data());
    CHECK(a_full == a_rng, "pack_a_i8_range matches pack_a_i8");

    std::vector<int32_t> b_full(2 * 2 * 128, -1), b_rng(2 * 2 * 128, -1);
    lggpu_pack_b_kn_i8(b_kn.data(), 0, 64, 64, 64, 0, 32, 2, b_full.data());
    lggpu_pack_b_kn_i8_range(b_kn.data(), 64, 2, 0, 2, 0, 2, b_rng.data());
    CHECK(b_full == b_rng, "pack_b_kn_i8_range matches pack_b_kn_i8");

    /* 2. lggpu_pack_gemv_i8 / lggpu_unpack_gemv_i8 roundtrip (no xor) */
    std::vector<int8_t> w_nk(32 * 32, 0);
    for (int i = 0; i < 32 * 32; ++i) w_nk[i] = static_cast<int8_t>((i * 13 + 5) % 29 - 14);
    std::vector<uint8_t> gemv_p(32 * 32, 0);
    std::vector<int8_t> gemv_u(32 * 32, 0);
    lggpu_pack_gemv_i8(w_nk.data(), 32, 32, 32, 32, gemv_p.data());
    lggpu_unpack_gemv_i8(gemv_p.data(), 32, 32, gemv_u.data());
    CHECK(gemv_u == w_nk, "pack/unpack gemv_i8 roundtrip");

    /* 3. lggpu_pack_gemv_kn_i8 (exact K*N + padded chunk + flip_sign against scalar ref) */
    const int64_t k_kn = 35, pad_blocks = 2, n_kn = 20, layout_n = 16;
    std::vector<int8_t> w_kn(k_kn * n_kn);
    for (int64_t r = 0; r < k_kn; ++r) {
        for (int64_t c = 0; c < n_kn; ++c) {
            w_kn[r * n_kn + c] = static_cast<int8_t>((r * 17 + c * 9) % 127 - 63);
        }
    }
    const int64_t n_chunks = (n_kn + layout_n - 1) / layout_n;
    const size_t chunk_words = static_cast<size_t>(pad_blocks) * 2u * static_cast<size_t>(layout_n) * 4u;
    std::vector<int32_t> kn_got(n_chunks * chunk_words, -1);
    std::vector<int32_t> kn_ref(n_chunks * chunk_words, 0);
    lggpu_pack_gemv_kn_i8(w_kn.data(), n_kn, layout_n, k_kn, pad_blocks, 1, kn_got.data());
    for (int64_t kb = 0; kb < pad_blocks; ++kb) {
        for (int64_t h = 0; h < 2; ++h) {
            const int64_t base = kb * 32 + h * 16;
            for (int64_t col = 0; col < n_kn; ++col) {
                const int64_t c = col / layout_n;
                const int64_t jc = col % layout_n;
                int32_t* out = kn_ref.data() + static_cast<size_t>(c) * chunk_words +
                    static_cast<size_t>(kb * 2 + h) * static_cast<size_t>(layout_n) * 4u +
                    static_cast<size_t>(jc) * 4u;
                for (int q = 0; q < 4; ++q) {
                    uint32_t word = 0;
                    for (int rr = 0; rr < 4; ++rr) {
                        const int64_t row = base + q * 4 + rr;
                        const uint8_t b = (row < k_kn)
                            ? static_cast<uint8_t>(static_cast<uint8_t>(w_kn[row * n_kn + col]) ^ 0x80u)
                            : 0u;
                        word |= static_cast<uint32_t>(b) << (rr * 8);
                    }
                    out[q] = static_cast<int32_t>(word);
                }
            }
        }
    }
    CHECK(kn_got == kn_ref, "pack_gemv_kn_i8 matches scalar ref with padding and flip_sign");

    /* 4. lggpu_pack_nbits_chunk (3-bit cross-byte zp + tail zeroing) & lggpu_dequant_nbits_f32 */
    const int n_nb = 2, blocks_nb = 2, chunk_nb = 3, bits_zp = 3;
    std::vector<uint8_t> w_nb(n_nb * blocks_nb * (32 * bits_zp / 8), 0x5au);
    std::vector<float> s_nb = {0.5f, 1.5f, 2.0f, 0.25f};
    std::vector<uint8_t> zp_packed = {0x1au, 0x2du}; // col0 bits [0..2]=2, [3..5]=3; col1 bits [0..2]=5, [3..5]=5
    std::vector<uint8_t> w_pl(blocks_nb * chunk_nb * (32 * bits_zp / 8), 0xffu);
    std::vector<float> s_pl(blocks_nb * chunk_nb, -1.0f);
    std::vector<uint8_t> z_pl(blocks_nb * chunk_nb, 0xffu);
    lggpu_pack_nbits_chunk(
        w_nb.data(), s_nb.data(), zp_packed.data(), 1, bits_zp,
        blocks_nb, chunk_nb, n_nb, 0, w_pl.data(), s_pl.data(), z_pl.data());
    CHECK(z_pl[0] == 2u && z_pl[chunk_nb + 0] == 3u && z_pl[chunk_nb + 1] == 5u,
          "pack_nbits_chunk 3-bit zp extraction");
    CHECK(z_pl[2] == 0u && s_pl[2] == 0.0f && w_pl[2 * 12] == 0u,
          "pack_nbits_chunk tail col zeroing");

    const uint8_t dq_w[1] = {0x73u}; // v0=3, v1=7
    const float dq_s[1] = {0.25f};
    const uint8_t dq_z[1] = {5u};
    float dq_out[2]{};
    lggpu_dequant_nbits_f32(dq_w, dq_s, dq_z, 1, 1, 4, 2, dq_out);
    CHECK(std::fabs(dq_out[0] - (-0.5f)) < 1e-6f && std::fabs(dq_out[1] - 0.5f) < 1e-6f,
          "dequant_nbits_f32");

    const uint8_t dqs_w[4] = {0x00u, 0x00u, 0x73u, 0x95u}; // col0 dummy; col1 kb0=(3,7), kb1=(5,9)
    const float dqs_s[4] = {1.0f, 1.0f, 0.5f, 0.25f};
    const uint8_t dqs_zp[2] = {0x00u, 0x84u}; // col1 4-bit packed: kb0=4, kb1=8
    float dqs_out[4]{};
    lggpu_dequant_nbits_strip_f32(dqs_w, dqs_s, dqs_zp, 1, 2, 4, 2, 1, 1, dqs_out);
    CHECK(std::fabs(dqs_out[0] - (-0.5f)) < 1e-6f && std::fabs(dqs_out[1] - 1.5f) < 1e-6f &&
              std::fabs(dqs_out[2] - (-0.75f)) < 1e-6f && std::fabs(dqs_out[3] - 0.25f) < 1e-6f,
          "dequant_nbits_strip_f32 packed zp + col0");

    // Verify 4-bit block_size=32 fast LSX/byte-pair path matches scalar formula.
    std::vector<uint8_t> dqs32_w(2 * 16);
    for (size_t i = 0; i < dqs32_w.size(); ++i) dqs32_w[i] = static_cast<uint8_t>((i * 53 + 7) & 0xffu);
    const float dqs32_s[2] = {0.25f, 0.5f};
    const uint8_t dqs32_zp[2] = {6u, 9u};
    std::vector<float> dqs32_out(32 * 2, 0.0f);
    lggpu_dequant_nbits_strip_f32(dqs32_w.data(), dqs32_s, dqs32_zp, 0, 1, 4, 32, 0, 2, dqs32_out.data());
    bool dqs32_ok = true;
    for (int col = 0; col < 2; ++col) {
        for (int v = 0; v < 32; ++v) {
            const uint8_t b = dqs32_w[col * 16 + (v >> 1)];
            const int q = (v & 1) ? (b >> 4) : (b & 0xf);
            const float expect = (static_cast<float>(q) - static_cast<float>(dqs32_zp[col])) * dqs32_s[col];
            if (std::fabs(dqs32_out[v * 2 + col] - expect) > 1e-6f) dqs32_ok = false;
        }
    }
    CHECK(dqs32_ok, "dequant_nbits_strip_f32 block_size=32 fast path");

    /* 5. lggpu_unpack_gemv_i4_q4 & lggpu_unpack_gemv_scales_f32 roundtrip (k=128, n=4) */
    std::vector<uint8_t> i4_orig(4 * 64);
    for (size_t i = 0; i < i4_orig.size(); ++i) i4_orig[i] = static_cast<uint8_t>((i * 41 + 3) & 0xffu);
    std::vector<float> sc_orig = {0.5f, 1.25f, 2.5f, 0.75f};
    std::vector<uint8_t> i4_pk(4 * 64, 0);
    std::vector<float> sc_pk(4, 0.0f);
    lggpu_pack_gemv_i4_q4(i4_orig.data(), sc_orig.data(), 4, 4, 128, 128, i4_pk.data(), sc_pk.data());
    std::vector<uint8_t> i4_rt(4 * 64, 0);
    std::vector<float> sc_rt(4, 0.0f);
    lggpu_unpack_gemv_i4_q4(i4_pk.data(), 4, 128, i4_rt.data());
    lggpu_unpack_gemv_scales_f32(sc_pk.data(), 4, 1, sc_rt.data());
    CHECK(i4_rt == i4_orig && sc_rt == sc_orig, "pack/unpack gemv_i4_q4 + scales roundtrip");

    /* 6. lggpu_quant_nbits_a_i32 exact parity with scalar round-half-away-from-zero */
    float nbits_a[64];
    for (int i = 0; i < 32; ++i) nbits_a[i] = static_cast<float>((i - 16) * 0.375f);
    for (int i = 0; i < 32; ++i) nbits_a[32 + i] = 0.0f;
    nbits_a[32 + 5] = 0.5f;
    nbits_a[32 + 6] = -0.5f;
    int32_t a32[64]{};
    float q_sc[2]{}, q_sum[2]{};
    uint8_t dp4a_bytes[64]{};
    lggpu_quant_nbits_a_i32(nbits_a, 2, a32, q_sc, q_sum, 1, dp4a_bytes);
    bool nbits_ok = true;
    for (int kb = 0; kb < 2; ++kb) {
        const float* row = nbits_a + kb * 32;
        float mx = 0.0f;
        for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(row[i]));
        const float exp_sc = mx > 0.0f ? mx / 127.0f : 1.0f;
        const float inv = mx > 0.0f ? 127.0f / mx : 1.0f;
        int exp_sum = 0;
        for (int i = 0; i < 32; ++i) {
            const float t = row[i] * inv;
            const int q = std::max(-127, std::min(127, static_cast<int>(t + (t >= 0.0f ? 0.5f : -0.5f))));
            if (a32[kb * 32 + i] != q) nbits_ok = false;
            exp_sum += q;
        }
        if (std::fabs(q_sc[kb] - exp_sc) > 1e-7f || std::fabs(q_sum[kb] - static_cast<float>(exp_sum)) > 1e-5f) {
            nbits_ok = false;
        }
    }
    CHECK(nbits_ok && dp4a_bytes[4] == static_cast<uint8_t>(static_cast<int8_t>(a32[1])),
          "quant_nbits_a_i32 + dp4a layout");

    /* 7. lggpu_writeback_fgemm32_tile accumulate + bias */
    const float wb_src[2 * 8] = {1.f, 2.f, 3.f, 4.f, 5.f,  9.f, 9.f, 9.f,
                                 6.f, 7.f, 8.f, 9.f, 10.f, 9.f, 9.f, 9.f};
    const float wb_bias[5] = {0.5f, -1.f, 2.f, 0.f, 1.5f};
    float wb_dst[2 * 6] = {10.f, 20.f, 30.f, 40.f, 50.f, 99.f,
                           1.f,  2.f,  3.f,  4.f,  5.f,  88.f};
    lggpu_writeback_fgemm32_tile(wb_src, 2, 5, 8, wb_dst, 6, 1, wb_bias);
    CHECK(std::fabs(wb_dst[0] - 11.5f) < 1e-6f && std::fabs(wb_dst[4] - 56.5f) < 1e-6f &&
              wb_dst[5] == 99.f && std::fabs(wb_dst[6 + 4] - 16.5f) < 1e-6f && wb_dst[6 + 5] == 88.f,
          "writeback_fgemm32_tile accumulate+bias");

    /* 8. lggpu_xor_u8_to_i8, lggpu_col_sum_i8, and lggpu_add_i32_zp_bias_row */
    const size_t xlen = 37;
    std::vector<uint8_t> xu8(xlen);
    std::vector<int8_t> xi8(xlen, 0);
    for (size_t i = 0; i < xlen; ++i) xu8[i] = static_cast<uint8_t>((i * 29 + 7) & 0xffu);
    lggpu_xor_u8_to_i8(xu8.data(), xlen, xi8.data());
    bool xor_ok = true;
    for (size_t i = 0; i < xlen; ++i) {
        if (xi8[i] != static_cast<int8_t>(xu8[i] ^ 0x80u)) xor_ok = false;
    }
    CHECK(xor_ok, "xor_u8_to_i8 exact parity");

    const int cs_k = 7, cs_n = 21;
    std::vector<int8_t> cs_b(static_cast<size_t>(cs_k) * cs_n);
    for (size_t i = 0; i < cs_b.size(); ++i) cs_b[i] = static_cast<int8_t>(((i * 37 + 11) % 255) - 127);
    std::vector<int64_t> cs_got(cs_n, 123);
    lggpu_col_sum_i8(cs_b.data(), cs_k, cs_n, cs_got.data());
    bool cs_ok = true;
    for (int j = 0; j < cs_n; ++j) {
        int64_t ref_s = 0;
        for (int t = 0; t < cs_k; ++t) ref_s += cs_b[static_cast<size_t>(t) * cs_n + j];
        if (cs_got[j] != ref_s) cs_ok = false;
    }
    CHECK(cs_ok, "col_sum_i8 exact parity");

    std::vector<int32_t> y_zp(cs_n);
    std::vector<int32_t> y_ref(cs_n);
    for (int j = 0; j < cs_n; ++j) {
        y_zp[j] = (j - 10) * 1000;
        y_ref[j] = y_zp[j] + static_cast<int32_t>(-int64_t{-3} * cs_got[j] + 777) + (-19);
    }
    lggpu_add_i32_zp_bias_row(y_zp.data(), cs_got.data(), cs_n, -3, 777, -19);
    CHECK(y_zp == y_ref, "add_i32_zp_bias_row exact parity");
}

} // namespace

int main(void) {
    test_quant_and_dequant();
    test_pack_b_and_gemv_u4();
    test_nchw_and_w4_helpers();
    test_ort_and_gemv_pack_extensions();
    if (g_failures != 0) {
        std::fprintf(stderr, "pack_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("pack_test: PASS\n");
    return 0;
}
