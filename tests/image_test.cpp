/* SPDX-License-Identifier: MIT */
/* Host unit tests for lggpu_rt_image parsing, FNV-1a, slot patching and geom. */

#include "lggpu_rt_image.h"

#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <vector>

namespace {

int test_parse_and_args() {
    std::vector<uint32_t> img(14 + 4 * 2 + 8, 0);
    img[0] = LGGPU_RT_LGB_MAGIC_VAL;
    img[1] = 5u;
    img[2] = static_cast<uint32_t>(img.size() * 4u);
    img[3] = 32u;
    img[4] = 2u;
    img[5] = 0u;
    img[6] = 116u;
    img[7] = 64u;
    img[8] = 24u;
    img[11] = 24u;
    /* arg 0: ptr @ 0 */
    img[14] = 1u; img[15] = 8u; img[16] = 0u;
    /* arg 1: scalar @ 8 */
    img[18] = 0u; img[19] = 4u; img[20] = 8u;

    lggpu_rt_image_header hdr{};
    if (!lggpu_rt_image_parse_abi(img.data(), img.size() * 4u, 3u, 6u, true, &hdr)) {
        std::fprintf(stderr, "FAIL: valid ABI5 parse rejected\n");
        return 1;
    }
    if (hdr.code_start_word != 22u || hdr.kernarg_bytes != 116u ||
        hdr.vgpr != 64u || hdr.sgpr != 24u || hdr.code_bytes != 32u ||
        hdr.insn_bytes != 24u) {
        std::fprintf(stderr, "FAIL: header fields mismatch\n");
        return 1;
    }
    lggpu_rt_arg_desc a0{}, a1{};
    if (!lggpu_rt_image_arg(img.data(), &hdr, 0, &a0) ||
        !lggpu_rt_image_arg(img.data(), &hdr, 1, &a1) ||
        lggpu_rt_image_arg(img.data(), &hdr, 2, &a1)) {
        std::fprintf(stderr, "FAIL: arg lookup mismatch\n");
        return 1;
    }
    if (a0.kind != 1u || a0.size != 8u || a0.off != 0u ||
        a1.kind != 0u || a1.size != 4u || a1.off != 8u) {
        std::fprintf(stderr, "FAIL: arg values mismatch\n");
        return 1;
    }
    /* Corrupt magic & truncated code */
    img[0] = 0x12345678u;
    if (lggpu_rt_image_parse(img.data(), img.size() * 4u, &hdr)) {
        std::fprintf(stderr, "FAIL: bad magic accepted\n");
        return 1;
    }
    img[0] = LGGPU_RT_LGB_MAGIC_VAL;
    img[3] = 64u;
    if (lggpu_rt_image_parse_abi(img.data(), img.size() * 4u, 3u, 6u, true, &hdr)) {
        std::fprintf(stderr, "FAIL: truncated code accepted\n");
        return 1;
    }
    return 0;
}

int test_patch_slot_and_fnv() {
    uint32_t code[6] = {
        0x10800u, 0x50680100u, /* patchable slot-0 load */
        0x10920u, 0x50680200u, /* outside 0x10800..0x10900 for arg_count>8 */
        0x10810u, 0x12340000u, /* non-matching opcode */
    };
    lggpu_rt_image_patch_slot_karg(code, 6u, 12u, 0x702000000ull);
    if (code[0] != 0x02000800u || code[2] != 0x10920u || code[4] != 0x10810u) {
        std::fprintf(stderr, "FAIL: slot karg patch mismatch (%x %x %x)\n",
                     code[0], code[2], code[4]);
        return 1;
    }
    const char sample[] = "lgcl-test";
    const uint64_t h1 = lggpu_rt_image_fnv1a64(sample, sizeof(sample) - 1);
    const uint64_t h2 = lggpu_rt_image_fnv1a64(sample, sizeof(sample) - 1);
    if (h1 == 0 || h1 != h2) {
        std::fprintf(stderr, "FAIL: fnv1a mismatch\n");
        return 1;
    }
    return 0;
}

int test_geom_and_record() {
    lggpu_rt_geom g{};
    if (!lggpu_rt_gemm32_geom(1024, 1792, 1024, &g)) {
        std::fprintf(stderr, "FAIL: 1024x1792x1024 geom rejected\n");
        return 1;
    }
    if (g.rows_real != 16u || g.cols != 16u || g.blocks != 256u ||
        g.waves != 16u || g.groups != 16u || g.items != 8192u ||
        g.grid != 512u || g.wg != 32u) {
        std::fprintf(stderr, "FAIL: 1024^3 geom fields wrong\n");
        return 1;
    }
    if (lggpu_rt_gemm32_geom(100, 16, 64, &g)) {
        std::fprintf(stderr, "FAIL: unaligned M accepted\n");
        return 1;
    }
    const char* why = nullptr;
    if (lggpu_rt_geom_for_rect(512, 17, 512, 64u, 64u, 16u, 2048u, &g, &why) ||
        why == nullptr) {
        std::fprintf(stderr, "FAIL: unaligned K accepted or missing reason\n");
        return 1;
    }
    uint8_t karg[124];
    std::memset(karg, 0xAA, sizeof(karg));
    lggpu_rt_write_geom_record(karg, 16u, g.items, g.groups, 32u);
    for (size_t i = 0; i < 16; ++i) {
        if (karg[i] != 0xAA) {
            std::fprintf(stderr, "FAIL: geom record wrote before rec_off\n");
            return 1;
        }
    }
    for (size_t i = 16; i < 16 + 48; ++i) {
        if (karg[i] != 0) {
            std::fprintf(stderr, "FAIL: geom record leading 48 bytes not zeroed\n");
            return 1;
        }
    }
    for (size_t i = 16 + 100; i < sizeof(karg); ++i) {
        if (karg[i] != 0xAA) {
            std::fprintf(stderr, "FAIL: geom record wrote past 100 bytes\n");
            return 1;
        }
    }
    uint64_t items_rd = 0;
    uint32_t groups_rd = 0, wd_rd = 0, wg_rd = 0;
    std::memcpy(&items_rd, karg + 16 + 48, 8);
    std::memcpy(&groups_rd, karg + 16 + 72, 4);
    std::memcpy(&wd_rd, karg + 16 + 84, 4);
    std::memcpy(&wg_rd, karg + 16 + 88, 4);
    if (items_rd != g.items || groups_rd != g.groups ||
        wd_rd != (1u | (g.groups << 8)) || wg_rd != 32u) {
        std::fprintf(stderr, "FAIL: geom record encoding mismatch\n");
        return 1;
    }
    return 0;
}

int test_kernarg_builder() {
    std::vector<uint32_t> img(14 + 4 * 2 + 8, 0);
    img[0] = LGGPU_RT_LGB_MAGIC_VAL;
    img[1] = 5u;
    img[2] = static_cast<uint32_t>(img.size() * 4u);
    img[3] = 32u;
    img[4] = 2u;
    img[5] = 0u;
    img[6] = 116u; /* 16 B args + 100 B ABI-5 geom */
    img[7] = 64u;
    img[8] = 24u;
    img[11] = 24u;
    img[14] = 1u; img[15] = 8u; img[16] = 0u;
    img[18] = 0u; img[19] = 4u; img[20] = 8u;

    lggpu_rt_image_header hdr{};
    if (!lggpu_rt_image_parse_abi(img.data(), img.size() * 4u, 5u, 6u, true, &hdr)) {
        std::fprintf(stderr, "FAIL: kernarg test header parse\n");
        return 1;
    }
    const uint64_t args[2] = {0x900123400ull, 0xdeadbeefu};
    std::vector<uint8_t> karg(hdr.kernarg_bytes + 16u, 0);
    if (!lggpu_rt_image_build_kernarg(
            img.data(), &hdr, args, 2u, karg.data(), karg.size(), true, 128u, 4u, 32u)) {
        std::fprintf(stderr, "FAIL: build_kernarg rejected valid args\n");
        return 1;
    }
    uint64_t ptr_rd = 0;
    uint32_t sc_rd = 0, grp_rd = 0;
    std::memcpy(&ptr_rd, karg.data() + 0u, 8);
    std::memcpy(&sc_rd, karg.data() + 8u, 4);
    std::memcpy(&grp_rd, karg.data() + 16u + 72u, 4);
    if (ptr_rd != args[0] || sc_rd != 0xdeadbeefu || grp_rd != 4u) {
        std::fprintf(stderr, "FAIL: build_kernarg encoded values wrong\n");
        return 1;
    }
    if (lggpu_rt_image_build_kernarg(
            img.data(), &hdr, args, 1u, karg.data(), karg.size(), true, 128u, 4u, 32u)) {
        std::fprintf(stderr, "FAIL: build_kernarg accepted short args array\n");
        return 1;
    }
    /* Overlapping arg (offset 20 >= rec=16) must fail ABI-5 guard. */
    img[20] = 20u;
    if (lggpu_rt_image_build_kernarg(
            img.data(), &hdr, args, 2u, karg.data(), karg.size(), true, 128u, 4u, 32u)) {
        std::fprintf(stderr, "FAIL: build_kernarg accepted arg overlapping geom100\n");
        return 1;
    }
    /* Invalid pointer size must fail. */
    img[20] = 8u;
    img[15] = 4u;
    if (lggpu_rt_image_build_kernarg(
            img.data(), &hdr, args, 2u, karg.data(), karg.size(), true, 128u, 4u, 32u)) {
        std::fprintf(stderr, "FAIL: build_kernarg accepted 4-byte pointer arg\n");
        return 1;
    }
    return 0;
}

int test_embedded_lookup() {
    static const unsigned char d0[] = {1};
    static const unsigned char d1[] = {2, 3};
    static const unsigned char d2[] = {4, 5, 6};
    const lggpu_rt_embedded_entry table[3] = {
        {"a.lgb", d0, sizeof(d0)},
        {"b.lgb", d1, sizeof(d1)},
        {"c.lgb", d2, sizeof(d2)},
    };
    const lggpu_rt_embedded_entry* e =
        lggpu_rt_find_embedded_entry(table, 3, "/tmp/dir/b.lgb");
    if (e != &table[1] || e->size != 2 || e->data != d1) {
        std::fprintf(stderr, "FAIL: find_embedded_entry path lookup\n");
        return 1;
    }
    if (lggpu_rt_find_embedded_entry(table, 3, "missing.lgb") != nullptr ||
        lggpu_rt_find_embedded_entry(table, 0, "a.lgb") != nullptr) {
        std::fprintf(stderr, "FAIL: find_embedded_entry miss/empty\n");
        return 1;
    }

    char tmp_path[128];
    std::snprintf(tmp_path, sizeof(tmp_path), "/tmp/lggpu_img_res_%d.lgb", static_cast<int>(getpid()));
    const unsigned char file_bytes[] = {9, 8, 7, 6};
    FILE* wf = std::fopen(tmp_path, "wb");
    if (!wf || std::fwrite(file_bytes, 1, sizeof(file_bytes), wf) != sizeof(file_bytes)) {
        if (wf) std::fclose(wf);
        return 1;
    }
    std::fclose(wf);

    // Rename test path into /tmp/a.lgb so basename matches table[0] ("a.lgb")!
    char alias_path[128];
    std::snprintf(alias_path, sizeof(alias_path), "/tmp/lggpu_res_dir_%d", static_cast<int>(getpid()));
    (void)alias_path;
    const lggpu_rt_embedded_entry emb_tmp[1] = {{tmp_path + 5, d0, sizeof(d0)}};
    std::vector<uint8_t> out;
    auto alloc_vec = [](void* ctx, size_t n) -> void* {
        auto* v = static_cast<std::vector<uint8_t>*>(ctx);
        v->resize(n);
        return v->data();
    };
    size_t got = 0;
    if (lggpu_rt_resolve_image(tmp_path, nullptr, emb_tmp, 1, nullptr, false, 1u << 20, alloc_vec, &out, &got) !=
            LGGPU_RT_IMAGE_SRC_EMBEDDED ||
        got != 1 || out[0] != 1) {
        std::remove(tmp_path);
        std::fprintf(stderr, "FAIL: resolve_image embedded priority\n");
        return 1;
    }
    if (lggpu_rt_resolve_image(tmp_path, nullptr, emb_tmp, 1, nullptr, true, 1u << 20, alloc_vec, &out, &got) !=
            LGGPU_RT_IMAGE_SRC_FILE ||
        got != sizeof(file_bytes) || std::memcmp(out.data(), file_bytes, sizeof(file_bytes)) != 0) {
        std::remove(tmp_path);
        std::fprintf(stderr, "FAIL: resolve_image prefer_file priority\n");
        return 1;
    }
    if (lggpu_rt_check_image_source(tmp_path, nullptr, emb_tmp, 1, nullptr, true) != LGGPU_RT_IMAGE_SRC_FILE ||
        lggpu_rt_check_image_source(tmp_path, nullptr, emb_tmp, 1, nullptr, false) != LGGPU_RT_IMAGE_SRC_EMBEDDED) {
        std::remove(tmp_path);
        std::fprintf(stderr, "FAIL: check_image_source mismatch\n");
        return 1;
    }
    std::remove(tmp_path);

    // prepare_slot_copy patches ABI 5 slot 1 and preserves slot 0.
    std::vector<uint32_t> raw(14 + 2, 0);
    raw[0] = LGGPU_RT_LGB_MAGIC_VAL;
    raw[1] = 5u;
    raw[2] = static_cast<uint32_t>(raw.size() * 4u);
    raw[3] = 8u;
    raw[6] = 112u;
    raw[11] = 8u;
    raw[14] = 0x10800u;
    raw[15] = 0x50680000u;
    lggpu_rt_image_header hdr{};
    if (!lggpu_rt_image_parse(raw.data(), raw.size() * 4u, &hdr)) return 1;
    std::vector<uint32_t> slot_copy(raw.size(), 0);
    lggpu_rt_image_prepare_slot_copy(raw.data(), raw.size() * 4u, &hdr, 1u, 0x702000000ull, slot_copy.data());
    if (slot_copy[14] != 0x02000800u) {
        std::fprintf(stderr, "FAIL: prepare_slot_copy did not patch ABI 5 slot 1 (0x%x)\n", slot_copy[14]);
        return 1;
    }

    // Typed args + ABI 4 geometry + patch records.
    std::vector<uint32_t> abi4(14 + 4 * 3 + 2 * 2 + 12, 0);
    abi4[0] = LGGPU_RT_LGB_MAGIC_VAL;
    abi4[1] = 4u;
    abi4[2] = static_cast<uint32_t>(abi4.size() * 4u);
    abi4[3] = 48u;
    abi4[4] = 3u;
    abi4[5] = 2u;
    abi4[6] = 128u;
    abi4[7] = 16u;
    abi4[8] = 16u;
    abi4[11] = 48u;
    // arg 0 ptr @ 0, arg 1 scalar @ 8, arg 2 ptr @ 16 (out-of-order relative to types)
    abi4[14] = 1u; abi4[15] = 8u; abi4[16] = 0u;
    abi4[18] = 0u; abi4[19] = 4u; abi4[20] = 8u;
    abi4[22] = 1u; abi4[23] = 8u; abi4[24] = 16u;
    // patch 0: kernarg[72] -> code[1]; patch 1: UINT32_MAX (wg) -> code[4]
    const uint32_t pbase = 14u + 4u * 3u;
    abi4[pbase + 0] = 24u + 72u;
    abi4[pbase + 1] = 1u;
    abi4[pbase + 2] = 0xffffffffu;
    abi4[pbase + 3] = 4u;
    lggpu_rt_image_header h4{};
    if (!lggpu_rt_image_parse(abi4.data(), abi4.size() * 4u, &h4)) return 1;
    const uint64_t pts[2] = {0x1122334455667788ull, 0xaabbccddeeff0011ull};
    const uint32_t scs[1] = {42u};
    std::vector<uint8_t> k4(128u, 0);
    uint32_t args_end4 = 0u;
    if (!lggpu_rt_image_fill_typed_args(abi4.data(), &h4, pts, 2u, scs, 1u, k4.data(), k4.size(), &args_end4) ||
        args_end4 != 24u || lggpu_rt_image_args_end(abi4.data(), &h4) != 24u) {
        std::fprintf(stderr, "FAIL: fill_typed_args mismatch\n");
        return 1;
    }
    uint64_t p0_rd = 0, p1_rd = 0;
    uint32_t s0_rd = 0;
    std::memcpy(&p0_rd, k4.data() + 0u, 8u);
    std::memcpy(&s0_rd, k4.data() + 8u, 4u);
    std::memcpy(&p1_rd, k4.data() + 16u, 8u);
    if (p0_rd != pts[0] || s0_rd != scs[0] || p1_rd != pts[1]) {
        std::fprintf(stderr, "FAIL: fill_typed_args values mismatch\n");
        return 1;
    }
    uint32_t code4[12]{};
    if (!lggpu_rt_image_apply_abi4_geometry(
            abi4.data(), &h4, args_end4, k4.data(), k4.size(), 1024ull, 32u, 32u, code4, 12u) ||
        code4[1] != 32u || code4[4] != 32u) {
        std::fprintf(stderr, "FAIL: apply_abi4_geometry mismatch\n");
        return 1;
    }

    uint32_t ab_code[12]{};
    const uint64_t a_va = 0x712345678ull;
    const uint64_t b_va = 0x7abcdef01ull;
    if (lggpu_rt_image_patch_ab(nullptr, sizeof(ab_code), a_va, b_va) ||
        lggpu_rt_image_patch_ab(ab_code, 32u, a_va, b_va) ||
        !lggpu_rt_image_patch_ab(ab_code, sizeof(ab_code), a_va, b_va) ||
        ab_code[2] != 0x12345678u || ab_code[4] != 0x7u ||
        ab_code[6] != 0xabcdef01u || ab_code[8] != 0x7u) {
        std::fprintf(stderr, "FAIL: patch_ab mismatch\n");
        return 1;
    }

    uint8_t sbuf[256]{};
    for (size_t i = 0; i < sizeof(sbuf); ++i) sbuf[i] = static_cast<uint8_t>(i);
    if (lggpu_rt_image_fnv1a64_sampled(sbuf, 32u, 64u) != lggpu_rt_image_fnv1a64(sbuf, 32u)) {
        std::fprintf(stderr, "FAIL: fnv1a64_sampled small span mismatch\n");
        return 1;
    }
    const uint64_t sh0 = lggpu_rt_image_fnv1a64_sampled(sbuf, sizeof(sbuf), 16u);
    sbuf[100] ^= 1u;  // strictly inside third gap between 16B windows [0..16), [64..80), [128..144), [240..256)
    const uint64_t sh1 = lggpu_rt_image_fnv1a64_sampled(sbuf, sizeof(sbuf), 16u);
    sbuf[200] ^= 1u;
    const uint64_t sh2 = lggpu_rt_image_fnv1a64_sampled(sbuf, sizeof(sbuf), 16u);
    sbuf[130] ^= 1u;  // inside window [128..144)
    const uint64_t sh3 = lggpu_rt_image_fnv1a64_sampled(sbuf, sizeof(sbuf), 16u);
    if (sh0 == 0 || sh0 != sh1 || sh1 != sh2 || sh2 == sh3) {
        std::fprintf(stderr, "FAIL: fnv1a64_sampled windowing mismatch\n");
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    if (test_parse_and_args() != 0) return 1;
    if (test_patch_slot_and_fnv() != 0) return 1;
    if (test_geom_and_record() != 0) return 1;
    if (test_kernarg_builder() != 0) return 1;
    if (test_embedded_lookup() != 0) return 1;
    std::printf("image_test: PASS\n");
    return 0;
}
