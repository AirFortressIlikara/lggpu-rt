/* SPDX-License-Identifier: MIT */
#include "blas_internal.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int g_failures = 0;

#define CHECK(cond, what)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", what, __LINE__);   \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

} // namespace

int main(void) {
    CHECK(lggpu_blas_align64(0) == 0, "align64(0)");
    CHECK(lggpu_blas_align64(1) == 64, "align64(1)");
    CHECK(lggpu_blas_align64(64) == 64, "align64(64)");
    CHECK(lggpu_blas_align64(65) == 128, "align64(65)");

    CHECK(f32_bits(lggpu_blas_fp16_to_f32(0x0000u)) == 0x00000000u, "fp16 +0");
    CHECK(f32_bits(lggpu_blas_fp16_to_f32(0x8000u)) == 0x80000000u, "fp16 -0");
    CHECK(lggpu_blas_fp16_to_f32(0x3c00u) == 1.0f, "fp16 +1.0");
    CHECK(lggpu_blas_fp16_to_f32(0xc000u) == -2.0f, "fp16 -2.0");
    CHECK(lggpu_blas_fp16_to_f32(0x0400u) == std::ldexp(1.0f, -14), "fp16 min normal");
    CHECK(lggpu_blas_fp16_to_f32(0x0001u) == std::ldexp(1.0f, -24), "fp16 min subnormal");
    CHECK(std::isinf(lggpu_blas_fp16_to_f32(0x7c00u)) && lggpu_blas_fp16_to_f32(0x7c00u) > 0.0f, "fp16 +inf");
    CHECK(std::isinf(lggpu_blas_fp16_to_f32(0xfc00u)) && lggpu_blas_fp16_to_f32(0xfc00u) < 0.0f, "fp16 -inf");
    CHECK(std::isnan(lggpu_blas_fp16_to_f32(0x7e00u)), "fp16 NaN");

    unsetenv("LGGPU_TEST_PACK_PRI");
    unsetenv("LGGPU_TEST_PACK_SEC");
    CHECK(lggpu_blas_env_pack_cap_bytes("LGGPU_TEST_PACK_PRI", "LGGPU_TEST_PACK_SEC", 16384, 512ull << 20) == (512ull << 20), "pack cap unset default");
    setenv("LGGPU_TEST_PACK_SEC", "64", 1);
    CHECK(lggpu_blas_env_pack_cap_bytes("LGGPU_TEST_PACK_PRI", "LGGPU_TEST_PACK_SEC", 16384, 512ull << 20) == (64ull << 20), "pack cap fallback");
    setenv("LGGPU_TEST_PACK_PRI", "", 1);
    CHECK(lggpu_blas_env_pack_cap_bytes("LGGPU_TEST_PACK_PRI", "LGGPU_TEST_PACK_SEC", 16384, 512ull << 20) == (64ull << 20), "pack cap empty primary uses fallback");
    setenv("LGGPU_TEST_PACK_PRI", "128", 1);
    CHECK(lggpu_blas_env_pack_cap_bytes("LGGPU_TEST_PACK_PRI", "LGGPU_TEST_PACK_SEC", 16384, 512ull << 20) == (128ull << 20), "pack cap primary beats fallback");
    setenv("LGGPU_TEST_PACK_PRI", "4", 1);
    CHECK(lggpu_blas_env_pack_cap_bytes("LGGPU_TEST_PACK_PRI", "LGGPU_TEST_PACK_SEC", 16384, 512ull << 20) == (512ull << 20), "pack cap below min uses default");
    unsetenv("LGGPU_TEST_PACK_PRI");
    unsetenv("LGGPU_TEST_PACK_SEC");

    unsetenv("LGGPU_GEMV_MAX_CL");
    CHECK(lggpu_blas_gemv_max_cl(2, true) == 2, "gemv_max_cl unset");
    setenv("LGGPU_GEMV_MAX_CL", "1", 1);
    CHECK(lggpu_blas_gemv_max_cl(4, false) == 1, "gemv_max_cl=1");
    setenv("LGGPU_GEMV_MAX_CL", "4", 1);
    CHECK(lggpu_blas_gemv_max_cl(2, true) == 4, "gemv_max_cl=4 allowed");
    CHECK(lggpu_blas_gemv_max_cl(4, false) == 4, "gemv_max_cl=4 disallowed returns default");
    setenv("LGGPU_GEMV_MAX_CL", "9", 1);
    CHECK(lggpu_blas_gemv_max_cl(2, true) == 2, "gemv_max_cl invalid");
    unsetenv("LGGPU_GEMV_MAX_CL");

    unsetenv("LGGPU_GEMV_MIN_MACS");
    CHECK(lggpu_blas_gemv_min_macs(393216ll) == 393216ll, "gemv_min_macs unset");
    setenv("LGGPU_GEMV_MIN_MACS", "1024", 1);
    CHECK(lggpu_blas_gemv_min_macs(393216ll) == 1024ll, "gemv_min_macs valid");
    setenv("LGGPU_GEMV_MIN_MACS", "-1", 1);
    CHECK(lggpu_blas_gemv_min_macs(393216ll) == 393216ll, "gemv_min_macs negative rejected");
    unsetenv("LGGPU_GEMV_MIN_MACS");

    unsetenv("LGGPU_Q_SPLIT_K");
    CHECK(lggpu_blas_q_split_k_shift(48, 6, 16384u) == 1u, "split_k heuristic on");
    CHECK(lggpu_blas_q_split_k_shift(49, 6, 16384u) == 0u, "split_k heuristic off >48 tiles");
    CHECK(lggpu_blas_q_split_k_shift(48, 5, 16384u) == 0u, "split_k heuristic off <6 sbs");
    setenv("LGGPU_Q_SPLIT_K", "4", 1);
    CHECK(lggpu_blas_q_split_k_shift(48, 6, 16384u) == 2u, "split_k=4");
    CHECK(lggpu_blas_q_split_k_shift(48, 2, 16384u) == 1u, "split_k=4 clamped by sbs=2");
    CHECK(lggpu_blas_q_split_k_shift(8000, 8, 16384u) == 1u, "split_k=4 clamped by max_tiles");
    setenv("LGGPU_Q_SPLIT_K", "2", 1);
    CHECK(lggpu_blas_q_split_k_shift(100, 8, 16384u) == 1u, "split_k=2");
    setenv("LGGPU_Q_SPLIT_K", "1", 1);
    CHECK(lggpu_blas_q_split_k_shift(48, 8, 16384u) == 0u, "split_k=1 forces 0");
    setenv("LGGPU_Q_SPLIT_K", "bad", 1);
    CHECK(lggpu_blas_q_split_k_shift(48, 8, 16384u) == 0u, "split_k invalid safely gives 0");
    unsetenv("LGGPU_Q_SPLIT_K");

    int64_t out_ktier = 0, out_npad = 0, out_waves = 0;
    int out_cl = 0;
    CHECK(!lggpu_blas_gemv_strip_geom(0, 1024, 1024, 2048, 2, &out_ktier, &out_npad, &out_cl, &out_waves),
          "strip_geom rejects n=0");
    CHECK(!lggpu_blas_gemv_strip_geom(256, 1024, 0, 2048, 2, &out_ktier, &out_npad, &out_cl, &out_waves),
          "strip_geom rejects k_tier=0");
    CHECK(lggpu_blas_gemv_strip_geom(2048, 1024, 1024, 2048, 4, &out_ktier, &out_npad, &out_cl, &out_waves) &&
          out_cl == 4 && out_npad == 2048 && out_waves == 16,
          "strip_geom cl4 at threshold=2048");
    CHECK(lggpu_blas_gemv_strip_geom(2048, 1024, 1024, 2049, 4, &out_ktier, &out_npad, &out_cl, &out_waves) &&
          out_cl == 2 && out_npad == 2048 && out_waves == 32,
          "strip_geom cl2 below threshold=2049");
    CHECK(lggpu_blas_gemv_strip_geom(4096, 1024, 1024, 2048, 2, &out_ktier, &out_npad, &out_cl, &out_waves) &&
          out_cl == 2 && out_npad == 4096 && out_waves == 64,
          "strip_geom respects cap_cl=2 when waves <= 2048");

    uint32_t cnt_buf[600];
    std::memset(cnt_buf, 0xa5, sizeof(cnt_buf));
    lggpu_blas_zero_gemv_counters(cnt_buf);
    bool cnt_ok = (cnt_buf[0] == 0xa5a5a5a5u);
    for (int l = 0; l < 32; ++l) {
        if (cnt_buf[320 + l * 8] != 0u) cnt_ok = false;
    }
    CHECK(cnt_ok, "zero_gemv_counters zeros 32 lanes without touching control words");

    unsetenv("LGGPU_GEMV_BATCH_SLOTS");
    CHECK(lggpu_blas_gemv_batch_slots(1) == 1u, "batch_slots(m=1) == 1");
    CHECK(lggpu_blas_gemv_batch_slots(4) == 4u, "batch_slots(m=4) == 4");
    CHECK(lggpu_blas_gemv_batch_slots(15) == LGGPU_RT_RING_SLOTS, "batch_slots(m=15) == 8");
    setenv("LGGPU_GEMV_BATCH_SLOTS", "2", 1);
    CHECK(lggpu_blas_gemv_batch_slots(15) == 2u, "batch_slots env=2");
    unsetenv("LGGPU_GEMV_BATCH_SLOTS");

    unsetenv("LGGPU_GEMM_SLOTS");
    CHECK(lggpu_blas_gemm_slots(4) == 4u, "gemm_slots default=4");
    setenv("LGGPU_GEMM_SLOTS", "8", 1);
    CHECK(lggpu_blas_gemm_slots(4) == 8u, "gemm_slots env=8");
    setenv("LGGPU_GEMM_SLOTS", "99", 1);
    CHECK(lggpu_blas_gemm_slots(4) == 4u, "gemm_slots out-of-range falls back to default");
    unsetenv("LGGPU_GEMM_SLOTS");

    lggpu_rt_detail::AsyncSlotTracker tracker;
    CHECK(!tracker.is_armed(0), "tracker initially unarmed");
    CHECK(!tracker.mark_armed(LGGPU_RT_RING_SLOTS), "tracker rejects out-of-range slot");
    for (unsigned s = 0; s < LGGPU_RT_RING_SLOTS; ++s) {
        CHECK(tracker.mark_armed(s), "tracker arms slot 0..7");
    }
    CHECK(!tracker.mark_armed(0), "tracker rejects already armed slot");
    tracker.mark_disarmed(1);
    tracker.mark_disarmed(0);
    unsigned popped = 99u;
    CHECK(tracker.pop_oldest_armed(&popped) && popped == 2u, "tracker pops 2 after 0,1 disarmed");
    CHECK(tracker.mark_armed(0), "tracker allows re-arming 0 after drain");
    unsigned expected_order[] = {3u, 4u, 5u, 6u, 7u, 0u};
    for (unsigned exp : expected_order) {
        CHECK(tracker.pop_oldest_armed(&popped) && popped == exp, "tracker FIFO order across wrap");
    }
    CHECK(!tracker.pop_oldest_armed(&popped), "tracker empty after draining all");

    if (g_failures != 0) {
        std::fprintf(stderr, "blas_internal_test: %d failures\n", g_failures);
        return 1;
    }
    std::printf("blas_internal_test: PASS\n");
    return 0;
}
