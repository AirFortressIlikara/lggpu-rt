/* SPDX-License-Identifier: MIT */
#include "blas_internal.h"
#include "lggpu_rt_cache.hpp"
#include "lggpu_rt_gemm.hpp"
#include "lggpu_rt_gemv.hpp"
#include "lggpu_rt_sync.hpp"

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

struct FakeRingOps {
    static bool acquire() { return true; }
    static void release() {}
    static void set_slot(unsigned) {}
    static bool wait_slot(unsigned) { return true; }
    template <class Arg>
    static bool submit(const Arg*) { return true; }
};

struct FakeW8A8Ops {
    using KernelHandle = int;
    std::vector<uint8_t> t[4];
    std::vector<uint8_t> a[4];
    std::vector<int32_t> c[4];
    int pack_a_calls = 0;
    int launches = 0;
    int bias_calls = 0;
    int32_t c_val = 10;
    lggpu::rt::sync::AsyncRingGuardT<FakeRingOps, 4>* ring_ref = nullptr;

    bool ensure_ticket_bo(unsigned s, size_t bytes) {
        t[s].assign(bytes, 0xa5u);
        return true;
    }
    bool ensure_a_bo(unsigned s, size_t bytes) {
        if (a[s].size() < bytes) a[s].resize(bytes, 0);
        return true;
    }
    bool ensure_c_bo(unsigned s, size_t bytes) {
        c[s].assign((bytes + 3) / 4, 0);
        return true;
    }
    void* slot_ticket_cpu(unsigned s) { return t[s].data(); }
    uint64_t slot_ticket_va(unsigned s) const { return 0x40000ull + s * 0x10000ull; }
    uint64_t slot_a_va(unsigned s) const { return 0x100000ull + s * 0x10000ull; }
    void* slot_c_cpu(unsigned s) { return c[s].data(); }
    uint64_t slot_c_va(unsigned s) const { return 0x200000ull + s * 0x10000ull; }
    bool resolve_kernel(bool, int64_t, int* io_kb, bool* use_f32, KernelHandle* kh) const {
        *use_f32 = false;
        *io_kb = 128;
        *kh = 1;
        return true;
    }
    bool compute_geom(int64_t, int64_t, int64_t nc_pad,
                      uint32_t* gm, uint32_t* gs, uint32_t* rr,
                      uint32_t* it, uint32_t* gr, uint32_t* gd) const {
        *gm = 1; *gs = 0; *rr = 1; *it = static_cast<uint32_t>(nc_pad); *gr = 1; *gd = 32;
        return true;
    }
    bool get_b_bo(unsigned, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int,
                  size_t, bool, uint64_t* out_va) const {
        *out_va = 0x300000ull;
        return true;
    }
    bool stage_epi(unsigned, int64_t, int64_t, int64_t, int64_t, const float*,
                   const float*, const float*, uint64_t*, uint64_t*, uint64_t*) const {
        return true;
    }
    void pack_a(const int8_t*, int64_t, int64_t, int64_t, int64_t, int64_t, int, unsigned) {
        ++pack_a_calls;
    }
    bool launch_tile(unsigned cur, bool use_ring, KernelHandle, const uint64_t*,
                     uint32_t, uint32_t, uint32_t, uint32_t, uint64_t,
                     int64_t m_r, int64_t nc_pad, int64_t, int64_t, int) {
        ++launches;
        for (int64_t i = 0; i < m_r * nc_pad; ++i) c[cur][static_cast<size_t>(i)] = c_val;
        if (use_ring) ring_ref->track_armed(cur);
        return true;
    }
    void dequant_c_i32_acc(const int32_t*, int64_t, const float*, const float*, float*,
                           int64_t, int64_t, int64_t, int64_t, int) const {}
    void add_i32_strided(int32_t* acc, const int32_t* cd, int64_t m_r, int64_t nc_r, int64_t nc_p) const {
        for (int64_t r = 0; r < m_r; ++r)
            for (int64_t j = 0; j < nc_r; ++j)
                acc[r * nc_r + j] += cd[r * nc_p + j];
    }
    void dequant_c_i32(const int32_t* acc, const float* asc, const float* wsc,
                       float* out, int64_t m_r, int64_t n_tot, int64_t n0, int64_t nc_r) const {
        for (int64_t r = 0; r < m_r; ++r)
            for (int64_t j = 0; j < nc_r; ++j)
                out[r * n_tot + n0 + j] = static_cast<float>(acc[r * nc_r + j]) * asc[r] * wsc[j];
    }
    void apply_bias(int64_t, int64_t) { ++bias_calls; }
};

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
    CHECK(
        lggpu_blas_env_pack_cap_bytes("LGGPU_TEST_PACK_PRI", "LGGPU_TEST_PACK_SEC", 16384, 512ull << 20) ==
            (512ull << 20),
        "pack cap unset default");
    setenv("LGGPU_TEST_PACK_SEC", "64", 1);
    CHECK(
        lggpu_blas_env_pack_cap_bytes("LGGPU_TEST_PACK_PRI", "LGGPU_TEST_PACK_SEC", 16384, 512ull << 20) ==
            (64ull << 20),
        "pack cap fallback");
    setenv("LGGPU_TEST_PACK_PRI", "", 1);
    CHECK(
        lggpu_blas_env_pack_cap_bytes("LGGPU_TEST_PACK_PRI", "LGGPU_TEST_PACK_SEC", 16384, 512ull << 20) ==
            (64ull << 20),
        "pack cap empty primary uses fallback");
    setenv("LGGPU_TEST_PACK_PRI", "128", 1);
    CHECK(
        lggpu_blas_env_pack_cap_bytes("LGGPU_TEST_PACK_PRI", "LGGPU_TEST_PACK_SEC", 16384, 512ull << 20) ==
            (128ull << 20),
        "pack cap primary beats fallback");
    setenv("LGGPU_TEST_PACK_PRI", "4", 1);
    CHECK(
        lggpu_blas_env_pack_cap_bytes("LGGPU_TEST_PACK_PRI", "LGGPU_TEST_PACK_SEC", 16384, 512ull << 20) ==
            (512ull << 20),
        "pack cap below min uses default");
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

    CHECK(lggpu::rt::gemm::pick_gemm32_kb(16) == 16, "pick_gemm32_kb 16");
    CHECK(lggpu::rt::gemm::pick_gemm32_kb(1792) == 112, "pick_gemm32_kb 1792");
    CHECK(lggpu::rt::gemm::pick_gemm32_kb(1800, true) == 112, "pick_gemm32_kb no_kdepth");
    CHECK(lggpu::rt::gemm::pick_gemm32_chunk_max(64, 4608) == 4608, "chunk_max 4608");
    CHECK(lggpu::rt::gemm::pick_gemm32_chunk_max(64, 5120) == 4608, "chunk_max 5120");
    CHECK(lggpu::rt::gemm::pick_gemm32_chunk_max(64, 8960) == 1792, "chunk_max 8960");
    CHECK(lggpu::rt::gemm::pick_fgemm32_kmax(64) == 64, "fgemm32 kmax 64");
    CHECK(lggpu::rt::gemm::pick_fgemm32_kmax(64, false) == 512, "fgemm32 kmax min512");
    CHECK(lggpu::rt::gemm::pick_fgemm32_kmax(2049) == 0, "fgemm32 kmax >2048");
    CHECK(lggpu::rt::gemm::kFgemm32PadFloats == 96, "fgemm32 pad floats");
    CHECK(!lggpu::rt::gemm::fgemm32_use_padded_kernel(512, 1024), "fgemm32 pad off small");
    CHECK(lggpu::rt::gemm::fgemm32_use_padded_kernel(2048, 1024), "fgemm32 pad on m2048");
    CHECK(lggpu::rt::gemm::fgemm32_use_padded_kernel(1024, 2048), "fgemm32 pad on n2048");
    CHECK(!lggpu::rt::gemm::fgemm32_use_padded_kernel(1024, 1024, 512), "fgemm32 pad off k512");
    CHECK(lggpu::rt::gemm::fgemm32_use_padded_kernel(1024, 1024, 1024), "fgemm32 pad on k1024");
    CHECK(!lggpu::rt::gemm::fgemm32_use_padded_kernel(512, 1024, 1024), "fgemm32 pad off k1024 one side");
    CHECK(lggpu::rt::gemm::fgemm32_use_padded_kernel(1024, 1024, 1792), "fgemm32 pad on k1792 both");
    CHECK(!lggpu::rt::gemm::fgemm32_use_padded_kernel(768, 1024, 1792), "fgemm32 pad off k1792 one side");
    CHECK(lggpu::rt::gemm::fgemm32_use_padded_kernel(512, 1024, 2048), "fgemm32 pad on k2048 one side");
    CHECK(lggpu::rt::gemm::fgemm32_use_padded_kernel(1024, 512, 2048), "fgemm32 pad on k2048 other side");
    CHECK(!lggpu::rt::gemm::fgemm32_use_padded_kernel(768, 768, 2048), "fgemm32 pad off k2048 neither");

    {
        float epi[64 + 64 + 64] = {};
        float a_sc[4] = {1.f, 2.f, 3.f, 4.f};
        float w_sc[4] = {0.1f, 0.2f, 0.3f, 0.4f};
        float b_sc[4] = {-1.f, 0.f, 1.f, 2.f};
        uint64_t ava = 0, wva = 0, bva = 0;
        lggpu::rt::gemm::stage_gemm32_epi(
            epi, 0x100000ull, 4, 64, 4, 64, a_sc, w_sc, b_sc, &ava, &wva, &bva);
        CHECK(ava == 0x100000ull && wva == 0x100100ull && bva == 0x100200ull, "stage_epi VAs");
        CHECK(epi[0] == 1.f && epi[4] == 0.f && epi[64] == 0.1f && epi[128 + 3] == 2.f, "stage_epi payload");

        float a_src[2 * 4] = {1.f, 2.f, 3.f, 0.f, 4.f, 5.f, 6.f, 0.f};
        float a_pack[3 * 64] = {};
        lggpu::rt::gemm::pack_fgemm32_a_k_major(a_src, 2, 64, 3, 4, a_pack);
        CHECK(a_pack[0 * 64 + 0] == 1.f && a_pack[2 * 64 + 1] == 6.f && a_pack[0 * 64 + 2] == 0.f,
              "pack_fgemm32_a_k_major");

        float b_src[2 * 3] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}; /* [nc=2][kc=3] */
        float b_pack[3 * 64] = {};
        lggpu::rt::gemm::pack_fgemm32_b(b_src, 3, 2, 64, 3, true, b_pack);
        CHECK(b_pack[0 * 64 + 1] == 4.f && b_pack[2 * 64 + 0] == 3.f && b_pack[1 * 64 + 2] == 0.f,
              "pack_fgemm32_b transpose");

        float out_tiled[64 * 64] = {};
        int tile_calls = 0;
        const bool ok_t = lggpu::rt::gemm::run_fgemm32_tiled_host_accum(
            64, 64, 2560, out_tiled,
            [](int64_t, int64_t, int64_t, int64_t) -> const float* {
                static float dummy = 1.f;
                return &dummy;
            },
            [&](int64_t m, int64_t nc, int64_t kc, int64_t k0, const float*, float* dst_c) {
                ++tile_calls;
                for (int64_t i = 0; i < m * nc; ++i) dst_c[i] = (k0 == 0) ? (float)kc : 1.0f;
                return true;
            },
            [](float* acc, const float* tmp, int64_t n) {
                for (int64_t i = 0; i < n; ++i) acc[i] += tmp[i];
            });
        CHECK(ok_t && tile_calls == 2 && out_tiled[0] == 2049.0f && out_tiled[64 * 64 - 1] == 2049.0f,
              "run_fgemm32_tiled_host_accum 2-K-chunk sum");
    }

    {
        lggpu::rt::sync::AsyncRingGuardT<FakeRingOps, 4> ring;
        ring.acquire();
        FakeW8A8Ops w8_ops;
        w8_ops.ring_ref = &ring;

        std::vector<int8_t> qa(64 * 4608, 1);
        std::vector<float> asc(64, 0.5f);
        std::vector<float> wsc(64, 0.25f);
        std::vector<float> out(64 * 64, 0.0f);
        /* k=4608 (>1792 when no_kdepth=true => 3 K-chunks) across 2 ring slots */
        const bool ok_w8 = lggpu::rt::gemm::run_w8a8_prefill<4>(
            64, 64, 4608, qa.data(), asc.data(), wsc.data(), nullptr, out.data(), 0,
            2u, true, false, false, w8_ops, ring);
        CHECK(ok_w8 && w8_ops.launches == 3 && w8_ops.pack_a_calls == 3 && w8_ops.bias_calls == 1,
              "run_w8a8_prefill 3-K-chunk 2-slot launch/bias counts");
        CHECK(std::fabs(out[0] - 3.75f) < 1e-5f && std::fabs(out[64 * 64 - 1] - 3.75f) < 1e-5f,
              "run_w8a8_prefill 3-K-chunk FIFO accumulation");

        struct FakeGenericOps {
            using KernelHandle = int;
            std::vector<uint8_t> t[4];
            std::vector<int32_t> c[4];
            int flush_calls = 0;
            int last_k0 = -1;
            lggpu::rt::sync::AsyncRingGuardT<FakeRingOps, 4>* ring_ref = nullptr;
            bool ensure_ticket_bo(unsigned s, size_t bytes) { t[s].assign(bytes, 0xa5u); return true; }
            bool ensure_a_bo(unsigned, size_t) { return true; }
            bool ensure_c_bo(unsigned s, size_t bytes) { c[s].assign((bytes + 3) / 4, 2); return true; }
            void* slot_ticket_cpu(unsigned s) { return t[s].data(); }
            uint64_t slot_ticket_va(unsigned s) const { return 0x40000ull + s * 0x10000ull; }
            uint64_t slot_a_va(unsigned s) const { return 0x100000ull + s * 0x10000ull; }
            void* slot_c_cpu(unsigned s) { return c[s].data(); }
            uint64_t slot_c_va(unsigned s) const { return 0x200000ull + s * 0x10000ull; }
            bool resolve_kernel(bool, int64_t, int* io_kb, bool* use_f32, KernelHandle* kh) const {
                *use_f32 = false; *io_kb = 128; *kh = 1; return true;
            }
            bool compute_geom(int64_t, int64_t, int64_t nc_pad,
                              uint32_t* gm, uint32_t* gs, uint32_t* rr,
                              uint32_t* it, uint32_t* gr, uint32_t* gd) const {
                *gm = 1; *gs = 0; *rr = 1; *it = static_cast<uint32_t>(nc_pad); *gr = 1; *gd = 32;
                return true;
            }
            bool get_b_bo(unsigned, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int,
                          size_t, bool, uint64_t* out_va) const {
                *out_va = 0x300000ull; return true;
            }
            void pack_a(int64_t, int64_t, int64_t, int64_t k0, int64_t, int, unsigned) {
                last_k0 = static_cast<int>(k0);
            }
            bool stage_epi(unsigned, int64_t, int64_t, int64_t, int64_t, int64_t,
                           uint64_t*, uint64_t*, uint64_t*) const {
                return true;
            }
            bool launch_tile(unsigned cur, bool use_ring, KernelHandle, const uint64_t*,
                             uint32_t, uint32_t, uint32_t, uint32_t, uint64_t,
                             int64_t, int64_t, int64_t, int64_t, int) {
                if (use_ring) ring_ref->track_armed(cur);
                return true;
            }
            void flush_i32_tile(const lggpu::rt::gemm::PendingGemm32Tile& pt, const int32_t*, int64_t nk) {
                ++flush_calls;
                CHECK(nk == 2 && pt.kidx == (flush_calls - 1), "generic prefill FIFO chunk order");
            }
        } gops;
        gops.ring_ref = &ring;
        const bool ok_gen = lggpu::rt::gemm::run_gemm32_prefill<4>(
            64, 64, 4096, 2048, 0, out.data(), 0, 2u, true, false, false, gops, ring);
        CHECK(ok_gen && gops.flush_calls == 2 && gops.last_k0 == 2048,
              "run_gemm32_prefill k_chunk_min=2048 2-chunk dispatch");

        lggpu::rt::gemv::StripGeom sg{};
        CHECK(lggpu::rt::gemv::compute_strip_geom(
                  2048, 1536, 1536, true, 2049, 4, 0, 0, 0, &sg) &&
                  sg.cl == 2 && sg.n_pad == 2048 && sg.waves == 32 && sg.np == 2048,
              "gemv::compute_strip_geom q4 boundary 2048->cl=2");
        CHECK(lggpu::rt::gemv::compute_strip_geom(
                  2048, 1536, 1536, true, 2048, 4, 0, 0, 0, &sg) &&
                  sg.cl == 4 && sg.n_pad == 2048 && sg.waves == 16,
              "gemv::compute_strip_geom u4 boundary 2048->cl=4");
        CHECK(lggpu::rt::gemv::compute_strip_geom(
                  128, 1024, 1024, false, 2048, 0, 0, 12, 2048, &sg) &&
                  sg.cl == 1 && sg.n_pad == 128 && sg.waves == 12 && sg.np == 2048,
              "gemv::compute_strip_geom non-u4 waves_floor & npad_align");

        std::vector<uint32_t> cnt(600, 0xffffffffu);
        lggpu::rt::gemv::zero_ticket_counters(cnt.data(), true);
        CHECK(cnt[0] == 0x0f0f0f0fu && cnt[1] == 0xf0f0f0f0u && cnt[320] == 0u && cnt[320 + 31 * 8] == 0u,
              "gemv::zero_ticket_counters q4 masks & slots");

        uint8_t ka_stack[64];
        std::vector<uint8_t> ka_heap;
        uint8_t* p1 = lggpu::rt::gemv::build_strip_kernarg(
            32u, ka_stack, sizeof(ka_stack), ka_heap,
            [](uint8_t* dst, size_t bytes) { dst[0] = 0x5au; return bytes == 32u; });
        uint8_t* p2 = lggpu::rt::gemv::build_strip_kernarg(
            128u, ka_stack, sizeof(ka_stack), ka_heap,
            [](uint8_t* dst, size_t bytes) { dst[100] = 0x3cu; return bytes == 128u; });
        CHECK(p1 == ka_stack && ka_stack[0] == 0x5au && p2 == ka_heap.data() && ka_heap[100] == 0x3cu,
              "gemv::build_strip_kernarg stack & heap paths");

        std::vector<int> finished;
        std::vector<unsigned> used_slots;
        const bool ok_batch =
            lggpu::rt::gemv::run_gemv_batch_slots<4, lggpu::rt::sync::AsyncRingGuardT<FakeRingOps, 4>>(
            5, 2u,
            [](int64_t, unsigned) {},
            [&](int64_t, unsigned s, bool use_ring, lggpu::rt::sync::AsyncRingGuardT<FakeRingOps, 4>* r) {
                used_slots.push_back(s);
                if (use_ring) r->track_armed(s);
                return true;
            },
            [&](int64_t r, unsigned s) {
                finished.push_back(static_cast<int>(r * 10 + s));
            });
        CHECK(ok_batch && finished.size() == 5 &&
                  finished[0] == 0 && finished[1] == 11 && finished[2] == 20 &&
                  finished[3] == 31 && finished[4] == 40 && used_slots.size() == 5,
              "gemv::run_gemv_batch_slots 5-row 2-slot FIFO");

        CHECK(lggpu::rt::gemv::pick_v12_tier(0) == 0 &&
                  lggpu::rt::gemv::pick_v12_tier(512) == 1024 &&
                  lggpu::rt::gemv::pick_v12_tier(1536) == 1536 &&
                  lggpu::rt::gemv::pick_v12_tier(18945) == 0,
              "gemv::pick_v12_tier boundaries");
        CHECK(lggpu::rt::gemv::pick_v13_tier(512) == 512 &&
                  lggpu::rt::gemv::pick_v13_tier(1536) == 1536 &&
                  lggpu::rt::gemv::pick_v13_tier(500) == 0 &&
                  lggpu::rt::gemv::pick_v13_tier(18945) == 0,
              "gemv::pick_v13_tier boundaries and k%128");
        CHECK(lggpu::rt::gemv::i8_pad_cost_acceptable(1024, 1536, 1536) &&
                  !lggpu::rt::gemv::i8_pad_cost_acceptable(1024, 16, 1024) &&
                  lggpu::rt::gemv::i8_pad_cost_acceptable(1024, 1000, 1024),
              "gemv::i8_pad_cost_acceptable");
        CHECK(lggpu::rt::gemv::i4_preferred_macs(1024, 512) &&
                  !lggpu::rt::gemv::i4_preferred_macs(512, 512) &&
                  !lggpu::rt::gemv::i4_preferred_macs(1024, 500),
              "gemv::i4_preferred_macs");

        char nbuf[64];
        lggpu::rt::gemv::format_v12_image_name(nbuf, sizeof(nbuf), 1536, 2);
        CHECK(std::strcmp(nbuf, "gemv_i8_f32_v12_k1536_c2.lgb") == 0, "format_v12_image_name");
        lggpu::rt::gemv::format_v13_image_name(nbuf, sizeof(nbuf), 2048, 4);
        CHECK(std::strcmp(nbuf, "gemv_i4_f32_v13_k2048_c4.lgb") == 0, "format_v13_image_name");

        CHECK(!lggpu::rt::gemm::fp32_gemm_cost_preferred(64, 64, 64) &&
                  lggpu::rt::gemm::fp32_gemm_cost_preferred(256, 1024, 256) &&
                  lggpu::rt::gemm::fp32_gemm_cost_preferred(1024, 1024, 1024),
              "gemm::fp32_gemm_cost_preferred");
        lggpu::rt::gemm::format_gemm32_i32_image_name(nbuf, sizeof(nbuf), 112);
        CHECK(std::strcmp(nbuf, "gemm32_1024.lgb") == 0, "format_gemm32_i32_image_name 112");
        lggpu::rt::gemm::format_gemm32_i32_image_name(nbuf, sizeof(nbuf), 64);
        CHECK(std::strcmp(nbuf, "gemm32_k64.lgb") == 0, "format_gemm32_i32_image_name 64");
        CHECK(!lggpu::rt::gemm::format_gemm32_f32_image_name(nbuf, sizeof(nbuf), 144) &&
                  lggpu::rt::gemm::format_gemm32_f32_image_name(nbuf, sizeof(nbuf), 96) &&
                  std::strcmp(nbuf, "gemm32_f32_k96.lgb") == 0,
              "format_gemm32_f32_image_name");
        int kb_fb = 64;
        const int picked_fb = lggpu::rt::gemm::resolve_gemm32_i32_with_fallback(
            &kb_fb, [](int kb) { return (kb == 112) ? 112 : 0; });
        CHECK(kb_fb == 112 && picked_fb == 112, "resolve_gemm32_i32_with_fallback");

        /* BTileI8Cache & BTileQ4Cache shared cache template checks */
        lggpu::rt::cache::BTileI8Cache<int> i8_cache;
        int next_bo = 1;
        int dropped_bos = 0;
        int synced_evicts = 0;
        int8_t dummy_w1 = 0, dummy_w2 = 0;
        /* nc_pad=32, kb_stride=1 => want = 1 * 1 * 512 = 512 bytes each; cap=512 */
        int b1 = i8_cache.get_or_insert(
            &dummy_w1, 0, 32, 32, 16, 0, 16, 1,
            [](size_t) { return size_t(512); },
            [&](size_t) { return next_bo++; },
            [](int) {},
            [&](auto&) { ++dropped_bos; },
            [&]() { ++synced_evicts; });
        int b1_hit = i8_cache.get_or_insert(
            &dummy_w1, 0, 32, 32, 16, 0, 16, 1,
            [](size_t) { return size_t(512); },
            [&](size_t) { return next_bo++; },
            [](int) {},
            [&](auto&) { ++dropped_bos; },
            [&]() { ++synced_evicts; });
        int b2 = i8_cache.get_or_insert(
            &dummy_w2, 0, 32, 32, 16, 0, 16, 1,
            [](size_t) { return size_t(512); },
            [&](size_t) { return next_bo++; },
            [](int) {},
            [&](auto&) { ++dropped_bos; },
            [&]() { ++synced_evicts; });
        CHECK(b1 == 1 && b1_hit == 1 && b2 == 2 && dropped_bos == 1 && synced_evicts == 1 &&
                  i8_cache.total_bytes == 512 && i8_cache.entries.size() == 1,
              "BTileI8Cache hit & LRU evict");
        const uintptr_t w2_addr = reinterpret_cast<uintptr_t>(&dummy_w2);
        i8_cache.invalidate_range(w2_addr, w2_addr + 1, [&](auto&) { ++dropped_bos; });
        CHECK(dropped_bos == 2 && i8_cache.entries.empty() && i8_cache.total_bytes == 0,
              "BTileI8Cache invalidate_range");

        lggpu::rt::cache::BTileQ4Cache<int> q4_cache;
        uint8_t dummy_q4 = 0;
        float dummy_sc = 1.0f;
        const auto* q_first = q4_cache.get_or_insert(
            &dummy_q4, &dummy_sc, 128, 0, 24, 32, 128, 0, 128, 1,
            true, true,
            [](size_t) { return size_t(1024); },
            [&](size_t) { return next_bo++; },
            [](int, float* out_wsc) { out_wsc[0] = 0.5f; },
            [&](auto&) { ++dropped_bos; },
            [&]() {});
        const auto* q_second = q4_cache.get_or_insert(
            &dummy_q4, &dummy_sc, 128, 0, 24, 32, 128, 0, 128, 1,
            true, true,
            [](size_t) { return size_t(1024); },
            [&](size_t) { return next_bo++; },
            [](int, float* out_wsc) { out_wsc[0] = 0.5f; },
            [&](auto&) { ++dropped_bos; },
            [&]() {});
        const auto* q_third = q4_cache.get_or_insert(
            &dummy_q4, &dummy_sc, 128, 0, 24, 32, 128, 0, 128, 1,
            true, true,
            [](size_t) { return size_t(1024); },
            [&](size_t) { return next_bo++; },
            [](int, float* out_wsc) { out_wsc[0] = 0.5f; },
            [&](auto&) { ++dropped_bos; },
            [&]() {});
        CHECK(q_first == nullptr && q_second != nullptr && q_third == q_second &&
                  q_second->w_sc.size() == 24 && q_second->w_sc[0] == 0.5f,
              "BTileQ4Cache promote_on_second_sight & hit");
        const uintptr_t q4_addr = reinterpret_cast<uintptr_t>(&dummy_q4);
        q4_cache.invalidate_range(q4_addr, q4_addr + 1, [&](auto&) { ++dropped_bos; });
        CHECK(q4_cache.entries.empty() && q4_cache.seen.empty() && dropped_bos == 3,
              "BTileQ4Cache invalidate_range clears entries & seen");
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "blas_internal_test: %d failures\n", g_failures);
        return 1;
    }
    std::printf("blas_internal_test: PASS\n");
    return 0;
}
