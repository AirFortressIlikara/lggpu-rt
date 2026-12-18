/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_GEMV_HPP
#define LGGPU_RT_GEMV_HPP

/*
 * Shared C++ strip-GEMV (v7/v9/v10/v12/v13) geometry, ticket counter zeroing,
 * kernarg scratch builder, and multi-slot ring batch runner shared between
 * lggpu-rt (op_gemv_i4 / op_gemv_i8) and ATen LGGPU (lggpu_gemv / lggpu_gemv13).
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace lggpu {
namespace rt {
namespace gemv {

inline int64_t pick_v12_tier(int64_t k) {
    if (k <= 0 || k > 18944) return 0;
    static constexpr int64_t kTiers[] = {
        1024, 1536, 2048, 3072, 3584, 4096, 8192, 8960, 11008, 18944};
    for (int64_t t : kTiers) {
        if (t >= k) return t;
    }
    return 0;
}

inline int64_t pick_v13_tier(int64_t k) {
    if (k <= 0 || k > 18944 || (k % 128) != 0) return 0;
    static constexpr int64_t kTiers[] = {
        512, 1024, 1536, 2048, 3072, 3584, 4096, 8192, 8960, 11008, 18944};
    for (int64_t t : kTiers) {
        if (t >= k) return t;
    }
    return 0;
}

inline bool i8_pad_cost_acceptable(int64_t n, int64_t k, int64_t k_tier) {
    if (k <= 0 || k_tier <= 0) return false;
    if (k_tier == k) return true;
    const double dev_ms =
        0.045 + (static_cast<double>(n) * static_cast<double>(k_tier) / 1e6) / 6.0;
    const double host_ms =
        0.294 * (static_cast<double>(n) * static_cast<double>(k) / 1e6);
    return dev_ms < host_ms * 0.95;
}

inline bool i4_preferred_macs(
    int64_t n,
    int64_t k,
    int64_t min_macs = 524288ll) {
    if (n <= 0 || k <= 0 || pick_v13_tier(k) == 0) return false;
    return (n * k) >= min_macs;
}

inline void format_v12_image_name(
    char* out,
    size_t cap,
    int64_t k_tier,
    int cl) {
    std::snprintf(
        out,
        cap,
        "gemv_i8_f32_v12_k%lld_c%d.lgb",
        static_cast<long long>(k_tier),
        cl);
}

inline void format_v13_image_name(
    char* out,
    size_t cap,
    int64_t k_tier,
    int cl) {
    std::snprintf(
        out,
        cap,
        "gemv_i4_f32_v13_k%lld_c%d.lgb",
        static_cast<long long>(k_tier),
        cl);
}

struct StripGeom {
    int64_t n_pad = 0;
    int64_t np = 0;
    int cl = 1;
    int64_t waves = 0;
    int64_t strip_cols = 32;
    bool wide = false;
    bool mid = false;
};

inline bool compute_strip_geom(
    int64_t n,
    int64_t k,
    int64_t k_tier,
    bool u4,
    int64_t cl4_threshold,
    int cap_cl,
    int64_t force_cols,
    int64_t waves_floor,
    int64_t npad_align,
    StripGeom* out) {
    if (!out || n <= 0 || k <= 0 || k_tier <= 0) return false;
    const int64_t n128 = ((n + 127) / 128) * 128;
    const int64_t n64 = ((n + 63) / 64) * 64;
    const int64_t n32 = ((n + 31) / 32) * 32;
    const bool wide = u4 ? (n >= cl4_threshold) : ((n128 / 128) >= 16);
    const bool mid = u4
        ? (!wide && n > 1024)
        : (!wide && (n64 / 64) <= 32 && (n64 / 64) > 16);
    int cl = wide ? 4 : (mid ? 2 : 1);
    if (u4 && cap_cl > 0 && cl > cap_cl &&
        ((n + 32LL * cap_cl - 1) / (32LL * cap_cl)) <= 2048) {
        cl = cap_cl;
    }
    int64_t strip_cols = 32LL * cl;
    int64_t n_pad = u4
        ? (((n + strip_cols - 1) / strip_cols) * strip_cols)
        : (wide ? n128 : (mid ? n64 : n32));
    if (force_cols > 0) {
        strip_cols = force_cols;
        n_pad = ((n + strip_cols - 1) / strip_cols) * strip_cols;
        cl = (strip_cols >= 128) ? 4 : ((strip_cols >= 64) ? 2 : 1);
    }
    int64_t waves = (n_pad + strip_cols - 1) / strip_cols;
    if (waves_floor > 1 && strip_cols <= 32 && waves < waves_floor) {
        waves = waves_floor;
    }
    if (waves <= 0 || waves > 2048) return false;
    int64_t np = n_pad;
    if (npad_align > 0 && (np % npad_align) != 0) {
        np = n_pad + (npad_align - (np % npad_align));
    }
    out->n_pad = n_pad;
    out->np = np;
    out->cl = cl;
    out->waves = waves;
    out->strip_cols = strip_cols;
    out->wide = wide;
    out->mid = mid;
    return true;
}

inline void zero_ticket_counters(void* cnt_cpu, bool write_q4_masks) {
    uint32_t* cnt_u32 = static_cast<uint32_t*>(cnt_cpu);
    if (write_q4_masks) {
        cnt_u32[0] = 0x0f0f0f0fu;
        cnt_u32[1] = 0xf0f0f0f0u;
    }
    for (int l = 0; l < 32; ++l) {
        cnt_u32[320 + l * 8] = 0u;
    }
}

template <class BuildFn>
inline uint8_t* build_strip_kernarg(
    size_t ka_bytes,
    uint8_t* stack_buf,
    size_t stack_cap,
    std::vector<uint8_t>& heap_buf,
    BuildFn&& build_fn) {
    uint8_t* ka = stack_buf;
    if (ka_bytes <= stack_cap) {
        std::memset(ka, 0, ka_bytes);
    } else {
        heap_buf.assign(ka_bytes, 0);
        ka = heap_buf.data();
    }
    return build_fn(ka, ka_bytes) ? ka : nullptr;
}

template <unsigned Slots, class RingGuard, class PrepRowFn, class LaunchSlotFn, class FinishRowFn>
inline bool run_gemv_batch_slots(
    int64_t m,
    unsigned slots_used,
    PrepRowFn&& prep_row,
    LaunchSlotFn&& launch_slot,
    FinishRowFn&& finish_row) {
    if (m <= 0) return true;
    if (slots_used <= 1u) {
        for (int64_t r = 0; r < m; ++r) {
            prep_row(r, 0u);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            if (!launch_slot(r, 0u, false, static_cast<RingGuard*>(nullptr))) return false;
            finish_row(r, 0u);
        }
        return true;
    }
    const unsigned cap = (slots_used < Slots) ? slots_used : Slots;
    RingGuard ring;
    if (!ring.acquire()) return false;
    for (int64_t r = 0; r < m; ++r) {
        const unsigned s = static_cast<unsigned>(r % cap);
        if (r >= static_cast<int64_t>(cap)) {
            if (!ring.wait_slot(s)) return false;
            finish_row(r - static_cast<int64_t>(cap), s);
        }
        prep_row(r, s);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (!launch_slot(r, s, true, &ring)) return false;
    }
    const int64_t tail = std::min<int64_t>(m, static_cast<int64_t>(cap));
    for (int64_t r = m - tail; r < m; ++r) {
        const unsigned s = static_cast<unsigned>(r % cap);
        if (!ring.wait_slot(s)) return false;
        finish_row(r, s);
    }
    return true;
}

} // namespace gemv
} // namespace rt
} // namespace lggpu

#endif /* LGGPU_RT_GEMV_HPP */
