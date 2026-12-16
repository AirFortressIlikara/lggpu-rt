/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_BLAS_INTERNAL_H
#define LGGPU_RT_BLAS_INTERNAL_H

#include "lggpu_blas.h"
#include "rt_internal.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

inline size_t lggpu_blas_align64(size_t v) {
    return (v + 63u) & ~size_t(63u);
}

inline float lggpu_blas_fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline size_t lggpu_blas_env_pack_cap_bytes(
    const char* primary_env,
    const char* fallback_env,
    int64_t max_mb,
    size_t default_bytes) {
    const char* s = lggpu_rt_env_str(primary_env);
    if ((!s || !*s) && fallback_env && *fallback_env) {
        s = lggpu_rt_env_str(fallback_env);
    }
    return lggpu_rt_parse_mb_bytes(s, 10, 16, max_mb, default_bytes);
}

inline int lggpu_blas_gemv_max_cl(int def_cl, bool allow_4) {
    const char* s = lggpu_rt_env_str("LGGPU_GEMV_MAX_CL");
    if (s && *s) {
        if (s[0] == '1') return 1;
        if (s[0] == '2') return 2;
        if (allow_4 && s[0] == '4') return 4;
    }
    return def_cl;
}

inline int64_t lggpu_blas_gemv_min_macs(int64_t def_macs) {
    return lggpu_rt_env_i64("LGGPU_GEMV_MIN_MACS", 10, 0, INT64_MAX, def_macs);
}

inline uint32_t lggpu_blas_q_split_k_shift(
    int64_t tiles,
    int64_t sbs,
    uint32_t max_tiles) {
    uint32_t split_shift = 0u;
    int64_t env_val = 0;
    const char* env_sk = lggpu_rt_env_str("LGGPU_Q_SPLIT_K");
    if (env_sk && *env_sk) {
        if (lggpu_rt_parse_i64(env_sk, 10, 0, INT64_MAX, &env_val)) {
            if (env_val >= 4) split_shift = 2u;
            else if (env_val >= 2) split_shift = 1u;
        }
    } else if (tiles <= 48 && sbs >= 6) {
        split_shift = 1u;
    }
    while (split_shift > 0u &&
           ((1u << split_shift) > static_cast<uint32_t>(sbs) ||
            static_cast<uint64_t>(tiles) * (1u << split_shift) > max_tiles)) {
        --split_shift;
    }
    return split_shift;
}

inline bool lggpu_blas_ensure_bo(
    lggpu_bo** bo,
    size_t* have,
    size_t want,
    size_t min_bytes,
    lggpu_rt_cache_trim_fn trim_fn,
    void* trim_user_data) {
    if (*bo && *have >= want) return true;
    if (*bo) {
        lggpu_rt_free_internal(*bo);
        *bo = nullptr;
        *have = 0;
    }
    const size_t alloc_sz = std::max(want, min_bytes);
    *bo = trim_fn
        ? lggpu_rt_alloc_preferred_with_relief(alloc_sz, false, trim_fn, trim_user_data)
        : lggpu_rt_alloc_gtt(alloc_sz, false);
    if (!*bo) {
        *have = 0;
        return false;
    }
    *have = alloc_sz;
    return true;
}

inline bool lggpu_blas_gemv_strip_geom(
    int64_t n,
    int64_t k,
    int64_t k_tier,
    int64_t cl4_threshold,
    int cap_cl,
    int64_t* out_ktier,
    int64_t* out_npad,
    int* out_cl,
    int64_t* out_waves) {
    if (n <= 0 || k <= 0 || k_tier <= 0) return false;
    int cl = (n >= cl4_threshold) ? 4 : ((n > 1024) ? 2 : 1);
    if (cl > cap_cl && ((n + 32LL * cap_cl - 1) / (32LL * cap_cl)) <= 2048) {
        cl = cap_cl;
    }
    const int64_t strip_cols = 32LL * cl;
    const int64_t n_pad = ((n + strip_cols - 1) / strip_cols) * strip_cols;
    const int64_t waves = n_pad / strip_cols;
    if (waves <= 0 || waves > 2048) return false;
    if (out_ktier) *out_ktier = k_tier;
    if (out_npad) *out_npad = n_pad;
    if (out_cl) *out_cl = cl;
    if (out_waves) *out_waves = waves;
    return true;
}

inline void lggpu_blas_zero_gemv_counters(void* cnt_cpu) {
    uint32_t* cnt_u32 = static_cast<uint32_t*>(cnt_cpu);
    for (int l = 0; l < 32; ++l) {
        cnt_u32[320 + l * 8] = 0u;
    }
}

inline bool lggpu_blas_patch_ab_code(
    const lggpu_kernel_image* img,
    unsigned slot,
    uint64_t a_va,
    uint64_t b_va) {
    if (lggpu_rt_kernel_version(img) >= 6u) return true;
    uint32_t* code = static_cast<uint32_t*>(lggpu_rt_kernel_code_cpu(img, slot));
    if (!code) return false;
    code[2] = static_cast<uint32_t>(a_va);
    code[4] = static_cast<uint32_t>(a_va >> 32);
    code[6] = static_cast<uint32_t>(b_va);
    code[8] = static_cast<uint32_t>(b_va >> 32);
    return true;
}

inline void lggpu_blas_init_launch_params(
    lggpu_launch_params* lp,
    const lggpu_kernel_image* img,
    unsigned slot,
    uint32_t lds,
    const void* kernarg,
    uint32_t kernarg_size,
    uint32_t grid_x,
    uint32_t wg_x,
    bool skip_sm_zero) {
    std::memset(lp, 0, sizeof(*lp));
    lp->prog_va = lggpu_rt_kernel_prog_va(img, slot);
    lp->sgpr = lggpu_rt_kernel_sgpr(img);
    lp->vgpr = lggpu_rt_kernel_vgpr(img);
    lp->lds = lds;
    lp->kernarg = kernarg;
    lp->kernarg_size = kernarg_size;
    lp->grid[0] = grid_x;
    lp->grid[1] = 1u;
    lp->grid[2] = 1u;
    lp->wg[0] = wg_x;
    lp->wg[1] = 1u;
    lp->wg[2] = 1u;
    lp->skip_sm_zero = skip_sm_zero;
}

inline bool lggpu_blas_run_gemv_and_finish(
    const char* op_name,
    const lggpu_kernel_image* img,
    const void* ka,
    size_t ka_bytes,
    uint32_t items,
    const void* y_dev_cpu,
    bool direct_y,
    float* y,
    const float* bias,
    int64_t n,
    int64_t k) {
    lggpu_launch_params lp;
    lggpu_blas_init_launch_params(
        &lp, img, 0u, 512u, ka, static_cast<uint32_t>(ka_bytes), items, 32u, true);
    const int rc = lggpu_rt_launch_run(&lp);
    if (rc != 0) {
        lggpu_rt_log(
            LGGPU_RT_LOG_ERROR,
            "lggpu-rt: %s launch rc=%d (n=%lld k=%lld)\n",
            op_name,
            rc,
            static_cast<long long>(n),
            static_cast<long long>(k));
        return false;
    }
    if (!direct_y && y && y_dev_cpu) {
        std::memcpy(y, y_dev_cpu, static_cast<size_t>(n) * 4u);
    }
    if (bias && y) {
        lggpu_add_bias_rows_strided_f32(y, n, bias, 1, n);
    }
    return true;
}

inline unsigned lggpu_blas_gemv_batch_slots(int64_t m) {
    if (m <= 1) return 1u;
    const int64_t cfg = lggpu_rt_env_i64(
        "LGGPU_GEMV_BATCH_SLOTS", 10, 1, static_cast<int64_t>(LGGPU_RT_RING_SLOTS),
        static_cast<int64_t>(LGGPU_RT_RING_SLOTS));
    const int64_t n = std::min(m, cfg);
    return static_cast<unsigned>(n);
}

namespace lggpu_rt_detail {

struct AsyncSlotTracker {
    bool armed[LGGPU_RT_RING_SLOTS] = {};
    unsigned fifo[LGGPU_RT_RING_SLOTS] = {};
    unsigned head = 0;
    unsigned count = 0;

    bool is_armed(unsigned slot) const {
        return slot < LGGPU_RT_RING_SLOTS && armed[slot];
    }

    bool mark_armed(unsigned slot) {
        if (slot >= LGGPU_RT_RING_SLOTS || armed[slot] || count >= LGGPU_RT_RING_SLOTS) {
            return false;
        }
        armed[slot] = true;
        fifo[(head + count) % LGGPU_RT_RING_SLOTS] = slot;
        ++count;
        return true;
    }

    void mark_disarmed(unsigned slot) {
        if (slot >= LGGPU_RT_RING_SLOTS || !armed[slot]) return;
        armed[slot] = false;
        while (count > 0 && !armed[fifo[head]]) {
            head = (head + 1u) % LGGPU_RT_RING_SLOTS;
            --count;
        }
    }

    bool pop_oldest_armed(unsigned* out_slot) {
        while (count > 0) {
            const unsigned s = fifo[head];
            head = (head + 1u) % LGGPU_RT_RING_SLOTS;
            --count;
            if (armed[s]) {
                armed[s] = false;
                if (out_slot) *out_slot = s;
                return true;
            }
        }
        return false;
    }
};

class AsyncRingGuard {
public:
    AsyncRingGuard() = default;
    AsyncRingGuard(const AsyncRingGuard&) = delete;
    AsyncRingGuard& operator=(const AsyncRingGuard&) = delete;

    ~AsyncRingGuard() {
        unsigned s = 0;
        while (tracker_.pop_oldest_armed(&s)) {
            if (held_) (void)lggpu_rt_wait_slot(s);
        }
        if (held_) {
            lggpu_rt_set_slot(0u);
            lggpu_rt_release();
            held_ = false;
        }
    }

    bool acquire() {
        if (held_) return true;
        if (lggpu_rt_acquire() != 0) return false;
        held_ = true;
        return true;
    }

    bool wait_slot(unsigned slot) {
        const unsigned s = slot % LGGPU_RT_RING_SLOTS;
        if (!tracker_.is_armed(s)) return true;
        tracker_.mark_disarmed(s);
        return lggpu_rt_wait_slot(s) == 0;
    }

    bool submit_slot(unsigned slot, const lggpu_launch_params* lp) {
        const unsigned s = slot % LGGPU_RT_RING_SLOTS;
        if (!held_ || !lp) return false;
        lggpu_rt_set_slot(s);
        if (lggpu_rt_launch_submit(lp) != 0) return false;
        return tracker_.mark_armed(s);
    }

    bool pop_oldest_armed(unsigned* out_slot) {
        return tracker_.pop_oldest_armed(out_slot);
    }

private:
    AsyncSlotTracker tracker_;
    bool held_ = false;
};

} // namespace lggpu_rt_detail

#endif /* LGGPU_RT_BLAS_INTERNAL_H */
