/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_BLAS_INTERNAL_H
#define LGGPU_RT_BLAS_INTERNAL_H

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

#endif /* LGGPU_RT_BLAS_INTERNAL_H */
