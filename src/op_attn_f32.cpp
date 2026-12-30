/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__loongarch_sx)
#include <lsxintrin.h>
#endif

namespace {

#if defined(__loongarch_sx)
inline __m128 attn_ld_f32(const float* p) {
    return reinterpret_cast<__m128>(__lsx_vld(p, 0));
}

inline __m128 attn_splat_f32(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return reinterpret_cast<__m128>(__lsx_vreplgr2vr_w(static_cast<int>(bits)));
}
#endif

inline float attn_fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            f = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1fu) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline float attn_dot_f32(const float* __restrict__ a, const float* __restrict__ b, int64_t n) {
    int64_t i = 0;
#if defined(__loongarch_sx)
    __m128 s0 = attn_splat_f32(0.0f);
    __m128 s1 = attn_splat_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        s0 = __lsx_vfmadd_s(attn_ld_f32(a + i), attn_ld_f32(b + i), s0);
        s1 = __lsx_vfmadd_s(attn_ld_f32(a + i + 4), attn_ld_f32(b + i + 4), s1);
    }
    __m128 s = __lsx_vfadd_s(s0, s1);
    for (; i + 4 <= n; i += 4) {
        s = __lsx_vfmadd_s(attn_ld_f32(a + i), attn_ld_f32(b + i), s);
    }
    float tmp[4];
    __lsx_vst(s, tmp, 0);
    float acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
#else
    float acc = 0.0f;
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

inline void attn_online_acc_f32(
    float* __restrict__ acc,
    const float* __restrict__ v,
    float alpha,
    float p,
    int64_t n) {
    int64_t i = 0;
#if defined(__loongarch_sx)
    const __m128 va = attn_splat_f32(alpha);
    const __m128 vp = attn_splat_f32(p);
    for (; i + 4 <= n; i += 4) {
        __m128 vo = __lsx_vfmul_s(attn_ld_f32(acc + i), va);
        vo = __lsx_vfmadd_s(attn_ld_f32(v + i), vp, vo);
        __lsx_vst(vo, acc + i, 0);
    }
#endif
    for (; i < n; ++i) {
        acc[i] = acc[i] * alpha + v[i] * p;
    }
}

inline void attn_scale_inplace_f32(float* __restrict__ dst, float s, int64_t n) {
    int64_t i = 0;
#if defined(__loongarch_sx)
    const __m128 vs = attn_splat_f32(s);
    for (; i + 4 <= n; i += 4) {
        __lsx_vst(__lsx_vfmul_s(attn_ld_f32(dst + i), vs), dst + i, 0);
    }
#endif
    for (; i < n; ++i) dst[i] *= s;
}

inline uint16_t attn_f32_to_fp16(float x) {
    uint32_t f = 0;
    std::memcpy(&f, &x, sizeof(f));
    const uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = f & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round = (mant >> (shift - 1u)) & 1u;
        return static_cast<uint16_t>(sign | ((mant >> shift) + round));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    }
    const uint32_t rounded = mant + 0x0fffu + ((mant >> 13) & 1u);
    if (rounded & 0x800000u) {
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

inline void attn_fp16_row_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t i = 0;
#if defined(__loongarch_sx)
    const __m128i v_zero = __lsx_vreplgr2vr_w(0);
    const __m128i v_sign_m = __lsx_vreplgr2vr_w(static_cast<int>(0x8000u));
    const __m128i v_exp_m = __lsx_vreplgr2vr_w(static_cast<int>(0x7c00u));
    const __m128i v_man_m = __lsx_vreplgr2vr_w(static_cast<int>(0x03ffu));
    const __m128i v_bias = __lsx_vreplgr2vr_w(static_cast<int>(0x1c000u));
    auto cvt4 = [&](__m128i vh, float* out4) {
        const __m128i ve_raw = __lsx_vand_v(vh, v_exp_m);
        const __m128i bad = __lsx_vor_v(__lsx_vseq_w(ve_raw, v_zero), __lsx_vseq_w(ve_raw, v_exp_m));
        if (__lsx_vpickve2gr_w(__lsx_vor_v(
                __lsx_vor_v(bad, __lsx_vbsrl_v(bad, 4)),
                __lsx_vbsrl_v(bad, 8)), 0) == 0 &&
            __lsx_vpickve2gr_w(bad, 3) == 0) {
            const __m128i vs = __lsx_vslli_w(__lsx_vand_v(vh, v_sign_m), 16);
            const __m128i ve = __lsx_vslli_w(__lsx_vadd_w(ve_raw, v_bias), 13);
            const __m128i vm = __lsx_vslli_w(__lsx_vand_v(vh, v_man_m), 13);
            __lsx_vst(__lsx_vor_v(vs, __lsx_vor_v(ve, vm)), out4, 0);
            return true;
        }
        return false;
    };
    for (; i + 8 <= n; i += 8) {
        const __m128i h8 = __lsx_vld(src + i, 0);
        const __m128i lo4 = __lsx_vilvl_h(v_zero, h8);
        const __m128i hi4 = __lsx_vilvh_h(v_zero, h8);
        if (!cvt4(lo4, dst + i)) {
            for (int j = 0; j < 4; ++j) dst[i + j] = attn_fp16_to_f32(src[i + j]);
        }
        if (!cvt4(hi4, dst + i + 4)) {
            for (int j = 4; j < 8; ++j) dst[i + j] = attn_fp16_to_f32(src[i + j]);
        }
    }
#endif
    for (; i < n; ++i) dst[i] = attn_fp16_to_f32(src[i]);
}

inline void attn_axpy_f32(float* __restrict__ acc, const float* __restrict__ v, float p, int64_t n) {
    int64_t i = 0;
#if defined(__loongarch_sx)
    const __m128 vp = attn_splat_f32(p);
    for (; i + 4 <= n; i += 4) {
        const __m128 vo = __lsx_vfmadd_s(attn_ld_f32(v + i), vp, attn_ld_f32(acc + i));
        __lsx_vst(vo, acc + i, 0);
    }
#endif
    for (; i < n; ++i) acc[i] += v[i] * p;
}

#if defined(__loongarch_sx)
inline bool attn_fp16x4_to_m128(__m128i vh, __m128* out) {
    const __m128i v_zero = __lsx_vreplgr2vr_w(0);
    const __m128i v_sign_m = __lsx_vreplgr2vr_w(static_cast<int>(0x8000u));
    const __m128i v_exp_m = __lsx_vreplgr2vr_w(static_cast<int>(0x7c00u));
    const __m128i v_man_m = __lsx_vreplgr2vr_w(static_cast<int>(0x03ffu));
    const __m128i v_bias = __lsx_vreplgr2vr_w(static_cast<int>(0x1c000u));
    const __m128i ve_raw = __lsx_vand_v(vh, v_exp_m);
    const __m128i bad = __lsx_vor_v(__lsx_vseq_w(ve_raw, v_zero), __lsx_vseq_w(ve_raw, v_exp_m));
    if (__lsx_vpickve2gr_w(__lsx_vor_v(
            __lsx_vor_v(bad, __lsx_vbsrl_v(bad, 4)),
            __lsx_vbsrl_v(bad, 8)), 0) == 0 &&
        __lsx_vpickve2gr_w(bad, 3) == 0) {
        const __m128i vs = __lsx_vslli_w(__lsx_vand_v(vh, v_sign_m), 16);
        const __m128i ve = __lsx_vslli_w(__lsx_vadd_w(ve_raw, v_bias), 13);
        const __m128i vm = __lsx_vslli_w(__lsx_vand_v(vh, v_man_m), 13);
        *out = reinterpret_cast<__m128>(__lsx_vor_v(vs, __lsx_vor_v(ve, vm)));
        return true;
    }
    return false;
}

inline __m128 attn_fp16x4_load_fallback(const uint16_t* src) {
    float tmp[4];
    for (int j = 0; j < 4; ++j) tmp[j] = attn_fp16_to_f32(src[j]);
    return attn_ld_f32(tmp);
}
#endif

// In-register FP16 dot product (no temporary float buffer round-trip).
inline float attn_dot_f16_f32(const float* __restrict__ q, const uint16_t* __restrict__ k_f16, int64_t n) {
#if defined(__loongarch_sx)
    const __m128i v_zero = __lsx_vreplgr2vr_w(0);
    __m128 s0 = attn_splat_f32(0.0f);
    __m128 s1 = attn_splat_f32(0.0f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h8 = __lsx_vld(k_f16 + i, 0);
        __m128 flo, fhi;
        if (!attn_fp16x4_to_m128(__lsx_vilvl_h(v_zero, h8), &flo)) flo = attn_fp16x4_load_fallback(k_f16 + i);
        if (!attn_fp16x4_to_m128(__lsx_vilvh_h(v_zero, h8), &fhi)) fhi = attn_fp16x4_load_fallback(k_f16 + i + 4);
        s0 = __lsx_vfmadd_s(attn_ld_f32(q + i), flo, s0);
        s1 = __lsx_vfmadd_s(attn_ld_f32(q + i + 4), fhi, s1);
    }
    float tmp[4];
    __lsx_vst(__lsx_vfadd_s(s0, s1), tmp, 0);
    float acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) acc += q[i] * attn_fp16_to_f32(k_f16[i]);
    return acc;
#else
    float acc = 0.0f;
    for (int64_t i = 0; i < n; ++i) acc += q[i] * attn_fp16_to_f32(k_f16[i]);
    return acc;
#endif
}

// In-register FP16 online softmax accumulation (no temporary float buffer round-trip).
inline void attn_online_acc_f16_f32(
    float* __restrict__ acc,
    const uint16_t* __restrict__ v_f16,
    float alpha,
    float p,
    int64_t n) {
#if defined(__loongarch_sx)
    const __m128i v_zero = __lsx_vreplgr2vr_w(0);
    const __m128 va = attn_splat_f32(alpha);
    const __m128 vp = attn_splat_f32(p);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h8 = __lsx_vld(v_f16 + i, 0);
        __m128 flo, fhi;
        if (!attn_fp16x4_to_m128(__lsx_vilvl_h(v_zero, h8), &flo)) flo = attn_fp16x4_load_fallback(v_f16 + i);
        if (!attn_fp16x4_to_m128(__lsx_vilvh_h(v_zero, h8), &fhi)) fhi = attn_fp16x4_load_fallback(v_f16 + i + 4);
        __m128 vo0 = __lsx_vfmadd_s(flo, vp, __lsx_vfmul_s(attn_ld_f32(acc + i), va));
        __m128 vo1 = __lsx_vfmadd_s(fhi, vp, __lsx_vfmul_s(attn_ld_f32(acc + i + 4), va));
        __lsx_vst(vo0, acc + i, 0);
        __lsx_vst(vo1, acc + i + 4, 0);
    }
    for (; i < n; ++i) acc[i] = acc[i] * alpha + attn_fp16_to_f32(v_f16[i]) * p;
#else
    for (int64_t i = 0; i < n; ++i) acc[i] = acc[i] * alpha + attn_fp16_to_f32(v_f16[i]) * p;
#endif
}

// Fused GQA FP16-K dot product: decodes each K chunk once in registers across all Q heads in the group.
inline void attn_gqa_dot_f16_group(
    float* __restrict__ sr,
    const float* __restrict__ q_base,
    const uint16_t* __restrict__ kr_f16,
    int64_t group,
    int64_t head_dim,
    float eff_scale) {
#if defined(__loongarch_sx)
    for (int64_t g0 = 0; g0 < group; g0 += 8) {
        const int64_t gn = std::min<int64_t>(8, group - g0);
        __m128 s[8];
        for (int64_t g = 0; g < gn; ++g) s[g] = attn_splat_f32(0.0f);
        const __m128i v_zero = __lsx_vreplgr2vr_w(0);
        int64_t i = 0;
        for (; i + 8 <= head_dim; i += 8) {
            const __m128i h8 = __lsx_vld(kr_f16 + i, 0);
            __m128 flo, fhi;
            if (!attn_fp16x4_to_m128(__lsx_vilvl_h(v_zero, h8), &flo)) flo = attn_fp16x4_load_fallback(kr_f16 + i);
            if (!attn_fp16x4_to_m128(__lsx_vilvh_h(v_zero, h8), &fhi)) fhi = attn_fp16x4_load_fallback(kr_f16 + i + 4);
            for (int64_t g = 0; g < gn; ++g) {
                const float* qg = q_base + (g0 + g) * head_dim + i;
                s[g] = __lsx_vfmadd_s(attn_ld_f32(qg), flo, s[g]);
                s[g] = __lsx_vfmadd_s(attn_ld_f32(qg + 4), fhi, s[g]);
            }
        }
        float tail_f[8];
        for (int64_t j = i; j < head_dim; ++j) tail_f[j - i] = attn_fp16_to_f32(kr_f16[j]);
        for (int64_t g = 0; g < gn; ++g) {
            float tmp[4];
            __lsx_vst(s[g], tmp, 0);
            float acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
            const float* qg = q_base + (g0 + g) * head_dim + i;
            for (int64_t j = 0; j < head_dim - i; ++j) acc += qg[j] * tail_f[j];
            sr[g0 + g] = acc * eff_scale;
        }
    }
#else
    for (int64_t g = 0; g < group; ++g) {
        const float* qg = q_base + g * head_dim;
        float acc = 0.0f;
        for (int64_t i = 0; i < head_dim; ++i) acc += qg[i] * attn_fp16_to_f32(kr_f16[i]);
        sr[g] = acc * eff_scale;
    }
#endif
}

// Fused GQA FP16-V axpy: decodes each V chunk once in registers and accumulates into all group outputs.
inline void attn_gqa_axpy_f16_group(
    float* __restrict__ acc_base,
    const uint16_t* __restrict__ vr_f16,
    const float* __restrict__ sr,
    int64_t group,
    int64_t head_dim) {
#if defined(__loongarch_sx)
    for (int64_t g0 = 0; g0 < group; g0 += 8) {
        const int64_t gn = std::min<int64_t>(8, group - g0);
        __m128 vp[8];
        for (int64_t g = 0; g < gn; ++g) vp[g] = attn_splat_f32(sr[g0 + g]);
        const __m128i v_zero = __lsx_vreplgr2vr_w(0);
        int64_t i = 0;
        for (; i + 8 <= head_dim; i += 8) {
            const __m128i h8 = __lsx_vld(vr_f16 + i, 0);
            __m128 flo, fhi;
            if (!attn_fp16x4_to_m128(__lsx_vilvl_h(v_zero, h8), &flo)) flo = attn_fp16x4_load_fallback(vr_f16 + i);
            if (!attn_fp16x4_to_m128(__lsx_vilvh_h(v_zero, h8), &fhi)) fhi = attn_fp16x4_load_fallback(vr_f16 + i + 4);
            for (int64_t g = 0; g < gn; ++g) {
                float* ag = acc_base + (g0 + g) * head_dim + i;
                __lsx_vst(__lsx_vfmadd_s(flo, vp[g], attn_ld_f32(ag)), ag, 0);
                __lsx_vst(__lsx_vfmadd_s(fhi, vp[g], attn_ld_f32(ag + 4)), ag + 4, 0);
            }
        }
        for (int64_t j = i; j < head_dim; ++j) {
            const float v = attn_fp16_to_f32(vr_f16[j]);
            for (int64_t g = 0; g < gn; ++g) {
                acc_base[(g0 + g) * head_dim + j] += v * sr[g0 + g];
            }
        }
    }
#else
    for (int64_t i = 0; i < head_dim; ++i) {
        const float v = attn_fp16_to_f32(vr_f16[i]);
        for (int64_t g = 0; g < group; ++g) acc_base[g * head_dim + i] += v * sr[g];
    }
#endif
}

template <typename KvT, typename LoadFn>
bool gqa_decode_impl(
    float* out,
    const float* q,
    const KvT* k_cache,
    const KvT* v_cache,
    int64_t n_q_heads,
    int64_t n_kv_heads,
    int64_t kv_len,
    int64_t kv_stride_head,
    int64_t head_dim,
    float scale,
    int64_t window,
    LoadFn&& load_kv_row) {
    if (!out || !q || !k_cache || !v_cache) return false;
    if (n_q_heads <= 0 || n_kv_heads <= 0 || kv_len <= 0 || head_dim <= 0) return false;
    if ((n_q_heads % n_kv_heads) != 0) return false;
    const int64_t kvh_stride = (kv_stride_head > 0) ? kv_stride_head : (kv_len * head_dim);
    if (kvh_stride < kv_len * head_dim) return false;

    const int64_t group = n_q_heads / n_kv_heads;
    const int64_t start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    const int64_t span = kv_len - start;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    // Split KV across threads when n_kv_heads alone doesn't saturate the cores.
    int64_t tiles_per_head = 1;
    if (span >= 256) {
        if (n_kv_heads == 1) tiles_per_head = 4;
        else if (n_kv_heads == 2) tiles_per_head = 4;
        else if (n_kv_heads < 4) tiles_per_head = 2;
    }
    const int64_t total_tasks = n_kv_heads * tiles_per_head;
    const int64_t tile_len = (span + tiles_per_head - 1) / tiles_per_head;

    std::vector<float> part_m(
        static_cast<size_t>(total_tasks) * static_cast<size_t>(group),
        -std::numeric_limits<float>::infinity());
    std::vector<float> part_l(
        static_cast<size_t>(total_tasks) * static_cast<size_t>(group), 0.0f);
    std::vector<float> part_acc(
        static_cast<size_t>(total_tasks) * static_cast<size_t>(group) * static_cast<size_t>(head_dim),
        0.0f);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_tasks >= 2 && span >= 64)
#endif
    for (int64_t tid = 0; tid < total_tasks; ++tid) {
        const int64_t kh = tid / tiles_per_head;
        const int64_t tl = tid % tiles_per_head;
        const int64_t p0 = start + tl * tile_len;
        const int64_t p1 = std::min<int64_t>(kv_len, p0 + tile_len);
        if (p0 >= p1) continue;
        const int64_t cnt = p1 - p0;

        const KvT* k_head = k_cache + kh * kvh_stride;
        const KvT* v_head = v_cache + kh * kvh_stride;
        const int64_t qh0 = kh * group;

        float* m_ptr = part_m.data() + static_cast<size_t>(tid) * static_cast<size_t>(group);
        float* l_ptr = part_l.data() + static_cast<size_t>(tid) * static_cast<size_t>(group);
        float* acc_ptr =
            part_acc.data() + static_cast<size_t>(tid) * static_cast<size_t>(group) * static_cast<size_t>(head_dim);

        std::vector<float> scores(static_cast<size_t>(cnt) * static_cast<size_t>(group));
        float kv_stack[256];
        std::vector<float> kv_heap;
        float* kv_buf = kv_stack;
        if (head_dim > 256) {
            kv_heap.resize(static_cast<size_t>(head_dim));
            kv_buf = kv_heap.data();
        }

        // Pass 1: score all K vectors once for all `group` Q heads (no exp).
        for (int64_t i = 0; i < cnt; ++i) {
            const float* kr = load_kv_row(k_head + (p0 + i) * head_dim, kv_buf, head_dim);
            float* sr = scores.data() + static_cast<size_t>(i) * static_cast<size_t>(group);
            for (int64_t gi = 0; gi < group; ++gi) {
                const float sc = attn_dot_f32(q + (qh0 + gi) * head_dim, kr, head_dim) * eff_scale;
                sr[gi] = sc;
                if (sc > m_ptr[gi]) m_ptr[gi] = sc;
            }
        }
        // Softmax weights per group head (1 exp per position instead of 2).
        for (int64_t i = 0; i < cnt; ++i) {
            float* sr = scores.data() + static_cast<size_t>(i) * static_cast<size_t>(group);
            for (int64_t gi = 0; gi < group; ++gi) {
                const float p = std::exp(sr[gi] - m_ptr[gi]);
                sr[gi] = p;
                l_ptr[gi] += p;
            }
        }
        // Pass 2: accumulate P*V reading each V vector once for all `group` Q heads.
        for (int64_t i = 0; i < cnt; ++i) {
            const float* vr = load_kv_row(v_head + (p0 + i) * head_dim, kv_buf, head_dim);
            const float* sr = scores.data() + static_cast<size_t>(i) * static_cast<size_t>(group);
            for (int64_t gi = 0; gi < group; ++gi) {
                attn_axpy_f32(acc_ptr + static_cast<size_t>(gi) * static_cast<size_t>(head_dim), vr, sr[gi], head_dim);
            }
        }
    }

    // Merge tiles per KV head with exact online-softmax reduction.
    for (int64_t kh = 0; kh < n_kv_heads; ++kh) {
        const int64_t qh0 = kh * group;
        for (int64_t gi = 0; gi < group; ++gi) {
            float m_g = -std::numeric_limits<float>::infinity();
            for (int64_t tl = 0; tl < tiles_per_head; ++tl) {
                const int64_t tid = kh * tiles_per_head + tl;
                m_g = std::max(m_g, part_m[static_cast<size_t>(tid) * static_cast<size_t>(group) + static_cast<size_t>(gi)]);
            }
            float* dst = out + (qh0 + gi) * head_dim;
            std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
            float l_g = 0.0f;
            for (int64_t tl = 0; tl < tiles_per_head; ++tl) {
                const int64_t tid = kh * tiles_per_head + tl;
                const float l_t = part_l[static_cast<size_t>(tid) * static_cast<size_t>(group) + static_cast<size_t>(gi)];
                if (l_t <= 0.0f) continue;
                const float m_t = part_m[static_cast<size_t>(tid) * static_cast<size_t>(group) + static_cast<size_t>(gi)];
                const float w = std::exp(m_t - m_g);
                l_g += l_t * w;
                const float* src =
                    part_acc.data() +
                    (static_cast<size_t>(tid) * static_cast<size_t>(group) + static_cast<size_t>(gi)) *
                        static_cast<size_t>(head_dim);
                attn_axpy_f32(dst, src, w, head_dim);
            }
            if (l_g > 0.0f) attn_scale_inplace_f32(dst, 1.0f / l_g, head_dim);
        }
    }
    return true;
}

} // namespace

template <typename KvT, typename LoadFn>
static bool sdpa_impl(
    float* out,
    const float* q,
    const KvT* k,
    const KvT* v,
    const float* mask,
    int64_t batch,
    int64_t n_q_heads,
    int64_t n_kv_heads,
    int64_t q_len,
    int64_t kv_len,
    int64_t head_dim,
    float scale,
    bool causal,
    LoadFn&& load_kv_row) {
    if (!out || !q || !k || !v) return false;
    if (batch <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || q_len <= 0 || kv_len <= 0 || head_dim <= 0) {
        return false;
    }
    if ((n_q_heads % n_kv_heads) != 0) return false;

    const int64_t group = n_q_heads / n_kv_heads;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int64_t q_head_stride = q_len * head_dim;
    const int64_t q_batch_stride = n_q_heads * q_head_stride;
    const int64_t kv_head_stride = kv_len * head_dim;
    const int64_t kv_batch_stride = n_kv_heads * kv_head_stride;
    const int64_t total_rows = batch * n_q_heads * q_len;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_rows * kv_len >= 4096)
#endif
    for (int64_t idx = 0; idx < total_rows; ++idx) {
        const int64_t qp = idx % q_len;
        const int64_t bh = idx / q_len;
        const int64_t qh = bh % n_q_heads;
        const int64_t bi = bh / n_q_heads;
        const int64_t kvh = qh / group;

        const float* qr = q + bi * q_batch_stride + qh * q_head_stride + qp * head_dim;
        const KvT* k_base = k + bi * kv_batch_stride + kvh * kv_head_stride;
        const KvT* v_base = v + bi * kv_batch_stride + kvh * kv_head_stride;
        const float* mask_row = mask ? (mask + qp * kv_len) : nullptr;
        float* dst = out + bi * q_batch_stride + qh * q_head_stride + qp * head_dim;

        const int64_t max_kp = causal ? std::min<int64_t>(kv_len, (kv_len - q_len) + qp + 1) : kv_len;

        float acc_stack[256];
        float kv_stack[256];
        std::vector<float> acc_heap;
        std::vector<float> kv_heap;
        float* acc = acc_stack;
        float* kv_buf = kv_stack;
        if (head_dim > 256) {
            acc_heap.assign(static_cast<size_t>(head_dim), 0.0f);
            kv_heap.resize(static_cast<size_t>(head_dim));
            acc = acc_heap.data();
            kv_buf = kv_heap.data();
        } else {
            std::memset(acc_stack, 0, static_cast<size_t>(head_dim) * sizeof(float));
        }

        float m_val = -std::numeric_limits<float>::infinity();
        float l_val = 0.0f;
        for (int64_t kp = 0; kp < max_kp; ++kp) {
            const float* kr = load_kv_row(k_base + kp * head_dim, kv_buf, head_dim);
            float score = attn_dot_f32(qr, kr, head_dim) * eff_scale;
            if (mask_row) score += mask_row[kp];
            if (score == -std::numeric_limits<float>::infinity()) continue;
            const float m_new = std::max(m_val, score);
            const float alpha = (m_val == -std::numeric_limits<float>::infinity())
                ? 0.0f
                : std::exp(m_val - m_new);
            const float p = std::exp(score - m_new);
            m_val = m_new;
            l_val = l_val * alpha + p;
            const float* vr = load_kv_row(v_base + kp * head_dim, kv_buf, head_dim);
            attn_online_acc_f32(acc, vr, alpha, p, head_dim);
        }

        std::memcpy(dst, acc, static_cast<size_t>(head_dim) * sizeof(float));
        if (l_val > 0.0f) {
            attn_scale_inplace_f32(dst, 1.0f / l_val, head_dim);
        }
    }
    return true;
}

extern "C" {

bool lggpu_rope_interleaved_f32(
    float* x,
    int64_t pos,
    int64_t n_heads,
    int64_t head_dim,
    int64_t rope_dim,
    float freq_base) {
    if (!x || n_heads <= 0 || head_dim <= 0 || rope_dim <= 0 || rope_dim > head_dim) {
        return false;
    }
    if ((rope_dim & 1) != 0 || freq_base <= 0.0f) return false;
    const int64_t pairs = rope_dim / 2;
    const float inv_dim = -2.0f / static_cast<float>(rope_dim);
    std::vector<float> cos_tab(static_cast<size_t>(pairs));
    std::vector<float> sin_tab(static_cast<size_t>(pairs));
    for (int64_t i = 0; i < pairs; ++i) {
        const float freq = std::pow(freq_base, static_cast<float>(i) * inv_dim);
        const float ang = static_cast<float>(pos) * freq;
        cos_tab[static_cast<size_t>(i)] = std::cos(ang);
        sin_tab[static_cast<size_t>(i)] = std::sin(ang);
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_heads * pairs >= 2048)
#endif
    for (int64_t h = 0; h < n_heads; ++h) {
        float* row = x + h * head_dim;
        for (int64_t i = 0; i < pairs; ++i) {
            const float c = cos_tab[static_cast<size_t>(i)];
            const float s = sin_tab[static_cast<size_t>(i)];
            const float x0 = row[2 * i];
            const float x1 = row[2 * i + 1];
            row[2 * i] = x0 * c - x1 * s;
            row[2 * i + 1] = x0 * s + x1 * c;
        }
    }
    return true;
}

bool lggpu_sdpa_f32(
    float* out,
    const float* q,
    const float* k,
    const float* v,
    const float* mask,
    int64_t batch,
    int64_t n_q_heads,
    int64_t n_kv_heads,
    int64_t q_len,
    int64_t kv_len,
    int64_t head_dim,
    float scale,
    bool causal) {
    return sdpa_impl<float>(
        out, q, k, v, mask, batch, n_q_heads, n_kv_heads, q_len, kv_len, head_dim, scale, causal,
        [](const float* src, float* /*tmp*/, int64_t /*d*/) { return src; });
}

bool lggpu_sdpa_f16kv_f32(
    float* out,
    const float* q,
    const uint16_t* k_f16,
    const uint16_t* v_f16,
    const float* mask,
    int64_t batch,
    int64_t n_q_heads,
    int64_t n_kv_heads,
    int64_t q_len,
    int64_t kv_len,
    int64_t head_dim,
    float scale,
    bool causal) {
    if (!out || !q || !k_f16 || !v_f16) return false;
    if (batch <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || q_len <= 0 || kv_len <= 0 || head_dim <= 0) {
        return false;
    }
    if ((n_q_heads % n_kv_heads) != 0) return false;

    const int64_t group = n_q_heads / n_kv_heads;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int64_t q_head_stride = q_len * head_dim;
    const int64_t q_batch_stride = n_q_heads * q_head_stride;
    const int64_t kv_head_stride = kv_len * head_dim;
    const int64_t kv_batch_stride = n_kv_heads * kv_head_stride;
    const int64_t total_rows = batch * n_q_heads * q_len;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_rows * kv_len >= 4096)
#endif
    for (int64_t idx = 0; idx < total_rows; ++idx) {
        const int64_t qp = idx % q_len;
        const int64_t bh = idx / q_len;
        const int64_t qh = bh % n_q_heads;
        const int64_t bi = bh / n_q_heads;
        const int64_t kvh = qh / group;

        const float* qr = q + bi * q_batch_stride + qh * q_head_stride + qp * head_dim;
        const uint16_t* k_base = k_f16 + bi * kv_batch_stride + kvh * kv_head_stride;
        const uint16_t* v_base = v_f16 + bi * kv_batch_stride + kvh * kv_head_stride;
        const float* mask_row = mask ? (mask + qp * kv_len) : nullptr;
        float* dst = out + bi * q_batch_stride + qh * q_head_stride + qp * head_dim;

        const int64_t max_kp = causal ? std::min<int64_t>(kv_len, (kv_len - q_len) + qp + 1) : kv_len;

        float acc_stack[256];
        std::vector<float> acc_heap;
        float* acc = acc_stack;
        if (head_dim > 256) {
            acc_heap.assign(static_cast<size_t>(head_dim), 0.0f);
            acc = acc_heap.data();
        } else {
            std::memset(acc_stack, 0, static_cast<size_t>(head_dim) * sizeof(float));
        }

        float m_val = -std::numeric_limits<float>::infinity();
        float l_val = 0.0f;
        for (int64_t kp = 0; kp < max_kp; ++kp) {
            float score = attn_dot_f16_f32(qr, k_base + kp * head_dim, head_dim) * eff_scale;
            if (mask_row) score += mask_row[kp];
            if (score == -std::numeric_limits<float>::infinity()) continue;
            const float m_new = std::max(m_val, score);
            const float alpha = (m_val == -std::numeric_limits<float>::infinity())
                ? 0.0f
                : std::exp(m_val - m_new);
            const float p = std::exp(score - m_new);
            m_val = m_new;
            l_val = l_val * alpha + p;
            attn_online_acc_f16_f32(acc, v_base + kp * head_dim, alpha, p, head_dim);
        }

        std::memcpy(dst, acc, static_cast<size_t>(head_dim) * sizeof(float));
        if (l_val > 0.0f) {
            attn_scale_inplace_f32(dst, 1.0f / l_val, head_dim);
        }
    }
    return true;
}

bool lggpu_qk_norm_f32(
    float* x,
    const float* weight,
    int64_t n_heads,
    int64_t head_dim,
    float eps,
    bool add_one) {
    if (!x || n_heads <= 0 || head_dim <= 0) return false;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_heads * head_dim >= 4096)
#endif
    for (int64_t h = 0; h < n_heads; ++h) {
        float* row = x + h * head_dim;
        const float ss = attn_dot_f32(row, row, head_dim);
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + eps);
        if (!weight) {
            attn_scale_inplace_f32(row, inv, head_dim);
        } else {
            int64_t i = 0;
#if defined(__loongarch_sx)
            const __m128 vinv = attn_splat_f32(inv);
            const __m128 vone = attn_splat_f32(1.0f);
            for (; i + 4 <= head_dim; i += 4) {
                __m128 vw = attn_ld_f32(weight + i);
                if (add_one) vw = __lsx_vfadd_s(vw, vone);
                const __m128 vx = attn_ld_f32(row + i);
                __lsx_vst(__lsx_vfmul_s(__lsx_vfmul_s(vx, vinv), vw), row + i, 0);
            }
#endif
            for (; i < head_dim; ++i) {
                const float w = add_one ? (1.0f + weight[i]) : weight[i];
                row[i] = row[i] * inv * w;
            }
        }
    }
    return true;
}

bool lggpu_gqa_decode_f32(
    float* out,
    const float* q,
    const float* k_cache,
    const float* v_cache,
    int64_t n_q_heads,
    int64_t n_kv_heads,
    int64_t kv_len,
    int64_t kv_stride_head,
    int64_t head_dim,
    float scale,
    int64_t window) {
    return gqa_decode_impl<float>(
        out, q, k_cache, v_cache, n_q_heads, n_kv_heads, kv_len, kv_stride_head,
        head_dim, scale, window,
        [](const float* src, float* /*tmp*/, int64_t /*d*/) { return src; });
}

bool lggpu_gqa_decode_f16kv_f32(
    float* out,
    const float* q,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
    int64_t n_q_heads,
    int64_t n_kv_heads,
    int64_t kv_len,
    int64_t kv_stride_head,
    int64_t head_dim,
    float scale,
    int64_t window) {
    if (!out || !q || !k_cache_f16 || !v_cache_f16) return false;
    if (n_q_heads <= 0 || n_kv_heads <= 0 || kv_len <= 0 || head_dim <= 0) return false;
    if ((n_q_heads % n_kv_heads) != 0) return false;
    const int64_t kvh_stride = (kv_stride_head > 0) ? kv_stride_head : (kv_len * head_dim);
    if (kvh_stride < kv_len * head_dim) return false;

    const int64_t group = n_q_heads / n_kv_heads;
    const int64_t start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    const int64_t span = kv_len - start;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    int64_t tiles_per_head = 1;
    if (span >= 256) {
        if (n_kv_heads == 1) tiles_per_head = 4;
        else if (n_kv_heads == 2) tiles_per_head = 4;
        else if (n_kv_heads < 4) tiles_per_head = 2;
    }
    const int64_t total_tasks = n_kv_heads * tiles_per_head;
    const int64_t tile_len = (span + tiles_per_head - 1) / tiles_per_head;

    std::vector<float> part_m(
        static_cast<size_t>(total_tasks) * static_cast<size_t>(group),
        -std::numeric_limits<float>::infinity());
    std::vector<float> part_l(
        static_cast<size_t>(total_tasks) * static_cast<size_t>(group), 0.0f);
    std::vector<float> part_acc(
        static_cast<size_t>(total_tasks) * static_cast<size_t>(group) * static_cast<size_t>(head_dim),
        0.0f);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_tasks >= 2 && span >= 64)
#endif
    for (int64_t tid = 0; tid < total_tasks; ++tid) {
        const int64_t kh = tid / tiles_per_head;
        const int64_t tl = tid % tiles_per_head;
        const int64_t p0 = start + tl * tile_len;
        const int64_t p1 = std::min<int64_t>(kv_len, p0 + tile_len);
        if (p0 >= p1) continue;
        const int64_t cnt = p1 - p0;

        const uint16_t* k_head = k_cache_f16 + kh * kvh_stride;
        const uint16_t* v_head = v_cache_f16 + kh * kvh_stride;
        const int64_t qh0 = kh * group;
        const float* q_base = q + qh0 * head_dim;

        float* m_ptr = part_m.data() + static_cast<size_t>(tid) * static_cast<size_t>(group);
        float* l_ptr = part_l.data() + static_cast<size_t>(tid) * static_cast<size_t>(group);
        float* acc_ptr =
            part_acc.data() + static_cast<size_t>(tid) * static_cast<size_t>(group) * static_cast<size_t>(head_dim);

        std::vector<float> scores(static_cast<size_t>(cnt) * static_cast<size_t>(group));

        // Pass 1: fused in-register FP16 decode + multi-head dot (no kv_buf round-trip).
        for (int64_t i = 0; i < cnt; ++i) {
            float* sr = scores.data() + static_cast<size_t>(i) * static_cast<size_t>(group);
            attn_gqa_dot_f16_group(sr, q_base, k_head + (p0 + i) * head_dim, group, head_dim, eff_scale);
            for (int64_t gi = 0; gi < group; ++gi) {
                if (sr[gi] > m_ptr[gi]) m_ptr[gi] = sr[gi];
            }
        }
        for (int64_t i = 0; i < cnt; ++i) {
            float* sr = scores.data() + static_cast<size_t>(i) * static_cast<size_t>(group);
            for (int64_t gi = 0; gi < group; ++gi) {
                const float p = std::exp(sr[gi] - m_ptr[gi]);
                sr[gi] = p;
                l_ptr[gi] += p;
            }
        }
        // Pass 2: fused in-register FP16 decode + multi-head axpy (no kv_buf round-trip).
        for (int64_t i = 0; i < cnt; ++i) {
            const float* sr = scores.data() + static_cast<size_t>(i) * static_cast<size_t>(group);
            attn_gqa_axpy_f16_group(acc_ptr, v_head + (p0 + i) * head_dim, sr, group, head_dim);
        }
    }

    for (int64_t kh = 0; kh < n_kv_heads; ++kh) {
        const int64_t qh0 = kh * group;
        for (int64_t gi = 0; gi < group; ++gi) {
            float m_g = -std::numeric_limits<float>::infinity();
            for (int64_t tl = 0; tl < tiles_per_head; ++tl) {
                const int64_t tid = kh * tiles_per_head + tl;
                m_g = std::max(m_g, part_m[static_cast<size_t>(tid) * static_cast<size_t>(group) + static_cast<size_t>(gi)]);
            }
            float* dst = out + (qh0 + gi) * head_dim;
            std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
            float l_g = 0.0f;
            for (int64_t tl = 0; tl < tiles_per_head; ++tl) {
                const int64_t tid = kh * tiles_per_head + tl;
                const float l_t = part_l[static_cast<size_t>(tid) * static_cast<size_t>(group) + static_cast<size_t>(gi)];
                if (l_t <= 0.0f) continue;
                const float m_t = part_m[static_cast<size_t>(tid) * static_cast<size_t>(group) + static_cast<size_t>(gi)];
                const float w = std::exp(m_t - m_g);
                l_g += l_t * w;
                const float* src =
                    part_acc.data() +
                    (static_cast<size_t>(tid) * static_cast<size_t>(group) + static_cast<size_t>(gi)) *
                        static_cast<size_t>(head_dim);
                attn_axpy_f32(dst, src, w, head_dim);
            }
            if (l_g > 0.0f) attn_scale_inplace_f32(dst, 1.0f / l_g, head_dim);
        }
    }
    return true;
}

bool lggpu_kv_append_f32(
    float* k_cache,
    float* v_cache,
    const float* k_new,
    const float* v_new,
    int64_t n_kv_heads,
    int64_t seq_len,
    int64_t pos_offset,
    int64_t max_kv_len,
    int64_t head_dim) {
    if (!k_cache || !v_cache || !k_new || !v_new) return false;
    if (n_kv_heads <= 0 || seq_len <= 0 || pos_offset < 0 || max_kv_len <= 0 || head_dim <= 0) {
        return false;
    }
    if (pos_offset + seq_len > max_kv_len) return false;
    const size_t copy_bytes = static_cast<size_t>(seq_len * head_dim) * sizeof(float);
    const int64_t src_stride = seq_len * head_dim;
    const int64_t dst_stride = max_kv_len * head_dim;
    const int64_t dst_off = pos_offset * head_dim;
    for (int64_t kh = 0; kh < n_kv_heads; ++kh) {
        std::memcpy(k_cache + kh * dst_stride + dst_off, k_new + kh * src_stride, copy_bytes);
        std::memcpy(v_cache + kh * dst_stride + dst_off, v_new + kh * src_stride, copy_bytes);
    }
    return true;
}

bool lggpu_kv_append_f16_from_f32(
    uint16_t* k_cache_f16,
    uint16_t* v_cache_f16,
    const float* k_new,
    const float* v_new,
    int64_t n_kv_heads,
    int64_t seq_len,
    int64_t pos_offset,
    int64_t max_kv_len,
    int64_t head_dim) {
    if (!k_cache_f16 || !v_cache_f16 || !k_new || !v_new) return false;
    if (n_kv_heads <= 0 || seq_len <= 0 || pos_offset < 0 || max_kv_len <= 0 || head_dim <= 0) {
        return false;
    }
    if (pos_offset + seq_len > max_kv_len) return false;
    const int64_t count = seq_len * head_dim;
    const int64_t dst_stride = max_kv_len * head_dim;
    const int64_t dst_off = pos_offset * head_dim;
    for (int64_t kh = 0; kh < n_kv_heads; ++kh) {
        uint16_t* kd = k_cache_f16 + kh * dst_stride + dst_off;
        uint16_t* vd = v_cache_f16 + kh * dst_stride + dst_off;
        const float* ks = k_new + kh * count;
        const float* vs = v_new + kh * count;
        for (int64_t i = 0; i < count; ++i) {
            kd[i] = attn_f32_to_fp16(ks[i]);
            vd[i] = attn_f32_to_fp16(vs[i]);
        }
    }
    return true;
}

#ifndef LGGPU_ATTN_STANDALONE
#if defined(__loongarch_sx)
static inline __m128 fa_lsx_expf(__m128 x) {
    const __m128 r = attn_splat_f32(0x1.8p23f);
    const __m128 z = __lsx_vfmadd_s(x, attn_splat_f32(0x1.715476p+0f), r);
    const __m128 n = __lsx_vfsub_s(z, r);
    const __m128 b = __lsx_vfmadd_s(
        n, attn_splat_f32(-0x1.7f7d1cp-20f),
        __lsx_vfmadd_s(n, attn_splat_f32(-0x1.62e4p-1f), x));
    const __m128i e = __lsx_vslli_w(reinterpret_cast<__m128i>(z), 23);
    const __m128 k = reinterpret_cast<__m128>(
        __lsx_vadd_w(e, reinterpret_cast<__m128i>(attn_splat_f32(1.0f))));
    const __m128 u = __lsx_vfmul_s(b, b);
    const __m128 p1 = __lsx_vfmadd_s(attn_splat_f32(0x1.0e4020p-7f), b, attn_splat_f32(0x1.573e2ep-5f));
    const __m128 p2 = __lsx_vfmadd_s(attn_splat_f32(0x1.555e66p-3f), b, attn_splat_f32(0x1.fffdb6p-2f));
    const __m128 j = __lsx_vfmadd_s(
        __lsx_vfmadd_s(p1, u, p2), u, __lsx_vfmul_s(attn_splat_f32(0x1.ffffecp-1f), b));
    return __lsx_vfmadd_s(j, k, k);
}
#endif

static inline void fa_convert_f16_or_f32_row(const void* src, float* dst, int64_t n, bool is_f16) {
    if (!is_f16) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    const uint16_t* h = static_cast<const uint16_t*>(src);
    int64_t i = 0;
#if defined(__loongarch_sx)
    for (; i + 7 < n; i += 8) {
        const __m128i hv = __lsx_vld(static_cast<const void*>(h + i), 0);
        __lsx_vst(reinterpret_cast<__m128i>(__lsx_vfcvtl_s_h(hv)), dst + i, 0);
        __lsx_vst(reinterpret_cast<__m128i>(__lsx_vfcvth_s_h(hv)), dst + i + 4, 0);
    }
#endif
    for (; i < n; ++i) dst[i] = attn_fp16_to_f32(h[i]);
}

bool lggpu_attn_prefill_w8a8(
    int64_t seq,
    int64_t n_kv,
    int64_t n_q_heads,
    int64_t n_kv_heads,
    int64_t head_dim,
    float scale,
    const float* q,
    size_t q_nb1,
    size_t q_nb2,
    const void* k,
    size_t k_nb1,
    size_t k_nb2,
    bool k_is_f16,
    const void* v,
    size_t v_nb1,
    size_t v_nb2,
    bool v_is_f16,
    const uint16_t* mask_f16,
    size_t mask_nb1,
    float* out,
    size_t out_nb1,
    size_t out_nb2) {
    if (!q || !k || !v || !out || seq < 64 || n_kv < 64 || n_kv_heads <= 0 ||
        n_q_heads <= 0 || (n_q_heads % n_kv_heads) != 0 || head_dim != 128) {
        return false;
    }
    const int64_t group = n_q_heads / n_kv_heads;

    // Detect standard lower-triangular F16 causal mask (0x0000 on t<=qp, 0xfc00 on t>qp).
    // Cuts softmax/mask/exp work in half, skips full F16->F32 mask conversion, and enables
    // causal Q-block tiling (each block q0..q0+qb only attends to K/V[0..q0+qb)).
    bool is_causal = false;
    if (mask_f16 && seq == n_kv) {
        is_causal = true;
        const size_t stride_e = mask_nb1 / sizeof(uint16_t);
        if ((mask_nb1 % sizeof(uint16_t)) != 0) {
            is_causal = false;
        } else {
            for (int64_t qp = 0; qp < seq && is_causal; ++qp) {
                const uint16_t* mr = mask_f16 + static_cast<size_t>(qp) * stride_e;
                if (mr[qp] != 0x0000u || (qp + 1 < seq && mr[qp + 1] != 0xfc00u) ||
                    (qp > 0 && mr[0] != 0x0000u) || (qp + 1 < seq && mr[seq - 1] != 0xfc00u)) {
                    is_causal = false;
                }
            }
        }
    }

    int64_t q_blk = seq;
    if (is_causal && seq >= 256) {
        q_blk = 128;
        if (const char* env = std::getenv("LGGPU_ATTN_QBLK")) {
            const long long v = std::strtoll(env, nullptr, 10);
            if (v == 0) q_blk = seq;
            else if (v >= 64) q_blk = std::min<int64_t>(seq, static_cast<int64_t>(v));
        }
    }
    const int64_t m_grp_max = group * q_blk;

    constexpr int64_t kScoreStripRows = 256;
    const int64_t scores_rows_max = std::min<int64_t>(m_grp_max, kScoreStripRows);

    thread_local std::vector<float> q_grp, k_f32, v_f32, scores, o_grp, mask_f32;
    thread_local std::vector<int8_t> k_i8, v_i8, p_i8;
    thread_local std::vector<float> k_sc, v_sc, p_sc;
    q_grp.resize(static_cast<size_t>(m_grp_max * head_dim));
    k_f32.resize(static_cast<size_t>(n_kv * head_dim));
    v_f32.resize(static_cast<size_t>(n_kv * head_dim));
    scores.resize(static_cast<size_t>(scores_rows_max * n_kv));
    o_grp.resize(static_cast<size_t>(m_grp_max * head_dim));
    k_i8.resize(static_cast<size_t>(n_kv * head_dim));
    v_i8.resize(static_cast<size_t>(head_dim * n_kv));
    p_i8.resize(static_cast<size_t>(m_grp_max * n_kv));
    k_sc.resize(static_cast<size_t>(n_kv));
    v_sc.resize(static_cast<size_t>(head_dim));
    p_sc.resize(static_cast<size_t>(m_grp_max));
    if (mask_f16 && !is_causal) mask_f32.resize(static_cast<size_t>(seq * n_kv));

    // Capture raw pointers before OpenMP parallel regions (worker threads have
    // their own empty thread_local vector instances).
    float* q_grp_p = q_grp.data();
    float* k_f32_p = k_f32.data();
    float* v_f32_p = v_f32.data();
    float* scores_p = scores.data();
    float* o_grp_p = o_grp.data();
    int8_t* k_i8_p = k_i8.data();
    int8_t* v_i8_p = v_i8.data();
    int8_t* p_i8_p = p_i8.data();
    float* k_sc_p = k_sc.data();
    float* v_sc_p = v_sc.data();
    float* p_sc_p = p_sc.data();
    float* mask_f32_p = (mask_f16 && !is_causal) ? mask_f32.data() : nullptr;

    const char* q_bytes = reinterpret_cast<const char*>(q);
    const char* k_bytes = reinterpret_cast<const char*>(k);
    const char* v_bytes = reinterpret_cast<const char*>(v);
    const char* m_bytes = reinterpret_cast<const char*>(mask_f16);
    char* o_bytes = reinterpret_cast<char*>(out);

    if (mask_f32_p) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t qp = 0; qp < seq; ++qp) {
            const void* mrow = m_bytes + static_cast<size_t>(qp) * mask_nb1;
            fa_convert_f16_or_f32_row(mrow, mask_f32_p + qp * n_kv, n_kv, true);
        }
    }

    for (int64_t g = 0; g < n_kv_heads; ++g) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t t = 0; t < n_kv; ++t) {
            fa_convert_f16_or_f32_row(
                k_bytes + static_cast<size_t>(t) * k_nb1 + static_cast<size_t>(g) * k_nb2,
                k_f32_p + t * head_dim, head_dim, k_is_f16);
        }
        lggpu_quant_rowwise_f32_i8(k_f32_p, k_i8_p, k_sc_p, n_kv, head_dim);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t t = 0; t < n_kv; ++t) {
            fa_convert_f16_or_f32_row(
                v_bytes + static_cast<size_t>(t) * v_nb1 + static_cast<size_t>(g) * v_nb2,
                v_f32_p + t * head_dim, head_dim, v_is_f16);
        }

        std::vector<float> v_amax(static_cast<size_t>(head_dim), 0.0f);
        std::vector<float> v_inv(static_cast<size_t>(head_dim));
        int64_t prev_kv_end = 0;

        for (int64_t q0 = 0; q0 < seq; q0 += q_blk) {
            const int64_t qb = std::min<int64_t>(q_blk, seq - q0);
            const int64_t kv_end = is_causal ? std::min<int64_t>(n_kv, q0 + qb) : n_kv;
            const int64_t m_grp = group * qb;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) collapse(2)
#endif
            for (int64_t hl = 0; hl < group; ++hl) {
                for (int64_t i = 0; i < qb; ++i) {
                    const int64_t h = g * group + hl;
                    const int64_t qp = q0 + i;
                    const char* qr = q_bytes + static_cast<size_t>(qp) * q_nb1 + static_cast<size_t>(h) * q_nb2;
                    std::memcpy(q_grp_p + (hl * qb + i) * head_dim, qr, static_cast<size_t>(head_dim) * sizeof(float));
                }
            }

            // Strip Q*K^T + fused softmax->i8 in 256-row strips (matching MSTRIP=256)
            // so the float score strip (<= 1 MB at n_kv=1024) stays hot in L3 cache.
            const int64_t r_step = kScoreStripRows;
            for (int64_t r0 = 0; r0 < m_grp; r0 += r_step) {
                const int64_t rb = std::min<int64_t>(r_step, m_grp - r0);
                if (!lggpu_gemm_w8a8_ex(
                        rb, kv_end, head_dim, q_grp_p + r0 * head_dim,
                        k_i8_p, k_sc_p, scores_p, nullptr, 0, false, false)) {
                    return false;
                }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for (int64_t ri = 0; ri < rb; ++ri) {
                    const int64_t r = r0 + ri;
                    const int64_t qp = q0 + (r % qb);
                    float* row = scores_p + ri * kv_end;
                    int8_t* qrow = p_i8_p + r * kv_end;
                const int64_t len = is_causal ? std::min<int64_t>(kv_end, qp + 1) : kv_end;
                const float* mrow = mask_f32_p ? (mask_f32_p + qp * n_kv) : nullptr;
                float mx = -1e38f;
                float eff_scale = scale;
                if (mrow) {
                    int64_t t = 0;
#if defined(__loongarch_sx)
                    const __m128 vscale = attn_splat_f32(scale);
                    __m128 vmx = attn_splat_f32(-1e38f);
                    for (; t + 3 < len; t += 4) {
                        const __m128 sv = __lsx_vfmul_s(attn_ld_f32(row + t), vscale);
                        const __m128 val = __lsx_vfadd_s(sv, attn_ld_f32(mrow + t));
                        __lsx_vst(reinterpret_cast<__m128i>(val), row + t, 0);
                        vmx = __lsx_vfmax_s(vmx, val);
                    }
                    __m128 t0 = __lsx_vfmax_s(vmx, reinterpret_cast<__m128>(__lsx_vshuf4i_w(reinterpret_cast<__m128i>(vmx), 0x0E)));
                    t0 = __lsx_vfmax_s(t0, reinterpret_cast<__m128>(__lsx_vshuf4i_w(reinterpret_cast<__m128i>(t0), 0x01)));
                    __lsx_vstelm_w(reinterpret_cast<__m128i>(t0), &mx, 0, 0);
#endif
                    for (; t < len; ++t) {
                        const float val = row[t] * scale + mrow[t];
                        row[t] = val;
                        if (val > mx) mx = val;
                    }
                    eff_scale = 1.0f;
                } else {
                    // Read-only 4x-unrolled LSX max scan (no store, no scale multiply).
                    int64_t t = 0;
#if defined(__loongarch_sx)
                    __m128 vmx0 = attn_splat_f32(-1e38f);
                    __m128 vmx1 = attn_splat_f32(-1e38f);
                    __m128 vmx2 = attn_splat_f32(-1e38f);
                    __m128 vmx3 = attn_splat_f32(-1e38f);
                    for (; t + 15 < len; t += 16) {
                        vmx0 = __lsx_vfmax_s(vmx0, attn_ld_f32(row + t + 0));
                        vmx1 = __lsx_vfmax_s(vmx1, attn_ld_f32(row + t + 4));
                        vmx2 = __lsx_vfmax_s(vmx2, attn_ld_f32(row + t + 8));
                        vmx3 = __lsx_vfmax_s(vmx3, attn_ld_f32(row + t + 12));
                    }
                    __m128 vmx = __lsx_vfmax_s(__lsx_vfmax_s(vmx0, vmx1), __lsx_vfmax_s(vmx2, vmx3));
                    for (; t + 3 < len; t += 4) {
                        vmx = __lsx_vfmax_s(vmx, attn_ld_f32(row + t));
                    }
                    __m128 t0 = __lsx_vfmax_s(vmx, reinterpret_cast<__m128>(__lsx_vshuf4i_w(reinterpret_cast<__m128i>(vmx), 0x0E)));
                    t0 = __lsx_vfmax_s(t0, reinterpret_cast<__m128>(__lsx_vshuf4i_w(reinterpret_cast<__m128i>(t0), 0x01)));
                    __lsx_vstelm_w(reinterpret_cast<__m128i>(t0), &mx, 0, 0);
#endif
                    for (; t < len; ++t) {
                        const float val = row[t];
                        if (val > mx) mx = val;
                    }
                }
                // Fused exp + sum + direct INT8 quantization:
                // Since max(p) = exp(0)/sum = 1/sum, sum cancels in p / (max(p)/127) = 127 * exp(d).
                float sum = 0.0f;
                int64_t t = 0;
#if defined(__loongarch_sx)
                const __m128 vmx = attn_splat_f32(mx);
                const __m128 vesc = attn_splat_f32(eff_scale);
                const __m128 vclamp = attn_splat_f32(-80.0f);
                const __m128 v127 = attn_splat_f32(127.0f);
                const __m128i k0 = __lsx_vreplgr2vr_w(0);
                const __m128i k127 = __lsx_vreplgr2vr_w(127);
                __m128 vsum0 = attn_splat_f32(0.0f);
                __m128 vsum1 = attn_splat_f32(0.0f);
                auto pack4b_u = [&](__m128 e) -> int32_t {
                    __m128i qi = __lsx_vftint_w_s(__lsx_vfmul_s(e, v127));
                    qi = __lsx_vmax_w(k0, __lsx_vmin_w(k127, qi));
                    const __m128i h = __lsx_vpickev_h(qi, qi);
                    const __m128i b = __lsx_vpickev_b(h, h);
                    return __lsx_vpickve2gr_w(b, 0);
                };
                for (; t + 7 < len; t += 8) {
                    const __m128 d0 = __lsx_vfmax_s(__lsx_vfmul_s(__lsx_vfsub_s(attn_ld_f32(row + t), vmx), vesc), vclamp);
                    const __m128 d1 = __lsx_vfmax_s(__lsx_vfmul_s(__lsx_vfsub_s(attn_ld_f32(row + t + 4), vmx), vesc), vclamp);
                    const __m128 e0 = fa_lsx_expf(d0);
                    const __m128 e1 = fa_lsx_expf(d1);
                    vsum0 = __lsx_vfadd_s(vsum0, e0);
                    vsum1 = __lsx_vfadd_s(vsum1, e1);
                    const int32_t w0 = pack4b_u(e0);
                    const int32_t w1 = pack4b_u(e1);
                    std::memcpy(qrow + t, &w0, 4);
                    std::memcpy(qrow + t + 4, &w1, 4);
                }
                for (; t + 3 < len; t += 4) {
                    const __m128 d0 = __lsx_vfmax_s(__lsx_vfmul_s(__lsx_vfsub_s(attn_ld_f32(row + t), vmx), vesc), vclamp);
                    const __m128 e0 = fa_lsx_expf(d0);
                    vsum0 = __lsx_vfadd_s(vsum0, e0);
                    const int32_t w0 = pack4b_u(e0);
                    std::memcpy(qrow + t, &w0, 4);
                }
                const __m128 vsum = __lsx_vfadd_s(vsum0, vsum1);
                __m128 t0 = __lsx_vfadd_s(vsum, reinterpret_cast<__m128>(__lsx_vshuf4i_w(reinterpret_cast<__m128i>(vsum), 0x0E)));
                t0 = __lsx_vfadd_s(t0, reinterpret_cast<__m128>(__lsx_vshuf4i_w(reinterpret_cast<__m128i>(t0), 0x01)));
                __lsx_vstelm_w(reinterpret_cast<__m128i>(t0), &sum, 0, 0);
#endif
                for (; t < len; ++t) {
                    const float d = (row[t] - mx) * eff_scale;
                    const float e = (d > -80.0f) ? std::exp(d) : 0.0f;
                    sum += e;
                    int qv = static_cast<int>(std::lrintf(e * 127.0f));
                    qv = qv < 0 ? 0 : (qv > 127 ? 127 : qv);
                    qrow[t] = static_cast<int8_t>(qv);
                }
                p_sc_p[r] = sum > 0.0f ? (1.0f / (127.0f * sum)) : 0.0f;
                if (len < kv_end) {
                    std::memset(qrow + len, 0, static_cast<size_t>(kv_end - len));
                }
                }
            }

            // Incremental contiguous-read LSX column amax (scans each V row once per head).
#if defined(__loongarch_sx)
            const __m128i abs_mask = __lsx_vreplgr2vr_w(0x7fffffff);
            for (int64_t t = prev_kv_end; t < kv_end; ++t) {
                const float* vr = v_f32_p + t * head_dim;
                for (int64_t d = 0; d < head_dim; d += 4) {
                    const __m128 av = reinterpret_cast<__m128>(
                        __lsx_vand_v(reinterpret_cast<__m128i>(attn_ld_f32(vr + d)), abs_mask));
                    const __m128 mx = __lsx_vfmax_s(attn_ld_f32(v_amax.data() + d), av);
                    __lsx_vst(reinterpret_cast<__m128i>(mx), v_amax.data() + d, 0);
                }
            }
#else
            for (int64_t t = prev_kv_end; t < kv_end; ++t) {
                const float* vr = v_f32_p + t * head_dim;
                for (int64_t d = 0; d < head_dim; ++d) {
                    const float a = std::fabs(vr[d]);
                    if (a > v_amax[static_cast<size_t>(d)]) v_amax[static_cast<size_t>(d)] = a;
                }
            }
#endif
            prev_kv_end = kv_end;

            for (int64_t d = 0; d < head_dim; ++d) {
                const float amax = v_amax[static_cast<size_t>(d)];
                const float sc = amax > 1e-8f ? (amax / 127.0f) : 1.0f;
                v_sc_p[d] = sc;
                v_inv[static_cast<size_t>(d)] = 1.0f / sc;
            }
            const float* v_inv_p = v_inv.data();

            // Contiguous-read LSX 4x4-tile transpose-quantize into v_i8[head_dim, kv_end].
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int64_t d = 0; d < head_dim; d += 4) {
#if defined(__loongarch_sx)
                const __m128 inv_v = attn_ld_f32(v_inv_p + d);
                const __m128i kmin = __lsx_vreplgr2vr_w(-127);
                const __m128i kmax = __lsx_vreplgr2vr_w(127);
                int8_t* r0 = v_i8_p + (d + 0) * kv_end;
                int8_t* r1 = v_i8_p + (d + 1) * kv_end;
                int8_t* r2 = v_i8_p + (d + 2) * kv_end;
                int8_t* r3 = v_i8_p + (d + 3) * kv_end;
                int64_t t = 0;
                for (; t + 3 < kv_end; t += 4) {
                    auto q4 = [&](int64_t row) -> __m128i {
                        const __m128 vv = __lsx_vfmul_s(attn_ld_f32(v_f32_p + row * head_dim + d), inv_v);
                        const __m128i qi = __lsx_vftint_w_s(vv);
                        return __lsx_vmax_w(kmin, __lsx_vmin_w(kmax, qi));
                    };
                    const __m128i q0 = q4(t + 0);
                    const __m128i q1 = q4(t + 1);
                    const __m128i q2 = q4(t + 2);
                    const __m128i q3 = q4(t + 3);
                    const __m128i a0 = __lsx_vilvl_w(q1, q0);
                    const __m128i a1 = __lsx_vilvh_w(q1, q0);
                    const __m128i a2 = __lsx_vilvl_w(q3, q2);
                    const __m128i a3 = __lsx_vilvh_w(q3, q2);
                    auto pack4b = [](const __m128i x) -> int32_t {
                        const __m128i h = __lsx_vpickev_h(x, x);
                        const __m128i b = __lsx_vpickev_b(h, h);
                        return __lsx_vpickve2gr_w(b, 0);
                    };
                    const int32_t w0 = pack4b(__lsx_vilvl_d(a2, a0));
                    const int32_t w1 = pack4b(__lsx_vilvh_d(a2, a0));
                    const int32_t w2 = pack4b(__lsx_vilvl_d(a3, a1));
                    const int32_t w3 = pack4b(__lsx_vilvh_d(a3, a1));
                    std::memcpy(r0 + t, &w0, 4);
                    std::memcpy(r1 + t, &w1, 4);
                    std::memcpy(r2 + t, &w2, 4);
                    std::memcpy(r3 + t, &w3, 4);
                }
                for (; t < kv_end; ++t) {
                    for (int64_t dd = 0; dd < 4; ++dd) {
                        int qv = static_cast<int>(std::lrintf(v_f32_p[t * head_dim + d + dd] * v_inv_p[d + dd]));
                        qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
                        v_i8_p[(d + dd) * kv_end + t] = static_cast<int8_t>(qv);
                    }
                }
#else
                for (int64_t dd = 0; dd < 4; ++dd) {
                    int8_t* dst_r = v_i8_p + (d + dd) * kv_end;
                    const float inv = v_inv_p[d + dd];
                    for (int64_t t = 0; t < kv_end; ++t) {
                        int qv = static_cast<int>(std::lrintf(v_f32_p[t * head_dim + d + dd] * inv));
                        qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
                        dst_r[t] = static_cast<int8_t>(qv);
                    }
                }
#endif
            }

            // P*V uses pre-quantized int8 softmax probabilities directly (sum cancelled).
            if (!lggpu_gemm_w8a8_prequant_a(
                    m_grp, head_dim, kv_end, p_i8_p, p_sc_p, v_i8_p, v_sc_p, o_grp_p, nullptr, 0, false)) {
                return false;
            }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) collapse(2)
#endif
            for (int64_t hl = 0; hl < group; ++hl) {
                for (int64_t i = 0; i < qb; ++i) {
                    const int64_t h = g * group + hl;
                    const int64_t qp = q0 + i;
                    char* dr = o_bytes + static_cast<size_t>(h) * out_nb1 + static_cast<size_t>(qp) * out_nb2;
                    std::memcpy(dr, o_grp_p + (hl * qb + i) * head_dim, static_cast<size_t>(head_dim) * sizeof(float));
                }
            }
        }
    }
    return true;
}
#endif // !LGGPU_ATTN_STANDALONE

} // extern "C"
