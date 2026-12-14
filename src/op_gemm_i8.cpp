/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"
#include "rt_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <lsxintrin.h>

void lggpu_internal_invalidate_gemv_i8(uintptr_t lo, uintptr_t hi);
void lggpu_internal_invalidate_gemv_i4(uintptr_t lo, uintptr_t hi);
void lggpu_internal_invalidate_gemm_i8(uintptr_t lo, uintptr_t hi);
size_t lggpu_internal_trim_gemv_i8(size_t target_bytes);
size_t lggpu_internal_trim_gemv_i4(size_t target_bytes);
size_t lggpu_internal_trim_gemv_q4k(size_t target_bytes);
size_t lggpu_internal_trim_gemv_q6k(size_t target_bytes);
size_t lggpu_internal_trim_gemm_i8(size_t target_bytes);

namespace {

/* The multi-call async GEMM paths use set_slot/submit/wait, so they must hold
 * the runtime launch lock across the whole sequence.  The lock is declared
 * after the per-operator mutex, preserving the op -> launcher lock order used
 * by the synchronous paths. */
class RuntimeLaunchGuard {
public:
    RuntimeLaunchGuard() : held_(lggpu_rt_acquire() == 0) {}
    ~RuntimeLaunchGuard() {
        if (held_) lggpu_rt_release();
    }
    RuntimeLaunchGuard(const RuntimeLaunchGuard&) = delete;
    RuntimeLaunchGuard& operator=(const RuntimeLaunchGuard&) = delete;
    bool held() const { return held_; }

private:
    bool held_;
};

size_t b_cache_cap_bytes() {
    static const size_t cached = []() -> size_t {
        const char* s = std::getenv("LGGPU_BCACHE_MB");
        if (s && *s) {
            char* end = nullptr;
            long mb = std::strtol(s, &end, 10);
            if (end && *end == '\0' && mb >= 16) return static_cast<size_t>(mb) << 20;
        }
        return 1408ull << 20;
    }();
    return cached;
}

float outlier_guard_ratio() {
    static const float cached = []() -> float {
        const char* s = std::getenv("LGGPU_OUTLIER_RATIO");
        if (s && *s) {
            char* end = nullptr;
            float v = std::strtof(s, &end);
            if (end && *end == '\0' && v >= 8.0f) return v;
        }
        return 128.0f;
    }();
    return cached;
}

lggpu_bo* alloc_gtt_with_relief(size_t bytes) {
    if (lggpu_bo* bo = lggpu_rt_alloc_gtt(bytes, false)) return bo;
    lggpu_internal_trim_gemv_i8(bytes);
    lggpu_internal_trim_gemv_i4(bytes);
    lggpu_internal_trim_gemv_q4k(bytes);
    lggpu_internal_trim_gemv_q6k(bytes);
    lggpu_rt_release_free_list();
    return lggpu_rt_alloc_gtt(bytes, false);
}

struct SpikeEntry {
    int64_t col;
    int64_t row;
    float delta;
};

void apply_sparse_col_repairs(
    std::vector<SpikeEntry>& repairs,
    int64_t n,
    int64_t k,
    const int8_t* w_nk,
    const float* w_scale,
    float* out_f32) {
    if (repairs.empty()) return;
    std::sort(repairs.begin(), repairs.end(), [](const SpikeEntry& a, const SpikeEntry& b) {
        if (a.col != b.col) return a.col < b.col;
        return a.row < b.row;
    });
    std::vector<float> w_col(static_cast<size_t>(n));
    size_t idx = 0;
    using v4f = float __attribute__((vector_size(16)));
    while (idx < repairs.size()) {
        const int64_t col = repairs[idx].col;
        for (int64_t c = 0; c < n; ++c) {
            w_col[static_cast<size_t>(c)] =
                static_cast<float>(w_nk[static_cast<size_t>(c) * k + col]) * w_scale[c];
        }
        const int64_t n4 = n & ~3ll;
        while (idx < repairs.size() && repairs[idx].col == col) {
            const float delta = repairs[idx].delta;
            float* yr = out_f32 + repairs[idx].row * n;
            const v4f vdelta = {delta, delta, delta, delta};
            const float* wc = w_col.data();
            for (int64_t c = 0; c < n4; c += 4) {
                v4f vy, vw;
                std::memcpy(&vy, yr + c, 16);
                std::memcpy(&vw, wc + c, 16);
                vy += vdelta * vw;
                std::memcpy(yr + c, &vy, 16);
            }
            for (int64_t c = n4; c < n; ++c) {
                yr[c] += delta * wc[c];
            }
            ++idx;
        }
    }
}

bool f32_epi_enabled() {
    static const int cached = []() -> int {
        const char* s = std::getenv("LGGPU_F32_EPI");
        if (s && *s) return (s[0] != '0') ? 1 : 0;
        return 1;
    }();
    return cached != 0;
}

int pick_gemm32_kb(int64_t kc) {
    const int64_t need_kb = (kc + 15) / 16;
    static constexpr int kTiers[] = {
        16, 20, 32, 40, 48, 64, 72, 80, 96, 112, 128, 144, 180, 288};
    for (int t : kTiers) {
        if (t >= need_kb) return t;
    }
    return 288;
}

int64_t pick_gemm32_chunk_max(int64_t m_pad, int64_t k) {
    const size_t max_a_bytes = 48ull << 20;
    auto a_ok = [&](int kb) -> bool {
        return static_cast<size_t>(m_pad / 32) * static_cast<size_t>(kb) * 512ull <= max_a_bytes;
    };
    if (k > 2048 && k <= 2304 && a_ok(144)) return 2304;
    if (k > 2304 && k <= 2880 && a_ok(180)) return 2880;
    if (k > 2880 && k <= 4608 && a_ok(288)) return 4608;
    if ((k % 2880) == 0 && a_ok(180)) return 2880;
    if (k > 4608 && (k % 4608) != 0 && k >= 5120 && a_ok(288) &&
        (k % 1792) != 0 && (k % 2048) != 0) {
        return 4608;
    }
    if ((k % 1792) != 0 && k >= 2048) return 2048;
    return 1792;
}

const lggpu_kernel_image* load_gemm32_i32_img(int* io_kb) {
    int kb = *io_kb;
    char fname[64];
    if (kb == 112) {
        std::snprintf(fname, sizeof(fname), "gemm32_1024.lgb");
    } else {
        std::snprintf(fname, sizeof(fname), "gemm32_k%d.lgb", kb);
    }
    const lggpu_kernel_image* img = lggpu_rt_load_kernel(fname);
    if (img) return img;
    if (kb != 112) {
        *io_kb = 112;
        return lggpu_rt_load_kernel("gemm32_1024.lgb");
    }
    return nullptr;
}

const lggpu_kernel_image* load_gemm32_f32_img(int kb) {
    if (kb > 128) return nullptr;
    char fname[64];
    std::snprintf(fname, sizeof(fname), "gemm32_f32_k%d.lgb", kb);
    const lggpu_kernel_image* img = lggpu_rt_load_kernel(fname);
    if (img && lggpu_rt_kernel_arg_count(img) >= 11) return img;
    return nullptr;
}

struct BTileI8Entry {
    const int8_t* w_nk = nullptr;
    int64_t n_off = 0, nc_real = 0, nc_pad = 0, k_src = 0, k_off = 0, kc = 0;
    int kb_stride = 0;
    lggpu_bo* bo = nullptr;
    size_t bytes = 0;
    uint64_t stamp = 0;
};

struct BTileQ4Entry {
    const uint8_t* w_q4 = nullptr;
    const float* w_scales = nullptr;
    int64_t group_size = 0;
    int64_t n_off = 0, nc_real = 0, nc_pad = 0, k_src = 0, k_off = 0, kc = 0;
    int kb_stride = 0;
    lggpu_bo* bo = nullptr;
    std::vector<float> w_sc;
    size_t bytes = 0;
    uint64_t stamp = 0;
};

struct GemmI8State {
    std::mutex mu;
    lggpu_bo* a[2]{};
    size_t a_bytes[2]{};
    lggpu_bo* b[2]{};
    size_t b_bytes[2]{};
    lggpu_bo* c[2]{};
    size_t c_bytes[2]{};
    lggpu_bo* epi[2]{};
    size_t epi_bytes[2]{};
    lggpu_bo* tickets[2]{};
    size_t t_bytes[2]{};

    std::vector<BTileI8Entry> b_i8_cache;
    size_t b_i8_bytes = 0;
    std::vector<BTileQ4Entry> b_q4_cache;
    size_t b_q4_bytes = 0;
    uint64_t clock = 0;
} g_g32;

bool ensure_bo(lggpu_bo** bo, size_t* have, size_t want) {
    if (*bo && *have >= want) return true;
    if (*bo) lggpu_rt_free_internal(*bo);
    *bo = alloc_gtt_with_relief(want);
    if (!*bo) {
        *have = 0;
        return false;
    }
    *have = want;
    return true;
}

lggpu_bo* get_cached_b_i8(
    const int8_t* w_nk,
    int64_t n_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride) {
    for (BTileI8Entry& e : g_g32.b_i8_cache) {
        if (e.w_nk == w_nk && e.n_off == n_off && e.nc_real == nc_real &&
            e.nc_pad == nc_pad && e.k_src == k_src && e.k_off == k_off &&
            e.kc == kc && e.kb_stride == kb_stride) {
            e.stamp = ++g_g32.clock;
            return e.bo;
        }
    }
    const size_t want = static_cast<size_t>(nc_pad / 32) * static_cast<size_t>(kb_stride) * 128u * 4u;
    const size_t cap = b_cache_cap_bytes();
    if (!g_g32.b_i8_cache.empty() && g_g32.b_i8_bytes + want > cap) {
        lggpu_rt_sync();
    }
    while (!g_g32.b_i8_cache.empty() && g_g32.b_i8_bytes + want > cap) {
        size_t lru = 0;
        for (size_t i = 1; i < g_g32.b_i8_cache.size(); ++i) {
            if (g_g32.b_i8_cache[i].stamp < g_g32.b_i8_cache[lru].stamp) lru = i;
        }
        g_g32.b_i8_bytes -= g_g32.b_i8_cache[lru].bytes;
        lggpu_rt_free_internal(g_g32.b_i8_cache[lru].bo);
        g_g32.b_i8_cache.erase(g_g32.b_i8_cache.begin() + static_cast<long>(lru));
    }
    lggpu_bo* bo = alloc_gtt_with_relief(want);
    if (!bo) {
        if (!g_g32.b_i8_cache.empty()) lggpu_rt_sync();
        while (!bo && !g_g32.b_i8_cache.empty()) {
            size_t lru = 0;
            for (size_t i = 1; i < g_g32.b_i8_cache.size(); ++i) {
                if (g_g32.b_i8_cache[i].stamp < g_g32.b_i8_cache[lru].stamp) lru = i;
            }
            g_g32.b_i8_bytes -= g_g32.b_i8_cache[lru].bytes;
            lggpu_rt_free_internal(g_g32.b_i8_cache[lru].bo);
            g_g32.b_i8_cache.erase(g_g32.b_i8_cache.begin() + static_cast<long>(lru));
            bo = alloc_gtt_with_relief(want);
        }
    }
    if (!bo) return nullptr;
    lggpu_pack_b_nk_i8(w_nk, n_off, nc_real, nc_pad, k_src, k_off, kc, kb_stride,
                       static_cast<int32_t*>(bo->cpu));
    g_g32.b_i8_cache.push_back(BTileI8Entry{
        w_nk, n_off, nc_real, nc_pad, k_src, k_off, kc, kb_stride, bo, want, ++g_g32.clock});
    g_g32.b_i8_bytes += want;
    return bo;
}

const BTileQ4Entry* get_cached_b_q4(
    const uint8_t* w_q4,
    const float* w_scales,
    int64_t group_size,
    int64_t n_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride) {
    for (BTileQ4Entry& e : g_g32.b_q4_cache) {
        if (e.w_q4 == w_q4 && e.w_scales == w_scales && e.group_size == group_size &&
            e.n_off == n_off && e.nc_real == nc_real && e.nc_pad == nc_pad &&
            e.k_src == k_src && e.k_off == k_off && e.kc == kc && e.kb_stride == kb_stride) {
            e.stamp = ++g_g32.clock;
            return &e;
        }
    }
    const size_t want = static_cast<size_t>(nc_pad / 32) * static_cast<size_t>(kb_stride) * 128u * 4u;
    const size_t cap = b_cache_cap_bytes();
    if (!g_g32.b_q4_cache.empty() && g_g32.b_q4_bytes + want > cap) {
        lggpu_rt_sync();
    }
    while (!g_g32.b_q4_cache.empty() && g_g32.b_q4_bytes + want > cap) {
        size_t lru = 0;
        for (size_t i = 1; i < g_g32.b_q4_cache.size(); ++i) {
            if (g_g32.b_q4_cache[i].stamp < g_g32.b_q4_cache[lru].stamp) lru = i;
        }
        g_g32.b_q4_bytes -= g_g32.b_q4_cache[lru].bytes;
        lggpu_rt_free_internal(g_g32.b_q4_cache[lru].bo);
        g_g32.b_q4_cache.erase(g_g32.b_q4_cache.begin() + static_cast<long>(lru));
    }
    lggpu_bo* bo = alloc_gtt_with_relief(want);
    if (!bo) {
        if (!g_g32.b_q4_cache.empty()) lggpu_rt_sync();
        while (!bo && !g_g32.b_q4_cache.empty()) {
            size_t lru = 0;
            for (size_t i = 1; i < g_g32.b_q4_cache.size(); ++i) {
                if (g_g32.b_q4_cache[i].stamp < g_g32.b_q4_cache[lru].stamp) lru = i;
            }
            g_g32.b_q4_bytes -= g_g32.b_q4_cache[lru].bytes;
            lggpu_rt_free_internal(g_g32.b_q4_cache[lru].bo);
            g_g32.b_q4_cache.erase(g_g32.b_q4_cache.begin() + static_cast<long>(lru));
            bo = alloc_gtt_with_relief(want);
        }
    }
    if (!bo) return nullptr;
    BTileQ4Entry e{};
    e.w_q4 = w_q4;
    e.w_scales = w_scales;
    e.group_size = group_size;
    e.n_off = n_off;
    e.nc_real = nc_real;
    e.nc_pad = nc_pad;
    e.k_src = k_src;
    e.k_off = k_off;
    e.kc = kc;
    e.kb_stride = kb_stride;
    e.bo = bo;
    e.w_sc.resize(static_cast<size_t>(nc_real));
    e.bytes = want;
    e.stamp = ++g_g32.clock;
    lggpu_pack_b_nk_i4_to_i8(
        w_q4, w_scales, group_size, n_off, nc_real, nc_pad, k_src, k_off, kc, kb_stride,
        static_cast<int32_t*>(bo->cpu), e.w_sc.data());
    g_g32.b_q4_cache.push_back(std::move(e));
    g_g32.b_q4_bytes += want;
    return &g_g32.b_q4_cache.back();
}

bool stage_epi(
    int cur,
    int64_t m_real,
    int64_t m_pad,
    int64_t nc_real,
    int64_t nc_pad,
    const float* a_scale,
    const float* w_scale,
    const float* bias,
    uint64_t* out_a_va,
    uint64_t* out_w_va,
    uint64_t* out_b_va) {
    const size_t a_sc_bytes = static_cast<size_t>(m_pad) * sizeof(float);
    const size_t wb_sc_bytes = static_cast<size_t>(nc_pad) * sizeof(float);
    const size_t total = a_sc_bytes + 2 * wb_sc_bytes;
    if (!ensure_bo(&g_g32.epi[cur], &g_g32.epi_bytes[cur], total)) return false;
    float* dst = static_cast<float*>(g_g32.epi[cur]->cpu);
    std::memcpy(dst, a_scale, static_cast<size_t>(m_real) * sizeof(float));
    if (m_pad > m_real) {
        std::memset(dst + m_real, 0, static_cast<size_t>(m_pad - m_real) * sizeof(float));
    }
    float* wd = dst + m_pad;
    std::memcpy(wd, w_scale, static_cast<size_t>(nc_real) * sizeof(float));
    if (nc_pad > nc_real) {
        std::memset(wd + nc_real, 0, static_cast<size_t>(nc_pad - nc_real) * sizeof(float));
    }
    float* bd = wd + nc_pad;
    if (bias) {
        std::memcpy(bd, bias, static_cast<size_t>(nc_real) * sizeof(float));
        if (nc_pad > nc_real) {
            std::memset(bd + nc_real, 0, static_cast<size_t>(nc_pad - nc_real) * sizeof(float));
        }
    } else {
        std::memset(bd, 0, wb_sc_bytes);
    }
    *out_a_va = g_g32.epi[cur]->va;
    *out_w_va = g_g32.epi[cur]->va + a_sc_bytes;
    *out_b_va = g_g32.epi[cur]->va + a_sc_bytes + wb_sc_bytes;
    return true;
}

void copy_f32_strided(
    const float* src,
    int64_t src_stride,
    float* dst,
    int64_t m,
    int64_t dst_stride,
    int64_t n0,
    int64_t nc_real) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * nc_real >= 8192)
#endif
    for (int64_t r = 0; r < m; ++r) {
        std::memcpy(dst + r * dst_stride + n0, src + r * src_stride,
                    static_cast<size_t>(nc_real) * sizeof(float));
    }
}

void pack_b_kn_raw(
    const int8_t* b,
    int64_t n,
    int kb_stride,
    int kb_count,
    int32_t* packed,
    int tc_end) {
    for (int tc = 0; tc < tc_end; ++tc) {
        for (int kb = 0; kb < kb_count; ++kb) {
            int32_t* out = packed + (static_cast<size_t>(tc) * kb_stride + kb) * 128;
            for (int lane = 0; lane < 32; ++lane) {
                const int row = kb * 16 + 4 * (lane % 4);
                const int col = tc * 32 + 4 * (lane / 4);
                uint32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
                std::memcpy(&r0, b + static_cast<size_t>(row) * n + col, 4);
                std::memcpy(&r1, b + static_cast<size_t>(row + 1) * n + col, 4);
                std::memcpy(&r2, b + static_cast<size_t>(row + 2) * n + col, 4);
                std::memcpy(&r3, b + static_cast<size_t>(row + 3) * n + col, 4);
                out[lane * 4 + 0] = static_cast<int32_t>(
                    (r0 & 0xffu) | ((r1 & 0xffu) << 8) | ((r2 & 0xffu) << 16) | ((r3 & 0xffu) << 24));
                out[lane * 4 + 1] = static_cast<int32_t>(
                    ((r0 >> 8) & 0xffu) | (((r1 >> 8) & 0xffu) << 8) |
                    (((r2 >> 8) & 0xffu) << 16) | (((r3 >> 8) & 0xffu) << 24));
                out[lane * 4 + 2] = static_cast<int32_t>(
                    ((r0 >> 16) & 0xffu) | (((r1 >> 16) & 0xffu) << 8) |
                    (((r2 >> 16) & 0xffu) << 16) | (((r3 >> 16) & 0xffu) << 24));
                out[lane * 4 + 3] = static_cast<int32_t>(
                    ((r0 >> 24) & 0xffu) | (((r1 >> 24) & 0xffu) << 8) |
                    (((r2 >> 24) & 0xffu) << 16) | (((r3 >> 24) & 0xffu) << 24));
            }
        }
    }
}

struct SlotDrainGuard {
    bool dbl;
    bool& has_prev;
    int& prev_slot;
    ~SlotDrainGuard() {
        if (dbl && has_prev) {
            lggpu_rt_wait_slot(static_cast<unsigned>(prev_slot));
        }
    }
};

} // namespace

void lggpu_internal_invalidate_gemm_i8(uintptr_t lo, uintptr_t hi) {
    std::lock_guard<std::mutex> lk(g_g32.mu);
    for (size_t i = 0; i < g_g32.b_i8_cache.size();) {
        uintptr_t p = reinterpret_cast<uintptr_t>(g_g32.b_i8_cache[i].w_nk);
        if (p >= lo && p < hi) {
            g_g32.b_i8_bytes -= g_g32.b_i8_cache[i].bytes;
            lggpu_rt_free_internal(g_g32.b_i8_cache[i].bo);
            g_g32.b_i8_cache.erase(g_g32.b_i8_cache.begin() + static_cast<long>(i));
        } else {
            ++i;
        }
    }
    for (size_t i = 0; i < g_g32.b_q4_cache.size();) {
        uintptr_t wp = reinterpret_cast<uintptr_t>(g_g32.b_q4_cache[i].w_q4);
        uintptr_t sp = reinterpret_cast<uintptr_t>(g_g32.b_q4_cache[i].w_scales);
        if ((wp >= lo && wp < hi) || (sp >= lo && sp < hi)) {
            g_g32.b_q4_bytes -= g_g32.b_q4_cache[i].bytes;
            lggpu_rt_free_internal(g_g32.b_q4_cache[i].bo);
            g_g32.b_q4_cache.erase(g_g32.b_q4_cache.begin() + static_cast<long>(i));
        } else {
            ++i;
        }
    }
}

void lggpu_internal_clear_gemm_i8(void) {
    std::lock_guard<std::mutex> lk(g_g32.mu);
    for (BTileI8Entry& e : g_g32.b_i8_cache) lggpu_rt_free_internal(e.bo);
    g_g32.b_i8_cache.clear();
    g_g32.b_i8_bytes = 0;
    for (BTileQ4Entry& e : g_g32.b_q4_cache) lggpu_rt_free_internal(e.bo);
    g_g32.b_q4_cache.clear();
    g_g32.b_q4_bytes = 0;
}

size_t lggpu_internal_trim_gemm_i8(size_t target_bytes) {
    std::unique_lock<std::mutex> lk(g_g32.mu, std::try_to_lock);
    if (!lk.owns_lock()) return 0;
    if (g_g32.b_i8_cache.empty() && g_g32.b_q4_cache.empty()) return 0;
    lggpu_rt_sync();
    size_t freed = 0;
    while (!g_g32.b_i8_cache.empty() && freed < target_bytes) {
        size_t lru = 0;
        for (size_t i = 1; i < g_g32.b_i8_cache.size(); ++i) {
            if (g_g32.b_i8_cache[i].stamp < g_g32.b_i8_cache[lru].stamp) lru = i;
        }
        freed += g_g32.b_i8_cache[lru].bytes;
        g_g32.b_i8_bytes -= g_g32.b_i8_cache[lru].bytes;
        lggpu_rt_free_internal(g_g32.b_i8_cache[lru].bo);
        g_g32.b_i8_cache.erase(g_g32.b_i8_cache.begin() + static_cast<long>(lru));
    }
    while (!g_g32.b_q4_cache.empty() && freed < target_bytes) {
        size_t lru = 0;
        for (size_t i = 1; i < g_g32.b_q4_cache.size(); ++i) {
            if (g_g32.b_q4_cache[i].stamp < g_g32.b_q4_cache[lru].stamp) lru = i;
        }
        freed += g_g32.b_q4_cache[lru].bytes;
        g_g32.b_q4_bytes -= g_g32.b_q4_cache[lru].bytes;
        lggpu_rt_free_internal(g_g32.b_q4_cache[lru].bo);
        g_g32.b_q4_cache.erase(g_g32.b_q4_cache.begin() + static_cast<long>(lru));
    }
    return freed;
}

extern "C" {

bool lggpu_gemm_w8a8_preferred(int64_t m, int64_t k, int64_t n) {
    if (m < 16 || n <= 0 || k < 64) return false;
    const int64_t m_pad = ((m + 63) / 64) * 64;
    if ((m_pad / 64) > 1024) return false;
    return (static_cast<double>(m) * k * n) >= 524288.0;
}

bool lggpu_gemm_i8_raw(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* a_mk,
    const int8_t* b_kn,
    int32_t* c_mn) {
    if (!a_mk || !b_kn || !c_mn) return false;
    if (lggpu_rt_init() != 0) return false;
    lggpu_gemm32_geom geom{};
    if (!lggpu_gemm32_compute_geom(m, k, n, &geom) || geom.blocks > 1024) return false;

    const int kb_count = static_cast<int>(k / 16);
    const int kb_stride = 112;
    if (kb_count > kb_stride) return false;

    const lggpu_kernel_image* img = lggpu_rt_load_kernel("gemm32_1024.lgb");
    if (!img) return false;

    std::lock_guard<std::mutex> lk(g_g32.mu);
    const size_t a_bytes = static_cast<size_t>(m / 32) * kb_stride * 128 * 4;
    const size_t b_bytes = static_cast<size_t>(n / 32) * kb_stride * 128 * 4;
    const size_t c_bytes = static_cast<size_t>(m) * n * 4;
    const size_t t_bytes = 64u << 10;
    if (!ensure_bo(&g_g32.a[0], &g_g32.a_bytes[0], a_bytes) ||
        !ensure_bo(&g_g32.b[0], &g_g32.b_bytes[0], b_bytes) ||
        !ensure_bo(&g_g32.c[0], &g_g32.c_bytes[0], c_bytes) ||
        !ensure_bo(&g_g32.tickets[0], &g_g32.t_bytes[0], t_bytes)) {
        return false;
    }

    std::memset(g_g32.a[0]->cpu, 0, a_bytes);
    std::memset(g_g32.b[0]->cpu, 0, b_bytes);
    std::memset(g_g32.c[0]->cpu, 0, c_bytes);
    std::memset(g_g32.tickets[0]->cpu, 0, t_bytes);

    lggpu_pack_a_i8(a_mk, m, m, k, 0, k, kb_stride, static_cast<int32_t*>(g_g32.a[0]->cpu));
    pack_b_kn_raw(b_kn, n, kb_stride, kb_count, static_cast<int32_t*>(g_g32.b[0]->cpu),
                  static_cast<int>(n / 32));

    const uint32_t ka_hdr = lggpu_rt_kernel_kernarg_bytes(img);
    std::vector<uint8_t> ka(ka_hdr + 16u, 0);
    const uint64_t ptrs[8] = {
        g_g32.a[0]->va,
        g_g32.b[0]->va,
        g_g32.c[0]->va,
        static_cast<uint64_t>(n),
        g_g32.tickets[0]->va,
        static_cast<uint64_t>(geom.gmagic),
        static_cast<uint64_t>(geom.gshift),
        static_cast<uint64_t>(geom.rows_real)};
    const uint32_t arg_cnt = std::min<uint32_t>(lggpu_rt_kernel_arg_count(img), 8u);
    for (uint32_t i = 0; i < arg_cnt; ++i) {
        lggpu_kernel_arg_desc ad{};
        if (!lggpu_rt_kernel_arg(img, i, &ad) || ad.off + ad.size > ka.size()) return false;
        if (ad.kind == 1) {
            std::memcpy(ka.data() + ad.off, &ptrs[i], 8);
        } else {
            uint32_t v = static_cast<uint32_t>(ptrs[i]);
            std::memcpy(ka.data() + ad.off, &v, ad.size);
        }
    }
    lggpu_rt_write_record(ka.data(), ka_hdr - 100u, geom.items, geom.groups, 32u);

    if (lggpu_rt_kernel_version(img) < 6) {
        uint32_t* code = static_cast<uint32_t*>(lggpu_rt_kernel_code_cpu(img, 0));
        if (!code) return false;
        code[2] = static_cast<uint32_t>(g_g32.a[0]->va);
        code[4] = static_cast<uint32_t>(g_g32.a[0]->va >> 32);
        code[6] = static_cast<uint32_t>(g_g32.b[0]->va);
        code[8] = static_cast<uint32_t>(g_g32.b[0]->va >> 32);
    }

    lggpu_launch_params lp{};
    lp.prog_va = lggpu_rt_kernel_prog_va(img, 0);
    lp.sgpr = lggpu_rt_kernel_sgpr(img);
    lp.vgpr = lggpu_rt_kernel_vgpr(img);
    lp.lds = 16384u;
    lp.skip_sm_zero = true;
    lp.kernarg = ka.data();
    lp.kernarg_size = static_cast<uint32_t>(ka.size());
    lp.grid[0] = geom.grid;
    lp.grid[1] = 1;
    lp.grid[2] = 1;
    lp.wg[0] = 32;
    lp.wg[1] = 1;
    lp.wg[2] = 1;

    if (lggpu_rt_launch_run(&lp) != 0) return false;
    std::memcpy(c_mn, g_g32.c[0]->cpu, c_bytes);
    return true;
}

bool lggpu_gemm_w8a8(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a_f32,
    const int8_t* w_nk,
    const float* w_scale,
    float* out_f32,
    const float* bias,
    uint64_t out_va,
    bool b_cache_ok) {
    if (!a_f32 || !w_nk || !w_scale || !out_f32 || m <= 0 || n <= 0 || k <= 0) return false;
    if (lggpu_rt_init() != 0) return false;

    const int64_t m_pad = ((m + 63) / 64) * 64;
    const int64_t row_blocks = m_pad / 64;
    if (row_blocks > 1024) return false;
    const int64_t max_n_blocks = std::max<int64_t>(1, 1024 / row_blocks);
    const int64_t n_tile_max = max_n_blocks * 64;

    lggpu_rt_sync();

    std::lock_guard<std::mutex> lk(g_g32.mu);
    RuntimeLaunchGuard launch_guard;
    if (!launch_guard.held()) return false;
    thread_local std::vector<int8_t> q_a;
    thread_local std::vector<float> a_scale;
    thread_local std::vector<float> row_amax;
    thread_local std::vector<float> row_sabs;
    thread_local std::vector<int32_t> acc_i32;
    q_a.resize(static_cast<size_t>(m) * k);
    a_scale.resize(static_cast<size_t>(m));
    row_amax.resize(static_cast<size_t>(m));
    row_sabs.resize(static_cast<size_t>(m));
    lggpu_quant_rowwise_f32_i8_stats(
        a_f32, q_a.data(), a_scale.data(), row_amax.data(), row_sabs.data(), m, k);

    std::vector<SpikeEntry> repairs;
    if (!lggpu_env_flag("LGGPU_NO_OUTLIER_GUARD", false)) {
        const float ratio = outlier_guard_ratio();
        const float inv_k = 1.0f / static_cast<float>(k);
        int64_t n_outlier = 0;
        int64_t n_extreme = 0;
        for (int64_t r = 0; r < m; ++r) {
            const float mean_abs = row_sabs[r] * inv_k;
            if (row_amax[r] > 1e-4f && row_amax[r] > ratio * mean_abs) {
                ++n_outlier;
                if (row_amax[r] > 256.0f * mean_abs) ++n_extreme;
            }
        }
        if (n_outlier > 0) {
            constexpr int64_t kMaxRowSpikes = 16;
            constexpr size_t kMaxTotalSpikes = 2048;
            bool need_fallback = false;
            for (int64_t r = 0; r < m; ++r) {
                const float mean_abs = row_sabs[r] * inv_k;
                if (row_amax[r] <= 1e-4f || row_amax[r] <= ratio * mean_abs) continue;
                const float thresh = ratio * mean_abs;
                const float* xr = a_f32 + r * k;
                float clamp_max = 0.0f;
                int64_t row_spikes = 0;
                int64_t spike_cols[kMaxRowSpikes];
                for (int64_t j = 0; j < k; ++j) {
                    const float av = std::fabs(xr[j]);
                    if (av > thresh) {
                        if (row_spikes < kMaxRowSpikes) {
                            spike_cols[row_spikes++] = j;
                        } else {
                            row_spikes = kMaxRowSpikes + 1;
                            break;
                        }
                    } else if (av > clamp_max) {
                        clamp_max = av;
                    }
                }
                if (row_spikes <= kMaxRowSpikes && repairs.size() + static_cast<size_t>(row_spikes) <= kMaxTotalSpikes) {
                    const float new_amax = (clamp_max > 1e-8f) ? clamp_max : 1e-8f;
                    const float sc = lggpu_quant_row_f32_i8_clamped(xr, q_a.data() + r * k, k, new_amax);
                    a_scale[r] = sc;
                    for (int64_t s = 0; s < row_spikes; ++s) {
                        const int64_t c = spike_cols[s];
                        const float qv = static_cast<float>(q_a[r * k + c]) * sc;
                        repairs.push_back(SpikeEntry{c, r, xr[c] - qv});
                    }
                } else if (n_extreme * 100 >= std::max<int64_t>(1, m) * 50) {
                    need_fallback = true;
                    break;
                }
            }
            if (need_fallback) return false;
        }
    }

    const int64_t k_chunk_max = pick_gemm32_chunk_max(m_pad, k);
    const int64_t n_kchunks = (k + k_chunk_max - 1) / k_chunk_max;
    const bool try_f32_epi = (n_kchunks == 1) && f32_epi_enabled();
    const bool direct_eligible = try_f32_epi && (out_va != 0) && ((m % 64) == 0) && ((n % 64) == 0);
    const size_t t_bytes = 64u << 10;
    const bool dbl = true;

    if (!ensure_bo(&g_g32.tickets[0], &g_g32.t_bytes[0], t_bytes) ||
        !ensure_bo(&g_g32.tickets[1], &g_g32.t_bytes[1], t_bytes)) {
        return false;
    }

    int chunk_idx = 0;
    bool has_prev = false;
    int prev_slot = 0;
    SlotDrainGuard guard{dbl, has_prev, prev_slot};
    int64_t prev_kidx = 0, prev_n0 = 0, prev_nc_real = 0, prev_nc_pad = 0;
    bool prev_use_f32 = false, prev_direct = false;

    auto flush_prev = [&]() -> bool {
        if (!has_prev) return true;
        if (lggpu_rt_wait_slot(static_cast<unsigned>(prev_slot)) != 0) return false;
        if (!prev_direct) {
            if (prev_use_f32) {
                copy_f32_strided(
                    static_cast<const float*>(g_g32.c[prev_slot]->cpu), prev_nc_pad,
                    out_f32, m, n, prev_n0, prev_nc_real);
            } else {
                const int32_t* c_dev = static_cast<const int32_t*>(g_g32.c[prev_slot]->cpu);
                if (n_kchunks == 1) {
                    lggpu_dequant_c_i32_f32_strided(
                        c_dev, prev_nc_pad, a_scale.data(), w_scale + prev_n0,
                        out_f32, m, n, prev_n0, prev_nc_real);
                    if (bias) {
                        lggpu_add_bias_rows_strided_f32(
                            out_f32 + prev_n0, n, bias + prev_n0, m, prev_nc_real);
                    }
                } else {
                    if (prev_kidx == 0) acc_i32.assign(static_cast<size_t>(m) * prev_nc_real, 0);
                    lggpu_add_i32_strided(acc_i32.data(), c_dev, m, prev_nc_real, prev_nc_pad);
                    if (prev_kidx == n_kchunks - 1) {
                        lggpu_dequant_c_i32_f32(
                            acc_i32.data(), a_scale.data(), w_scale + prev_n0, out_f32, m, n, prev_n0, prev_nc_real);
                        if (bias) {
                            lggpu_add_bias_rows_strided_f32(
                                out_f32 + prev_n0, n, bias + prev_n0, m, prev_nc_real);
                        }
                    }
                }
            }
        }
        has_prev = false;
        return true;
    };

    for (int64_t n0 = 0; n0 < n; n0 += n_tile_max) {
        const int64_t nc_real = std::min(n_tile_max, n - n0);
        const int64_t nc_pad = ((nc_real + 63) / 64) * 64;
        const size_t c_bytes = static_cast<size_t>(m_pad) * nc_pad * 4;
        for (int64_t kidx = 0; kidx < n_kchunks; ++kidx) {
            const int cur = chunk_idx & 1;
            const int64_t k0 = kidx * k_chunk_max;
            const int64_t kc = std::min(k_chunk_max, k - k0);
            int kb_stride = pick_gemm32_kb(kc);
            const lggpu_kernel_image* img = try_f32_epi ? load_gemm32_f32_img(kb_stride) : nullptr;
            const bool use_f32_epi = (img != nullptr && kb_stride * 16 >= kc);
            if (!use_f32_epi) img = load_gemm32_i32_img(&kb_stride);
            if (!img || kb_stride * 16 < kc) return false;

            const bool direct_out = use_f32_epi && direct_eligible;
            lggpu_gemm32_geom geom{};
            if (!lggpu_gemm32_compute_geom(m_pad, static_cast<int64_t>(kb_stride) * 16, nc_pad, &geom) ||
                geom.blocks > 1024) {
                return false;
            }
            const size_t a_bytes = static_cast<size_t>(m_pad / 32) * kb_stride * 128 * 4;
            const size_t b_bytes = static_cast<size_t>(nc_pad / 32) * kb_stride * 128 * 4;
            if (!ensure_bo(&g_g32.a[cur], &g_g32.a_bytes[cur], a_bytes) ||
                (!direct_out && !ensure_bo(&g_g32.c[cur], &g_g32.c_bytes[cur], c_bytes))) {
                return false;
            }

            uint64_t epi_a_va = 0, epi_w_va = 0, epi_b_va = 0;
            if (use_f32_epi &&
                !stage_epi(cur, m, m_pad, nc_real, nc_pad, a_scale.data(),
                           w_scale + n0, bias ? (bias + n0) : nullptr,
                           &epi_a_va, &epi_w_va, &epi_b_va)) {
                return false;
            }

            lggpu_pack_a_i8(q_a.data(), m, m_pad, k, k0, kc, kb_stride,
                            static_cast<int32_t*>(g_g32.a[cur]->cpu));

            lggpu_bo* b_bo = nullptr;
            if (b_cache_ok) {
                b_bo = get_cached_b_i8(w_nk, n0, nc_real, nc_pad, k, k0, kc, kb_stride);
            } else {
                if (!ensure_bo(&g_g32.b[cur], &g_g32.b_bytes[cur], b_bytes)) return false;
                lggpu_pack_b_nk_i8(w_nk, n0, nc_real, nc_pad, k, k0, kc, kb_stride,
                                   static_cast<int32_t*>(g_g32.b[cur]->cpu));
                b_bo = g_g32.b[cur];
            }
            if (!b_bo) return false;

            std::memset(g_g32.tickets[cur]->cpu, 0, t_bytes);

            const uint32_t ka_hdr = lggpu_rt_kernel_kernarg_bytes(img);
            const size_t ka_sz = static_cast<size_t>(ka_hdr) + 16u;
            uint8_t ka_stack[512];
            std::vector<uint8_t> ka_heap;
            uint8_t* ka_ptr = ka_stack;
            if (ka_sz <= sizeof(ka_stack)) {
                std::memset(ka_ptr, 0, ka_sz);
            } else {
                ka_heap.assign(ka_sz, 0);
                ka_ptr = ka_heap.data();
            }
            const uint64_t ptrs[11] = {
                g_g32.a[cur]->va,
                b_bo->va,
                direct_out ? (out_va + static_cast<uint64_t>(n0) * 4ull) : g_g32.c[cur]->va,
                static_cast<uint64_t>(direct_out ? n : nc_pad),
                g_g32.tickets[cur]->va,
                static_cast<uint64_t>(geom.gmagic),
                static_cast<uint64_t>(geom.gshift),
                static_cast<uint64_t>(geom.rows_real),
                epi_a_va,
                epi_w_va,
                epi_b_va};
            const uint32_t arg_cnt = std::min<uint32_t>(lggpu_rt_kernel_arg_count(img), 11u);
            for (uint32_t i = 0; i < arg_cnt; ++i) {
                lggpu_kernel_arg_desc ad{};
                if (!lggpu_rt_kernel_arg(img, i, &ad) || ad.off + ad.size > ka_sz) return false;
                if (ad.kind == 1) {
                    std::memcpy(ka_ptr + ad.off, &ptrs[i], 8);
                } else {
                    uint32_t v = static_cast<uint32_t>(ptrs[i]);
                    std::memcpy(ka_ptr + ad.off, &v, ad.size);
                }
            }
            lggpu_rt_write_record(ka_ptr, ka_hdr - 100u, geom.items, geom.groups, 32u);

            if (lggpu_rt_kernel_version(img) < 6) {
                uint32_t* code = static_cast<uint32_t*>(lggpu_rt_kernel_code_cpu(img, static_cast<unsigned>(cur)));
                if (!code) return false;
                code[2] = static_cast<uint32_t>(g_g32.a[cur]->va);
                code[4] = static_cast<uint32_t>(g_g32.a[cur]->va >> 32);
                code[6] = static_cast<uint32_t>(b_bo->va);
                code[8] = static_cast<uint32_t>(b_bo->va >> 32);
            }

            lggpu_launch_params lp{};
            lp.prog_va = lggpu_rt_kernel_prog_va(img, static_cast<unsigned>(cur));
            lp.sgpr = lggpu_rt_kernel_sgpr(img);
            lp.vgpr = lggpu_rt_kernel_vgpr(img);
            lp.lds = 16384u;
            lp.skip_sm_zero = true;
            lp.kernarg = ka_ptr;
            lp.kernarg_size = static_cast<uint32_t>(ka_sz);
            lp.grid[0] = geom.grid;
            lp.grid[1] = 1;
            lp.grid[2] = 1;
            lp.wg[0] = 32;
            lp.wg[1] = 1;
            lp.wg[2] = 1;

            lggpu_rt_set_slot(static_cast<unsigned>(cur));
            if (lggpu_rt_launch_submit(&lp) != 0) return false;

            if (!flush_prev()) return false;
            has_prev = true;
            prev_slot = cur;
            prev_kidx = kidx;
            prev_n0 = n0;
            prev_nc_real = nc_real;
            prev_nc_pad = nc_pad;
            prev_use_f32 = use_f32_epi;
            prev_direct = direct_out;
            ++chunk_idx;
        }
    }
    if (!flush_prev()) return false;
    apply_sparse_col_repairs(repairs, n, k, w_nk, w_scale, out_f32);
    return true;
}

bool lggpu_gemm_w4a8(
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size,
    const float* a_f32,
    const uint8_t* w_q4,
    const float* w_scales,
    float* out_f32,
    const float* bias,
    uint64_t out_va,
    bool b_cache_ok) {
    if (!a_f32 || !w_q4 || !w_scales || !out_f32 || m <= 0 || n <= 0 || k <= 0 || group_size <= 0) {
        return false;
    }
    if (lggpu_rt_init() != 0) return false;

    const int64_t m_pad = ((m + 63) / 64) * 64;
    const int64_t row_blocks = m_pad / 64;
    if (row_blocks > 1024) return false;
    const int64_t max_n_blocks = std::max<int64_t>(1, 1024 / row_blocks);
    const int64_t n_tile_max = max_n_blocks * 64;

    lggpu_rt_sync();

    std::lock_guard<std::mutex> lk(g_g32.mu);
    RuntimeLaunchGuard launch_guard;
    if (!launch_guard.held()) return false;
    thread_local std::vector<int8_t> q_a;
    thread_local std::vector<int32_t> acc_i32;
    std::vector<float> a_scale_buf[2];
    std::vector<float> w_scale_buf[2];
    a_scale_buf[0].resize(static_cast<size_t>(m));
    a_scale_buf[1].resize(static_cast<size_t>(m));

    const int64_t k_chunk_max = std::max<int64_t>(group_size, pick_gemm32_chunk_max(m_pad, k));
    const int64_t n_kchunks = (k + k_chunk_max - 1) / k_chunk_max;
    const bool try_f32_epi = (n_kchunks == 1) && f32_epi_enabled();
    const bool direct_eligible = try_f32_epi && (out_va != 0) && ((m % 64) == 0) && ((n % 64) == 0);
    const size_t t_bytes = 64u << 10;
    const bool dbl = true;

    if (!ensure_bo(&g_g32.tickets[0], &g_g32.t_bytes[0], t_bytes) ||
        !ensure_bo(&g_g32.tickets[1], &g_g32.t_bytes[1], t_bytes)) {
        return false;
    }

    int chunk_idx = 0;
    bool has_prev = false;
    int prev_slot = 0;
    int64_t last_k0[2] = {-1, -1};
    SlotDrainGuard guard{dbl, has_prev, prev_slot};
    int64_t prev_kidx = 0, prev_n0 = 0, prev_nc_real = 0, prev_nc_pad = 0;
    bool prev_use_f32 = false, prev_direct = false;

    /* Accumulate across multiple K-chunks in fp32 via dequant-acc when n_kchunks > 1 */
    for (int64_t n0 = 0; n0 < n; n0 += n_tile_max) {
        const int64_t nc_real = std::min(n_tile_max, n - n0);
        const int64_t nc_pad = ((nc_real + 63) / 64) * 64;
        const size_t c_bytes = static_cast<size_t>(m_pad) * nc_pad * 4;
        for (int64_t kidx = 0; kidx < n_kchunks; ++kidx) {
            const int cur = chunk_idx & 1;
            const int64_t k0 = kidx * k_chunk_max;
            const int64_t kc = std::min(k_chunk_max, k - k0);
            int kb_stride = pick_gemm32_kb(kc);
            const lggpu_kernel_image* img = try_f32_epi ? load_gemm32_f32_img(kb_stride) : nullptr;
            const bool use_f32_epi = (img != nullptr && kb_stride * 16 >= kc);
            if (!use_f32_epi) img = load_gemm32_i32_img(&kb_stride);
            if (!img || kb_stride * 16 < kc) return false;

            const bool direct_out = use_f32_epi && direct_eligible;
            lggpu_gemm32_geom geom{};
            if (!lggpu_gemm32_compute_geom(m_pad, static_cast<int64_t>(kb_stride) * 16, nc_pad, &geom) ||
                geom.blocks > 1024) {
                return false;
            }
            const size_t a_bytes = static_cast<size_t>(m_pad / 32) * kb_stride * 128 * 4;
            const size_t b_bytes = static_cast<size_t>(nc_pad / 32) * kb_stride * 128 * 4;
            if (!ensure_bo(&g_g32.a[cur], &g_g32.a_bytes[cur], a_bytes) ||
                (!direct_out && !ensure_bo(&g_g32.c[cur], &g_g32.c_bytes[cur], c_bytes))) {
                return false;
            }

            if (last_k0[cur] != k0) {
                q_a.resize(static_cast<size_t>(m) * kc);
                lggpu_quant_rowwise_slice_f32_i8(a_f32, q_a.data(), a_scale_buf[cur].data(), m, k, k0, kc);
                lggpu_pack_a_i8(q_a.data(), m, m_pad, kc, 0, kc, kb_stride,
                                static_cast<int32_t*>(g_g32.a[cur]->cpu));
                last_k0[cur] = k0;
            }

            lggpu_bo* b_bo = nullptr;
            if (b_cache_ok) {
                const BTileQ4Entry* cached = get_cached_b_q4(
                    w_q4, w_scales, group_size, n0, nc_real, nc_pad, k, k0, kc, kb_stride);
                if (!cached) return false;
                b_bo = cached->bo;
                w_scale_buf[cur] = cached->w_sc;
            } else {
                if (!ensure_bo(&g_g32.b[cur], &g_g32.b_bytes[cur], b_bytes)) return false;
                w_scale_buf[cur].resize(static_cast<size_t>(nc_real));
                lggpu_pack_b_nk_i4_to_i8(
                    w_q4, w_scales, group_size, n0, nc_real, nc_pad, k, k0, kc, kb_stride,
                    static_cast<int32_t*>(g_g32.b[cur]->cpu), w_scale_buf[cur].data());
                b_bo = g_g32.b[cur];
            }

            uint64_t epi_a_va = 0, epi_w_va = 0, epi_b_va = 0;
            if (use_f32_epi &&
                !stage_epi(cur, m, m_pad, nc_real, nc_pad, a_scale_buf[cur].data(),
                           w_scale_buf[cur].data(), bias ? (bias + n0) : nullptr,
                           &epi_a_va, &epi_w_va, &epi_b_va)) {
                return false;
            }
            std::memset(g_g32.tickets[cur]->cpu, 0, t_bytes);

            const uint32_t ka_hdr = lggpu_rt_kernel_kernarg_bytes(img);
            const size_t ka_sz = static_cast<size_t>(ka_hdr) + 16u;
            uint8_t ka_stack[512];
            std::vector<uint8_t> ka_heap;
            uint8_t* ka_ptr = ka_stack;
            if (ka_sz <= sizeof(ka_stack)) {
                std::memset(ka_ptr, 0, ka_sz);
            } else {
                ka_heap.assign(ka_sz, 0);
                ka_ptr = ka_heap.data();
            }
            const uint64_t ptrs[11] = {
                g_g32.a[cur]->va,
                b_bo->va,
                direct_out ? (out_va + static_cast<uint64_t>(n0) * 4ull) : g_g32.c[cur]->va,
                static_cast<uint64_t>(direct_out ? n : nc_pad),
                g_g32.tickets[cur]->va,
                static_cast<uint64_t>(geom.gmagic),
                static_cast<uint64_t>(geom.gshift),
                static_cast<uint64_t>(geom.rows_real),
                epi_a_va,
                epi_w_va,
                epi_b_va};
            const uint32_t arg_cnt = std::min<uint32_t>(lggpu_rt_kernel_arg_count(img), 11u);
            for (uint32_t i = 0; i < arg_cnt; ++i) {
                lggpu_kernel_arg_desc ad{};
                if (!lggpu_rt_kernel_arg(img, i, &ad) || ad.off + ad.size > ka_sz) return false;
                if (ad.kind == 1) {
                    std::memcpy(ka_ptr + ad.off, &ptrs[i], 8);
                } else {
                    uint32_t v = static_cast<uint32_t>(ptrs[i]);
                    std::memcpy(ka_ptr + ad.off, &v, ad.size);
                }
            }
            lggpu_rt_write_record(ka_ptr, ka_hdr - 100u, geom.items, geom.groups, 32u);

            if (lggpu_rt_kernel_version(img) < 6) {
                uint32_t* code = static_cast<uint32_t*>(lggpu_rt_kernel_code_cpu(img, static_cast<unsigned>(cur)));
                if (!code) return false;
                code[2] = static_cast<uint32_t>(g_g32.a[cur]->va);
                code[4] = static_cast<uint32_t>(g_g32.a[cur]->va >> 32);
                code[6] = static_cast<uint32_t>(b_bo->va);
                code[8] = static_cast<uint32_t>(b_bo->va >> 32);
            }

            lggpu_launch_params lp{};
            lp.prog_va = lggpu_rt_kernel_prog_va(img, static_cast<unsigned>(cur));
            lp.sgpr = lggpu_rt_kernel_sgpr(img);
            lp.vgpr = lggpu_rt_kernel_vgpr(img);
            lp.lds = 16384u;
            lp.skip_sm_zero = true;
            lp.kernarg = ka_ptr;
            lp.kernarg_size = static_cast<uint32_t>(ka_sz);
            lp.grid[0] = geom.grid;
            lp.grid[1] = 1;
            lp.grid[2] = 1;
            lp.wg[0] = 32;
            lp.wg[1] = 1;
            lp.wg[2] = 1;

            lggpu_rt_set_slot(static_cast<unsigned>(cur));
            if (lggpu_rt_launch_submit(&lp) != 0) return false;

            /* Wait previous chunk before adding partial fp32 sum into out_f32 if kidx > 0 */
            if (has_prev) {
                if (lggpu_rt_wait_slot(static_cast<unsigned>(prev_slot)) != 0) return false;
                if (!prev_direct) {
                    if (prev_use_f32) {
                        copy_f32_strided(
                            static_cast<const float*>(g_g32.c[prev_slot]->cpu), prev_nc_pad,
                            out_f32, m, n, prev_n0, prev_nc_real);
                    } else {
                        const int32_t* c_dev = static_cast<const int32_t*>(g_g32.c[prev_slot]->cpu);
                        if (prev_kidx == 0) {
                            lggpu_dequant_c_i32_f32_strided(
                                c_dev, prev_nc_pad, a_scale_buf[prev_slot].data(),
                                w_scale_buf[prev_slot].data(), out_f32, m, n, prev_n0, prev_nc_real);
                            if (bias) {
                                lggpu_add_bias_rows_strided_f32(
                                    out_f32 + prev_n0, n, bias + prev_n0, m, prev_nc_real);
                            }
                        } else {
                            for (int64_t r = 0; r < m; ++r) {
                                const int32_t* cr = c_dev + r * prev_nc_pad;
                                float* yr = out_f32 + r * n + prev_n0;
                                const float as = a_scale_buf[prev_slot][static_cast<size_t>(r)];
                                const float* ws = w_scale_buf[prev_slot].data();
                                for (int64_t c = 0; c < prev_nc_real; ++c) {
                                    yr[c] += static_cast<float>(cr[c]) * as * ws[c];
                                }
                            }
                        }
                    }
                }
                has_prev = false;
            }
            has_prev = true;
            prev_slot = cur;
            prev_kidx = kidx;
            prev_n0 = n0;
            prev_nc_real = nc_real;
            prev_nc_pad = nc_pad;
            prev_use_f32 = use_f32_epi;
            prev_direct = direct_out;
            ++chunk_idx;
        }
    }
    if (has_prev) {
        if (lggpu_rt_wait_slot(static_cast<unsigned>(prev_slot)) != 0) return false;
        if (!prev_direct) {
            if (prev_use_f32) {
                copy_f32_strided(
                    static_cast<const float*>(g_g32.c[prev_slot]->cpu), prev_nc_pad,
                    out_f32, m, n, prev_n0, prev_nc_real);
            } else {
                const int32_t* c_dev = static_cast<const int32_t*>(g_g32.c[prev_slot]->cpu);
                if (prev_kidx == 0) {
                    lggpu_dequant_c_i32_f32_strided(
                        c_dev, prev_nc_pad, a_scale_buf[prev_slot].data(),
                        w_scale_buf[prev_slot].data(), out_f32, m, n, prev_n0, prev_nc_real);
                    if (bias) {
                        lggpu_add_bias_rows_strided_f32(
                            out_f32 + prev_n0, n, bias + prev_n0, m, prev_nc_real);
                    }
                } else {
                    for (int64_t r = 0; r < m; ++r) {
                        const int32_t* cr = c_dev + r * prev_nc_pad;
                        float* yr = out_f32 + r * n + prev_n0;
                        const float as = a_scale_buf[prev_slot][static_cast<size_t>(r)];
                        const float* ws = w_scale_buf[prev_slot].data();
                        for (int64_t c = 0; c < prev_nc_real; ++c) {
                            yr[c] += static_cast<float>(cr[c]) * as * ws[c];
                        }
                    }
                }
            }
        }
        has_prev = false;
    }
    return true;
}

} // extern "C"
