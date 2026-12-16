/* SPDX-License-Identifier: MIT */
#include "blas_internal.h"
#include "lggpu_blas.h"
#include "lggpu_rt_cache.hpp"
#include "lggpu_rt_host.h"
#include "rt_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

void invalidate_gemv_i8_cb(const void* cpu_lo, size_t size, void*);
size_t trim_gemv_i8_cb(size_t target_bytes, void*);
void invalidate_w_ver_cb(const void* cpu_lo, size_t size, void*);

std::once_flag g_gemv_i8_hooks_once;
void ensure_gemv_i8_hooks() {
    std::call_once(g_gemv_i8_hooks_once, [] {
        lggpu_rt_cache_register(&invalidate_gemv_i8_cb, nullptr);
        lggpu_rt_cache_register_trim(&trim_gemv_i8_cb, nullptr);
    });
}

std::once_flag g_w_ver_hook_once;
void ensure_w_ver_hook() {
    std::call_once(g_w_ver_hook_once, [] {
        lggpu_rt_cache_register(&invalidate_w_ver_cb, nullptr);
    });
}

size_t pack_cap_bytes() {
    static const size_t cached = lggpu_blas_env_pack_cap_bytes(
        "LGGPU_PACK_CAP_MB", nullptr, 16384, 1536ull << 20);
    return cached;
}

int64_t pick_v12_tier(int64_t k) {
    if (k <= 0 || k > 18944) return 0;
    static constexpr int64_t kTiers[] = {
        1024, 1536, 2048, 3072, 3584, 4096, 8192, 8960, 11008, 18944};
    for (int64_t t : kTiers) {
        if (t >= k) return t;
    }
    return 0;
}

int max_gemv_i8_cl() {
    static const int cached = lggpu_blas_gemv_max_cl(2, true);
    return cached;
}

bool compute_v12_geom(int64_t n, int64_t k, int64_t* out_ktier, int64_t* out_npad,
                      int* out_cl, int64_t* out_waves) {
    return lggpu_blas_gemv_strip_geom(
        n, k, pick_v12_tier(k), 2048, max_gemv_i8_cl(),
        out_ktier, out_npad, out_cl, out_waves);
}

struct PackEntryI8 {
    const int8_t* w = nullptr;
    const float* s = nullptr;
    int64_t n = 0;
    int64_t k = 0;
    int64_t np = 0;
    int64_t k_tier = 0;
    lggpu_bo* bo = nullptr;
    lggpu_bo* s_bo = nullptr;
    size_t bytes = 0;
    size_t s_bytes = 0;
    uint64_t stamp = 0;
};

struct InplaceEntryI8 {
    uint64_t va = 0;
    size_t size = 0;
};

struct GemvI8State {
    std::mutex mu;
    lggpu_bo* x = nullptr;
    size_t x_bytes = 0;
    lggpu_bo* s = nullptr;
    size_t s_bytes = 0;
    lggpu_bo* y = nullptr;
    size_t y_bytes = 0;
    lggpu_bo* cnt = nullptr;
    size_t cnt_bytes = 0;
    std::vector<PackEntryI8> packs;
    std::unordered_map<const int8_t*, size_t> packs_idx;
    std::unordered_map<const void*, InplaceEntryI8> inplace;
    size_t pack_bytes = 0;
    uint64_t clock = 0;
} g_gemv_i8;

void rebuild_packs_i8_idx() {
    g_gemv_i8.packs_idx.clear();
    for (size_t i = 0; i < g_gemv_i8.packs.size(); ++i) {
        g_gemv_i8.packs_idx.emplace(g_gemv_i8.packs[i].w, i);
    }
}

int64_t gemv_min_macs() {
    static const int64_t cached = lggpu_blas_gemv_min_macs(524288ll);
    return cached;
}

lggpu_bo* alloc_preferred_i8_with_relief(size_t bytes, bool prefer_vram) {
    return lggpu_rt_alloc_preferred_with_relief(bytes, prefer_vram, &trim_gemv_i8_cb, nullptr);
}

bool ensure_bo(lggpu_bo** bo, size_t* have, size_t want) {
    return lggpu_blas_ensure_bo(bo, have, want, 0u, &trim_gemv_i8_cb, nullptr);
}

const lggpu_bo* get_packed_i8(const int8_t* w, const float* s,
                              int64_t n, int64_t k, int64_t np, int64_t k_tier,
                              bool* out_is_inplace, uint64_t* out_va, uint64_t* out_s_va) {
    ensure_gemv_i8_hooks();
    *out_s_va = 0;
    if (np == n && k_tier == k) {
        auto it = g_gemv_i8.inplace.find(w);
        if (it != g_gemv_i8.inplace.end() &&
            it->second.size >= static_cast<size_t>(np) * static_cast<size_t>(k_tier)) {
            if (out_is_inplace) *out_is_inplace = true;
            *out_va = it->second.va;
            return nullptr;
        }
    }
    if (out_is_inplace) *out_is_inplace = false;
    {
        auto it = g_gemv_i8.packs_idx.find(w);
        if (it != g_gemv_i8.packs_idx.end()) {
            PackEntryI8& p = g_gemv_i8.packs[it->second];
            if (p.w == w && p.s == s && p.n == n && p.k == k && p.np == np && p.k_tier == k_tier) {
                p.stamp = ++g_gemv_i8.clock;
                *out_va = p.bo->va;
                *out_s_va = p.s_bo ? p.s_bo->va : 0;
                return p.bo;
            }
        }
    }
    const size_t want = static_cast<size_t>(np) * static_cast<size_t>(k_tier);
    const size_t s_want = static_cast<size_t>(np) * sizeof(float);
    const size_t cap = pack_cap_bytes();
    auto drop_i8_pack = [](PackEntryI8& p) {
        lggpu_rt_free_internal(p.bo);
        if (p.s_bo) lggpu_rt_free_internal(p.s_bo);
    };
    const size_t before_sz = g_gemv_i8.packs.size();
    lggpu::rt::cache::evict_lru_to_fit(
        g_gemv_i8.packs, g_gemv_i8.pack_bytes, cap, want + s_want,
        [](const PackEntryI8& p) { return p.stamp; },
        [](const PackEntryI8& p) { return p.bytes + p.s_bytes; },
        drop_i8_pack,
        []() { lggpu_rt_sync(); },
        2 * cap);
    bool evicted = (g_gemv_i8.packs.size() != before_sz);

    lggpu_bo* bo = alloc_preferred_i8_with_relief(want, true);
    if (!bo && !g_gemv_i8.packs.empty()) {
        lggpu_rt_sync();
        while (!bo && !g_gemv_i8.packs.empty()) {
            lggpu::rt::cache::trim_lru(
                g_gemv_i8.packs, g_gemv_i8.pack_bytes, 1u,
                [](const PackEntryI8& p) { return p.stamp; },
                [](const PackEntryI8& p) { return p.bytes + p.s_bytes; },
                drop_i8_pack,
                []() {});
            evicted = true;
            bo = alloc_preferred_i8_with_relief(want, true);
        }
    }
    if (!bo) {
        if (evicted) rebuild_packs_i8_idx();
        return nullptr;
    }
    lggpu_bo* s_bo = nullptr;
    if (s) {
        s_bo = alloc_preferred_i8_with_relief(s_want, true);
        if (s_bo) {
            std::memcpy(s_bo->cpu, s, static_cast<size_t>(n) * sizeof(float));
            if (np > n) {
                std::memset(static_cast<uint8_t*>(s_bo->cpu) + static_cast<size_t>(n) * sizeof(float),
                            0, static_cast<size_t>(np - n) * sizeof(float));
            }
        }
    }
    lggpu_pack_gemv_i8_u4(w, n, np, k, k_tier, static_cast<uint8_t*>(bo->cpu));
    if (bo->kind == LGGPU_MEM_VRAM || (s_bo && s_bo->kind == LGGPU_MEM_VRAM)) {
        __sync_synchronize();
    }
    g_gemv_i8.packs.push_back(PackEntryI8{
        w, s, n, k, np, k_tier, bo, s_bo, want, s_bo ? s_want : 0u, ++g_gemv_i8.clock});
    if (evicted) {
        rebuild_packs_i8_idx();
    } else {
        g_gemv_i8.packs_idx[w] = g_gemv_i8.packs.size() - 1;
    }
    g_gemv_i8.pack_bytes += want + (s_bo ? s_want : 0u);
    *out_va = bo->va;
    *out_s_va = s_bo ? s_bo->va : 0;
    return bo;
}

void invalidate_gemv_i8_cb(const void* cpu_lo, size_t size, void*) {
    if (!cpu_lo || size == 0) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(cpu_lo);
    const uintptr_t hi = lo + static_cast<uintptr_t>(size);
    std::lock_guard<std::mutex> lk(g_gemv_i8.mu);
    const size_t erased = lggpu::rt::cache::invalidate_entries(
        g_gemv_i8.packs, g_gemv_i8.pack_bytes,
        [](const PackEntryI8& p) { return p.bytes + p.s_bytes; },
        [lo, hi](const PackEntryI8& p) {
            const uintptr_t wp = reinterpret_cast<uintptr_t>(p.w);
            const uintptr_t sp = reinterpret_cast<uintptr_t>(p.s);
            return (wp >= lo && wp < hi) || (sp >= lo && sp < hi);
        },
        [](PackEntryI8& p) {
            lggpu_rt_free_internal(p.bo);
            if (p.s_bo) lggpu_rt_free_internal(p.s_bo);
        });
    if (erased > 0) rebuild_packs_i8_idx();
    for (auto it = g_gemv_i8.inplace.begin(); it != g_gemv_i8.inplace.end();) {
        const uintptr_t wp = reinterpret_cast<uintptr_t>(it->first);
        if (wp >= lo && wp < hi) it = g_gemv_i8.inplace.erase(it);
        else ++it;
    }
}

void invalidate_w_ver_cb(const void* cpu_lo, size_t size, void*) {
    lggpu_rt_cache_forget_versions_range(cpu_lo, size);
}

size_t trim_gemv_i8_cb(size_t target_bytes, void*) {
    std::unique_lock<std::mutex> lk(g_gemv_i8.mu, std::try_to_lock);
    if (!lk.owns_lock() || g_gemv_i8.packs.empty()) return 0;
    const size_t before_sz = g_gemv_i8.packs.size();
    const size_t freed = lggpu::rt::cache::trim_lru(
        g_gemv_i8.packs, g_gemv_i8.pack_bytes, target_bytes,
        [](const PackEntryI8& p) { return p.stamp; },
        [](const PackEntryI8& p) { return p.bytes + p.s_bytes; },
        [](PackEntryI8& p) {
            lggpu_rt_free_internal(p.bo);
            if (p.s_bo) lggpu_rt_free_internal(p.s_bo);
        },
        []() { lggpu_rt_sync(); });
    if (g_gemv_i8.packs.size() != before_sz) rebuild_packs_i8_idx();
    return freed;
}

} // namespace

void lggpu_internal_clear_gemv_i8(void) {
    std::lock_guard<std::mutex> lk(g_gemv_i8.mu);
    lggpu::rt::cache::clear_entries(
        g_gemv_i8.packs, g_gemv_i8.pack_bytes,
        [](PackEntryI8& p) {
            lggpu_rt_free_internal(p.bo);
            if (p.s_bo) lggpu_rt_free_internal(p.s_bo);
        });
    g_gemv_i8.packs_idx.clear();
    g_gemv_i8.inplace.clear();
}

extern "C" {

void lggpu_blas_invalidate_range(const void* cpu_lo, size_t size) {
    if (!cpu_lo || size == 0) return;
    lggpu_rt_cache_notify(cpu_lo, size);
}

void lggpu_blas_note_weight_version(const void* ptr, uint32_t ver) {
    if (!ptr) return;
    ensure_w_ver_hook();
    if (lggpu_rt_cache_note_version(ptr, ver) > 0) {
        lggpu_blas_invalidate_range(ptr, 1);
    }
}

void lggpu_blas_forget_weight(const void* ptr) {
    if (!ptr) return;
    lggpu_rt_cache_forget_version(ptr);
    lggpu_blas_invalidate_range(ptr, 1);
}

void lggpu_blas_clear_caches(void) {
    lggpu_rt_sync();
    lggpu_internal_clear_gemv_i8();
    lggpu_internal_clear_gemv_i4();
    lggpu_internal_clear_gemv_q4k();
    lggpu_internal_clear_gemv_q6k();
    lggpu_internal_clear_gemm_i8();
    lggpu_rt_cache_clear_versions();
}

bool lggpu_gemv_i8_geometry(int64_t n, int64_t k, int64_t* out_ktier, int64_t* out_npad) {
    int cl = 0;
    int64_t waves = 0;
    return compute_v12_geom(n, k, out_ktier, out_npad, &cl, &waves);
}

bool lggpu_gemv_i8_preferred(int64_t n, int64_t k) {
    int64_t k_tier = 0, n_pad = 0;
    if (!lggpu_gemv_i8_geometry(n, k, &k_tier, &n_pad)) return false;
    if (k_tier != k) {
        const double dev_ms = 0.045 + (static_cast<double>(n) * k_tier / 1e6) / 6.0;
        const double host_ms = 0.294 * (static_cast<double>(n) * k / 1e6);
        if (dev_ms >= host_ms * 0.95) return false;
    }
    return (n * k) >= gemv_min_macs();
}

bool lggpu_gemv_i8_register_inplace(const void* w_ptr, uint64_t w_va, size_t w_bytes) {
    if (!w_ptr || w_va == 0 || w_bytes == 0) return false;
    std::lock_guard<std::mutex> lk(g_gemv_i8.mu);
    g_gemv_i8.inplace[w_ptr] = InplaceEntryI8{w_va, w_bytes};
    return true;
}

namespace {

bool gemv_i8_batch_impl(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* w_nk,
    const float* scale,
    const float* x,
    int64_t x_stride,
    float* y,
    int64_t y_stride,
    const float* bias,
    uint64_t scale_va,
    uint64_t y_va) {
    if (!w_nk || !scale || !x || m <= 0 || n <= 0 || k <= 0) return false;
    const int64_t xs = (x_stride > 0) ? x_stride : k;
    const int64_t ys = (y_stride > 0) ? y_stride : n;
    if (xs < k || ys < n) return false;
    if (lggpu_rt_init() != 0) return false;

    int64_t k_tier = 0, np = 0, waves = 0;
    int cl = 0;
    if (!compute_v12_geom(n, k, &k_tier, &np, &cl, &waves)) return false;

    char fname[64];
    std::snprintf(fname, sizeof(fname), "gemv_i8_f32_v12_k%lld_c%d.lgb",
                  static_cast<long long>(k_tier), cl);
    const lggpu_kernel_image* img = lggpu_rt_load_kernel(fname);
    if (!img) return false;

    std::lock_guard<std::mutex> lk(g_gemv_i8.mu);
    uint64_t w_va = 0, cached_s_va = 0;
    bool is_inplace = false;
    get_packed_i8(w_nk, (scale_va != 0 && n == np) ? nullptr : scale,
                  n, k, np, k_tier, &is_inplace, &w_va, &cached_s_va);
    if (w_va == 0) return false;

    const uint64_t use_s_va = (scale_va != 0 && n == np) ? scale_va : cached_s_va;
    const bool direct_s = (use_s_va != 0);
    const bool direct_y = (m == 1 && y_va != 0 && n == np);
    const unsigned slots_used = (m == 1) ? 1u : lggpu_blas_gemv_batch_slots(m);
    const size_t x_slot_bytes = lggpu_blas_align64(static_cast<size_t>(k_tier + 1) * 4u);
    const size_t y_slot_bytes = lggpu_blas_align64(static_cast<size_t>(np) * 4u);
    const size_t cnt_slot_bytes = 64u << 10;

    if (!ensure_bo(&g_gemv_i8.x, &g_gemv_i8.x_bytes, static_cast<size_t>(slots_used) * x_slot_bytes) ||
        (!direct_s && !ensure_bo(&g_gemv_i8.s, &g_gemv_i8.s_bytes, static_cast<size_t>(np) * 4u)) ||
        (!direct_y && !ensure_bo(&g_gemv_i8.y, &g_gemv_i8.y_bytes, static_cast<size_t>(slots_used) * y_slot_bytes)) ||
        !ensure_bo(&g_gemv_i8.cnt, &g_gemv_i8.cnt_bytes, static_cast<size_t>(slots_used) * cnt_slot_bytes)) {
        return false;
    }

    if (!direct_s) {
        std::memcpy(g_gemv_i8.s->cpu, scale, static_cast<size_t>(n) * 4u);
        if (np > n) {
            std::memset(static_cast<uint8_t*>(g_gemv_i8.s->cpu) + static_cast<size_t>(n) * 4u,
                        0, static_cast<size_t>(np - n) * 4u);
        }
    }

    const uint32_t ka_bytes_hdr = lggpu_rt_kernel_kernarg_bytes(img);
    const size_t ka_bytes = static_cast<size_t>(ka_bytes_hdr) + 16u;
    if (ka_bytes > 512u) return false;
    const uint32_t items = static_cast<uint32_t>(waves * 32);

    auto prep_row = [&](int64_t r, unsigned slot) {
        const size_t x_off = static_cast<size_t>(slot) * x_slot_bytes;
        const size_t cnt_off = static_cast<size_t>(slot) * cnt_slot_bytes;
        float* x_dev = reinterpret_cast<float*>(static_cast<uint8_t*>(g_gemv_i8.x->cpu) + x_off);
        const float* xr = x + r * xs;
        std::memcpy(x_dev, xr, static_cast<size_t>(k) * 4u);
        if (k_tier > k) {
            std::memset(x_dev + k, 0, static_cast<size_t>(k_tier - k) * 4u);
        }
        x_dev[k_tier] = -128.0f * lggpu_lsx_sum_f32(xr, k);
        lggpu_blas_zero_gemv_counters(static_cast<uint8_t*>(g_gemv_i8.cnt->cpu) + cnt_off);
    };

    auto finish_row = [&](int64_t r, unsigned slot) {
        if (!y) return;
        float* dst = y + r * ys;
        if (!direct_y) {
            const uint8_t* y_src =
                static_cast<const uint8_t*>(g_gemv_i8.y->cpu) + static_cast<size_t>(slot) * y_slot_bytes;
            std::memcpy(dst, y_src, static_cast<size_t>(n) * 4u);
        }
        if (bias) {
            lggpu_add_bias_rows_strided_f32(dst, n, bias, 1, n);
        }
    };

    auto build_slot_ka = [&](unsigned slot, uint8_t* ka) {
        std::memset(ka, 0, ka_bytes);
        const uint64_t ptrs[7] = {
            w_va,
            g_gemv_i8.x->va + static_cast<uint64_t>(slot) * x_slot_bytes,
            direct_y ? y_va : (g_gemv_i8.y->va + static_cast<uint64_t>(slot) * y_slot_bytes),
            direct_s ? use_s_va : g_gemv_i8.s->va,
            g_gemv_i8.cnt->va + static_cast<uint64_t>(slot) * cnt_slot_bytes,
            static_cast<uint64_t>(np),
            static_cast<uint64_t>(np)};
        return lggpu_rt_kernel_build_kernarg(img, ptrs, 7u, ka, ka_bytes, items, 1u, 32u);
    };

    if (m == 1) {
        uint8_t ka[512];
        if (!build_slot_ka(0u, ka)) return false;
        prep_row(0, 0u);
        return lggpu_blas_run_gemv_and_finish(
            "gemv_i8", img, ka, ka_bytes, items,
            g_gemv_i8.y ? g_gemv_i8.y->cpu : nullptr, direct_y, y, bias, n, k);
    }

    uint8_t ka_slots[LGGPU_RT_RING_SLOTS][512];
    for (unsigned s = 0; s < slots_used; ++s) {
        if (!build_slot_ka(s, ka_slots[s])) return false;
    }

    if (slots_used == 1u) {
        for (int64_t r = 0; r < m; ++r) {
            prep_row(r, 0u);
            __sync_synchronize();
            lggpu_launch_params lp;
            lggpu_blas_init_launch_params(
                &lp, img, 0u, 512u, ka_slots[0], static_cast<uint32_t>(ka_bytes), items, 32u, true);
            if (lggpu_rt_launch_run(&lp) != 0) return false;
            finish_row(r, 0u);
        }
        return true;
    }

    lggpu_rt_detail::AsyncRingGuard ring;
    if (!ring.acquire()) return false;
    for (int64_t r = 0; r < m; ++r) {
        const unsigned s = static_cast<unsigned>(r % slots_used);
        if (r >= static_cast<int64_t>(slots_used)) {
            if (!ring.wait_slot(s)) return false;
            finish_row(r - static_cast<int64_t>(slots_used), s);
        }
        prep_row(r, s);
        __sync_synchronize();
        lggpu_launch_params lp;
        lggpu_blas_init_launch_params(
            &lp, img, s, 512u, ka_slots[s], static_cast<uint32_t>(ka_bytes), items, 32u, true);
        if (!ring.submit_slot(s, &lp)) {
            lggpu_rt_log(LGGPU_RT_LOG_ERROR, "lggpu-rt: gemv_i8 batch submit failed (row=%lld/%lld n=%lld k=%lld)\n",
                         static_cast<long long>(r), static_cast<long long>(m),
                         static_cast<long long>(n), static_cast<long long>(k));
            return false;
        }
    }
    const int64_t tail = std::min<int64_t>(m, slots_used);
    for (int64_t r = m - tail; r < m; ++r) {
        const unsigned s = static_cast<unsigned>(r % slots_used);
        if (!ring.wait_slot(s)) return false;
        finish_row(r, s);
    }
    return true;
}

} // namespace

bool lggpu_gemv_i8_batch(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* w_nk,
    const float* scale,
    const float* x,
    int64_t x_stride,
    float* y,
    int64_t y_stride,
    const float* bias) {
    return gemv_i8_batch_impl(m, n, k, w_nk, scale, x, x_stride, y, y_stride, bias, 0, 0);
}

bool lggpu_gemv_i8(
    int64_t n,
    int64_t k,
    const int8_t* w_nk,
    const float* scale,
    const float* x,
    float* y,
    const float* bias,
    uint64_t scale_va,
    uint64_t y_va) {
    return gemv_i8_batch_impl(1, n, k, w_nk, scale, x, k, y, n, bias, scale_va, y_va);
}

} // extern "C"
