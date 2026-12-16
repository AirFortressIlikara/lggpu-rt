/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"
#include "lggpu_rt_cache.hpp"
#include "rt_internal.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

void invalidate_gemv_i4_cb(const void* cpu_lo, size_t size, void*);
size_t trim_gemv_i4_cb(size_t target_bytes, void*);

std::once_flag g_gemv_i4_hooks_once;
void ensure_gemv_i4_hooks() {
    std::call_once(g_gemv_i4_hooks_once, [] {
        lggpu_rt_cache_register(&invalidate_gemv_i4_cb, nullptr);
        lggpu_rt_cache_register_trim(&trim_gemv_i4_cb, nullptr);
    });
}

lggpu_bo* alloc_preferred_i4_with_relief(size_t bytes, bool prefer_vram) {
    return lggpu_rt_alloc_preferred_with_relief(bytes, prefer_vram, &trim_gemv_i4_cb, nullptr);
}

size_t pack_cap_bytes() {
    static const size_t cached =
        lggpu_rt_env_mb_bytes("LGGPU_PACK_CAP_MB", 10, 16, 1ll << 20, 1536ull << 20);
    return cached;
}

int64_t pick_v13_tier(int64_t k) {
    if (k <= 0 || k > 18944 || (k % 128) != 0) return 0;
    static constexpr int64_t kTiers[] = {
        512, 1024, 1536, 2048, 3072, 3584, 4096, 8192, 8960, 11008, 18944};
    for (int64_t t : kTiers) {
        if (t >= k) return t;
    }
    return 0;
}

int max_gemv_i4_cl() {
    static const int cached = []() -> int {
        const char* s = std::getenv("LGGPU_GEMV_MAX_CL");
        if (s && *s) {
            if (s[0] == '1') return 1;
            if (s[0] == '2') return 2;
        }
        return 4;
    }();
    return cached;
}

bool compute_v13_geom(int64_t n, int64_t k, int64_t* out_ktier, int64_t* out_npad,
                      int* out_cl, int64_t* out_waves) {
    if (n <= 0 || k <= 0) return false;
    const int64_t k_tier = pick_v13_tier(k);
    if (k_tier == 0) return false;
    int cl = (n > 2048) ? 4 : ((n > 1024) ? 2 : 1);
    const int cap_cl = max_gemv_i4_cl();
    if (cl > cap_cl && ((n + 32LL * cap_cl - 1) / (32LL * cap_cl)) <= 2048) cl = cap_cl;
    const int64_t strip_cols = 32LL * cl;
    const int64_t n_pad = ((n + strip_cols - 1) / strip_cols) * strip_cols;
    const int64_t waves = n_pad / strip_cols;
    if (waves <= 0 || waves > 2048) return false;
    *out_ktier = k_tier;
    *out_npad = n_pad;
    *out_cl = cl;
    *out_waves = waves;
    return true;
}

struct PackEntryI4 {
    const uint8_t* w = nullptr;
    const float* s = nullptr;
    int64_t n = 0;
    int64_t k = 0;
    int64_t np = 0;
    int64_t k_tier = 0;
    lggpu_bo* w_bo = nullptr;
    lggpu_bo* s_bo = nullptr;
    size_t w_bytes = 0;
    size_t s_bytes = 0;
    uint64_t stamp = 0;
};

struct GemvI4State {
    std::mutex mu;
    lggpu_bo* x = nullptr;
    size_t x_bytes = 0;
    lggpu_bo* y = nullptr;
    size_t y_bytes = 0;
    lggpu_bo* cnt = nullptr;
    size_t cnt_bytes = 0;
    std::vector<PackEntryI4> packs;
    std::unordered_map<const uint8_t*, size_t> packs_idx;
    size_t pack_bytes = 0;
    uint64_t clock = 0;
} g_gemv_i4;

void rebuild_packs_i4_idx() {
    g_gemv_i4.packs_idx.clear();
    for (size_t i = 0; i < g_gemv_i4.packs.size(); ++i) {
        g_gemv_i4.packs_idx.emplace(g_gemv_i4.packs[i].w, i);
    }
}

bool ensure_bo(lggpu_bo** bo, size_t* have, size_t want) {
    if (*bo && *have >= want) return true;
    if (*bo) lggpu_rt_free_internal(*bo);
    *bo = alloc_preferred_i4_with_relief(want, false);
    if (!*bo) {
        *have = 0;
        return false;
    }
    *have = want;
    return true;
}

const PackEntryI4* get_packed_i4(const uint8_t* w, const float* s,
                                 int64_t n, int64_t k, int64_t np, int64_t k_tier) {
    ensure_gemv_i4_hooks();
    {
        auto it = g_gemv_i4.packs_idx.find(w);
        if (it != g_gemv_i4.packs_idx.end()) {
            PackEntryI4& p = g_gemv_i4.packs[it->second];
            if (p.w == w && p.s == s && p.n == n && p.k == k && p.np == np && p.k_tier == k_tier) {
                p.stamp = ++g_gemv_i4.clock;
                return &p;
            }
        }
    }
    const size_t w_want = static_cast<size_t>(np) * static_cast<size_t>(k_tier / 2);
    const size_t s_want = static_cast<size_t>(np) * static_cast<size_t>(k_tier / 128) * sizeof(float);
    const size_t cap = pack_cap_bytes();
    const size_t before_sz = g_gemv_i4.packs.size();
    lggpu::rt::cache::evict_lru_to_fit(
        g_gemv_i4.packs, g_gemv_i4.pack_bytes, cap, w_want + s_want,
        [](const PackEntryI4& p) { return p.stamp; },
        [](const PackEntryI4& p) { return p.w_bytes + p.s_bytes; },
        [](PackEntryI4& p) {
            lggpu_rt_free_internal(p.w_bo);
            lggpu_rt_free_internal(p.s_bo);
        },
        []() { lggpu_rt_sync(); },
        2 * cap);
    const bool evicted = (g_gemv_i4.packs.size() != before_sz);

    lggpu_bo* w_bo = alloc_preferred_i4_with_relief(w_want, true);
    if (!w_bo) {
        if (evicted) rebuild_packs_i4_idx();
        return nullptr;
    }
    lggpu_bo* s_bo = alloc_preferred_i4_with_relief(s_want, true);
    if (!s_bo) {
        lggpu_rt_free_internal(w_bo);
        if (evicted) rebuild_packs_i4_idx();
        return nullptr;
    }
    lggpu_pack_gemv_i4_q4(w, s, n, np, k, k_tier,
                          static_cast<uint8_t*>(w_bo->cpu),
                          static_cast<float*>(s_bo->cpu));
    if (w_bo->kind == LGGPU_MEM_VRAM || s_bo->kind == LGGPU_MEM_VRAM) {
        __sync_synchronize();
    }
    g_gemv_i4.packs.push_back(PackEntryI4{w, s, n, k, np, k_tier, w_bo, s_bo, w_want, s_want, ++g_gemv_i4.clock});
    if (evicted) {
        rebuild_packs_i4_idx();
    } else {
        g_gemv_i4.packs_idx[w] = g_gemv_i4.packs.size() - 1;
    }
    g_gemv_i4.pack_bytes += w_want + s_want;
    return &g_gemv_i4.packs.back();
}

void invalidate_gemv_i4_cb(const void* cpu_lo, size_t size, void*) {
    if (!cpu_lo || size == 0) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(cpu_lo);
    const uintptr_t hi = lo + static_cast<uintptr_t>(size);
    std::lock_guard<std::mutex> lk(g_gemv_i4.mu);
    const size_t erased = lggpu::rt::cache::invalidate_entries(
        g_gemv_i4.packs, g_gemv_i4.pack_bytes,
        [](const PackEntryI4& p) { return p.w_bytes + p.s_bytes; },
        [lo, hi](const PackEntryI4& p) {
            const uintptr_t wp = reinterpret_cast<uintptr_t>(p.w);
            const uintptr_t sp = reinterpret_cast<uintptr_t>(p.s);
            return (wp >= lo && wp < hi) || (sp >= lo && sp < hi);
        },
        [](PackEntryI4& p) {
            lggpu_rt_free_internal(p.w_bo);
            lggpu_rt_free_internal(p.s_bo);
        });
    if (erased > 0) rebuild_packs_i4_idx();
}

size_t trim_gemv_i4_cb(size_t target_bytes, void*) {
    std::unique_lock<std::mutex> lk(g_gemv_i4.mu, std::try_to_lock);
    if (!lk.owns_lock() || g_gemv_i4.packs.empty()) return 0;
    const size_t before_sz = g_gemv_i4.packs.size();
    const size_t freed = lggpu::rt::cache::trim_lru(
        g_gemv_i4.packs, g_gemv_i4.pack_bytes, target_bytes,
        [](const PackEntryI4& p) { return p.stamp; },
        [](const PackEntryI4& p) { return p.w_bytes + p.s_bytes; },
        [](PackEntryI4& p) {
            lggpu_rt_free_internal(p.w_bo);
            lggpu_rt_free_internal(p.s_bo);
        },
        []() { lggpu_rt_sync(); });
    if (g_gemv_i4.packs.size() != before_sz) rebuild_packs_i4_idx();
    return freed;
}

} // namespace

void lggpu_internal_clear_gemv_i4(void) {
    std::lock_guard<std::mutex> lk(g_gemv_i4.mu);
    lggpu::rt::cache::clear_entries(
        g_gemv_i4.packs, g_gemv_i4.pack_bytes,
        [](PackEntryI4& p) {
            lggpu_rt_free_internal(p.w_bo);
            lggpu_rt_free_internal(p.s_bo);
        });
    g_gemv_i4.packs_idx.clear();
}

extern "C" {

bool lggpu_gemv_i4_geometry(int64_t n, int64_t k, int64_t* out_ktier, int64_t* out_npad) {
    int cl = 0;
    int64_t waves = 0;
    return compute_v13_geom(n, k, out_ktier, out_npad, &cl, &waves);
}

bool lggpu_gemv_i4_preferred(int64_t n, int64_t k) {
    int64_t k_tier = 0, n_pad = 0;
    if (!lggpu_gemv_i4_geometry(n, k, &k_tier, &n_pad)) return false;
    return (n * k) >= 524288;
}

bool lggpu_gemv_i4(
    int64_t n,
    int64_t k,
    const uint8_t* w_q4,
    const float* scales,
    const float* x,
    float* y,
    const float* bias,
    uint64_t y_va) {
    if (!w_q4 || !scales || !x || n <= 0 || k <= 0) return false;
    if (lggpu_rt_init() != 0) return false;

    int64_t k_tier = 0, np = 0, waves = 0;
    int cl = 0;
    if (!compute_v13_geom(n, k, &k_tier, &np, &cl, &waves)) return false;

    char fname[64];
    std::snprintf(fname, sizeof(fname), "gemv_i4_f32_v13_k%lld_c%d.lgb",
                  static_cast<long long>(k_tier), cl);
    const lggpu_kernel_image* img = lggpu_rt_load_kernel(fname);
    if (!img) return false;

    std::lock_guard<std::mutex> lk(g_gemv_i4.mu);
    const int64_t groups_tier = k_tier / 128;
    const size_t need_x_bytes = static_cast<size_t>(k_tier + groups_tier) * 4u;
    const bool direct_y = (y_va != 0 && n == np);
    if (!ensure_bo(&g_gemv_i4.x, &g_gemv_i4.x_bytes, need_x_bytes) ||
        (!direct_y && !ensure_bo(&g_gemv_i4.y, &g_gemv_i4.y_bytes, static_cast<size_t>(np) * 4u)) ||
        !ensure_bo(&g_gemv_i4.cnt, &g_gemv_i4.cnt_bytes, 64u << 10)) {
        return false;
    }

    const PackEntryI4* pk = get_packed_i4(w_q4, scales, n, k, np, k_tier);
    if (!pk) return false;

    lggpu_prepare_gemv_i4_x(k, k_tier, x, static_cast<float*>(g_gemv_i4.x->cpu));

    uint32_t* cnt_u32 = static_cast<uint32_t*>(g_gemv_i4.cnt->cpu);
    cnt_u32[0] = 0x0f0f0f0fu;
    cnt_u32[1] = 0xf0f0f0f0u;
    for (int l = 0; l < 32; ++l) cnt_u32[320 + l * 8] = 0u;

    const uint32_t ka_bytes_hdr = lggpu_rt_kernel_kernarg_bytes(img);
    const size_t ka_bytes = static_cast<size_t>(ka_bytes_hdr) + 16u;
    uint8_t ka_stack[512];
    std::vector<uint8_t> ka_heap;
    uint8_t* ka = ka_stack;
    if (ka_bytes <= sizeof(ka_stack)) {
        std::memset(ka, 0, ka_bytes);
    } else {
        ka_heap.assign(ka_bytes, 0);
        ka = ka_heap.data();
    }
    const uint64_t ptrs[7] = {
        pk->w_bo->va,
        g_gemv_i4.x->va,
        direct_y ? y_va : g_gemv_i4.y->va,
        pk->s_bo->va,
        g_gemv_i4.cnt->va,
        static_cast<uint64_t>(np),
        static_cast<uint64_t>(np)};
    const uint32_t items = static_cast<uint32_t>(waves * 32);
    if (!lggpu_rt_kernel_build_kernarg(
            img, ptrs, 7u, ka, ka_bytes, items, 1u, 32u)) {
        return false;
    }

    lggpu_launch_params lp{};
    lp.prog_va = lggpu_rt_kernel_prog_va(img, 0);
    lp.sgpr = lggpu_rt_kernel_sgpr(img);
    lp.vgpr = lggpu_rt_kernel_vgpr(img);
    lp.lds = 512u;
    lp.kernarg = ka;
    lp.kernarg_size = static_cast<uint32_t>(ka_bytes);
    lp.grid[0] = items;
    lp.grid[1] = 1;
    lp.grid[2] = 1;
    lp.wg[0] = 32;
    lp.wg[1] = 1;
    lp.wg[2] = 1;
    lp.skip_sm_zero = true;

    const int rc = lggpu_rt_launch_run(&lp);
    if (rc != 0) {
        std::fprintf(stderr, "lggpu-rt: gemv_i4 launch rc=%d (n=%lld k=%lld)\n",
                     rc, (long long)n, (long long)k);
        return false;
    }
    if (!direct_y && y) {
        std::memcpy(y, g_gemv_i4.y->cpu, static_cast<size_t>(n) * 4u);
    }
    if (bias && y) {
        lggpu_add_bias_rows_strided_f32(y, n, bias, 1, n);
    }
    return true;
}

} // extern "C"
