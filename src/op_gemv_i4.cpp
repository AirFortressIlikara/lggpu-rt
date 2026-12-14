/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"
#include "rt_internal.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

size_t lggpu_internal_trim_gemm_i8(size_t target_bytes);
size_t lggpu_internal_trim_gemv_i8(size_t target_bytes);
size_t lggpu_internal_trim_gemv_i4(size_t target_bytes);
size_t lggpu_internal_trim_gemv_q4k(size_t target_bytes);
size_t lggpu_internal_trim_gemv_q6k(size_t target_bytes);

namespace {

lggpu_bo* alloc_preferred_i4_with_relief(size_t bytes, bool prefer_vram) {
    if (lggpu_bo* bo = lggpu_rt_alloc_preferred(bytes, prefer_vram, false)) return bo;
    lggpu_internal_trim_gemm_i8(bytes);
    lggpu_internal_trim_gemv_i8(bytes);
    lggpu_internal_trim_gemv_q4k(bytes);
    lggpu_internal_trim_gemv_q6k(bytes);
    lggpu_rt_release_free_list();
    return lggpu_rt_alloc_preferred(bytes, prefer_vram, false);
}

size_t pack_cap_bytes() {
    static const size_t cached = []() -> size_t {
        const char* s = std::getenv("LGGPU_PACK_CAP_MB");
        if (s && *s) {
            char* end = nullptr;
            long mb = std::strtol(s, &end, 10);
            if (end && *end == '\0' && mb >= 16) return static_cast<size_t>(mb) << 20;
        }
        return 1536ull << 20;
    }();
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
    if (!g_gemv_i4.packs.empty() && g_gemv_i4.pack_bytes + w_want + s_want > cap) {
        lggpu_rt_sync();
    }
    bool evicted = false;
    while (!g_gemv_i4.packs.empty() && g_gemv_i4.pack_bytes + w_want + s_want > cap) {
        size_t lru = 0;
        for (size_t i = 1; i < g_gemv_i4.packs.size(); ++i) {
            if (g_gemv_i4.packs[i].stamp < g_gemv_i4.packs[lru].stamp) lru = i;
        }
        if (g_gemv_i4.packs.size() == 1 && g_gemv_i4.pack_bytes + w_want + s_want <= 2 * cap) break;
        g_gemv_i4.pack_bytes -= (g_gemv_i4.packs[lru].w_bytes + g_gemv_i4.packs[lru].s_bytes);
        lggpu_rt_free_internal(g_gemv_i4.packs[lru].w_bo);
        lggpu_rt_free_internal(g_gemv_i4.packs[lru].s_bo);
        g_gemv_i4.packs.erase(g_gemv_i4.packs.begin() + static_cast<long>(lru));
        evicted = true;
    }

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

} // namespace

void lggpu_internal_invalidate_gemv_i4(uintptr_t lo, uintptr_t hi) {
    std::lock_guard<std::mutex> lk(g_gemv_i4.mu);
    bool erased = false;
    for (size_t i = 0; i < g_gemv_i4.packs.size();) {
        const uintptr_t wp = reinterpret_cast<uintptr_t>(g_gemv_i4.packs[i].w);
        const uintptr_t sp = reinterpret_cast<uintptr_t>(g_gemv_i4.packs[i].s);
        if ((wp >= lo && wp < hi) || (sp >= lo && sp < hi)) {
            g_gemv_i4.pack_bytes -= (g_gemv_i4.packs[i].w_bytes + g_gemv_i4.packs[i].s_bytes);
            lggpu_rt_free_internal(g_gemv_i4.packs[i].w_bo);
            lggpu_rt_free_internal(g_gemv_i4.packs[i].s_bo);
            g_gemv_i4.packs.erase(g_gemv_i4.packs.begin() + static_cast<long>(i));
            erased = true;
        } else {
            ++i;
        }
    }
    if (erased) rebuild_packs_i4_idx();
}

void lggpu_internal_clear_gemv_i4(void) {
    std::lock_guard<std::mutex> lk(g_gemv_i4.mu);
    for (PackEntryI4& p : g_gemv_i4.packs) {
        lggpu_rt_free_internal(p.w_bo);
        lggpu_rt_free_internal(p.s_bo);
    }
    g_gemv_i4.packs.clear();
    g_gemv_i4.packs_idx.clear();
    g_gemv_i4.pack_bytes = 0;
}

size_t lggpu_internal_trim_gemv_i4(size_t target_bytes) {
    std::unique_lock<std::mutex> lk(g_gemv_i4.mu, std::try_to_lock);
    if (!lk.owns_lock() || g_gemv_i4.packs.empty()) return 0;
    lggpu_rt_sync();
    size_t freed = 0;
    bool evicted = false;
    while (!g_gemv_i4.packs.empty() && freed < target_bytes) {
        size_t lru = 0;
        for (size_t i = 1; i < g_gemv_i4.packs.size(); ++i) {
            if (g_gemv_i4.packs[i].stamp < g_gemv_i4.packs[lru].stamp) lru = i;
        }
        const size_t pb = g_gemv_i4.packs[lru].w_bytes + g_gemv_i4.packs[lru].s_bytes;
        freed += pb;
        g_gemv_i4.pack_bytes -= pb;
        lggpu_rt_free_internal(g_gemv_i4.packs[lru].w_bo);
        lggpu_rt_free_internal(g_gemv_i4.packs[lru].s_bo);
        g_gemv_i4.packs.erase(g_gemv_i4.packs.begin() + static_cast<long>(lru));
        evicted = true;
    }
    if (evicted) rebuild_packs_i4_idx();
    return freed;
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
    uint32_t n_off = 0, np_off = 0;
    const uint32_t arg_cnt = lggpu_rt_kernel_arg_count(img);
    for (uint32_t i = 0; i < arg_cnt; ++i) {
        lggpu_kernel_arg_desc ad{};
        if (!lggpu_rt_kernel_arg(img, i, &ad) || ad.off + ad.size > ka_bytes) return false;
        if (ad.kind == 1) {
            const uint64_t va = (i == 0) ? pk->w_bo->va
                : (i == 1)               ? g_gemv_i4.x->va
                : (i == 2)               ? (direct_y ? y_va : g_gemv_i4.y->va)
                : (i == 3)               ? pk->s_bo->va
                                         : g_gemv_i4.cnt->va;
            std::memcpy(ka + ad.off, &va, 8);
        } else if (i == 5) {
            n_off = ad.off;
        } else if (i == 6) {
            np_off = ad.off;
        }
    }
    const uint32_t n32 = static_cast<uint32_t>(np);
    std::memcpy(ka + n_off, &n32, 4);
    if (np_off != 0) std::memcpy(ka + np_off, &n32, 4);

    const uint32_t items = static_cast<uint32_t>(waves * 32);
    lggpu_rt_write_record(ka, ka_bytes_hdr - 100u, items, 1u, 32u);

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
