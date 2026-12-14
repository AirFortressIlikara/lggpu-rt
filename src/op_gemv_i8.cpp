/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"
#include "rt_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

/* Cache invalidation dispatch implemented across op_gemv_i8, op_gemv_i4, op_gemm_i8 */
void lggpu_internal_invalidate_gemv_i8(uintptr_t lo, uintptr_t hi);
void lggpu_internal_invalidate_gemv_i4(uintptr_t lo, uintptr_t hi);
void lggpu_internal_invalidate_gemv_q4k(uintptr_t lo, uintptr_t hi);
void lggpu_internal_invalidate_gemv_q6k(uintptr_t lo, uintptr_t hi);
void lggpu_internal_invalidate_gemm_i8(uintptr_t lo, uintptr_t hi);
void lggpu_internal_clear_gemv_i8(void);
void lggpu_internal_clear_gemv_i4(void);
void lggpu_internal_clear_gemv_q4k(void);
void lggpu_internal_clear_gemv_q6k(void);
void lggpu_internal_clear_gemm_i8(void);
size_t lggpu_internal_trim_gemm_i8(size_t target_bytes);
size_t lggpu_internal_trim_gemv_i4(size_t target_bytes);
size_t lggpu_internal_trim_gemv_q4k(size_t target_bytes);
size_t lggpu_internal_trim_gemv_q6k(size_t target_bytes);

namespace {

std::mutex g_ver_mu;
std::unordered_map<const void*, uint32_t> g_w_ver;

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
    static const int cached = []() -> int {
        const char* s = std::getenv("LGGPU_GEMV_MAX_CL");
        if (s && *s) {
            if (s[0] == '1') return 1;
            if (s[0] == '2') return 2;
            if (s[0] == '4') return 4;
        }
        return 2;
    }();
    return cached;
}

bool compute_v12_geom(int64_t n, int64_t k, int64_t* out_ktier, int64_t* out_npad,
                      int* out_cl, int64_t* out_waves) {
    if (n <= 0 || k <= 0) return false;
    const int64_t k_tier = pick_v12_tier(k);
    if (k_tier == 0) return false;
    int cl = (n >= 2048) ? 4 : ((n > 1024) ? 2 : 1);
    const int cap_cl = max_gemv_i8_cl();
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
    static const int64_t cached = []() -> int64_t {
        const char* s = std::getenv("LGGPU_GEMV_MIN_MACS");
        if (s && *s) {
            char* end = nullptr;
            long long v = std::strtoll(s, &end, 10);
            if (end && *end == '\0' && v >= 0) return static_cast<int64_t>(v);
        }
        return 524288ll; /* 512K MACs: keeps 512x1024+ on GPU, skips tiny N=16/64 ops */
    }();
    return cached;
}

lggpu_bo* alloc_preferred_i8_with_relief(size_t bytes, bool prefer_vram) {
    if (lggpu_bo* bo = lggpu_rt_alloc_preferred(bytes, prefer_vram, false)) return bo;
    lggpu_internal_trim_gemm_i8(bytes);
    lggpu_internal_trim_gemv_i4(bytes);
    lggpu_internal_trim_gemv_q4k(bytes);
    lggpu_internal_trim_gemv_q6k(bytes);
    lggpu_rt_release_free_list();
    return lggpu_rt_alloc_preferred(bytes, prefer_vram, false);
}

bool ensure_bo(lggpu_bo** bo, size_t* have, size_t want) {
    if (*bo && *have >= want) return true;
    if (*bo) lggpu_rt_free_internal(*bo);
    *bo = alloc_preferred_i8_with_relief(want, false);
    if (!*bo) {
        *have = 0;
        return false;
    }
    *have = want;
    return true;
}

const lggpu_bo* get_packed_i8(const int8_t* w, const float* s,
                              int64_t n, int64_t k, int64_t np, int64_t k_tier,
                              bool* out_is_inplace, uint64_t* out_va, uint64_t* out_s_va) {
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
    if (!g_gemv_i8.packs.empty() && g_gemv_i8.pack_bytes + want + s_want > cap) {
        lggpu_rt_sync();
    }
    bool evicted = false;
    while (!g_gemv_i8.packs.empty() && g_gemv_i8.pack_bytes + want + s_want > cap) {
        size_t lru = 0;
        for (size_t i = 1; i < g_gemv_i8.packs.size(); ++i) {
            if (g_gemv_i8.packs[i].stamp < g_gemv_i8.packs[lru].stamp) lru = i;
        }
        if (g_gemv_i8.packs.size() == 1 && g_gemv_i8.pack_bytes + want + s_want <= 2 * cap) break;
        g_gemv_i8.pack_bytes -= (g_gemv_i8.packs[lru].bytes + g_gemv_i8.packs[lru].s_bytes);
        lggpu_rt_free_internal(g_gemv_i8.packs[lru].bo);
        if (g_gemv_i8.packs[lru].s_bo) lggpu_rt_free_internal(g_gemv_i8.packs[lru].s_bo);
        g_gemv_i8.packs.erase(g_gemv_i8.packs.begin() + static_cast<long>(lru));
        evicted = true;
    }

    lggpu_bo* bo = alloc_preferred_i8_with_relief(want, true);
    if (!bo) {
        if (!g_gemv_i8.packs.empty()) lggpu_rt_sync();
        while (!bo && !g_gemv_i8.packs.empty()) {
            size_t lru = 0;
            for (size_t i = 1; i < g_gemv_i8.packs.size(); ++i) {
                if (g_gemv_i8.packs[i].stamp < g_gemv_i8.packs[lru].stamp) lru = i;
            }
            g_gemv_i8.pack_bytes -= (g_gemv_i8.packs[lru].bytes + g_gemv_i8.packs[lru].s_bytes);
            lggpu_rt_free_internal(g_gemv_i8.packs[lru].bo);
            if (g_gemv_i8.packs[lru].s_bo) lggpu_rt_free_internal(g_gemv_i8.packs[lru].s_bo);
            g_gemv_i8.packs.erase(g_gemv_i8.packs.begin() + static_cast<long>(lru));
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

} // namespace

void lggpu_internal_invalidate_gemv_i8(uintptr_t lo, uintptr_t hi) {
    std::lock_guard<std::mutex> lk(g_gemv_i8.mu);
    bool erased = false;
    for (size_t i = 0; i < g_gemv_i8.packs.size();) {
        const uintptr_t wp = reinterpret_cast<uintptr_t>(g_gemv_i8.packs[i].w);
        const uintptr_t sp = reinterpret_cast<uintptr_t>(g_gemv_i8.packs[i].s);
        if ((wp >= lo && wp < hi) || (sp >= lo && sp < hi)) {
            g_gemv_i8.pack_bytes -= (g_gemv_i8.packs[i].bytes + g_gemv_i8.packs[i].s_bytes);
            lggpu_rt_free_internal(g_gemv_i8.packs[i].bo);
            if (g_gemv_i8.packs[i].s_bo) lggpu_rt_free_internal(g_gemv_i8.packs[i].s_bo);
            g_gemv_i8.packs.erase(g_gemv_i8.packs.begin() + static_cast<long>(i));
            erased = true;
        } else {
            ++i;
        }
    }
    if (erased) rebuild_packs_i8_idx();
    for (auto it = g_gemv_i8.inplace.begin(); it != g_gemv_i8.inplace.end();) {
        const uintptr_t wp = reinterpret_cast<uintptr_t>(it->first);
        if (wp >= lo && wp < hi) it = g_gemv_i8.inplace.erase(it);
        else ++it;
    }
}

void lggpu_internal_clear_gemv_i8(void) {
    std::lock_guard<std::mutex> lk(g_gemv_i8.mu);
    for (PackEntryI8& p : g_gemv_i8.packs) {
        lggpu_rt_free_internal(p.bo);
        if (p.s_bo) lggpu_rt_free_internal(p.s_bo);
    }
    g_gemv_i8.packs.clear();
    g_gemv_i8.packs_idx.clear();
    g_gemv_i8.inplace.clear();
    g_gemv_i8.pack_bytes = 0;
}

size_t lggpu_internal_trim_gemv_i8(size_t target_bytes) {
    std::unique_lock<std::mutex> lk(g_gemv_i8.mu, std::try_to_lock);
    if (!lk.owns_lock() || g_gemv_i8.packs.empty()) return 0;
    lggpu_rt_sync();
    size_t freed = 0;
    bool evicted = false;
    while (!g_gemv_i8.packs.empty() && freed < target_bytes) {
        size_t lru = 0;
        for (size_t i = 1; i < g_gemv_i8.packs.size(); ++i) {
            if (g_gemv_i8.packs[i].stamp < g_gemv_i8.packs[lru].stamp) lru = i;
        }
        const size_t pb = g_gemv_i8.packs[lru].bytes + g_gemv_i8.packs[lru].s_bytes;
        freed += pb;
        g_gemv_i8.pack_bytes -= pb;
        lggpu_rt_free_internal(g_gemv_i8.packs[lru].bo);
        if (g_gemv_i8.packs[lru].s_bo) lggpu_rt_free_internal(g_gemv_i8.packs[lru].s_bo);
        g_gemv_i8.packs.erase(g_gemv_i8.packs.begin() + static_cast<long>(lru));
        evicted = true;
    }
    if (evicted) rebuild_packs_i8_idx();
    return freed;
}

extern "C" {

void lggpu_blas_invalidate_range(const void* cpu_lo, size_t size) {
    if (!cpu_lo || size == 0) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(cpu_lo);
    const uintptr_t hi = lo + static_cast<uintptr_t>(size);
    lggpu_internal_invalidate_gemv_i8(lo, hi);
    lggpu_internal_invalidate_gemv_i4(lo, hi);
    lggpu_internal_invalidate_gemv_q4k(lo, hi);
    lggpu_internal_invalidate_gemv_q6k(lo, hi);
    lggpu_internal_invalidate_gemm_i8(lo, hi);
    std::lock_guard<std::mutex> lk(g_ver_mu);
    for (auto it = g_w_ver.begin(); it != g_w_ver.end();) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(it->first);
        if (p >= lo && p < hi) it = g_w_ver.erase(it);
        else ++it;
    }
}

void lggpu_blas_note_weight_version(const void* ptr, uint32_t ver) {
    if (!ptr) return;
    bool changed = false;
    {
        std::lock_guard<std::mutex> lk(g_ver_mu);
        auto it = g_w_ver.find(ptr);
        if (it == g_w_ver.end()) {
            g_w_ver.emplace(ptr, ver);
            return;
        }
        if (it->second != ver) {
            it->second = ver;
            changed = true;
        }
    }
    if (changed) {
        lggpu_blas_invalidate_range(ptr, 1);
    }
}

void lggpu_blas_forget_weight(const void* ptr) {
    if (!ptr) return;
    lggpu_blas_invalidate_range(ptr, 1);
}

void lggpu_blas_clear_caches(void) {
    lggpu_rt_sync();
    lggpu_internal_clear_gemv_i8();
    lggpu_internal_clear_gemv_i4();
    lggpu_internal_clear_gemv_q4k();
    lggpu_internal_clear_gemv_q6k();
    lggpu_internal_clear_gemm_i8();
    std::lock_guard<std::mutex> lk(g_ver_mu);
    g_w_ver.clear();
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
    if (!w_nk || !scale || !x || n <= 0 || k <= 0) return false;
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
    const bool direct_y = (y_va != 0 && n == np);
    if (!ensure_bo(&g_gemv_i8.x, &g_gemv_i8.x_bytes, static_cast<size_t>(k_tier + 1) * 4u) ||
        (!direct_s && !ensure_bo(&g_gemv_i8.s, &g_gemv_i8.s_bytes, static_cast<size_t>(np) * 4u)) ||
        (!direct_y && !ensure_bo(&g_gemv_i8.y, &g_gemv_i8.y_bytes, static_cast<size_t>(np) * 4u)) ||
        !ensure_bo(&g_gemv_i8.cnt, &g_gemv_i8.cnt_bytes, 64u << 10)) {
        return false;
    }

    float* x_dev = static_cast<float*>(g_gemv_i8.x->cpu);
    std::memcpy(x_dev, x, static_cast<size_t>(k) * 4u);
    if (k_tier > k) {
        std::memset(x_dev + k, 0, static_cast<size_t>(k_tier - k) * 4u);
    }
    x_dev[k_tier] = -128.0f * lggpu_lsx_sum_f32(x, k);

    if (!direct_s) {
        std::memcpy(g_gemv_i8.s->cpu, scale, static_cast<size_t>(n) * 4u);
        if (np > n) {
            std::memset(static_cast<uint8_t*>(g_gemv_i8.s->cpu) + static_cast<size_t>(n) * 4u,
                        0, static_cast<size_t>(np - n) * 4u);
        }
    }

    uint32_t* cnt_u32 = static_cast<uint32_t*>(g_gemv_i8.cnt->cpu);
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
            const uint64_t va = (i == 0) ? w_va
                : (i == 1)               ? g_gemv_i8.x->va
                : (i == 2)               ? (direct_y ? y_va : g_gemv_i8.y->va)
                : (i == 3)               ? (direct_s ? use_s_va : g_gemv_i8.s->va)
                                         : g_gemv_i8.cnt->va;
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
        std::fprintf(stderr, "lggpu-rt: gemv_i8 launch rc=%d (n=%lld k=%lld)\n",
                     rc, (long long)n, (long long)k);
        return false;
    }
    if (!direct_y && y) {
        std::memcpy(y, g_gemv_i8.y->cpu, static_cast<size_t>(n) * 4u);
    }
    if (bias && y) {
        lggpu_add_bias_rows_strided_f32(y, n, bias, 1, n);
    }
    return true;
}

} // extern "C"
