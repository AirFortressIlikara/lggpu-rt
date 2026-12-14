/* SPDX-License-Identifier: MIT */
#include "lggpu_blas.h"
#include "rt_internal.h"

#include <lsxintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int kMaxMulti = 4;
constexpr uint32_t kMaxTiles = 16384u;
constexpr size_t kCntBytes = 4096u;
constexpr size_t kRawBlockBytes = 144u; // sizeof(block_q4_K)

#pragma pack(push, 1)
struct RawBlockQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ4K) == kRawBlockBytes, "RawBlockQ4K size mismatch");

inline size_t align64(size_t v) {
    return (v + 63u) & ~size_t(63u);
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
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

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

size_t pack_cap_bytes() {
    static const size_t cap = []() -> size_t {
        const char* s = std::getenv("LGGPU_PACK_CACHE_MB");
        if (!s || !*s) s = std::getenv("LGGPU_WEIGHT_CACHE_MB");
        if (s && *s) {
            char* end = nullptr;
            long mb = std::strtol(s, &end, 10);
            if (end && *end == '\0' && mb >= 16) return static_cast<size_t>(mb) << 20;
        }
        return 1536ull << 20;
    }();
    return cap;
}

int64_t gemv_min_macs() {
    static const int64_t cached = []() -> int64_t {
        const char* s = std::getenv("LGGPU_GEMV_MIN_MACS");
        if (s && *s) {
            char* end = nullptr;
            long long v = std::strtoll(s, &end, 10);
            if (end && *end == '\0' && v >= 0) return static_cast<int64_t>(v);
        }
        return 393216ll;
    }();
    return cached;
}

lggpu_bo* alloc_preferred_q4k_with_relief(size_t bytes, bool prefer_vram) {
    if (lggpu_bo* bo = lggpu_rt_alloc_preferred(bytes, prefer_vram, false)) return bo;
    lggpu_internal_trim_gemm_i8(bytes);
    lggpu_internal_trim_gemv_i8(bytes);
    lggpu_internal_trim_gemv_i4(bytes);
    lggpu_internal_trim_gemv_q6k(bytes);
    lggpu_rt_release_free_list();
    return lggpu_rt_alloc_preferred(bytes, prefer_vram, false);
}

struct Segment {
    const void* ptr = nullptr;
    int64_t n = 0;
    size_t raw_bytes = 0;
};

struct CacheKey {
    int64_t k = 0;
    int count = 0;
    const void* w[kMaxMulti] = {};
    int64_t n[kMaxMulti] = {};

    bool operator==(const CacheKey& o) const {
        if (k != o.k || count != o.count) return false;
        for (int i = 0; i < count; ++i) {
            if (w[i] != o.w[i] || n[i] != o.n[i]) return false;
        }
        return true;
    }
};

struct CacheKeyHash {
    size_t operator()(const CacheKey& k) const {
        size_t h = std::hash<int64_t>()(k.k) ^ (static_cast<size_t>(k.count) * 0x9e3779b97f4a7c15ull);
        for (int i = 0; i < k.count; ++i) {
            h ^= std::hash<const void*>()(k.w[i]) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= std::hash<int64_t>()(k.n[i]) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        return h;
    }
};

struct CacheEntry {
    CacheKey key;
    int64_t n_total = 0;
    int64_t np = 0;
    int64_t sbs = 0;
    lggpu_bo* bo = nullptr;
    size_t scm_off = 0;
    size_t dmf_off = 0;
    size_t total_bytes = 0;
    Segment segs[kMaxMulti] = {};
    std::list<CacheKey>::iterator lru_it;
};

struct Q4KState {
    std::mutex mu;
    const lggpu_kernel_image* img = nullptr;
    const lggpu_kernel_image* img_sk = nullptr;
    std::unordered_map<CacheKey, CacheEntry, CacheKeyHash> map;
    std::list<CacheKey> lru;
    size_t total_bytes = 0;
    lggpu_bo* work_bo = nullptr;
    size_t work_cap = 0;
};

Q4KState g_q4k;

void free_entry_bos(const CacheEntry& e) {
    if (e.bo) lggpu_rt_free_internal(e.bo);
}

void evict_if_needed_locked(size_t incoming) {
    const size_t cap = pack_cap_bytes();
    while (!g_q4k.lru.empty() && g_q4k.total_bytes + incoming > cap) {
        CacheKey victim = g_q4k.lru.back();
        g_q4k.lru.pop_back();
        auto it = g_q4k.map.find(victim);
        if (it != g_q4k.map.end()) {
            g_q4k.total_bytes -= it->second.total_bytes;
            free_entry_bos(it->second);
            g_q4k.map.erase(it);
        }
    }
}

bool resolve_row(const Segment* segs, int count, int64_t col, const RawBlockQ4K** out_row, int64_t sbs) {
    int64_t off = col;
    for (int i = 0; i < count; ++i) {
        if (off < segs[i].n) {
            const auto* base = static_cast<const RawBlockQ4K*>(segs[i].ptr);
            *out_row = base + off * sbs;
            return true;
        }
        off -= segs[i].n;
    }
    return false;
}

void pack_q4k_weights(
    const Segment* segs,
    int count,
    int64_t n_total,
    int64_t np,
    int64_t sbs,
    uint8_t* w_dst,
    uint32_t* scm_dst,
    float* dmf_dst) {
    const int64_t tiles = np / 32;
    const int64_t work_items = sbs * tiles;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (work_items >= 64)
#endif
    for (int64_t item = 0; item < work_items; ++item) {
        const int64_t sbk = item / tiles;
        const int64_t tile = item % tiles;

        const size_t tile_byte_off = (static_cast<size_t>(sbk) * static_cast<size_t>(tiles) + static_cast<size_t>(tile)) * 304u * 16u;
        uint8_t* tile_ptr = w_dst + tile_byte_off;
        uint32_t* scm_tile = reinterpret_cast<uint32_t*>(tile_ptr + 256u * 16u);
        float* dmf_tile = reinterpret_cast<float*>(tile_ptr + 288u * 16u);
        (void)scm_dst;
        (void)dmf_dst;

        // Pack ScM and DmF for the 32 columns of this tile
        for (int c = 0; c < 32; ++c) {
            const int64_t col = tile * 32 + c;
            const RawBlockQ4K* row = nullptr;
            if (col < n_total && resolve_row(segs, count, col, &row, sbs)) {
                const RawBlockQ4K& blk = row[sbk];
                uint8_t sc[8], m[8];
                for (int s = 0; s < 8; ++s) {
                    get_scale_min_k4(s, blk.scales, &sc[s], &m[s]);
                }
                uint32_t sc0 = 0, sc1 = 0, m0 = 0, m1 = 0;
                for (int j = 0; j < 4; ++j) {
                    sc0 |= static_cast<uint32_t>(sc[j]) << (j * 8);
                    sc1 |= static_cast<uint32_t>(sc[4 + j]) << (j * 8);
                    m0 |= static_cast<uint32_t>(m[j]) << (j * 8);
                    m1 |= static_cast<uint32_t>(m[4 + j]) << (j * 8);
                }
                scm_tile[c * 4 + 0] = sc0;
                scm_tile[c * 4 + 1] = sc1;
                scm_tile[c * 4 + 2] = m0;
                scm_tile[c * 4 + 3] = m1;
                dmf_tile[c * 2 + 0] = fp16_to_f32(blk.d);
                dmf_tile[c * 2 + 1] = -fp16_to_f32(blk.dmin);
            } else {
                scm_tile[c * 4 + 0] = 0;
                scm_tile[c * 4 + 1] = 0;
                scm_tile[c * 4 + 2] = 0;
                scm_tile[c * 4 + 3] = 0;
                dmf_tile[c * 2 + 0] = 0.0f;
                dmf_tile[c * 2 + 1] = 0.0f;
            }
        }

        // Unpack nibbles of the 32 columns for this (sbk, tile) into tile_ptr[0..255] uint4
        const RawBlockQ4K* blk_col[32];
        for (int c = 0; c < 32; ++c) {
            const int64_t col = tile * 32 + c;
            const RawBlockQ4K* row = nullptr;
            if (col < n_total && resolve_row(segs, count, col, &row, sbs)) {
                blk_col[c] = &row[sbk];
            } else {
                blk_col[c] = nullptr;
            }
        }

        for (int p = 0; p < 4; ++p) {
            for (int lane = 0; lane < 32; ++lane) {
                const int row8 = lane >> 2;
                const int k4 = lane & 3;
                const size_t base_lo = (static_cast<size_t>(p * 2) * 32u + static_cast<size_t>(lane)) * 16u;
                const size_t base_hi = base_lo + 32u * 16u;

                for (int cg = 0; cg < 4; ++cg) {
                    const RawBlockQ4K* blk = blk_col[cg * 8 + row8];
                    if (blk) {
                        const uint8_t* q = blk->qs + p * 32 + k4 * 4;
                        uint32_t w_lo = 0, w_hi = 0;
                        for (int j = 0; j < 4; ++j) {
                            const uint8_t b0 = q[j];
                            const uint8_t b1 = q[16 + j];
                            const uint8_t p_lo = static_cast<uint8_t>((b0 & 0x0fu) | ((b1 & 0x0fu) << 4));
                            const uint8_t p_hi = static_cast<uint8_t>((b0 >> 4) | (b1 & 0xf0u));
                            w_lo |= static_cast<uint32_t>(p_lo) << (j * 8);
                            w_hi |= static_cast<uint32_t>(p_hi) << (j * 8);
                        }
                        std::memcpy(tile_ptr + base_lo + cg * 4, &w_lo, 4);
                        std::memcpy(tile_ptr + base_hi + cg * 4, &w_hi, 4);
                    } else {
                        std::memset(tile_ptr + base_lo + cg * 4, 0, 4);
                        std::memset(tile_ptr + base_hi + cg * 4, 0, 4);
                    }
                }
            }
        }
    }
}

using v4f = float __attribute__((vector_size(16)));
using v4i = int32_t __attribute__((vector_size(16)));

inline v4f load_v4f(const float* p) {
    v4f v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline int32_t hsum_v4i(__m128i v) {
    v4i x;
    std::memcpy(&x, &v, sizeof(x));
    return (x[0] + x[1]) + (x[2] + x[3]);
}

void quantize_x_q8k_q4k(
    const float* __restrict__ x,
    int64_t sbs,
    uint64_t* __restrict__ xq64,
    int32_t* __restrict__ xsum,
    float* __restrict__ xd) {
    constexpr v4i kAbsMask = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    constexpr v4i kMin127 = {-127, -127, -127, -127};
    constexpr v4i kMax127 = {127, 127, 127, 127};

    for (int64_t sbk = 0; sbk < sbs; ++sbk) {
        const float* xp = x + sbk * 256;
        v4f vmax0 = {0.f, 0.f, 0.f, 0.f};
        v4f vmax1 = {0.f, 0.f, 0.f, 0.f};
        for (int j = 0; j < 256; j += 8) {
            v4f v0 = reinterpret_cast<v4f>(reinterpret_cast<v4i>(load_v4f(xp + j)) & kAbsMask);
            v4f v1 = reinterpret_cast<v4f>(reinterpret_cast<v4i>(load_v4f(xp + j + 4)) & kAbsMask);
            vmax0 = reinterpret_cast<v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(v0)));
            vmax1 = reinterpret_cast<v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax1), reinterpret_cast<__m128>(v1)));
        }
        v4f vm = reinterpret_cast<v4f>(__lsx_vfmax_s(reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(vmax1)));
        const float amax = std::max(std::max(vm[0], vm[1]), std::max(vm[2], vm[3]));
        const float dx = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / dx;
        xd[sbk] = dx;
        const v4f inv_v = {inv, inv, inv, inv};

        auto q16 = [&](const float* p, int32_t* out_sum) -> __m128i {
            auto q4 = [&](int off) -> __m128i {
                __m128i qi = __lsx_vftint_w_s(reinterpret_cast<__m128>(load_v4f(p + off) * inv_v));
                return __lsx_vmax_w(reinterpret_cast<__m128i>(kMin127), __lsx_vmin_w(reinterpret_cast<__m128i>(kMax127), qi));
            };
            __m128i i0 = q4(0), i1 = q4(4), i2 = q4(8), i3 = q4(12);
            __m128i sum_w = __lsx_vadd_w(__lsx_vadd_w(i0, i1), __lsx_vadd_w(i2, i3));
            *out_sum = hsum_v4i(sum_w);
            __m128i h0 = __lsx_vpickev_h(i1, i0);
            __m128i h1 = __lsx_vpickev_h(i3, i2);
            return __lsx_vpickev_b(h1, h0);
        };

        for (int s = 0; s < 8; ++s) {
            const float* sp = xp + s * 32;
            int32_t sum_lo = 0, sum_hi = 0;
            __m128i blo = q16(sp, &sum_lo);
            __m128i bhi = q16(sp + 16, &sum_hi);
            xsum[sbk * 8 + s] = sum_lo + sum_hi;

            // Interleave 32-bit words of blo (k4=0..3 lo) and bhi (k4=0..3 hi) into ulong[4]
            __m128i p01 = __lsx_vilvl_w(bhi, blo);
            __m128i p23 = __lsx_vilvh_w(bhi, blo);
            std::memcpy(&xq64[sbk * 32 + s * 4 + 0], &p01, 16);
            std::memcpy(&xq64[sbk * 32 + s * 4 + 2], &p23, 16);
        }
    }
}

bool ensure_work_bo_locked(size_t need_bytes) {
    if (g_q4k.work_bo && g_q4k.work_cap >= need_bytes) return true;
    if (g_q4k.work_bo) {
        lggpu_rt_free_internal(g_q4k.work_bo);
        g_q4k.work_bo = nullptr;
        g_q4k.work_cap = 0;
    }
    const size_t alloc_sz = std::max(need_bytes, size_t(128u << 10));
    g_q4k.work_bo = lggpu_rt_alloc_gtt(alloc_sz, false);
    if (!g_q4k.work_bo) return false;
    g_q4k.work_cap = alloc_sz;
    return true;
}

} // namespace

void lggpu_internal_invalidate_gemv_q4k(uintptr_t lo, uintptr_t hi) {
    std::lock_guard<std::mutex> lk(g_q4k.mu);
    for (auto it = g_q4k.map.begin(); it != g_q4k.map.end();) {
        bool hit = false;
        for (int i = 0; i < it->second.key.count; ++i) {
            const uintptr_t s_lo = reinterpret_cast<uintptr_t>(it->second.segs[i].ptr);
            const uintptr_t s_hi = s_lo + static_cast<uintptr_t>(it->second.segs[i].raw_bytes);
            if (!(s_hi <= lo || s_lo >= hi)) {
                hit = true;
                break;
            }
        }
        if (hit) {
            g_q4k.total_bytes -= it->second.total_bytes;
            g_q4k.lru.erase(it->second.lru_it);
            free_entry_bos(it->second);
            it = g_q4k.map.erase(it);
        } else {
            ++it;
        }
    }
}

void lggpu_internal_clear_gemv_q4k(void) {
    std::lock_guard<std::mutex> lk(g_q4k.mu);
    for (auto& kv : g_q4k.map) {
        free_entry_bos(kv.second);
    }
    g_q4k.map.clear();
    g_q4k.lru.clear();
    g_q4k.total_bytes = 0;
    if (g_q4k.work_bo) {
        lggpu_rt_free_internal(g_q4k.work_bo);
        g_q4k.work_bo = nullptr;
        g_q4k.work_cap = 0;
    }
}

size_t lggpu_internal_trim_gemv_q4k(size_t target_bytes) {
    std::lock_guard<std::mutex> lk(g_q4k.mu);
    size_t freed = 0;
    while (!g_q4k.lru.empty() && freed < target_bytes) {
        CacheKey victim = g_q4k.lru.back();
        g_q4k.lru.pop_back();
        auto it = g_q4k.map.find(victim);
        if (it != g_q4k.map.end()) {
            freed += it->second.total_bytes;
            g_q4k.total_bytes -= it->second.total_bytes;
            free_entry_bos(it->second);
            g_q4k.map.erase(it);
        }
    }
    return freed;
}

extern "C" {

bool lggpu_gemv_q4k_preferred(int64_t n, int64_t k) {
    if (n <= 0 || k <= 0 || (k % 256) != 0) return false;
    if ((n + 31) / 32 > static_cast<int64_t>(kMaxTiles)) return false;
    return (n * k) >= gemv_min_macs();
}

bool lggpu_gemv_q4k_multi(
    int count,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_q4k_list,
    const float* x,
    float* const* y_list,
    const float* const* bias_list) {
    return [&]() -> bool {
        if (count <= 0 || count > kMaxMulti || !n_list || !w_q4k_list || !x || !y_list) return false;
        if (k <= 0 || (k % 256) != 0) return false;
        int64_t n_total = 0;
        for (int i = 0; i < count; ++i) {
            if (n_list[i] <= 0 || !w_q4k_list[i] || !y_list[i]) return false;
            n_total += n_list[i];
        }
        const int64_t tiles = (n_total + 31) / 32;
        if (tiles <= 0 || tiles > static_cast<int64_t>(kMaxTiles)) return false;
        const int64_t np = tiles * 32;
        const int64_t sbs = k / 256;

        uint32_t split_shift = 0u;
        if (const char* env_sk = std::getenv("LGGPU_Q_SPLIT_K")) {
            long v = std::strtol(env_sk, nullptr, 10);
            if (v >= 4) split_shift = 2u;
            else if (v >= 2) split_shift = 1u;
        } else if (tiles <= 48 && sbs >= 6) {
            split_shift = 1u;
        }
        while (split_shift > 0u && ((1u << split_shift) > static_cast<uint32_t>(sbs) ||
               static_cast<uint64_t>(tiles) * (1u << split_shift) > kMaxTiles)) {
            --split_shift;
        }
        const uint32_t split_k = 1u << split_shift;

        if (lggpu_rt_init() != 0) return false;
        if (lggpu_rt_prime() != 0) return false;

        CacheKey key{};
        key.k = k;
        key.count = count;
        for (int i = 0; i < count; ++i) {
            key.w[i] = w_q4k_list[i];
            key.n[i] = n_list[i];
        }

        // Fast lookup first
        const lggpu_kernel_image* img = nullptr;
        uint64_t w_base_va = 0;
        size_t scm_off = 0, dmf_off = 0;
        {
            std::lock_guard<std::mutex> lk(g_q4k.mu);
            const lggpu_kernel_image*& slot = (split_shift > 0u) ? g_q4k.img_sk : g_q4k.img;
            if (!slot) {
                slot = lggpu_rt_load_kernel(split_shift > 0u ? "gemv_q4k_8816_sk.lgb" : "gemv_q4k_8816.lgb");
                if (!slot) return false;
            }
            img = slot;
            auto it = g_q4k.map.find(key);
            if (it != g_q4k.map.end()) {
                g_q4k.lru.splice(g_q4k.lru.begin(), g_q4k.lru, it->second.lru_it);
                w_base_va = it->second.bo->va;
                scm_off = it->second.scm_off;
                dmf_off = it->second.dmf_off;
            }
        }

        if (w_base_va == 0) {
            const size_t w_bytes = align64(static_cast<size_t>(tiles) * static_cast<size_t>(sbs) * 304u * 16u);
            const size_t tot = w_bytes;
            const bool prefer_vram = !lggpu_env_flag("LGGPU_NO_VRAM_PACK", false);

            lggpu_bo* bo = alloc_preferred_q4k_with_relief(tot, prefer_vram);
            if (!bo) return false;

            Segment segs[kMaxMulti]{};
            for (int i = 0; i < count; ++i) {
                segs[i].ptr = w_q4k_list[i];
                segs[i].n = n_list[i];
                segs[i].raw_bytes = static_cast<size_t>(n_list[i]) * static_cast<size_t>(sbs) * kRawBlockBytes;
            }
            uint8_t* p_base = static_cast<uint8_t*>(bo->cpu);
            pack_q4k_weights(segs, count, n_total, np, sbs, p_base, nullptr, nullptr);
            if (bo->kind == LGGPU_MEM_VRAM) {
                __sync_synchronize();
            }

            std::lock_guard<std::mutex> lk(g_q4k.mu);
            auto it = g_q4k.map.find(key);
            if (it != g_q4k.map.end()) {
                lggpu_rt_free_internal(bo);
                g_q4k.lru.splice(g_q4k.lru.begin(), g_q4k.lru, it->second.lru_it);
                w_base_va = it->second.bo->va;
                scm_off = it->second.scm_off;
                dmf_off = it->second.dmf_off;
            } else {
                evict_if_needed_locked(tot);
                g_q4k.lru.push_front(key);
                CacheEntry entry{};
                entry.key = key;
                entry.n_total = n_total;
                entry.np = np;
                entry.sbs = sbs;
                entry.bo = bo;
                entry.scm_off = 256u * 16u;
                entry.dmf_off = 288u * 16u;
                entry.total_bytes = tot;
                for (int i = 0; i < count; ++i) entry.segs[i] = segs[i];
                entry.lru_it = g_q4k.lru.begin();
                g_q4k.total_bytes += tot;
                g_q4k.map.emplace(key, entry);
                w_base_va = bo->va;
                scm_off = entry.scm_off;
                dmf_off = entry.dmf_off;
            }
        }

        // Compute work buffer layout + run
        const size_t xq_off = 0u;
        const size_t xsum_off = align64(static_cast<size_t>(sbs) * 256u);
        const size_t xd_off = align64(xsum_off + static_cast<size_t>(sbs) * 8u * 4u);
        const size_t y_off = align64(xd_off + static_cast<size_t>(sbs) * 4u);
        const size_t cnt_off = align64(y_off + static_cast<size_t>(split_k) * static_cast<size_t>(np) * 4u);
        const size_t work_need = cnt_off + kCntBytes;

        std::lock_guard<std::mutex> lk(g_q4k.mu);
        if (!ensure_work_bo_locked(work_need)) return false;

        uint8_t* wcpu = static_cast<uint8_t*>(g_q4k.work_bo->cpu);
        const uint64_t wva = g_q4k.work_bo->va;

        quantize_x_q8k_q4k(
            x, sbs,
            reinterpret_cast<uint64_t*>(wcpu + xq_off),
            reinterpret_cast<int32_t*>(wcpu + xsum_off),
            reinterpret_cast<float*>(wcpu + xd_off));

        uint32_t* cnt32 = reinterpret_cast<uint32_t*>(wcpu + cnt_off);
        for (int l = 0; l < 32; ++l) {
            cnt32[320 + l * 8] = 0u;
        }

        const uint32_t ka_hdr = lggpu_rt_kernel_kernarg_bytes(img);
        const uint32_t ka_bytes = ka_hdr + 16u;
        if (ka_bytes > 512u) return false;
        uint8_t ka[512];
        std::memset(ka, 0, ka_bytes);

        uint32_t n_off = 0, np_off = 0, sbs_off = 0, split_off = 0;
        const uint32_t argc = lggpu_rt_kernel_arg_count(img);
        for (uint32_t i = 0; i < argc; ++i) {
            lggpu_kernel_arg_desc ad{};
            if (!lggpu_rt_kernel_arg(img, i, &ad) || ad.off + ad.size > ka_bytes) return false;
            if (ad.kind == 1) {
                uint64_t va = 0;
                switch (i) {
                    case 0: va = w_base_va; break;
                    case 1: va = w_base_va + scm_off; break;
                    case 2: va = w_base_va + dmf_off; break;
                    case 3: va = wva + xq_off; break;
                    case 4: va = wva + xsum_off; break;
                    case 5: va = wva + xd_off; break;
                    case 6: va = wva + y_off; break;
                    default: va = wva + cnt_off; break;
                }
                std::memcpy(ka + ad.off, &va, 8);
            } else if (i == 8) {
                n_off = ad.off;
            } else if (i == 9) {
                np_off = ad.off;
            } else if (i == 10) {
                sbs_off = ad.off;
            } else if (i == 11) {
                split_off = ad.off;
            }
        }
        const uint32_t n32 = static_cast<uint32_t>(n_total);
        const uint32_t np32 = static_cast<uint32_t>(np);
        const uint32_t sbs32 = static_cast<uint32_t>(sbs);
        std::memcpy(ka + n_off, &n32, 4);
        std::memcpy(ka + np_off, &np32, 4);
        std::memcpy(ka + sbs_off, &sbs32, 4);
        std::memcpy(ka + split_off, &split_shift, 4);

        const uint32_t wg_x = 32u;
        const uint32_t items = static_cast<uint32_t>(tiles * split_k * 32u);
        lggpu_rt_write_record(ka, ka_hdr - 100u, items, 1u, wg_x);

        lggpu_launch_params lp{};
        lp.prog_va = lggpu_rt_kernel_prog_va(img, 0);
        lp.sgpr = lggpu_rt_kernel_sgpr(img);
        lp.vgpr = lggpu_rt_kernel_vgpr(img);
        lp.lds = 512u;
        lp.kernarg = ka;
        lp.kernarg_size = ka_bytes;
        lp.grid[0] = items;
        lp.grid[1] = 1;
        lp.grid[2] = 1;
        lp.wg[0] = wg_x;
        lp.wg[1] = 1;
        lp.wg[2] = 1;
        lp.skip_sm_zero = true;

        const int rc = lggpu_rt_launch_run(&lp);
        if (rc != 0) {
            std::fprintf(stderr, "lggpu-rt: gemv_q4k launch rc=%d (n=%lld k=%lld)\n",
                         rc, (long long)n_total, (long long)k);
            return false;
        }

        const float* y_src = reinterpret_cast<const float*>(wcpu + y_off);
        int64_t row_off = 0;
        for (int i = 0; i < count; ++i) {
            const int64_t ni = n_list[i];
            if (split_k == 1u) {
                std::memcpy(y_list[i], y_src + row_off, static_cast<size_t>(ni) * 4u);
            } else {
                float* dst = y_list[i];
                const float* p0 = y_src + row_off;
                const float* p1 = p0 + np;
                int64_t j = 0;
                for (; j + 4 <= ni; j += 4) {
                    v4f sum = load_v4f(p0 + j) + load_v4f(p1 + j);
                    for (uint32_t p = 2u; p < split_k; ++p) {
                        sum += load_v4f(y_src + static_cast<size_t>(p) * static_cast<size_t>(np) + row_off + j);
                    }
                    std::memcpy(dst + j, &sum, 16);
                }
                for (; j < ni; ++j) {
                    float sum = p0[j] + p1[j];
                    for (uint32_t p = 2u; p < split_k; ++p) {
                        sum += y_src[static_cast<size_t>(p) * static_cast<size_t>(np) + row_off + j];
                    }
                    dst[j] = sum;
                }
            }
            if (bias_list && bias_list[i]) {
                lggpu_add_bias_rows_strided_f32(y_list[i], ni, bias_list[i], 1, ni);
            }
            row_off += ni;
        }
        return true;
    }();
}

bool lggpu_gemv_q4k(
    int64_t n,
    int64_t k,
    const void* w_q4k,
    const float* x,
    float* y,
    const float* bias,
    uint64_t y_va) {
    // Note: if direct y_va is desired on single calls, still safe via y_list staging or direct if n%32==0.
    // Staging GTT copy of N floats is <2 us for N<=8960, and direct y_va requires n==np (padding safe).
    // Fast-path direct y_va when n%32==0 and y_va!=0? Actually y_off staging is universally safe even when n%32!=0.
    (void)y_va;
    return lggpu_gemv_q4k_multi(1, &n, k, &w_q4k, x, &y, bias ? &bias : nullptr);
}

} // extern "C"
