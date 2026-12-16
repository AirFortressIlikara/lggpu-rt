/* SPDX-License-Identifier: MIT */
#include "blas_internal.h"
#include "lggpu_blas.h"
#include "lggpu_rt_cache.hpp"
#include "lggpu_rt_host.h"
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

namespace {

void invalidate_gemm_i8_cb(const void* cpu_lo, size_t size, void*);
size_t trim_gemm_i8_cb(size_t target_bytes, void*);

std::once_flag g_gemm_i8_hooks_once;
void ensure_gemm_i8_hooks() {
    std::call_once(g_gemm_i8_hooks_once, [] {
        lggpu_rt_cache_register(&invalidate_gemm_i8_cb, nullptr);
        lggpu_rt_cache_register_trim(&trim_gemm_i8_cb, nullptr);
    });
}

size_t b_cache_cap_bytes() {
    static const size_t cached =
        lggpu_rt_env_mb_bytes("LGGPU_BCACHE_MB", 10, 16, 1ll << 20, 1408ull << 20);
    return cached;
}

size_t effective_bcache_cap(size_t current_bytes) {
    const size_t cfg = b_cache_cap_bytes();
    static const bool user_override = lggpu_rt_env_present("LGGPU_BCACHE_MB");
    if (user_override) return cfg;
    const size_t avail = lggpu_rt_host_mem_available();
    constexpr size_t kHeadroom = 1536ull << 20;
    constexpr size_t kMinFloor = 256ull << 20;
    if (avail == 0u || avail >= kHeadroom) return cfg;
    const size_t deficit = kHeadroom - avail;
    const size_t target = (current_bytes > deficit) ? (current_bytes - deficit) : 0u;
    return std::min(cfg, std::max(kMinFloor, target));
}

float outlier_guard_ratio() {
    static const float cached = static_cast<float>(
        lggpu_rt_env_double("LGGPU_OUTLIER_RATIO", 8.0, 1e12, 128.0));
    return cached;
}

lggpu_bo* alloc_gtt_with_relief(size_t bytes) {
    return lggpu_rt_alloc_gtt_with_relief(bytes, &trim_gemm_i8_cb, nullptr);
}

struct SpikeEntry {
    int64_t col;
    int64_t row;
    float delta;
};

struct PackedBTile {
    int64_t n0 = 0;
    int64_t nc_real = 0;
    int64_t k0 = 0;
    int64_t kc = 0;
    int kb_stride = 0;
    const lggpu_bo* bo = nullptr;
};

int8_t read_packed_b_i8(
    const std::vector<PackedBTile>& tiles,
    int64_t c,
    int64_t col) {
    for (const PackedBTile& pt : tiles) {
        if (c < pt.n0 || c >= pt.n0 + pt.nc_real) continue;
        if (col < pt.k0 || col >= pt.k0 + pt.kc) continue;
        if (!pt.bo || !pt.bo->cpu) return 0;
        const int64_t cn = c - pt.n0;
        const int64_t ck = col - pt.k0;
        const int tc = static_cast<int>(cn / 32);
        const int cl = static_cast<int>(cn % 32);
        const int kb = static_cast<int>(ck / 16);
        const int k_sub = static_cast<int>(ck % 16);
        const size_t word_idx =
            (static_cast<size_t>(tc) * static_cast<size_t>(pt.kb_stride) + static_cast<size_t>(kb)) * 128u +
            static_cast<size_t>((cl / 4) * 4 + (k_sub / 4)) * 4u +
            static_cast<size_t>(cl % 4);
        const uint32_t word = static_cast<const uint32_t*>(pt.bo->cpu)[word_idx];
        return static_cast<int8_t>((word >> ((k_sub % 4) * 8)) & 0xffu);
    }
    return 0;
}

void apply_sparse_col_repairs(
    std::vector<SpikeEntry>& repairs,
    int64_t n,
    int64_t k,
    const int8_t* w_nk,
    const std::vector<PackedBTile>& packed_tiles,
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
            const int8_t q = w_nk
                ? w_nk[static_cast<size_t>(c) * k + col]
                : read_packed_b_i8(packed_tiles, c, col);
            w_col[static_cast<size_t>(c)] = static_cast<float>(q) * w_scale[c];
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
    static const bool cached = lggpu_rt_env_on_unless_zero("LGGPU_F32_EPI", true);
    return cached;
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
    lggpu_bo* a[LGGPU_RT_RING_SLOTS]{};
    size_t a_bytes[LGGPU_RT_RING_SLOTS]{};
    lggpu_bo* b[LGGPU_RT_RING_SLOTS]{};
    size_t b_bytes[LGGPU_RT_RING_SLOTS]{};
    lggpu_bo* c[LGGPU_RT_RING_SLOTS]{};
    size_t c_bytes[LGGPU_RT_RING_SLOTS]{};
    lggpu_bo* epi[LGGPU_RT_RING_SLOTS]{};
    size_t epi_bytes[LGGPU_RT_RING_SLOTS]{};
    lggpu_bo* tickets[LGGPU_RT_RING_SLOTS]{};
    size_t t_bytes[LGGPU_RT_RING_SLOTS]{};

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

template <class CacheVec, class DropFn>
lggpu_bo* alloc_bcache_bo(CacheVec& cache, size_t& cache_bytes, size_t want, DropFn drop_fn) {
    lggpu_bo* bo = lggpu_rt_alloc_gtt(want, false);
    if (!bo && !cache.empty()) {
        lggpu_rt_sync();
        while (!bo && !cache.empty()) {
            lggpu::rt::cache::trim_lru(
                cache, cache_bytes, want,
                [](const auto& e) { return e.stamp; },
                [](const auto& e) { return e.bytes; },
                drop_fn,
                []() {});
            bo = lggpu_rt_alloc_gtt(want, false);
        }
    }
    if (!bo) {
        bo = alloc_gtt_with_relief(want);
    }
    return bo;
}

void pack_b_nk_i8_dequant(
    lggpu_dequant_rows_f32_fn dequant_fn,
    const void* user_ctx,
    int64_t n_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    float* w_scale,
    bool compute_scale,
    int32_t* packed) {
    const int tc_end = static_cast<int>(nc_pad / 32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tc_end >= 2)
#endif
    for (int tc = 0; tc < tc_end; ++tc) {
        thread_local std::vector<float> f32_tile;
        thread_local std::vector<int8_t> i8_tile;
        const int64_t row0 = tc * 32;
        const int64_t valid = std::max<int64_t>(0, std::min<int64_t>(32, nc_real - row0));
        if (valid > 0) {
            const size_t need = static_cast<size_t>(valid) * static_cast<size_t>(kc);
            if (f32_tile.size() < need) f32_tile.resize(need);
            if (i8_tile.size() < need) i8_tile.resize(need);
            dequant_fn(user_ctx, n_off + row0, valid, k_off, kc, f32_tile.data());
            if (compute_scale) {
                lggpu_quant_rowwise_f32_i8(
                    f32_tile.data(), i8_tile.data(), w_scale + n_off + row0, valid, kc);
            } else {
                for (int64_t r = 0; r < valid; ++r) {
                    const float amax = std::fabs(w_scale[n_off + row0 + r]) * 127.0f;
                    (void)lggpu_quant_row_f32_i8_clamped(
                        f32_tile.data() + static_cast<size_t>(r) * static_cast<size_t>(kc),
                        i8_tile.data() + static_cast<size_t>(r) * static_cast<size_t>(kc),
                        kc,
                        amax);
                }
            }
        }
        lggpu_pack_b_nk_i8(
            i8_tile.data(), 0, valid, 32, kc, 0, kc, kb_stride,
            packed + static_cast<size_t>(tc) * static_cast<size_t>(kb_stride) * 128u);
    }
}

lggpu_bo* get_cached_b_i8(
    const void* b_key,
    const int8_t* w_nk,
    lggpu_dequant_rows_f32_fn dequant_fn,
    const void* user_ctx,
    float* w_scale,
    bool compute_scale,
    int64_t n_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride) {
    ensure_gemm_i8_hooks();
    const int8_t* key_ptr = static_cast<const int8_t*>(b_key);
    for (BTileI8Entry& e : g_g32.b_i8_cache) {
        if (e.w_nk == key_ptr && e.n_off == n_off && e.nc_real == nc_real &&
            e.nc_pad == nc_pad && e.k_src == k_src && e.k_off == k_off &&
            e.kc == kc && e.kb_stride == kb_stride) {
            e.stamp = ++g_g32.clock;
            return e.bo;
        }
    }
    const size_t want = static_cast<size_t>(nc_pad / 32) * static_cast<size_t>(kb_stride) * 128u * 4u;
    const size_t cap = effective_bcache_cap(g_g32.b_i8_bytes);
    auto drop_i8 = [](BTileI8Entry& e) { lggpu_rt_free_internal(e.bo); };
    lggpu::rt::cache::evict_lru_to_fit(
        g_g32.b_i8_cache, g_g32.b_i8_bytes, cap, want,
        [](const BTileI8Entry& e) { return e.stamp; },
        [](const BTileI8Entry& e) { return e.bytes; },
        drop_i8,
        []() { lggpu_rt_sync(); });
    lggpu_bo* bo = alloc_bcache_bo(g_g32.b_i8_cache, g_g32.b_i8_bytes, want, drop_i8);
    if (!bo) return nullptr;
    if (w_nk) {
        lggpu_pack_b_nk_i8(w_nk, n_off, nc_real, nc_pad, k_src, k_off, kc, kb_stride,
                           static_cast<int32_t*>(bo->cpu));
    } else {
        pack_b_nk_i8_dequant(
            dequant_fn, user_ctx, n_off, nc_real, nc_pad, k_off, kc, kb_stride,
            w_scale, compute_scale, static_cast<int32_t*>(bo->cpu));
    }
    g_g32.b_i8_cache.push_back(BTileI8Entry{
        key_ptr, n_off, nc_real, nc_pad, k_src, k_off, kc, kb_stride, bo, want, ++g_g32.clock});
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
    ensure_gemm_i8_hooks();
    for (BTileQ4Entry& e : g_g32.b_q4_cache) {
        if (e.w_q4 == w_q4 && e.w_scales == w_scales && e.group_size == group_size &&
            e.n_off == n_off && e.nc_real == nc_real && e.nc_pad == nc_pad &&
            e.k_src == k_src && e.k_off == k_off && e.kc == kc && e.kb_stride == kb_stride) {
            e.stamp = ++g_g32.clock;
            return &e;
        }
    }
    const size_t want = static_cast<size_t>(nc_pad / 32) * static_cast<size_t>(kb_stride) * 128u * 4u;
    const size_t cap = effective_bcache_cap(g_g32.b_q4_bytes);
    auto drop_q4 = [](BTileQ4Entry& e) { lggpu_rt_free_internal(e.bo); };
    lggpu::rt::cache::evict_lru_to_fit(
        g_g32.b_q4_cache, g_g32.b_q4_bytes, cap, want,
        [](const BTileQ4Entry& e) { return e.stamp; },
        [](const BTileQ4Entry& e) { return e.bytes; },
        drop_q4,
        []() { lggpu_rt_sync(); });
    lggpu_bo* bo = alloc_bcache_bo(g_g32.b_q4_cache, g_g32.b_q4_bytes, want, drop_q4);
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

struct PendingGemmTile {
    unsigned slot = 0u;
    int64_t kidx = 0;
    int64_t n0 = 0;
    int64_t nc_real = 0;
    int64_t nc_pad = 0;
    bool use_f32 = false;
    bool direct = false;
};

bool launch_gemm32_tile(
    const lggpu_kernel_image* img,
    unsigned slot,
    lggpu_rt_detail::AsyncRingGuard* ring,
    const uint64_t* ptrs,
    uint32_t ptr_count,
    const lggpu_gemm32_geom& geom) {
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
    if (!lggpu_rt_kernel_build_kernarg(
            img, ptrs, ptr_count, ka_ptr, ka_sz, geom.items, geom.groups, 32u)) {
        return false;
    }
    if (!lggpu_blas_patch_ab_code(img, slot, ptrs[0], ptrs[1])) {
        return false;
    }
    lggpu_launch_params lp;
    lggpu_blas_init_launch_params(
        &lp, img, slot, 16384u, ka_ptr, static_cast<uint32_t>(ka_sz), geom.grid, 32u, true);
    return ring ? ring->submit_slot(slot, &lp) : (lggpu_rt_launch_run(&lp) == 0);
}

void flush_w8a8_tile(
    const PendingGemmTile& pt,
    int64_t m,
    int64_t n,
    int64_t n_kchunks,
    const float* a_scale,
    const float* w_scale,
    const float* bias,
    float* out_f32,
    std::vector<int32_t>& acc_i32) {
    if (pt.direct) return;
    if (pt.use_f32) {
        copy_f32_strided(
            static_cast<const float*>(g_g32.c[pt.slot]->cpu), pt.nc_pad,
            out_f32, m, n, pt.n0, pt.nc_real);
        return;
    }
    const int32_t* c_dev = static_cast<const int32_t*>(g_g32.c[pt.slot]->cpu);
    if (n_kchunks == 1) {
        lggpu_dequant_c_i32_f32_strided(
            c_dev, pt.nc_pad, a_scale, w_scale + pt.n0,
            out_f32, m, n, pt.n0, pt.nc_real);
        if (bias) {
            lggpu_add_bias_rows_strided_f32(
                out_f32 + pt.n0, n, bias + pt.n0, m, pt.nc_real);
        }
    } else {
        if (pt.kidx == 0) acc_i32.assign(static_cast<size_t>(m) * pt.nc_real, 0);
        lggpu_add_i32_strided(acc_i32.data(), c_dev, m, pt.nc_real, pt.nc_pad);
        if (pt.kidx == n_kchunks - 1) {
            lggpu_dequant_c_i32_f32(
                acc_i32.data(), a_scale, w_scale + pt.n0, out_f32, m, n, pt.n0, pt.nc_real);
            if (bias) {
                lggpu_add_bias_rows_strided_f32(
                    out_f32 + pt.n0, n, bias + pt.n0, m, pt.nc_real);
            }
        }
    }
}

void flush_w4a8_tile(
    const PendingGemmTile& pt,
    int64_t m,
    int64_t n,
    const std::vector<float>* a_scale_buf,
    const std::vector<float>* w_scale_buf,
    const float* bias,
    float* out_f32) {
    if (pt.direct) return;
    if (pt.use_f32) {
        copy_f32_strided(
            static_cast<const float*>(g_g32.c[pt.slot]->cpu), pt.nc_pad,
            out_f32, m, n, pt.n0, pt.nc_real);
        return;
    }
    const int32_t* c_dev = static_cast<const int32_t*>(g_g32.c[pt.slot]->cpu);
    if (pt.kidx == 0) {
        lggpu_dequant_c_i32_f32_strided(
            c_dev, pt.nc_pad, a_scale_buf[pt.slot].data(),
            w_scale_buf[pt.slot].data(), out_f32, m, n, pt.n0, pt.nc_real);
        if (bias) {
            lggpu_add_bias_rows_strided_f32(
                out_f32 + pt.n0, n, bias + pt.n0, m, pt.nc_real);
        }
    } else {
        for (int64_t r = 0; r < m; ++r) {
            const int32_t* cr = c_dev + r * pt.nc_pad;
            float* yr = out_f32 + r * n + pt.n0;
            const float as = a_scale_buf[pt.slot][static_cast<size_t>(r)];
            const float* ws = w_scale_buf[pt.slot].data();
            for (int64_t c = 0; c < pt.nc_real; ++c) {
                yr[c] += static_cast<float>(cr[c]) * as * ws[c];
            }
        }
    }
}

void invalidate_gemm_i8_cb(const void* cpu_lo, size_t size, void*) {
    if (!cpu_lo || size == 0) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(cpu_lo);
    const uintptr_t hi = lo + static_cast<uintptr_t>(size);
    std::lock_guard<std::mutex> lk(g_g32.mu);
    lggpu::rt::cache::invalidate_entries(
        g_g32.b_i8_cache, g_g32.b_i8_bytes,
        [](const BTileI8Entry& e) { return e.bytes; },
        [lo, hi](const BTileI8Entry& e) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(e.w_nk);
            return p >= lo && p < hi;
        },
        [](BTileI8Entry& e) { lggpu_rt_free_internal(e.bo); });
    lggpu::rt::cache::invalidate_entries(
        g_g32.b_q4_cache, g_g32.b_q4_bytes,
        [](const BTileQ4Entry& e) { return e.bytes; },
        [lo, hi](const BTileQ4Entry& e) {
            const uintptr_t wp = reinterpret_cast<uintptr_t>(e.w_q4);
            const uintptr_t sp = reinterpret_cast<uintptr_t>(e.w_scales);
            return (wp >= lo && wp < hi) || (sp >= lo && sp < hi);
        },
        [](BTileQ4Entry& e) { lggpu_rt_free_internal(e.bo); });
}

size_t trim_gemm_i8_cb(size_t target_bytes, void*) {
    std::unique_lock<std::mutex> lk(g_g32.mu, std::try_to_lock);
    if (!lk.owns_lock()) return 0;
    if (g_g32.b_i8_cache.empty() && g_g32.b_q4_cache.empty()) return 0;
    lggpu_rt_sync();
    size_t freed = lggpu::rt::cache::trim_lru(
        g_g32.b_i8_cache, g_g32.b_i8_bytes, target_bytes,
        [](const BTileI8Entry& e) { return e.stamp; },
        [](const BTileI8Entry& e) { return e.bytes; },
        [](BTileI8Entry& e) { lggpu_rt_free_internal(e.bo); },
        []() {});
    if (freed < target_bytes) {
        freed += lggpu::rt::cache::trim_lru(
            g_g32.b_q4_cache, g_g32.b_q4_bytes, target_bytes - freed,
            [](const BTileQ4Entry& e) { return e.stamp; },
            [](const BTileQ4Entry& e) { return e.bytes; },
            [](BTileQ4Entry& e) { lggpu_rt_free_internal(e.bo); },
            []() {});
    }
    return freed;
}

bool gemm_w8a8_impl(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a_f32,
    const void* b_key,
    const int8_t* w_nk,
    lggpu_dequant_rows_f32_fn dequant_fn,
    const void* user_ctx,
    float* w_scale,
    bool* w_scale_ready,
    float* out_f32,
    const float* bias,
    uint64_t out_va,
    bool b_cache_ok) {
    if (!a_f32 || (!w_nk && (!dequant_fn || !b_key || !w_scale_ready)) ||
        !w_scale || !out_f32 || m <= 0 || n <= 0 || k <= 0) {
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
    lggpu_rt_detail::AsyncRingGuard ring;
    if (!ring.acquire()) return false;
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
    const int64_t n_ntiles = (n + n_tile_max - 1) / n_tile_max;
    const unsigned slots_used = std::min<unsigned>(
        lggpu_blas_gemm_slots(4),
        static_cast<unsigned>(std::max<int64_t>(1, n_ntiles * n_kchunks)));

    std::vector<int8_t> scoped_w_i8;
    const int8_t* pack_src_i8 = w_nk;
    const bool scale_ready_in = !w_scale_ready || *w_scale_ready;
    const bool compute_scale_inline = (!scale_ready_in) && (n_kchunks == 1);
    if (!pack_src_i8 && !scale_ready_in && n_kchunks > 1) {
        scoped_w_i8.resize(static_cast<size_t>(n) * static_cast<size_t>(k));
        constexpr int64_t kStripRows = 32;
        const int64_t n_strips = (n + kStripRows - 1) / kStripRows;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_strips >= 2)
#endif
        for (int64_t si = 0; si < n_strips; ++si) {
            thread_local std::vector<float> tmp_f32;
            const int64_t row0 = si * kStripRows;
            const int64_t rows = std::min<int64_t>(kStripRows, n - row0);
            const size_t need = static_cast<size_t>(rows) * static_cast<size_t>(k);
            if (tmp_f32.size() < need) tmp_f32.resize(need);
            dequant_fn(user_ctx, row0, rows, 0, k, tmp_f32.data());
            lggpu_quant_rowwise_f32_i8(
                tmp_f32.data(),
                scoped_w_i8.data() + static_cast<size_t>(row0) * static_cast<size_t>(k),
                w_scale + row0,
                rows,
                k);
        }
        *w_scale_ready = true;
        pack_src_i8 = scoped_w_i8.data();
    }

    for (unsigned s = 0u; s < slots_used; ++s) {
        if (!ensure_bo(&g_g32.tickets[s], &g_g32.t_bytes[s], t_bytes)) {
            return false;
        }
    }

    PendingGemmTile pending[LGGPU_RT_RING_SLOTS]{};
    unsigned q_head = 0u, q_count = 0u;
    int64_t last_k0[LGGPU_RT_RING_SLOTS];
    int last_kb[LGGPU_RT_RING_SLOTS];
    for (unsigned s = 0u; s < LGGPU_RT_RING_SLOTS; ++s) {
        last_k0[s] = -1;
        last_kb[s] = -1;
    }

    auto drain_oldest = [&]() -> bool {
        if (q_count == 0u) return true;
        const PendingGemmTile pt = pending[q_head];
        q_head = (q_head + 1u) % LGGPU_RT_RING_SLOTS;
        --q_count;
        if (!ring.wait_slot(pt.slot)) return false;
        flush_w8a8_tile(pt, m, n, n_kchunks, a_scale.data(), w_scale, bias, out_f32, acc_i32);
        return true;
    };

    std::vector<PackedBTile> packed_tiles;
    const bool need_packed_ref = !repairs.empty() && (pack_src_i8 == nullptr);
    int chunk_idx = 0;
    for (int64_t n0 = 0; n0 < n; n0 += n_tile_max) {
        const int64_t nc_real = std::min(n_tile_max, n - n0);
        const int64_t nc_pad = ((nc_real + 63) / 64) * 64;
        const size_t c_bytes = static_cast<size_t>(m_pad) * nc_pad * 4;
        for (int64_t kidx = 0; kidx < n_kchunks; ++kidx) {
            if (q_count >= slots_used && !drain_oldest()) return false;
            const unsigned cur = static_cast<unsigned>(chunk_idx) % slots_used;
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

            lggpu_bo* b_bo = nullptr;
            if (b_cache_ok) {
                b_bo = get_cached_b_i8(
                    b_key, pack_src_i8, dequant_fn, user_ctx, w_scale,
                    compute_scale_inline, n0, nc_real, nc_pad, k, k0, kc, kb_stride);
            } else {
                if (!ensure_bo(&g_g32.b[cur], &g_g32.b_bytes[cur], b_bytes)) return false;
                if (pack_src_i8) {
                    lggpu_pack_b_nk_i8(pack_src_i8, n0, nc_real, nc_pad, k, k0, kc, kb_stride,
                                       static_cast<int32_t*>(g_g32.b[cur]->cpu));
                } else {
                    pack_b_nk_i8_dequant(
                        dequant_fn, user_ctx, n0, nc_real, nc_pad, k0, kc, kb_stride,
                        w_scale, compute_scale_inline, static_cast<int32_t*>(g_g32.b[cur]->cpu));
                }
                b_bo = g_g32.b[cur];
            }
            if (!b_bo) return false;
            if (need_packed_ref) {
                packed_tiles.push_back(PackedBTile{n0, nc_real, k0, kc, kb_stride, b_bo});
            }

            uint64_t epi_a_va = 0, epi_w_va = 0, epi_b_va = 0;
            if (use_f32_epi &&
                !stage_epi(static_cast<int>(cur), m, m_pad, nc_real, nc_pad, a_scale.data(),
                           w_scale + n0, bias ? (bias + n0) : nullptr,
                           &epi_a_va, &epi_w_va, &epi_b_va)) {
                return false;
            }

            if (last_k0[cur] != k0 || last_kb[cur] != kb_stride) {
                lggpu_pack_a_i8(q_a.data(), m, m_pad, k, k0, kc, kb_stride,
                                static_cast<int32_t*>(g_g32.a[cur]->cpu));
                last_k0[cur] = k0;
                last_kb[cur] = kb_stride;
            }

            std::memset(g_g32.tickets[cur]->cpu, 0, t_bytes);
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
            if (!launch_gemm32_tile(
                    img, cur, (slots_used > 1u) ? &ring : nullptr, ptrs, 11u, geom)) {
                return false;
            }

            const PendingGemmTile pt{cur, kidx, n0, nc_real, nc_pad, use_f32_epi, direct_out};
            if (slots_used == 1u) {
                flush_w8a8_tile(pt, m, n, n_kchunks, a_scale.data(), w_scale, bias, out_f32, acc_i32);
            } else {
                pending[(q_head + q_count) % LGGPU_RT_RING_SLOTS] = pt;
                ++q_count;
            }
            ++chunk_idx;
        }
    }
    while (q_count > 0u) {
        if (!drain_oldest()) return false;
    }
    if (w_scale_ready && compute_scale_inline) {
        *w_scale_ready = true;
    }
    apply_sparse_col_repairs(repairs, n, k, pack_src_i8, packed_tiles, w_scale, out_f32);
    return true;
}

} // namespace

void lggpu_internal_clear_gemm_i8(void) {
    std::lock_guard<std::mutex> lk(g_g32.mu);
    lggpu::rt::cache::clear_entries(
        g_g32.b_i8_cache, g_g32.b_i8_bytes,
        [](BTileI8Entry& e) { lggpu_rt_free_internal(e.bo); });
    lggpu::rt::cache::clear_entries(
        g_g32.b_q4_cache, g_g32.b_q4_bytes,
        [](BTileQ4Entry& e) { lggpu_rt_free_internal(e.bo); });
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

    const uint64_t ptrs[8] = {
        g_g32.a[0]->va,
        g_g32.b[0]->va,
        g_g32.c[0]->va,
        static_cast<uint64_t>(n),
        g_g32.tickets[0]->va,
        static_cast<uint64_t>(geom.gmagic),
        static_cast<uint64_t>(geom.gshift),
        static_cast<uint64_t>(geom.rows_real)};
    if (!launch_gemm32_tile(img, 0u, nullptr, ptrs, 8u, geom)) return false;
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
    return gemm_w8a8_impl(
        m, n, k, a_f32, w_nk, w_nk, nullptr, nullptr,
        const_cast<float*>(w_scale), nullptr, out_f32, bias, out_va, b_cache_ok);
}

bool lggpu_gemm_w8a8_dequant(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a_f32,
    const void* w_key,
    lggpu_dequant_rows_f32_fn dequant_fn,
    const void* user_ctx,
    float* w_scale,
    bool* w_scale_ready,
    float* out_f32,
    const float* bias,
    uint64_t out_va,
    bool b_cache_ok) {
    return gemm_w8a8_impl(
        m, n, k, a_f32, w_key, nullptr, dequant_fn, user_ctx,
        w_scale, w_scale_ready, out_f32, bias, out_va, b_cache_ok);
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
    lggpu_rt_detail::AsyncRingGuard ring;
    if (!ring.acquire()) return false;
    thread_local std::vector<int8_t> q_a_w4;
    std::vector<float> a_scale_buf[LGGPU_RT_RING_SLOTS];
    std::vector<float> w_scale_buf[LGGPU_RT_RING_SLOTS];

    const int64_t k_chunk_max = std::max<int64_t>(group_size, pick_gemm32_chunk_max(m_pad, k));
    const int64_t n_kchunks = (k + k_chunk_max - 1) / k_chunk_max;
    const bool try_f32_epi = (n_kchunks == 1) && f32_epi_enabled();
    const bool direct_eligible = try_f32_epi && (out_va != 0) && ((m % 64) == 0) && ((n % 64) == 0);
    const size_t t_bytes = 64u << 10;
    const int64_t n_ntiles = (n + n_tile_max - 1) / n_tile_max;
    const unsigned slots_used = std::min<unsigned>(
        lggpu_blas_gemm_slots(4),
        static_cast<unsigned>(std::max<int64_t>(1, n_ntiles * n_kchunks)));

    for (unsigned s = 0u; s < slots_used; ++s) {
        a_scale_buf[s].resize(static_cast<size_t>(m));
        if (!ensure_bo(&g_g32.tickets[s], &g_g32.t_bytes[s], t_bytes)) {
            return false;
        }
    }

    PendingGemmTile pending[LGGPU_RT_RING_SLOTS]{};
    unsigned q_head = 0u, q_count = 0u;
    int64_t last_k0[LGGPU_RT_RING_SLOTS];
    int last_kb[LGGPU_RT_RING_SLOTS];
    for (unsigned s = 0u; s < LGGPU_RT_RING_SLOTS; ++s) {
        last_k0[s] = -1;
        last_kb[s] = -1;
    }

    auto drain_oldest = [&]() -> bool {
        if (q_count == 0u) return true;
        const PendingGemmTile pt = pending[q_head];
        q_head = (q_head + 1u) % LGGPU_RT_RING_SLOTS;
        --q_count;
        if (!ring.wait_slot(pt.slot)) return false;
        flush_w4a8_tile(pt, m, n, a_scale_buf, w_scale_buf, bias, out_f32);
        return true;
    };

    int chunk_idx = 0;
    /* Accumulate across multiple K-chunks in fp32 via dequant-acc when n_kchunks > 1 */
    for (int64_t n0 = 0; n0 < n; n0 += n_tile_max) {
        const int64_t nc_real = std::min(n_tile_max, n - n0);
        const int64_t nc_pad = ((nc_real + 63) / 64) * 64;
        const size_t c_bytes = static_cast<size_t>(m_pad) * nc_pad * 4;
        for (int64_t kidx = 0; kidx < n_kchunks; ++kidx) {
            if (q_count >= slots_used && !drain_oldest()) return false;
            const unsigned cur = static_cast<unsigned>(chunk_idx) % slots_used;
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

            if (last_k0[cur] != k0 || last_kb[cur] != kb_stride) {
                q_a_w4.resize(static_cast<size_t>(m) * kc);
                lggpu_quant_rowwise_slice_f32_i8(a_f32, q_a_w4.data(), a_scale_buf[cur].data(), m, k, k0, kc);
                lggpu_pack_a_i8(q_a_w4.data(), m, m_pad, kc, 0, kc, kb_stride,
                                static_cast<int32_t*>(g_g32.a[cur]->cpu));
                last_k0[cur] = k0;
                last_kb[cur] = kb_stride;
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
                !stage_epi(static_cast<int>(cur), m, m_pad, nc_real, nc_pad, a_scale_buf[cur].data(),
                           w_scale_buf[cur].data(), bias ? (bias + n0) : nullptr,
                           &epi_a_va, &epi_w_va, &epi_b_va)) {
                return false;
            }
            std::memset(g_g32.tickets[cur]->cpu, 0, t_bytes);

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
            if (!launch_gemm32_tile(
                    img, cur, (slots_used > 1u) ? &ring : nullptr, ptrs, 11u, geom)) {
                return false;
            }

            const PendingGemmTile pt{cur, kidx, n0, nc_real, nc_pad, use_f32_epi, direct_out};
            if (slots_used == 1u) {
                flush_w4a8_tile(pt, m, n, a_scale_buf, w_scale_buf, bias, out_f32);
            } else {
                pending[(q_head + q_count) % LGGPU_RT_RING_SLOTS] = pt;
                ++q_count;
            }
            ++chunk_idx;
        }
    }
    while (q_count > 0u) {
        if (!drain_oldest()) return false;
    }
    return true;
}

} // extern "C"
