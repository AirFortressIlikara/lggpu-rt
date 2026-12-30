/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_GEMM_HPP
#define LGGPU_RT_GEMM_HPP

/*
 * Shared C++ GEMM32 (W8A8 INT8 MMA) & FGEMM32 (FP32 MMA) tile/chunk policy,
 * host staging, epilogue helpers, and policy-parameterised prefill/tiled runners
 * shared between lggpu-rt (op_gemm_i8 / op_gemm_f32) and ATen LGGPU
 * (lggpu_prefill / lggpu_mm / lggpu_gemv13 / lggpu_fused).
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "lggpu_rt_pack.h"

namespace lggpu {
namespace rt {
namespace gemm {

inline int pick_gemm32_kb(int64_t kc, bool no_kdepth = false) {
    if (no_kdepth) return 112;
    const int64_t need_kb = (kc + 15) / 16;
    static constexpr int kTiers[] = {
        16, 20, 32, 40, 48, 64, 72, 80, 96, 112, 128, 144, 180, 288};
    for (int t : kTiers) {
        if (t >= need_kb) return t;
    }
    return 288;
}

inline int64_t pick_gemm32_chunk_max(int64_t m_pad, int64_t k, bool no_kdepth = false) {
    if (no_kdepth) return 1792;
    constexpr size_t kMaxABytes = 48ull << 20;
    auto a_ok = [&](int kb) -> bool {
        return static_cast<size_t>(m_pad / 32) * static_cast<size_t>(kb) * 512ull <= kMaxABytes;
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

inline int64_t pick_fgemm32_kmax(int64_t kc, bool allow_small_tiers = true) {
    if (allow_small_tiers) {
        if (kc <= 64) return 64;
        if (kc <= 256) return 256;
    }
    static constexpr int64_t kTiers[4] = {512, 1024, 1792, 2048};
    for (int64_t t : kTiers) {
        if (kc <= t) return t;
    }
    return 0;
}

/* Packed fgemm32 row stride padding.  LG200 has no L2 and a small set-associative
 * L1: a packed row stride of 8192 B (2048 floats) maps every K row onto the same
 * cache sets, which costs up to ~30% on 2048-wide shapes.  Shapes whose m_pad or
 * n_pad is a multiple of 2048 always use the matching fgemm32_k*_pad.lgb kernel,
 * which adds kFgemm32PadFloats to both packed row strides; the host packs with the
 * same stride.
 *
 * 1024-wide shapes were measured separately.  They gain when KMAX >= 2048 (one
 * 1024-wide side is enough: 1024x2048x1024 +2.4%, 1024x2048x512 +6.7%,
 * 512x2048x1024 +1.7%) and when both sides are 1024-wide for KMAX 1024/1792
 * (1024^3 +0.6%, 1024x1792x1024 +2.0%).  With KMAX=1024 and only one 1024-wide
 * side the same padding was 0.8..2.4% slower (512x1024x1024, 1024x1024x768,
 * 1024x1024x512), and KMAX=512 was 1.5..5.2% slower on 1024-wide sides, so those
 * cases keep the unpadded kernels. */
inline constexpr int64_t kFgemm32PadFloats = 96;

inline bool fgemm32_use_padded_kernel(int64_t m_pad, int64_t n_pad, int64_t kmax = 0) {
    if (kmax > 0 && kmax < 512) return false;
    if ((m_pad % 2048) == 0 || (n_pad % 2048) == 0) return true;
    if (kmax >= 2048 && ((m_pad % 1024) == 0 || (n_pad % 1024) == 0)) return true;
    return kmax >= 1024 && ((m_pad % 1024) == 0 && (n_pad % 1024) == 0);
}

inline void stage_gemm32_epi(
    float* dst,
    uint64_t dst_va,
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
    if (bias != nullptr) {
        std::memcpy(bd, bias, static_cast<size_t>(nc_real) * sizeof(float));
        if (nc_pad > nc_real) {
            std::memset(bd + nc_real, 0, static_cast<size_t>(nc_pad - nc_real) * sizeof(float));
        }
    } else {
        std::memset(bd, 0, wb_sc_bytes);
    }
    *out_a_va = dst_va;
    *out_w_va = dst_va + a_sc_bytes;
    *out_b_va = dst_va + a_sc_bytes + wb_sc_bytes;
}

inline void copy_f32_strided(
    const float* __restrict__ src,
    int64_t src_stride,
    float* __restrict__ dst,
    int64_t m,
    int64_t dst_stride,
    int64_t n0,
    int64_t nc_real) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * nc_real >= 8192)
#endif
    for (int64_t r = 0; r < m; ++r) {
        std::memcpy(
            dst + r * dst_stride + n0,
            src + r * src_stride,
            static_cast<size_t>(nc_real) * sizeof(float));
    }
}

inline void pack_fgemm32_a_k_major(
    const float* __restrict__ a,
    int64_t m,
    int64_t m_pad,
    int64_t kc,
    int64_t lda,
    float* __restrict__ dst) {
    ::lggpu_pack_fgemm32_a_k_major(a, m, m_pad, kc, lda, dst);
}

inline void pack_fgemm32_b(
    const float* __restrict__ b,
    int64_t kc,
    int64_t nc,
    int64_t n_pad,
    int64_t ldb,
    bool b_trans_nk,
    float* __restrict__ dst) {
    ::lggpu_pack_fgemm32_b(b, kc, nc, n_pad, ldb, b_trans_nk ? 1 : 0, dst);
}

inline void writeback_fgemm32_tile(
    const float* __restrict__ c_src,
    int64_t m,
    int64_t nc,
    int64_t n_pad,
    float* __restrict__ c_dst,
    int64_t ldc,
    bool accumulate,
    const float* __restrict__ bias_row = nullptr) {
    ::lggpu_writeback_fgemm32_tile(
        c_src, m, nc, n_pad, c_dst, ldc, accumulate ? 1 : 0, bias_row);
}

/* 128x128 / 16-k-chunk fgemm32 (two waves per VU).
 *
 * A_pack[br][kb][kl][j][r] = A[br*128 + 8*r + j][kb*16 + kl]
 * B_pack[bc][kb][kl][p][half][c][j2]
 *     = B[kb*16 + kl][bc*128 + 64*half + 8*c + 2*p + j2]
 *
 * The kernel's final staging read goes two chunks past the pack, so the
 * caller must allocate kFgemm32_128x128PadFloats (16 KiB) of zeroed tail
 * after each pack.  The pack functions write the data region in full
 * (including zeros for rows/columns beyond m/n/k). */
inline constexpr int64_t kFgemm32_128x128ChunkFloats = 2048;
inline constexpr int64_t kFgemm32_128x128PadFloats = 4096;

inline int64_t fgemm32_128x128_nbr(int64_t m) { return (m + 127) / 128; }
inline int64_t fgemm32_128x128_nbc(int64_t n) { return (n + 127) / 128; }
inline int64_t fgemm32_128x128_nchunks(int64_t k) { return (k + 15) / 16; }

inline int64_t fgemm32_128x128_pack_a_floats(int64_t nbr, int64_t nchunks) {
    return nbr * nchunks * kFgemm32_128x128ChunkFloats + kFgemm32_128x128PadFloats;
}

inline int64_t fgemm32_128x128_pack_b_floats(int64_t nbc, int64_t nchunks) {
    return nbc * nchunks * kFgemm32_128x128ChunkFloats + kFgemm32_128x128PadFloats;
}

inline void pack_fgemm32_128x128_a(
    const float* __restrict__ a,
    int64_t m,
    int64_t k,
    int64_t lda,
    int64_t nbr,
    int64_t nchunks,
    float* __restrict__ dst) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t br = 0; br < nbr; ++br) {
        float* d = dst + static_cast<size_t>(br) * static_cast<size_t>(nchunks) *
                              kFgemm32_128x128ChunkFloats;
        for (int64_t kb = 0; kb < nchunks; ++kb) {
            for (int64_t kl = 0; kl < 16; ++kl) {
                const int64_t col = kb * 16 + kl;
                for (int64_t j = 0; j < 8; ++j) {
                    for (int64_t r = 0; r < 16; ++r) {
                        const int64_t row = br * 128 + 8 * r + j;
                        const float v = (row < m && col < k)
                            ? a[static_cast<size_t>(row) * static_cast<size_t>(lda) +
                                static_cast<size_t>(col)]
                            : 0.0f;
                        *d++ = v;
                    }
                }
            }
        }
    }
}

inline void pack_fgemm32_128x128_b(
    const float* __restrict__ b,
    int64_t k,
    int64_t n,
    int64_t ldb,
    bool b_trans_nk,
    int64_t nbc,
    int64_t nchunks,
    float* __restrict__ dst) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t bc = 0; bc < nbc; ++bc) {
        float* d = dst + static_cast<size_t>(bc) * static_cast<size_t>(nchunks) *
                              kFgemm32_128x128ChunkFloats;
        for (int64_t kb = 0; kb < nchunks; ++kb) {
            for (int64_t kl = 0; kl < 16; ++kl) {
                const int64_t row = kb * 16 + kl;
                for (int64_t p = 0; p < 4; ++p) {
                    for (int64_t half = 0; half < 2; ++half) {
                        for (int64_t c = 0; c < 8; ++c) {
                            for (int64_t j2 = 0; j2 < 2; ++j2) {
                                const int64_t col =
                                    bc * 128 + 64 * half + 8 * c + 2 * p + j2;
                                float v = 0.0f;
                                if (row < k && col < n) {
                                    v = b_trans_nk
                                        ? b[static_cast<size_t>(col) * static_cast<size_t>(ldb) +
                                            static_cast<size_t>(row)]
                                        : b[static_cast<size_t>(row) * static_cast<size_t>(ldb) +
                                            static_cast<size_t>(col)];
                                }
                                *d++ = v;
                            }
                        }
                    }
                }
            }
        }
    }
}

inline void writeback_fgemm32_128x128(
    const float* __restrict__ c_src,
    int64_t m,
    int64_t n,
    int64_t c_stride,
    float* __restrict__ c_dst,
    int64_t ldc) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t r = 0; r < m; ++r) {
        std::memcpy(
            c_dst + static_cast<size_t>(r) * static_cast<size_t>(ldc),
            c_src + static_cast<size_t>(r) * static_cast<size_t>(c_stride),
            static_cast<size_t>(n) * sizeof(float));
    }
}

template <typename PrepBFn, typename LaunchTileFn, typename AddInplaceFn>
inline bool run_fgemm32_tiled_host_accum(
    int64_t m,
    int64_t n,
    int64_t k,
    float* out_base,
    PrepBFn&& prep_b,
    LaunchTileFn&& launch_tile,
    AddInplaceFn&& add_inplace,
    const float* __restrict__ bias_row = nullptr) {
    const int64_t m_pad = ((m + 63) / 64) * 64;
    const int64_t rows32 = m_pad / 32;
    if (rows32 <= 0 || rows32 > 1024) return false;
    const int64_t max_nb = std::max<int64_t>(1, 1024 / rows32);
    const int64_t n_tile_max = max_nb * 64;
    thread_local std::vector<float> acc, tmp;
    for (int64_t n0 = 0; n0 < n; n0 += n_tile_max) {
        const int64_t nc = std::min(n_tile_max, n - n0);
        const bool multi_k = (k > 2048);
        const bool need_stage = multi_k || (n0 > 0) || (nc < n);
        const size_t elems = static_cast<size_t>(m) * nc;
        if (multi_k) {
            acc.resize(elems);
            tmp.resize(elems);
        } else if (need_stage) {
            tmp.resize(elems);
        }
        for (int64_t k0 = 0; k0 < k; k0 += 2048) {
            const int64_t kc = std::min<int64_t>(2048, k - k0);
            const float* b_ptr = prep_b(n0, nc, k0, kc);
            if (!b_ptr) return false;
            float* dst_c = !need_stage
                ? out_base
                : ((multi_k && k0 == 0) ? acc.data() : tmp.data());
            if (!launch_tile(m, nc, kc, k0, b_ptr, dst_c)) {
                return false;
            }
            if (multi_k && k0 > 0) {
                add_inplace(acc.data(), tmp.data(), static_cast<int64_t>(elems));
            }
        }
        if (need_stage) {
            const float* src_c = multi_k ? acc.data() : tmp.data();
            writeback_fgemm32_tile(
                src_c, m, nc, nc, out_base + n0, n, false,
                bias_row != nullptr ? (bias_row + n0) : nullptr);
        }
    }
    return true;
}

struct PendingGemm32Tile {
    unsigned slot = 0u;
    int64_t kidx = 0;
    int64_t n0 = 0;
    int64_t nc_real = 0;
    int64_t nc_pad = 0;
    bool use_f32 = false;
    bool direct = false;
};

template <size_t Slots, typename Ops, typename RingGuard>
inline bool run_gemm32_prefill(
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t k_chunk_min,
    int64_t n_tile_cap,
    float* out_f32,
    uint64_t out_va,
    unsigned cfg_slots,
    bool no_kdepth,
    bool f32_epi_ok,
    bool compute_scale_inline,
    Ops& ops,
    RingGuard& ring) {
    const int64_t m_pad = ((m + 63) / 64) * 64;
    const int64_t row_blocks = m_pad / 64;
    if (row_blocks <= 0 || row_blocks > 1024) return false;
    const int64_t max_n_blocks = std::max<int64_t>(1, 1024 / row_blocks);
    int64_t n_tile_max = max_n_blocks * 64;
    if (n_tile_cap > 0) n_tile_max = std::min(n_tile_max, n_tile_cap);

    int64_t k_chunk_max = pick_gemm32_chunk_max(m_pad, k, no_kdepth);
    if (k_chunk_min > k_chunk_max) k_chunk_max = k_chunk_min;
    const int64_t n_kchunks = (k + k_chunk_max - 1) / k_chunk_max;
    const bool try_f32_epi = (n_kchunks == 1) && f32_epi_ok;
    const bool direct_eligible = try_f32_epi && (out_va != 0) && ((m % 64) == 0) && ((n % 64) == 0);
    const size_t t_bytes = 64u << 10;
    const int64_t n_ntiles = (n + n_tile_max - 1) / n_tile_max;
    const unsigned slots_used = std::min<unsigned>(
        cfg_slots > 0u ? cfg_slots : 1u,
        static_cast<unsigned>(std::min<int64_t>(
            static_cast<int64_t>(Slots), std::max<int64_t>(1, n_ntiles * n_kchunks))));

    for (unsigned s = 0u; s < slots_used; ++s) {
        if (!ops.ensure_ticket_bo(s, t_bytes)) return false;
    }

    PendingGemm32Tile pending[Slots]{};
    unsigned q_head = 0u, q_count = 0u;
    int64_t last_k0[Slots];
    int last_kb[Slots];
    for (unsigned s = 0u; s < Slots; ++s) {
        last_k0[s] = -1;
        last_kb[s] = -1;
    }

    auto flush_tile = [&](const PendingGemm32Tile& pt) {
        if (pt.direct) return;
        const void* c_cpu = ops.slot_c_cpu(pt.slot);
        if (pt.use_f32) {
            copy_f32_strided(
                static_cast<const float*>(c_cpu), pt.nc_pad,
                out_f32, m, n, pt.n0, pt.nc_real);
            return;
        }
        ops.flush_i32_tile(pt, static_cast<const int32_t*>(c_cpu), n_kchunks);
    };

    auto drain_oldest = [&]() -> bool {
        if (q_count == 0u) return true;
        const PendingGemm32Tile pt = pending[q_head];
        q_head = (q_head + 1u) % Slots;
        --q_count;
        if (!ring.wait_slot(pt.slot)) return false;
        flush_tile(pt);
        return true;
    };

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
            int kb_stride = pick_gemm32_kb(kc, no_kdepth);
            bool use_f32_epi = false;
            typename Ops::KernelHandle kh{};
            if (!ops.resolve_kernel(try_f32_epi, kc, &kb_stride, &use_f32_epi, &kh) ||
                kb_stride * 16 < kc) {
                return false;
            }

            const bool direct_out = use_f32_epi && direct_eligible;
            uint32_t gmagic = 0, gshift = 0, rows_real = 0, items = 0, groups = 0, grid = 0;
            if (!ops.compute_geom(
                    m_pad, static_cast<int64_t>(kb_stride) * 16, nc_pad,
                    &gmagic, &gshift, &rows_real, &items, &groups, &grid)) {
                return false;
            }
            const size_t a_bytes = static_cast<size_t>(m_pad / 32) * kb_stride * 128 * 4;
            const size_t b_bytes = static_cast<size_t>(nc_pad / 32) * kb_stride * 128 * 4;
            if (!ops.ensure_a_bo(cur, a_bytes)) return false;
            if (!direct_out && !ops.ensure_c_bo(cur, c_bytes)) return false;

            uint64_t b_va = 0;
            if (!ops.get_b_bo(
                    cur, n0, nc_real, nc_pad, k, k0, kc, kb_stride, b_bytes,
                    compute_scale_inline, &b_va)) {
                return false;
            }

            if (last_k0[cur] != k0 || last_kb[cur] != kb_stride) {
                ops.pack_a(m, m_pad, k, k0, kc, kb_stride, cur);
                last_k0[cur] = k0;
                last_kb[cur] = kb_stride;
            }

            uint64_t epi_a_va = 0, epi_w_va = 0, epi_b_va = 0;
            if (use_f32_epi &&
                !ops.stage_epi(
                    cur, m, m_pad, n0, nc_real, nc_pad, &epi_a_va, &epi_w_va, &epi_b_va)) {
                return false;
            }

            std::memset(ops.slot_ticket_cpu(cur), 0, t_bytes);
            const uint64_t ptrs[11] = {
                ops.slot_a_va(cur),
                b_va,
                direct_out ? (out_va + static_cast<uint64_t>(n0) * 4ull) : ops.slot_c_va(cur),
                static_cast<uint64_t>(direct_out ? n : nc_pad),
                ops.slot_ticket_va(cur),
                static_cast<uint64_t>(gmagic),
                static_cast<uint64_t>(gshift),
                static_cast<uint64_t>(rows_real),
                epi_a_va,
                epi_w_va,
                epi_b_va};
            if (!ops.launch_tile(
                    cur, slots_used > 1u, kh, ptrs, 11u, items, groups, grid, b_va,
                    m, nc_pad, k0, kc, kb_stride)) {
                return false;
            }

            const PendingGemm32Tile pt{cur, kidx, n0, nc_real, nc_pad, use_f32_epi, direct_out};
            if (slots_used == 1u) {
                flush_tile(pt);
            } else {
                pending[(q_head + q_count) % Slots] = pt;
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

template <size_t Slots, typename Ops, typename RingGuard>
inline bool run_w8a8_prefill(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* q_a,
    const float* a_scale,
    float* w_scale,
    const float* bias,
    float* out_f32,
    uint64_t out_va,
    unsigned cfg_slots,
    bool no_kdepth,
    bool f32_epi_ok,
    bool compute_scale_inline,
    Ops& inner_ops,
    RingGuard& ring,
    int64_t n_tile_cap = 0) {
    struct W8Adapter {
        using KernelHandle = typename Ops::KernelHandle;
        Ops& inner;
        const int8_t* q_a;
        const float* a_scale;
        float* w_scale;
        const float* bias;
        float* out_f32;
        int64_t m;
        int64_t n;
        std::vector<int32_t> acc_i32;

        bool ensure_ticket_bo(unsigned s, size_t b) { return inner.ensure_ticket_bo(s, b); }
        bool ensure_a_bo(unsigned s, size_t b) { return inner.ensure_a_bo(s, b); }
        bool ensure_c_bo(unsigned s, size_t b) { return inner.ensure_c_bo(s, b); }
        void* slot_ticket_cpu(unsigned s) const { return inner.slot_ticket_cpu(s); }
        uint64_t slot_ticket_va(unsigned s) const { return inner.slot_ticket_va(s); }
        uint64_t slot_a_va(unsigned s) const { return inner.slot_a_va(s); }
        void* slot_c_cpu(unsigned s) const { return inner.slot_c_cpu(s); }
        uint64_t slot_c_va(unsigned s) const { return inner.slot_c_va(s); }
        bool resolve_kernel(bool t, int64_t kc, int* kb, bool* f32, KernelHandle* kh) const {
            return inner.resolve_kernel(t, kc, kb, f32, kh);
        }
        bool compute_geom(int64_t mp, int64_t ke, int64_t np, uint32_t* gm, uint32_t* gs,
                          uint32_t* rr, uint32_t* it, uint32_t* gr, uint32_t* gd) const {
            return inner.compute_geom(mp, ke, np, gm, gs, rr, it, gr, gd);
        }
        bool get_b_bo(unsigned c, int64_t n0, int64_t ncr, int64_t ncp, int64_t kt,
                      int64_t k0, int64_t kc, int kb, size_t bb, bool csi, uint64_t* va) {
            return inner.get_b_bo(c, n0, ncr, ncp, kt, k0, kc, kb, bb, csi, va);
        }
        void pack_a(int64_t m_r, int64_t m_p, int64_t k_t, int64_t k0, int64_t kc, int kb, unsigned c) {
            inner.pack_a(q_a, m_r, m_p, k_t, k0, kc, kb, c);
        }
        bool stage_epi(unsigned c, int64_t m_r, int64_t m_p, int64_t n0, int64_t ncr,
                       int64_t ncp, uint64_t* ava, uint64_t* wva, uint64_t* bva) {
            return inner.stage_epi(
                c, m_r, m_p, ncr, ncp, a_scale, w_scale + n0,
                bias ? (bias + n0) : nullptr, ava, wva, bva);
        }
        bool launch_tile(unsigned c, bool ur, KernelHandle kh, const uint64_t* p, uint32_t np,
                         uint32_t it, uint32_t gr, uint32_t gd, uint64_t bva,
                         int64_t mr, int64_t ncp, int64_t k0, int64_t kc, int kb) {
            return inner.launch_tile(c, ur, kh, p, np, it, gr, gd, bva, mr, ncp, k0, kc, kb);
        }
        void flush_i32_tile(const PendingGemm32Tile& pt, const int32_t* c_dev, int64_t n_kchunks) {
            if (n_kchunks == 1) {
                inner.dequant_c_i32_acc(
                    c_dev, pt.nc_pad, a_scale, w_scale + pt.n0, out_f32, m, n, pt.n0, pt.nc_real, 0);
                inner.apply_bias(pt.n0, pt.nc_real);
            } else {
                if (pt.kidx == 0) acc_i32.assign(static_cast<size_t>(m) * pt.nc_real, 0);
                inner.add_i32_strided(acc_i32.data(), c_dev, m, pt.nc_real, pt.nc_pad);
                if (pt.kidx == n_kchunks - 1) {
                    inner.dequant_c_i32(
                        acc_i32.data(), a_scale, w_scale + pt.n0, out_f32, m, n, pt.n0, pt.nc_real);
                    inner.apply_bias(pt.n0, pt.nc_real);
                }
            }
        }
    } w8{inner_ops, q_a, a_scale, w_scale, bias, out_f32, m, n, {}};
    return run_gemm32_prefill<Slots>(
        m, n, k, 0, n_tile_cap, out_f32, out_va, cfg_slots, no_kdepth, f32_epi_ok,
        compute_scale_inline, w8, ring);
}

inline bool fp32_gemm_cost_preferred(int64_t m, int64_t k, int64_t n) {
    if (m <= 0 || k <= 0 || n <= 0) return false;
    const double flops = 2.0 * static_cast<double>(m) * k * n;
    const double chunks = static_cast<double>((k + 2047) / 2048);
    const double dev_ms = 0.24 * chunks + flops * 0.021e-6;
    const double host_ms = flops * 0.145e-6;
    return dev_ms < host_ms * 0.9;
}

inline void format_gemm32_i32_image_name(char* out, size_t cap, int kb) {
    if (kb == 112) {
        std::snprintf(out, cap, "gemm32_1024.lgb");
    } else {
        std::snprintf(out, cap, "gemm32_k%d.lgb", kb);
    }
}

inline bool format_gemm32_f32_image_name(char* out, size_t cap, int kb) {
    if (kb <= 0 || kb > 128) return false;
    std::snprintf(out, cap, "gemm32_f32_k%d.lgb", kb);
    return true;
}

template <typename LoadImgFn>
inline auto resolve_gemm32_i32_with_fallback(int* io_kb, LoadImgFn&& load_img)
    -> decltype(load_img(*io_kb)) {
    auto img = load_img(*io_kb);
    if (img) return img;
    if (*io_kb != 112) {
        *io_kb = 112;
        return load_img(112);
    }
    return img;
}

} // namespace gemm
} // namespace rt
} // namespace lggpu

#endif /* LGGPU_RT_GEMM_HPP */
