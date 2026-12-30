/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_OP_GEMV_Q_COMMON_H
#define LGGPU_RT_OP_GEMV_Q_COMMON_H

#include "blas_internal.h"
#include "lggpu_blas.h"

#include <cstdint>
#include <cstring>
#include <functional>
#include <list>
#include <mutex>
#include <unordered_map>

namespace lggpu_rt_detail {

constexpr int kQGemvMaxMulti = 4;
constexpr uint32_t kQGemvMaxTiles = 16384u;
constexpr size_t kQGemvCntBytes = 4096u;

struct QGemvSegment {
    const void* ptr = nullptr;
    int64_t n = 0;
    size_t raw_bytes = 0;
};

template <typename RawBlock>
inline bool resolve_qgemv_row(
    const QGemvSegment* segs,
    int count,
    int64_t col,
    const RawBlock** out_row,
    int64_t sbs) {
    int64_t off = col;
    for (int i = 0; i < count; ++i) {
        if (off < segs[i].n) {
            const auto* base = static_cast<const RawBlock*>(segs[i].ptr);
            *out_row = base + off * sbs;
            return true;
        }
        off -= segs[i].n;
    }
    return false;
}

struct QGemvCacheKey {
    int64_t k = 0;
    int count = 0;
    const void* w[kQGemvMaxMulti] = {};
    int64_t n[kQGemvMaxMulti] = {};

    bool operator==(const QGemvCacheKey& o) const {
        if (k != o.k || count != o.count) return false;
        for (int i = 0; i < count; ++i) {
            if (w[i] != o.w[i] || n[i] != o.n[i]) return false;
        }
        return true;
    }
};

struct QGemvCacheKeyHash {
    size_t operator()(const QGemvCacheKey& k) const {
        size_t h = std::hash<int64_t>()(k.k) ^
            (static_cast<size_t>(k.count) * 0x9e3779b97f4a7c15ull);
        for (int i = 0; i < k.count; ++i) {
            h ^= std::hash<const void*>()(k.w[i]) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= std::hash<int64_t>()(k.n[i]) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        return h;
    }
};

struct QGemvCacheEntry {
    QGemvCacheKey key;
    int64_t n_total = 0;
    int64_t np = 0;
    int64_t sbs = 0;
    lggpu_bo* bo = nullptr;
    size_t arg1_off = 0;
    size_t arg2_off = 0;
    size_t total_bytes = 0;
    QGemvSegment segs[kQGemvMaxMulti] = {};
    std::list<QGemvCacheKey>::iterator lru_it;
};

template <typename Traits>
class QGemvEngine {
public:
    using v4f = float __attribute__((vector_size(16)));

    static size_t pack_cap_bytes() {
        static const size_t cap = lggpu_blas_env_pack_cap_bytes(
            "LGGPU_PACK_CACHE_MB", "LGGPU_WEIGHT_CACHE_MB", 1ll << 20, 1536ull << 20);
        return cap;
    }

    static int64_t gemv_min_macs() {
        static const int64_t cached = lggpu_blas_gemv_min_macs(393216ll);
        return cached;
    }

    static bool preferred(int64_t n, int64_t k) {
        if (n <= 0 || k <= 0 || (k % 256) != 0) return false;
        if ((n + 31) / 32 > static_cast<int64_t>(kQGemvMaxTiles)) return false;
        return (n * k) >= gemv_min_macs();
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : map_) {
            if (kv.second.bo) lggpu_rt_free_internal(kv.second.bo);
        }
        map_.clear();
        lru_.clear();
        total_bytes_ = 0;
        if (work_bo_) {
            lggpu_rt_free_internal(work_bo_);
            work_bo_ = nullptr;
            work_cap_ = 0;
        }
    }

    bool run_multi(
        int count,
        const int64_t* n_list,
        int64_t k,
        const void* const* w_list,
        const float* x,
        float* const* y_list,
        const float* const* bias_list,
        uint64_t y_va = 0) {
        return run_multi_batch(
            count, 1, n_list, k, w_list, x, k, y_list, n_list, bias_list, y_va);
    }

    bool run_multi_batch(
        int count,
        int64_t m,
        const int64_t* n_list,
        int64_t k,
        const void* const* w_list,
        const float* x,
        int64_t x_stride,
        float* const* y_list,
        const int64_t* y_stride_list,
        const float* const* bias_list,
        uint64_t y_va = 0) {
        if (m <= 0 || count <= 0 || count > kQGemvMaxMulti || !n_list || !w_list || !x || !y_list) {
            return false;
        }
        if (k <= 0 || (k % 256) != 0) return false;
        const int64_t xs = (x_stride > 0) ? x_stride : k;
        if (xs < k) return false;
        int64_t ys[kQGemvMaxMulti] = {};
        int64_t n_total = 0;
        for (int i = 0; i < count; ++i) {
            if (n_list[i] <= 0 || !w_list[i] || !y_list[i]) return false;
            ys[i] = (y_stride_list && y_stride_list[i] > 0) ? y_stride_list[i] : n_list[i];
            if (ys[i] < n_list[i]) return false;
            n_total += n_list[i];
        }
        const int64_t tiles = (n_total + 31) / 32;
        if (tiles <= 0 || tiles > static_cast<int64_t>(kQGemvMaxTiles)) return false;
        const int64_t np = tiles * 32;
        const int64_t sbs = k / 256;

        const uint32_t split_shift = lggpu_blas_q_split_k_shift(tiles, sbs, kQGemvMaxTiles);
        const uint32_t split_k = 1u << split_shift;

        if (lggpu_rt_init() != 0) return false;
        if (lggpu_rt_prime() != 0) return false;

        QGemvCacheKey key{};
        key.k = k;
        key.count = count;
        for (int i = 0; i < count; ++i) {
            key.w[i] = w_list[i];
            key.n[i] = n_list[i];
        }

        const lggpu_kernel_image* img = nullptr;
        uint64_t w_base_va = 0;
        size_t arg1_off = 0;
        size_t arg2_off = 0;
        /* Keep mu_ held across the cache hit and the launch: invalidate/trim
         * callbacks take mu_ before freeing a cached BO, so releasing it here
         * would leave w_base_va stale while the BO is unmapped.  Only the
         * cache-miss pack path unlocks, then re-checks the map. */
        std::unique_lock<std::mutex> lk(mu_);
        const lggpu_kernel_image*& slot = (split_shift > 0u) ? img_sk_ : img_;
        if (!slot) {
            slot = lggpu_rt_load_kernel(
                split_shift > 0u ? Traits::kKernelSk : Traits::kKernel);
            if (!slot) return false;
        }
        img = slot;
        auto it = map_.find(key);
        if (it != map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second.lru_it);
            w_base_va = it->second.bo->va;
            arg1_off = it->second.arg1_off;
            arg2_off = it->second.arg2_off;
        }

        if (w_base_va == 0) {
            const size_t tot = Traits::packed_bytes(tiles, sbs);
            const bool prefer_vram = !lggpu_env_flag("LGGPU_NO_VRAM_PACK", false);

            lk.unlock();
            lggpu_bo* bo = alloc_preferred_with_relief(tot, prefer_vram);
            if (!bo) return false;

            QGemvSegment segs[kQGemvMaxMulti]{};
            for (int i = 0; i < count; ++i) {
                segs[i].ptr = w_list[i];
                segs[i].n = n_list[i];
                segs[i].raw_bytes =
                    static_cast<size_t>(n_list[i]) * static_cast<size_t>(sbs) * Traits::kRawBlockBytes;
            }
            Traits::pack_weights(segs, count, n_total, np, sbs, static_cast<uint8_t*>(bo->cpu));
            if (bo->kind == LGGPU_MEM_VRAM) {
                __sync_synchronize();
            }

            lk.lock();
            auto it = map_.find(key);
            if (it != map_.end()) {
                lggpu_rt_free_internal(bo);
                lru_.splice(lru_.begin(), lru_, it->second.lru_it);
                w_base_va = it->second.bo->va;
                arg1_off = it->second.arg1_off;
                arg2_off = it->second.arg2_off;
            } else {
                evict_if_needed_locked(tot);
                lru_.push_front(key);
                QGemvCacheEntry entry{};
                entry.key = key;
                entry.n_total = n_total;
                entry.np = np;
                entry.sbs = sbs;
                entry.bo = bo;
                entry.arg1_off = Traits::kArg1Off;
                entry.arg2_off = Traits::kArg2Off;
                entry.total_bytes = tot;
                for (int i = 0; i < count; ++i) entry.segs[i] = segs[i];
                entry.lru_it = lru_.begin();
                total_bytes_ += tot;
                map_.emplace(key, entry);
                w_base_va = bo->va;
                arg1_off = entry.arg1_off;
                arg2_off = entry.arg2_off;
            }
        }

        const size_t xq_off = 0u;
        const size_t xsum_off = lggpu_blas_align64(static_cast<size_t>(sbs) * 256u);
        const size_t xd_off = lggpu_blas_align64(xsum_off + Traits::xsum_bytes(sbs));
        const size_t y_off = lggpu_blas_align64(xd_off + static_cast<size_t>(sbs) * 4u);
        const size_t cnt_off =
            lggpu_blas_align64(y_off + static_cast<size_t>(split_k) * static_cast<size_t>(np) * 4u);
        const size_t work_need = cnt_off + kQGemvCntBytes;
        const size_t slot_stride = lggpu_blas_align64(work_need);
        const unsigned slots_used = lggpu_blas_gemv_batch_slots(m);

        const size_t total_work = (m == 1) ? work_need : static_cast<size_t>(slots_used) * slot_stride;
        if (!lggpu_blas_ensure_bo(&work_bo_, &work_cap_, total_work, size_t(128u << 10), nullptr, nullptr)) {
            return false;
        }

        const uint32_t ka_hdr = lggpu_rt_kernel_kernarg_bytes(img);
        const uint32_t ka_bytes = ka_hdr + 16u;
        if (ka_bytes > 512u) return false;

        uint32_t ptr_off[8] = {};
        uint32_t n_off = 0, np_off = 0, sbs_off = 0, split_off = 0;
        const uint32_t argc = lggpu_rt_kernel_arg_count(img);
        for (uint32_t i = 0; i < argc; ++i) {
            lggpu_kernel_arg_desc ad{};
            if (!lggpu_rt_kernel_arg(img, i, &ad) || ad.off + ad.size > ka_bytes) return false;
            if (ad.kind == 1 && i < 8u) {
                ptr_off[i] = ad.off;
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

        const uint32_t wg_x = 32u;
        const uint32_t items = static_cast<uint32_t>(tiles * split_k * 32u);
        const uint32_t n32 = static_cast<uint32_t>(n_total);
        const uint32_t np32 = static_cast<uint32_t>(np);
        const uint32_t sbs32 = static_cast<uint32_t>(sbs);
        uint8_t* wcpu = static_cast<uint8_t*>(work_bo_->cpu);
        const uint64_t wva = work_bo_->va;

        const bool direct_y =
            (m == 1 && y_va != 0 && count == 1 && n_list[0] == np && split_k == 1u);
        auto fill_ka_for_slice = [&](uint8_t* ka, uint64_t slice_va, uint64_t y_override) {
            std::memset(ka, 0, ka_bytes);
            const uint64_t ptr_vals[8] = {
                w_base_va,
                w_base_va + arg1_off,
                w_base_va + arg2_off,
                slice_va + xq_off,
                slice_va + xsum_off,
                slice_va + xd_off,
                y_override ? y_override : (slice_va + y_off),
                slice_va + cnt_off};
            for (uint32_t i = 0; i < 8u && i < argc; ++i) {
                std::memcpy(ka + ptr_off[i], &ptr_vals[i], 8);
            }
            std::memcpy(ka + n_off, &n32, 4);
            std::memcpy(ka + np_off, &np32, 4);
            std::memcpy(ka + sbs_off, &sbs32, 4);
            std::memcpy(ka + split_off, &split_shift, 4);
            lggpu_rt_write_record(ka, ka_hdr - 100u, items, 1u, wg_x);
        };

        auto finish_row = [&](int64_t row_idx, uint8_t* slice_cpu) {
            const float* y_src = reinterpret_cast<const float*>(slice_cpu + y_off);
            int64_t row_off = 0;
            for (int i = 0; i < count; ++i) {
                const int64_t ni = n_list[i];
                float* dst = y_list[i] + row_idx * ys[i];
                if (direct_y) {
                    /* The kernel wrote straight into y_va; only bias is left. */
                } else if (split_k == 1u) {
                    std::memcpy(dst, y_src + row_off, static_cast<size_t>(ni) * 4u);
                } else {
                    const float* p0 = y_src + row_off;
                    const float* p1 = p0 + np;
                    int64_t j = 0;
                    for (; j + 4 <= ni; j += 4) {
                        v4f sum = load_v4f(p0 + j) + load_v4f(p1 + j);
                        for (uint32_t p = 2u; p < split_k; ++p) {
                            sum += load_v4f(
                                y_src + static_cast<size_t>(p) * static_cast<size_t>(np) + row_off + j);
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
                    lggpu_add_bias_rows_strided_f32(dst, ni, bias_list[i], 1, ni);
                }
                row_off += ni;
            }
        };

        if (m == 1) {
            uint8_t ka[512];
            fill_ka_for_slice(ka, wva, direct_y ? y_va : 0);
            Traits::quantize_x(
                x, sbs,
                reinterpret_cast<uint64_t*>(wcpu + xq_off),
                reinterpret_cast<int32_t*>(wcpu + xsum_off),
                reinterpret_cast<float*>(wcpu + xd_off));
            lggpu_blas_zero_gemv_counters(wcpu + cnt_off);
            lggpu_launch_params lp;
            lggpu_blas_init_launch_params(&lp, img, 0u, 512u, ka, ka_bytes, items, wg_x, true);
            const int rc = lggpu_rt_launch_run(&lp);
            if (rc != 0) {
                lggpu_rt_log(
                    LGGPU_RT_LOG_ERROR,
                    "lggpu-rt: %s launch rc=%d (n=%lld k=%lld)\n",
                    Traits::kLogName, rc,
                    static_cast<long long>(n_total), static_cast<long long>(k));
                return false;
            }
            finish_row(0, wcpu);
            return true;
        }

        uint8_t ka_slots[LGGPU_RT_RING_SLOTS][512];
        for (unsigned s = 0; s < slots_used; ++s) {
            fill_ka_for_slice(ka_slots[s], wva + static_cast<uint64_t>(s) * slot_stride, 0);
        }

        AsyncRingGuard ring;
        if (!ring.acquire()) return false;

        if (slots_used == 1u) {
            for (int64_t r = 0; r < m; ++r) {
                Traits::quantize_x(
                    x + r * xs, sbs,
                    reinterpret_cast<uint64_t*>(wcpu + xq_off),
                    reinterpret_cast<int32_t*>(wcpu + xsum_off),
                    reinterpret_cast<float*>(wcpu + xd_off));
                lggpu_blas_zero_gemv_counters(wcpu + cnt_off);
                __sync_synchronize();
                lggpu_launch_params lp;
                lggpu_blas_init_launch_params(&lp, img, 0u, 512u, ka_slots[0], ka_bytes, items, wg_x, true);
                if (lggpu_rt_launch_run(&lp) != 0) return false;
                finish_row(r, wcpu);
            }
            return true;
        }

        for (int64_t r = 0; r < m; ++r) {
            const unsigned s = static_cast<unsigned>(r % slots_used);
            const size_t slice_off = static_cast<size_t>(s) * slot_stride;
            uint8_t* slice_cpu = wcpu + slice_off;
            if (r >= static_cast<int64_t>(slots_used)) {
                if (!ring.wait_slot(s)) return false;
                finish_row(r - static_cast<int64_t>(slots_used), slice_cpu);
            }
            Traits::quantize_x(
                x + r * xs, sbs,
                reinterpret_cast<uint64_t*>(slice_cpu + xq_off),
                reinterpret_cast<int32_t*>(slice_cpu + xsum_off),
                reinterpret_cast<float*>(slice_cpu + xd_off));
            lggpu_blas_zero_gemv_counters(slice_cpu + cnt_off);
            __sync_synchronize();
            lggpu_launch_params lp;
            lggpu_blas_init_launch_params(&lp, img, s, 512u, ka_slots[s], ka_bytes, items, wg_x, true);
            if (!ring.submit_slot(s, &lp)) {
                lggpu_rt_log(
                    LGGPU_RT_LOG_ERROR,
                    "lggpu-rt: %s batch submit failed (row=%lld/%lld n=%lld k=%lld)\n",
                    Traits::kLogName, static_cast<long long>(r), static_cast<long long>(m),
                    static_cast<long long>(n_total), static_cast<long long>(k));
                return false;
            }
        }

        const int64_t tail = std::min<int64_t>(m, slots_used);
        for (int64_t r = m - tail; r < m; ++r) {
            const unsigned s = static_cast<unsigned>(r % slots_used);
            if (!ring.wait_slot(s)) return false;
            finish_row(r, wcpu + static_cast<size_t>(s) * slot_stride);
        }
        return true;
    }

private:
    static v4f load_v4f(const float* p) {
        v4f v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    static QGemvEngine& self_from_user_data(void* ud) {
        return *static_cast<QGemvEngine*>(ud);
    }

    static void invalidate_cb(const void* cpu_lo, size_t size, void* ud) {
        self_from_user_data(ud).invalidate(cpu_lo, size);
    }

    static size_t trim_cb(size_t target_bytes, void* ud) {
        return self_from_user_data(ud).trim(target_bytes);
    }

    void ensure_hooks() {
        std::call_once(hooks_once_, [this] {
            lggpu_rt_cache_register(&QGemvEngine::invalidate_cb, this);
            lggpu_rt_cache_register_trim(&QGemvEngine::trim_cb, this);
        });
    }

    lggpu_bo* alloc_preferred_with_relief(size_t bytes, bool prefer_vram) {
        ensure_hooks();
        return lggpu_rt_alloc_preferred_with_relief(
            bytes, prefer_vram, &QGemvEngine::trim_cb, this);
    }

    void evict_if_needed_locked(size_t incoming) {
        const size_t cap = pack_cap_bytes();
        while (!lru_.empty() && total_bytes_ + incoming > cap) {
            QGemvCacheKey victim = lru_.back();
            lru_.pop_back();
            auto it = map_.find(victim);
            if (it != map_.end()) {
                total_bytes_ -= it->second.total_bytes;
                if (it->second.bo) lggpu_rt_free_internal(it->second.bo);
                map_.erase(it);
            }
        }
    }

    void invalidate(const void* cpu_lo, size_t size) {
        if (!cpu_lo || size == 0) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(cpu_lo);
        const uintptr_t hi = lo + static_cast<uintptr_t>(size);
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = map_.begin(); it != map_.end();) {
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
                total_bytes_ -= it->second.total_bytes;
                lru_.erase(it->second.lru_it);
                if (it->second.bo) lggpu_rt_free_internal(it->second.bo);
                it = map_.erase(it);
            } else {
                ++it;
            }
        }
    }

    size_t trim(size_t target_bytes) {
        std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
        if (!lk.owns_lock()) return 0;
        size_t freed = 0;
        while (!lru_.empty() && freed < target_bytes) {
            QGemvCacheKey victim = lru_.back();
            lru_.pop_back();
            auto it = map_.find(victim);
            if (it != map_.end()) {
                freed += it->second.total_bytes;
                total_bytes_ -= it->second.total_bytes;
                if (it->second.bo) lggpu_rt_free_internal(it->second.bo);
                map_.erase(it);
            }
        }
        return freed;
    }

    std::once_flag hooks_once_;
    std::mutex mu_;
    const lggpu_kernel_image* img_ = nullptr;
    const lggpu_kernel_image* img_sk_ = nullptr;
    std::unordered_map<QGemvCacheKey, QGemvCacheEntry, QGemvCacheKeyHash> map_;
    std::list<QGemvCacheKey> lru_;
    size_t total_bytes_ = 0;
    lggpu_bo* work_bo_ = nullptr;
    size_t work_cap_ = 0;
};

} // namespace lggpu_rt_detail

#endif /* LGGPU_RT_OP_GEMV_Q_COMMON_H */
