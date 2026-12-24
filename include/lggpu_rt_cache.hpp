/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_CACHE_HPP
#define LGGPU_RT_CACHE_HPP

/*
 * Header-only C++ LRU eviction, trim, and range-invalidation helpers for
 * packed weight / transpose caches across lggpu-rt and ATen LGGPU.
 */

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lggpu {
namespace rt {
namespace cache {

template <
    typename Entry,
    typename StampFn,
    typename BytesFn,
    typename DropFn,
    typename BeforeEvictFn>
inline size_t evict_lru_while(
    std::vector<Entry>& entries,
    size_t& total_bytes,
    StampFn&& stamp_of,
    BytesFn&& bytes_of,
    DropFn&& drop_fn,
    BeforeEvictFn&& before_evict,
    size_t limit_bytes,
    size_t want_bytes,
    bool trim_mode,
    size_t trim_target,
    size_t single_entry_cap = 0) {
    size_t freed = 0;
    bool synced = false;
    while (!entries.empty()) {
        if (trim_mode) {
            if (freed >= trim_target) break;
        } else {
            if (total_bytes + want_bytes <= limit_bytes) break;
            if (entries.size() == 1 && single_entry_cap > limit_bytes &&
                total_bytes + want_bytes <= single_entry_cap) {
                break;
            }
        }
        if (!synced) {
            before_evict();
            synced = true;
        }
        size_t lru = 0;
        auto lru_stamp = stamp_of(entries[0]);
        for (size_t i = 1; i < entries.size(); ++i) {
            const auto st = stamp_of(entries[i]);
            if (st < lru_stamp) {
                lru_stamp = st;
                lru = i;
            }
        }
        const size_t eb = bytes_of(entries[lru]);
        drop_fn(entries[lru]);
        total_bytes = (total_bytes >= eb) ? (total_bytes - eb) : 0;
        freed += eb;
        entries.erase(entries.begin() + static_cast<long>(lru));
    }
    return freed;
}

template <
    typename Entry,
    typename StampFn,
    typename BytesFn,
    typename DropFn,
    typename BeforeEvictFn>
inline void evict_lru_to_fit(
    std::vector<Entry>& entries,
    size_t& total_bytes,
    size_t cap_bytes,
    size_t want_bytes,
    StampFn&& stamp_of,
    BytesFn&& bytes_of,
    DropFn&& drop_fn,
    BeforeEvictFn&& before_evict,
    size_t single_entry_cap = 0) {
    (void)evict_lru_while(
        entries,
        total_bytes,
        stamp_of,
        bytes_of,
        drop_fn,
        before_evict,
        cap_bytes,
        want_bytes,
        false,
        0,
        single_entry_cap);
}

template <
    typename Entry,
    typename StampFn,
    typename BytesFn,
    typename DropFn,
    typename BeforeEvictFn>
inline size_t trim_lru(
    std::vector<Entry>& entries,
    size_t& total_bytes,
    size_t target_bytes,
    StampFn&& stamp_of,
    BytesFn&& bytes_of,
    DropFn&& drop_fn,
    BeforeEvictFn&& before_evict) {
    return evict_lru_while(
        entries,
        total_bytes,
        stamp_of,
        bytes_of,
        drop_fn,
        before_evict,
        0,
        0,
        true,
        target_bytes);
}

template <typename Entry, typename BytesFn, typename PredFn, typename DropFn>
inline size_t invalidate_entries(
    std::vector<Entry>& entries,
    size_t& total_bytes,
    BytesFn&& bytes_of,
    PredFn&& should_drop,
    DropFn&& drop_fn) {
    size_t dropped = 0;
    for (size_t i = 0; i < entries.size();) {
        if (should_drop(entries[i])) {
            const size_t eb = bytes_of(entries[i]);
            drop_fn(entries[i]);
            total_bytes = (total_bytes >= eb) ? (total_bytes - eb) : 0;
            entries.erase(entries.begin() + static_cast<long>(i));
            ++dropped;
        } else {
            ++i;
        }
    }
    return dropped;
}

template <typename Entry, typename DropFn>
inline void clear_entries(
    std::vector<Entry>& entries,
    size_t& total_bytes,
    DropFn&& drop_fn) {
    for (auto& e : entries) {
        drop_fn(e);
    }
    entries.clear();
    total_bytes = 0;
}

template <typename Handle>
struct BTileI8Entry {
    const int8_t* w = nullptr;
    int64_t n_off = 0, nc_real = 0, nc_pad = 0;
    int64_t k_src = 0, k_off = 0, kc = 0;
    int kb_stride = 112;
    Handle bo{};
    size_t bytes = 0;
    uint64_t stamp = 0;
};

template <typename Handle>
struct BTileQ4Entry {
    const uint8_t* w = nullptr;
    const float* s = nullptr;
    int64_t group_size = 0;
    int64_t n_off = 0, nc_real = 0, nc_pad = 0;
    int64_t k_src = 0, k_off = 0, kc = 0;
    int kb_stride = 112;
    Handle bo{};
    std::vector<float> w_sc;
    size_t bytes = 0;
    uint64_t stamp = 0;
};

template <typename Handle>
struct BTileF32Entry {
    const float* b_root = nullptr;
    size_t sub_elems = 0;
    int64_t kc = 0;
    int64_t nc = 0;
    int64_t kmax = 0;
    int64_t n_pad = 0;
    int64_t ldb = 0;
    bool b_trans_nk = false;
    Handle bo{};
    size_t bo_bytes = 0;
    uint64_t stamp = 0;
};

template <typename Handle>
struct BTileI8Cache {
    std::vector<BTileI8Entry<Handle>> entries;
    size_t total_bytes = 0;
    uint64_t clock = 0;

    template <
        typename CapFn,
        typename AllocFn,
        typename PackFn,
        typename DropFn,
        typename BeforeEvictFn>
    Handle get_or_insert(
        const int8_t* key,
        int64_t n_off,
        int64_t nc_real,
        int64_t nc_pad,
        int64_t k_src,
        int64_t k_off,
        int64_t kc,
        int kb_stride,
        CapFn&& cap_fn,
        AllocFn&& alloc_fn,
        PackFn&& pack_fn,
        DropFn&& drop_fn,
        BeforeEvictFn&& before_evict) {
        for (auto& e : entries) {
            if (e.w == key && e.n_off == n_off && e.nc_real == nc_real &&
                e.nc_pad == nc_pad && e.k_src == k_src && e.k_off == k_off &&
                e.kc == kc && e.kb_stride == kb_stride) {
                e.stamp = ++clock;
                return e.bo;
            }
        }
        const size_t want =
            static_cast<size_t>(nc_pad / 32) * static_cast<size_t>(kb_stride) * 128u * 4u;
        const size_t cap = cap_fn(total_bytes);
        evict_lru_to_fit(
            entries,
            total_bytes,
            cap,
            want,
            [](const BTileI8Entry<Handle>& e) { return e.stamp; },
            [](const BTileI8Entry<Handle>& e) { return e.bytes; },
            drop_fn,
            before_evict);
        Handle bo = alloc_fn(want);
        if (!bo) return Handle{};
        pack_fn(bo);
        entries.push_back(BTileI8Entry<Handle>{
            key, n_off, nc_real, nc_pad, k_src, k_off, kc, kb_stride, bo, want, ++clock});
        total_bytes += want;
        return bo;
    }

    template <typename DropFn>
    void invalidate_range(uintptr_t lo, uintptr_t hi, DropFn&& drop_fn) {
        invalidate_entries(
            entries,
            total_bytes,
            [](const BTileI8Entry<Handle>& e) { return e.bytes; },
            [lo, hi](const BTileI8Entry<Handle>& e) {
                const uintptr_t p = reinterpret_cast<uintptr_t>(e.w);
                return p >= lo && p < hi;
            },
            drop_fn);
    }

    template <typename DropFn, typename BeforeEvictFn>
    size_t trim(size_t target_bytes, DropFn&& drop_fn, BeforeEvictFn&& before_evict) {
        return trim_lru(
            entries,
            total_bytes,
            target_bytes,
            [](const BTileI8Entry<Handle>& e) { return e.stamp; },
            [](const BTileI8Entry<Handle>& e) { return e.bytes; },
            drop_fn,
            before_evict);
    }

    template <typename DropFn>
    void clear(DropFn&& drop_fn) {
        clear_entries(entries, total_bytes, drop_fn);
    }
};

template <typename Handle>
struct BTileQ4Cache {
    std::vector<BTileQ4Entry<Handle>> entries;
    size_t total_bytes = 0;
    uint64_t clock = 0;
    std::unordered_map<const uint8_t*, uint64_t> seen;
    static constexpr size_t kSeenCap = 4096;

    template <
        typename CapFn,
        typename AllocFn,
        typename PackFn,
        typename DropFn,
        typename BeforeEvictFn>
    const BTileQ4Entry<Handle>* get_or_insert(
        const uint8_t* w,
        const float* s,
        int64_t group_size,
        int64_t n_off,
        int64_t nc_real,
        int64_t nc_pad,
        int64_t k_src,
        int64_t k_off,
        int64_t kc,
        int kb_stride,
        bool promote_on_second_sight,
        bool reject_over_cap,
        CapFn&& cap_fn,
        AllocFn&& alloc_fn,
        PackFn&& pack_fn,
        DropFn&& drop_fn,
        BeforeEvictFn&& before_evict) {
        for (auto& e : entries) {
            if (e.w == w && e.s == s && e.group_size == group_size &&
                e.n_off == n_off && e.nc_real == nc_real && e.nc_pad == nc_pad &&
                e.k_src == k_src && e.k_off == k_off && e.kc == kc &&
                e.kb_stride == kb_stride) {
                e.stamp = ++clock;
                return &e;
            }
        }
        const size_t want =
            static_cast<size_t>(nc_pad / 32) * static_cast<size_t>(kb_stride) * 128u * 4u;
        const size_t cap = cap_fn(total_bytes);
        if (reject_over_cap && (cap == 0 || want > cap)) return nullptr;
        if (promote_on_second_sight) {
            auto it = seen.find(w);
            if (it == seen.end()) {
                if (seen.size() >= kSeenCap) seen.clear();
                seen.emplace(w, ++clock);
                return nullptr;
            }
            it->second = ++clock;
        }
        evict_lru_to_fit(
            entries,
            total_bytes,
            cap,
            want,
            [](const BTileQ4Entry<Handle>& e) { return e.stamp; },
            [](const BTileQ4Entry<Handle>& e) { return e.bytes; },
            drop_fn,
            before_evict);
        Handle bo = alloc_fn(want);
        if (!bo) return nullptr;
        BTileQ4Entry<Handle> e{};
        e.w = w;
        e.s = s;
        e.group_size = group_size;
        e.n_off = n_off;
        e.nc_real = nc_real;
        e.nc_pad = nc_pad;
        e.k_src = k_src;
        e.k_off = k_off;
        e.kc = kc;
        e.kb_stride = kb_stride;
        e.bo = bo;
        e.bytes = want;
        e.w_sc.resize(static_cast<size_t>(nc_real));
        pack_fn(bo, e.w_sc.data());
        e.stamp = ++clock;
        total_bytes += want;
        entries.push_back(std::move(e));
        return &entries.back();
    }

    template <typename DropFn>
    void invalidate_range(uintptr_t lo, uintptr_t hi, DropFn&& drop_fn) {
        invalidate_entries(
            entries,
            total_bytes,
            [](const BTileQ4Entry<Handle>& e) { return e.bytes; },
            [lo, hi](const BTileQ4Entry<Handle>& e) {
                const uintptr_t pw = reinterpret_cast<uintptr_t>(e.w);
                const uintptr_t ps = reinterpret_cast<uintptr_t>(e.s);
                return (pw >= lo && pw < hi) || (ps >= lo && ps < hi);
            },
            drop_fn);
        for (auto it = seen.begin(); it != seen.end();) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(it->first);
            if (p >= lo && p < hi) {
                it = seen.erase(it);
            } else {
                ++it;
            }
        }
    }

    template <typename DropFn, typename BeforeEvictFn>
    size_t trim(size_t target_bytes, DropFn&& drop_fn, BeforeEvictFn&& before_evict) {
        return trim_lru(
            entries,
            total_bytes,
            target_bytes,
            [](const BTileQ4Entry<Handle>& e) { return e.stamp; },
            [](const BTileQ4Entry<Handle>& e) { return e.bytes; },
            drop_fn,
            before_evict);
    }

    template <typename DropFn>
    void clear(DropFn&& drop_fn) {
        clear_entries(entries, total_bytes, drop_fn);
        seen.clear();
    }
};

template <typename Handle>
struct BTileF32Cache {
    std::vector<BTileF32Entry<Handle>> entries;
    size_t total_bytes = 0;
    uint64_t clock = 0;

    template <
        typename AllocFn,
        typename PackFn,
        typename DropFn,
        typename BeforeEvictFn>
    Handle get_or_insert(
        const float* b_root,
        size_t sub_elems,
        int64_t kc,
        int64_t nc,
        int64_t kmax,
        int64_t n_pad,
        int64_t ldb,
        bool b_trans_nk,
        size_t cap_bytes,
        AllocFn&& alloc_fn,
        PackFn&& pack_fn,
        DropFn&& drop_fn,
        BeforeEvictFn&& before_evict,
        size_t extra_bytes = 0) {
        for (auto& e : entries) {
            if (e.b_root == b_root && e.sub_elems == sub_elems && e.kc == kc &&
                e.nc == nc && e.kmax == kmax && e.n_pad == n_pad &&
                e.ldb == ldb && e.b_trans_nk == b_trans_nk) {
                e.stamp = ++clock;
                return e.bo;
            }
        }
        const size_t want =
            static_cast<size_t>(kmax) * static_cast<size_t>(n_pad) * 4u;
        const size_t total_want = want + extra_bytes;
        if (total_want > cap_bytes) return Handle{};
        evict_lru_to_fit(
            entries,
            total_bytes,
            cap_bytes,
            total_want,
            [](const BTileF32Entry<Handle>& e) { return e.stamp; },
            [](const BTileF32Entry<Handle>& e) { return e.bo_bytes; },
            drop_fn,
            before_evict);
        Handle bo = alloc_fn(want);
        if (!bo) return Handle{};
        pack_fn(bo, want);
        entries.push_back(BTileF32Entry<Handle>{
            b_root, sub_elems, kc, nc, kmax, n_pad, ldb, b_trans_nk, bo, total_want, ++clock});
        total_bytes += total_want;
        return bo;
    }

    template <typename DropFn>
    void invalidate_range(uintptr_t lo, uintptr_t hi, DropFn&& drop_fn) {
        invalidate_entries(
            entries,
            total_bytes,
            [](const BTileF32Entry<Handle>& e) { return e.bo_bytes; },
            [lo, hi](const BTileF32Entry<Handle>& e) {
                const uintptr_t p = reinterpret_cast<uintptr_t>(e.b_root);
                return p >= lo && p < hi;
            },
            drop_fn);
    }

    template <typename DropFn, typename BeforeEvictFn>
    size_t trim(size_t target_bytes, DropFn&& drop_fn, BeforeEvictFn&& before_evict) {
        return trim_lru(
            entries,
            total_bytes,
            target_bytes,
            [](const BTileF32Entry<Handle>& e) { return e.stamp; },
            [](const BTileF32Entry<Handle>& e) { return e.bo_bytes; },
            drop_fn,
            before_evict);
    }

    template <typename DropFn>
    void clear(DropFn&& drop_fn) {
        clear_entries(entries, total_bytes, drop_fn);
    }
};

} // namespace cache
} // namespace rt
} // namespace lggpu

#endif /* LGGPU_RT_CACHE_HPP */
