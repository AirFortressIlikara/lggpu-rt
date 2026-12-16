/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_CACHE_HPP
#define LGGPU_RT_CACHE_HPP

/*
 * Header-only C++ LRU eviction, trim, and range-invalidation helpers for
 * packed weight / transpose caches across lggpu-rt and ATen LGGPU.
 */

#include <cstddef>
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

} // namespace cache
} // namespace rt
} // namespace lggpu

#endif /* LGGPU_RT_CACHE_HPP */
