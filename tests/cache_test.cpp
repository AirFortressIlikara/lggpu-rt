/* SPDX-License-Identifier: MIT */
/* Host test for the cache invalidation protocol. */

#include "lggpu_rt_cache.h"
#include "lggpu_rt_cache.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

struct Recorder {
    std::atomic<int> calls{0};
    std::atomic<uintptr_t> lo{0};
    std::atomic<size_t> size{0};
};

void record(const void* cpu_lo, size_t size, void* user_data) {
    auto* r = static_cast<Recorder*>(user_data);
    r->lo.store(reinterpret_cast<uintptr_t>(cpu_lo));
    r->size.store(size);
    r->calls.fetch_add(1);
}

} // namespace

int main(void) {
    Recorder a;
    Recorder b;
    lggpu_rt_cache_register(&record, &a);
    lggpu_rt_cache_register(&record, &a);
    lggpu_rt_cache_register(&record, &b);
    lggpu_rt_cache_register(nullptr, nullptr);

    const int marker = 0;
    lggpu_rt_cache_notify(&marker, 4096);
    if (a.calls.load() != 1 || b.calls.load() != 1 ||
        a.lo.load() != reinterpret_cast<uintptr_t>(&marker) ||
        a.size.load() != 4096) {
        std::fprintf(stderr, "FAIL: broadcast to all hooks\n");
        return 1;
    }

    lggpu_rt_cache_notify(nullptr, 4096);
    lggpu_rt_cache_notify(&marker, 0);
    if (a.calls.load() != 1 || b.calls.load() != 1) {
        std::fprintf(stderr, "FAIL: null/zero notify was delivered\n");
        return 1;
    }

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&failures] {
            for (int i = 0; i < 100; ++i) {
                const int local = i;
                lggpu_rt_cache_notify(&local, 64);
            }
        });
    }
    for (auto& thread : threads) thread.join();
    if (a.calls.load() < 401 || b.calls.load() < 401) {
        failures.fetch_add(1);
    }

    if (failures.load() != 0) {
        std::fprintf(stderr, "cache_test: %d failure(s)\n", failures.load());
        return 1;
    }

    // Trim hook registry tests
    struct TrimState {
        size_t avail = 0;
        size_t calls = 0;
    } ts1{512, 0}, ts2{1024, 0};
    auto trim_fn = [](size_t target, void* ud) -> size_t {
        auto* s = static_cast<TrimState*>(ud);
        ++s->calls;
        const size_t take = target < s->avail ? target : s->avail;
        s->avail -= take;
        return take;
    };
    lggpu_rt_cache_register_trim(trim_fn, &ts1);
    lggpu_rt_cache_register_trim(trim_fn, &ts1);
    lggpu_rt_cache_register_trim(trim_fn, &ts2);
    const size_t got_trimmed = lggpu_rt_cache_trim(800, trim_fn, &ts1);
    if (got_trimmed != 800 || ts1.calls != 0 || ts2.calls != 1 || ts2.avail != 224) {
        std::fprintf(stderr, "FAIL: trim registry exclude/budget mismatch (%zu)\n", got_trimmed);
        return 1;
    }

    // Header-only C++ LRU helpers tests
    struct Item {
        int key;
        size_t bytes;
        uint64_t stamp;
    };
    std::vector<Item> items = {
        {1, 100, 10},
        {2, 200, 5},
        {3, 300, 20},
    };
    size_t total = 600;
    int syncs = 0;
    std::vector<int> dropped_keys;
    lggpu::rt::cache::evict_lru_to_fit(
        items, total, 450, 200,
        [](const Item& e) { return e.stamp; },
        [](const Item& e) { return e.bytes; },
        [&](Item& e) { dropped_keys.push_back(e.key); },
        [&]() { ++syncs; });
    if (syncs != 1 || total != 0 || !items.empty() || dropped_keys.size() != 3 ||
        dropped_keys[0] != 2 || dropped_keys[1] != 1 || dropped_keys[2] != 3) {
        std::fprintf(stderr, "FAIL: lru evict order/accounting mismatch\n");
        return 1;
    }
    items = {{10, 128, 1}, {11, 256, 2}, {12, 512, 3}};
    total = 896;
    const size_t n_inv = lggpu::rt::cache::invalidate_entries(
        items, total,
        [](const Item& e) { return e.bytes; },
        [](const Item& e) { return e.key == 11; },
        [](Item&) {});
    if (n_inv != 1 || total != 640 || items.size() != 2) {
        std::fprintf(stderr, "FAIL: invalidate_entries mismatch\n");
        return 1;
    }
    const size_t t_freed = lggpu::rt::cache::trim_lru(
        items, total, 100,
        [](const Item& e) { return e.stamp; },
        [](const Item& e) { return e.bytes; },
        [](Item&) {},
        []() {});
    if (t_freed != 128 || total != 512 || items.size() != 1 || items[0].key != 12) {
        std::fprintf(stderr, "FAIL: trim_lru mismatch\n");
        return 1;
    }
    lggpu::rt::cache::clear_entries(items, total, [](Item&) {});
    if (!items.empty() || total != 0) {
        std::fprintf(stderr, "FAIL: clear_entries mismatch\n");
        return 1;
    }

    // Weight-version registry tests
    int buf[4]{};
    if (lggpu_rt_cache_note_version(&buf[0], 1u) != 0 ||
        lggpu_rt_cache_note_version(&buf[0], 1u) != 0 ||
        lggpu_rt_cache_note_version(&buf[0], 2u) != 1 ||
        lggpu_rt_cache_note_version(&buf[0], 2u) != 0) {
        std::fprintf(stderr, "FAIL: note_version transition mismatch\n");
        return 1;
    }
    lggpu_rt_cache_note_version(&buf[2], 7u);
    lggpu_rt_cache_forget_versions_range(&buf[0], sizeof(int) * 2);
    if (lggpu_rt_cache_note_version(&buf[0], 2u) != 0 ||
        lggpu_rt_cache_note_version(&buf[2], 8u) != 1) {
        std::fprintf(stderr, "FAIL: forget_versions_range mismatch\n");
        return 1;
    }
    lggpu_rt_cache_forget_version(&buf[2]);
    if (lggpu_rt_cache_note_version(&buf[2], 8u) != 0) {
        std::fprintf(stderr, "FAIL: forget_version mismatch\n");
        return 1;
    }
    lggpu_rt_cache_clear_versions();
    if (lggpu_rt_cache_note_version(&buf[0], 99u) != 0) {
        std::fprintf(stderr, "FAIL: clear_versions mismatch\n");
        return 1;
    }

    // BTileF32Cache tests (hit, LRU eviction, invalidate_range, trim)
    {
        ::lggpu::rt::cache::BTileF32Cache<int> fcache;
        int next_h = 1;
        int dropped = 0;
        const float w1[4]{}, w2[4]{};
        int h1 = fcache.get_or_insert(
            w1, 0, 64, 64, 64, 64, 64, false, 40000,
            [&](size_t) { return next_h++; },
            [](int, size_t) {},
            [&](::lggpu::rt::cache::BTileF32Entry<int>&) { ++dropped; },
            []() {});
        int h1_hit = fcache.get_or_insert(
            w1, 0, 64, 64, 64, 64, 64, false, 40000,
            [&](size_t) { return next_h++; },
            [](int, size_t) {},
            [&](::lggpu::rt::cache::BTileF32Entry<int>&) { ++dropped; },
            []() {});
        int h2 = fcache.get_or_insert(
            w2, 0, 64, 64, 64, 64, 64, false, 40000,
            [&](size_t) { return next_h++; },
            [](int, size_t) {},
            [&](::lggpu::rt::cache::BTileF32Entry<int>&) { ++dropped; },
            []() {});
        if (h1 != 1 || h1_hit != 1 || h2 != 2 || fcache.total_bytes != 32768 || dropped != 0) {
            std::fprintf(stderr, "FAIL: BTileF32Cache hit/accounting mismatch\n");
            return 1;
        }
        fcache.invalidate_range(
            reinterpret_cast<uintptr_t>(w1),
            reinterpret_cast<uintptr_t>(w1) + sizeof(w1),
            [&](::lggpu::rt::cache::BTileF32Entry<int>&) { ++dropped; });
        if (dropped != 1 || fcache.total_bytes != 16384 || fcache.entries.size() != 1) {
            std::fprintf(stderr, "FAIL: BTileF32Cache invalidate mismatch\n");
            return 1;
        }
    }

    std::printf("cache_test: PASS\n");
    return 0;
}
