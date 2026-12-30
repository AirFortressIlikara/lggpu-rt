/* SPDX-License-Identifier: MIT */
/* Host test for the output-BO pool.  Uses fake alloc/free callbacks so no
 * device or KCD is opened; real fixed-VA GTT is covered by the board test. */

#include "lggpu_rt_outbo.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, what)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", what, __LINE__);   \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

struct FakeStats {
    std::atomic<int> live{0};
    std::atomic<int> allocs{0};
    std::atomic<int> frees{0};
    std::mutex va_mu;
    std::unordered_set<uint64_t> vas;
};

struct FakeHandle {
    void* cpu;
    uint64_t va;
};

bool fake_alloc(
    void* user_data,
    uint64_t va,
    size_t bytes,
    void** cpu_out,
    uint64_t* va_out,
    void** handle_out) {
    auto* stats = static_cast<FakeStats*>(user_data);
    if (bytes == 0) return false;
    {
        std::lock_guard<std::mutex> lock(stats->va_mu);
        if (!stats->vas.insert(va).second) return false;
    }
    void* cpu = std::malloc(bytes);
    if (cpu == nullptr) {
        std::lock_guard<std::mutex> lock(stats->va_mu);
        stats->vas.erase(va);
        return false;
    }
    auto* handle = new FakeHandle{cpu, va};
    stats->live.fetch_add(1, std::memory_order_relaxed);
    stats->allocs.fetch_add(1, std::memory_order_relaxed);
    *cpu_out = cpu;
    *va_out = va;
    *handle_out = handle;
    return true;
}

void fake_free(void* user_data, void* handle) {
    auto* stats = static_cast<FakeStats*>(user_data);
    auto* h = static_cast<FakeHandle*>(handle);
    if (h == nullptr) return;
    std::free(h->cpu);
    {
        std::lock_guard<std::mutex> lock(stats->va_mu);
        stats->vas.erase(h->va);
    }
    delete h;
    stats->live.fetch_sub(1, std::memory_order_relaxed);
    stats->frees.fetch_add(1, std::memory_order_relaxed);
}

lggpu_rt_outbo_ops make_ops(FakeStats* stats) {
    return lggpu_rt_outbo_ops{stats, &fake_alloc, &fake_free};
}

lggpu_rt_outbo_pool* make_pool(
    uint64_t base,
    uint64_t end,
    uint64_t align,
    size_t max_bytes,
    FakeStats* stats) {
    lggpu_rt_outbo_config cfg{base, end, align, max_bytes};
    lggpu_rt_outbo_ops ops = make_ops(stats);
    return lggpu_rt_outbo_pool_create(&cfg, &ops);
}

} // namespace

int main(void) {
    FakeStats stats;
    const lggpu_rt_outbo_config base_cfg{0x100000000ull, 0x104000000ull, 0, 0};
    const lggpu_rt_outbo_ops good_ops = make_ops(&stats);
    CHECK(lggpu_rt_outbo_pool_create(nullptr, &good_ops) == nullptr,
          "NULL config");
    CHECK(lggpu_rt_outbo_pool_create(&base_cfg, nullptr) == nullptr,
          "NULL ops");

    lggpu_rt_outbo_config bad = base_cfg;
    bad.va_base = 0;
    CHECK(lggpu_rt_outbo_pool_create(&bad, &good_ops) == nullptr,
          "zero base");
    bad = base_cfg;
    bad.va_end = bad.va_base;
    CHECK(lggpu_rt_outbo_pool_create(&bad, &good_ops) == nullptr,
          "empty window");
    bad = base_cfg;
    bad.va_end = 0x1000000001ull;
    CHECK(lggpu_rt_outbo_pool_create(&bad, &good_ops) == nullptr,
          "window past 64 GiB");
    bad = base_cfg;
    bad.va_align = 0x3000;
    CHECK(lggpu_rt_outbo_pool_create(&bad, &good_ops) == nullptr,
          "align below 64 KiB");
    bad = base_cfg;
    bad.va_align = 0x4000;
    CHECK(lggpu_rt_outbo_pool_create(&bad, &good_ops) == nullptr,
          "align 16 KiB below 64 KiB");
    bad = base_cfg;
    bad.va_align = 3ull << 20;
    CHECK(lggpu_rt_outbo_pool_create(&bad, &good_ops) == nullptr,
          "non-power-of-two align");
    bad = base_cfg;
    bad.va_base = 0x100000001ull;
    CHECK(lggpu_rt_outbo_pool_create(&bad, &good_ops) == nullptr,
          "unaligned base");
    lggpu_rt_outbo_ops bad_ops = good_ops;
    bad_ops.alloc = nullptr;
    CHECK(lggpu_rt_outbo_pool_create(&base_cfg, &bad_ops) == nullptr,
          "missing alloc callback");
    bad_ops = good_ops;
    bad_ops.free_bo = nullptr;
    CHECK(lggpu_rt_outbo_pool_create(&base_cfg, &bad_ops) == nullptr,
          "missing free callback");

    lggpu_rt_outbo_pool* pool =
        make_pool(0x100000000ull, 0x104000000ull, 0, 4 << 20, &stats);
    CHECK(pool != nullptr, "create pool");
    if (pool == nullptr) return 1;

    void* cpu1 = nullptr;
    uint64_t va1 = 0;
    CHECK(lggpu_rt_outbo_alloc(pool, 1 << 20, &cpu1, &va1), "alloc 1 MiB");
    CHECK(cpu1 != nullptr && va1 == 0x100000000ull, "1 MiB base/va");
    uint64_t looked_up = 0;
    CHECK(lggpu_rt_outbo_lookup(pool, cpu1, &looked_up) && looked_up == va1,
          "lookup live BO");
    int unrelated = 0;
    CHECK(!lggpu_rt_outbo_lookup(pool, &unrelated, &looked_up),
          "lookup unknown pointer");

    void* cpu2 = nullptr;
    uint64_t va2 = 0;
    CHECK(lggpu_rt_outbo_alloc(pool, 2 << 20, &cpu2, &va2), "alloc 2 MiB");
    CHECK(cpu2 != nullptr && cpu2 != cpu1 && va2 == va1 + (2ull << 20),
          "2 MiB stride");
    CHECK(!lggpu_rt_outbo_alloc(pool, 5 << 20, &cpu2, &va2),
          "max_bytes rejects 5 MiB");

    CHECK(lggpu_rt_outbo_alloc(pool, 0, &cpu2, &va2) == false,
          "zero allocation");

    lggpu_rt_outbo_free(pool, cpu1);
    void* cpu3 = nullptr;
    uint64_t va3 = 0;
    CHECK(lggpu_rt_outbo_alloc(pool, 1 << 20, &cpu3, &va3),
          "reuse 1 MiB");
    CHECK(cpu3 == cpu1 && va3 == va1, "reuse returns same BO");

    lggpu_rt_outbo_free(pool, cpu2);
    lggpu_rt_outbo_free(pool, cpu3);
    lggpu_rt_outbo_free(pool, nullptr);
    lggpu_rt_outbo_free(pool, &unrelated);
    lggpu_rt_outbo_pool_destroy(pool);
    CHECK(stats.live.load() == 0, "destroy frees all BOs");

    FakeStats exhaust_stats;
    lggpu_rt_outbo_pool* small =
        make_pool(0x200000000ull, 0x200400000ull, 0, 2 << 20, &exhaust_stats);
    CHECK(small != nullptr, "create small pool");
    if (small != nullptr) {
        void* a = nullptr;
        void* b = nullptr;
        void* c = nullptr;
        uint64_t va = 0;
        CHECK(lggpu_rt_outbo_alloc(small, 2 << 20, &a, &va), "fill slot 0");
        CHECK(lggpu_rt_outbo_alloc(small, 2 << 20, &b, &va), "fill slot 1");
        CHECK(!lggpu_rt_outbo_alloc(small, 2 << 20, &c, &va),
              "window exhausted");
        lggpu_rt_outbo_free(small, a);
        CHECK(lggpu_rt_outbo_alloc(small, 2 << 20, &c, &va),
              "reuse after exhaustion");
        lggpu_rt_outbo_pool_destroy(small);
        CHECK(exhaust_stats.live.load() == 0, "small destroy frees BOs");
    }

    FakeStats concurrent_stats;
    lggpu_rt_outbo_pool* concurrent =
        make_pool(0x300000000ull, 0x304000000ull, 0, 4 << 20, &concurrent_stats);
    CHECK(concurrent != nullptr, "create concurrent pool");
    if (concurrent != nullptr) {
        std::atomic<int> failures{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([concurrent, &failures] {
                for (int i = 0; i < 200; ++i) {
                    void* cpu = nullptr;
                    uint64_t va = 0;
                    if (!lggpu_rt_outbo_alloc(concurrent, 1 << 20, &cpu, &va)) {
                        failures.fetch_add(1);
                        continue;
                    }
                    uint64_t thread_va = 0;
                    if (!lggpu_rt_outbo_lookup(concurrent, cpu, &thread_va) ||
                        thread_va != va) {
                        failures.fetch_add(1);
                    }
                    lggpu_rt_outbo_free(concurrent, cpu);
                }
            });
        }
        for (auto& thread : threads) thread.join();
        CHECK(failures.load() == 0, "concurrent alloc/lookup/free");
        lggpu_rt_outbo_pool_destroy(concurrent);
        CHECK(concurrent_stats.live.load() == 0, "concurrent destroy frees BOs");
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "outbo_pool_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("outbo_pool_test: PASS\n");
    return 0;
}
