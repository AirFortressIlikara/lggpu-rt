/* SPDX-License-Identifier: MIT */
/* Host test for the per-client memory accounting API.  No device is opened. */

#include "lggpu_rt_mem.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <thread>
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

#define CHECK_STAT(s, c, p, a, f, what)                                     \
    do {                                                                    \
        CHECK((s).current == (c), what " current");                         \
        CHECK((s).peak == (p), what " peak");                               \
        CHECK((s).allocated == (a), what " allocated");                     \
        CHECK((s).freed == (f), what " freed");                             \
    } while (0)

} // namespace

int main(void) {
    lggpu_rt_mem_stats* stats = lggpu_rt_mem_stats_create();
    CHECK(stats != nullptr, "create");
    if (stats == nullptr) return 1;

    lggpu_rt_mem_stats_view view{};
    CHECK(lggpu_rt_mem_stats_snapshot(stats, 4096, &view) == 0, "snapshot empty");
    CHECK_STAT(view.allocation, 0, 0, 0, 0, "empty allocation");
    CHECK_STAT(view.active, 0, 0, 0, 0, "empty active");
    CHECK_STAT(view.segment, 0, 0, 0, 0, "empty segment");
    CHECK_STAT(view.allocated_bytes, 0, 0, 0, 0, "empty bytes");
    CHECK(view.reserved_bytes == 4096, "empty reserved current");
    CHECK(view.reserved_peak == 4096, "empty reserved peak");
    CHECK(view.num_device_alloc == 0 && view.num_device_free == 0,
          "empty device counts");

    lggpu_rt_mem_stats_on_alloc(stats, 100, true);
    CHECK(lggpu_rt_mem_stats_snapshot(stats, 4096, &view) == 0, "device snapshot");
    CHECK_STAT(view.allocation, 1, 1, 1, 0, "device allocation");
    CHECK_STAT(view.active, 1, 1, 1, 0, "device active");
    CHECK_STAT(view.segment, 1, 1, 1, 0, "device segment");
    CHECK_STAT(view.allocated_bytes, 100, 100, 100, 0, "device bytes");
    CHECK(view.reserved_bytes == 4096 && view.reserved_peak == 4096,
          "device reserved");
    CHECK(view.num_device_alloc == 1 && view.num_device_free == 0,
          "device alloc count");

    lggpu_rt_mem_stats_on_alloc(stats, 50, false);
    CHECK(lggpu_rt_mem_stats_snapshot(stats, 4096, &view) == 0, "mixed snapshot");
    CHECK_STAT(view.allocation, 2, 2, 2, 0, "mixed allocation");
    CHECK_STAT(view.segment, 1, 1, 1, 0, "mixed segment");
    CHECK_STAT(view.allocated_bytes, 150, 150, 150, 0, "mixed bytes");
    CHECK(view.num_device_alloc == 1, "mixed device alloc count");

    lggpu_rt_mem_stats_on_free(stats, 100, true);
    CHECK(lggpu_rt_mem_stats_snapshot(stats, 4096, &view) == 0, "free snapshot");
    CHECK_STAT(view.allocation, 1, 2, 2, 1, "free allocation");
    CHECK_STAT(view.active, 1, 2, 2, 1, "free active");
    CHECK_STAT(view.segment, 0, 1, 1, 1, "free segment");
    CHECK_STAT(view.allocated_bytes, 50, 150, 150, 100, "free bytes");
    CHECK(view.num_device_alloc == 1 && view.num_device_free == 1,
          "free device counts");

    lggpu_rt_mem_stats_reset_peak(stats, 1024);
    CHECK(lggpu_rt_mem_stats_snapshot(stats, 1024, &view) == 0, "peak snapshot");
    CHECK_STAT(view.allocation, 1, 1, 2, 1, "peak allocation");
    CHECK_STAT(view.segment, 0, 0, 1, 1, "peak segment");
    CHECK_STAT(view.allocated_bytes, 50, 50, 150, 100, "peak bytes");
    CHECK(view.reserved_bytes == 1024 && view.reserved_peak == 1024,
          "peak reserved");

    CHECK(lggpu_rt_mem_stats_snapshot(stats, 2048, &view) == 0, "reserved high");
    CHECK(view.reserved_bytes == 2048 && view.reserved_peak == 2048,
          "reserved high values");
    CHECK(lggpu_rt_mem_stats_snapshot(stats, 512, &view) == 0, "reserved low");
    CHECK(view.reserved_bytes == 512 && view.reserved_peak == 2048,
          "reserved low keeps peak");

    lggpu_rt_mem_stats_reset_accumulated(stats);
    CHECK(lggpu_rt_mem_stats_snapshot(stats, 512, &view) == 0, "accum snapshot");
    CHECK_STAT(view.allocation, 1, 1, 0, 0, "accum allocation");
    CHECK_STAT(view.active, 1, 1, 0, 0, "accum active");
    CHECK_STAT(view.segment, 0, 0, 0, 0, "accum segment");
    CHECK_STAT(view.allocated_bytes, 50, 50, 0, 0, "accum bytes");
    CHECK(view.reserved_bytes == 512 && view.reserved_peak == 2048,
          "accum reserved");
    CHECK(view.num_device_alloc == 0 && view.num_device_free == 0,
          "accum device counts");

    lggpu_rt_mem_stats_on_free(stats, 50, false);
    CHECK(lggpu_rt_mem_stats_snapshot(stats, 512, &view) == 0, "final snapshot");
    CHECK_STAT(view.allocation, 0, 1, 0, 1, "final allocation");
    CHECK_STAT(view.active, 0, 1, 0, 1, "final active");
    CHECK_STAT(view.segment, 0, 0, 0, 0, "final segment");
    CHECK_STAT(view.allocated_bytes, 0, 50, 0, 50, "final bytes");
    lggpu_rt_mem_stats_destroy(stats);

    CHECK(lggpu_rt_mem_stats_snapshot(nullptr, 0, &view) == -EINVAL,
          "NULL handle snapshot");
    lggpu_rt_mem_stats_on_alloc(nullptr, 1, true);
    lggpu_rt_mem_stats_on_free(nullptr, 1, true);
    lggpu_rt_mem_stats_reset_accumulated(nullptr);
    lggpu_rt_mem_stats_reset_peak(nullptr, 0);
    lggpu_rt_mem_stats_destroy(nullptr);
    stats = lggpu_rt_mem_stats_create();
    CHECK(stats != nullptr, "recreate");
    if (stats != nullptr) {
        CHECK(lggpu_rt_mem_stats_snapshot(stats, 0, nullptr) == -EINVAL,
              "NULL output snapshot");
        lggpu_rt_mem_stats_destroy(stats);
    }

    lggpu_rt_mem_stats* concurrent = lggpu_rt_mem_stats_create();
    CHECK(concurrent != nullptr, "concurrent create");
    if (concurrent != nullptr) {
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([concurrent] {
                for (int i = 0; i < 1000; ++i) {
                    lggpu_rt_mem_stats_on_alloc(concurrent, 16, true);
                    lggpu_rt_mem_stats_on_free(concurrent, 16, true);
                }
            });
        }
        for (auto& t : threads) t.join();
        CHECK(lggpu_rt_mem_stats_snapshot(concurrent, 0, &view) == 0,
              "concurrent snapshot");
        CHECK_STAT(view.allocation, 0, view.allocation.peak, 4000, 4000,
                   "concurrent allocation");
        CHECK_STAT(view.active, 0, view.active.peak, 4000, 4000,
                   "concurrent active");
        CHECK_STAT(view.segment, 0, view.segment.peak, 4000, 4000,
                   "concurrent segment");
        CHECK_STAT(view.allocated_bytes, 0, view.allocated_bytes.peak, 64000,
                   64000, "concurrent bytes");
        CHECK(view.num_device_alloc == 4000 && view.num_device_free == 4000,
              "concurrent device counts");
        lggpu_rt_mem_stats_destroy(concurrent);
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "mem_stats_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("mem_stats_test: PASS\n");
    return 0;
}
