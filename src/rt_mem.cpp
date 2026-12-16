/* SPDX-License-Identifier: MIT */
#include "lggpu_rt_mem.hpp"

#include <cerrno>
#include <new>

struct lggpu_rt_mem_stats {
    lggpu_rt::MemStats impl;
};

extern "C" {

lggpu_rt_mem_stats* lggpu_rt_mem_stats_create(void) {
    return new (std::nothrow) lggpu_rt_mem_stats();
}

void lggpu_rt_mem_stats_destroy(lggpu_rt_mem_stats* stats) {
    delete stats;
}

void lggpu_rt_mem_stats_on_alloc(
    lggpu_rt_mem_stats* stats,
    size_t usable_bytes,
    bool device_backed) {
    if (stats == nullptr) return;
    stats->impl.on_alloc(usable_bytes, device_backed);
}

void lggpu_rt_mem_stats_on_free(
    lggpu_rt_mem_stats* stats,
    size_t usable_bytes,
    bool device_backed) {
    if (stats == nullptr) return;
    stats->impl.on_free(usable_bytes, device_backed);
}

void lggpu_rt_mem_stats_reset_accumulated(lggpu_rt_mem_stats* stats) {
    if (stats == nullptr) return;
    stats->impl.reset_accumulated();
}

void lggpu_rt_mem_stats_reset_peak(
    lggpu_rt_mem_stats* stats,
    int64_t reserved_now) {
    if (stats == nullptr) return;
    stats->impl.reset_peak(reserved_now);
}

int lggpu_rt_mem_stats_snapshot(
    lggpu_rt_mem_stats* stats,
    int64_t reserved_now,
    lggpu_rt_mem_stats_view* out) {
    if (stats == nullptr || out == nullptr) return -EINVAL;
    stats->impl.snapshot(reserved_now, out);
    return 0;
}

} // extern "C"
