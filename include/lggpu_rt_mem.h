/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_MEM_H
#define LGGPU_RT_MEM_H

/*
 * Per-client allocation accounting for LG200 consumers.
 *
 * The runtime cannot see framework-private allocator state, so it provides the
 * thread-safe accounting state machine and a portable snapshot.  A consumer
 * creates one opaque handle per client, calls on_alloc/on_free at its allocator
 * boundary, and maps the snapshot into its own statistics structures.  The
 * framework glue (c10 DeviceStats, ORT allocator types) stays in the consumer.
 *
 * Counters follow the c10 semantics used by the torch adapter:
 *   allocation/active/segment are counts; allocated_bytes is bytes.
 *   on_alloc increments current/peak/allocated, on_free decrements current and
 *   increments freed.  reset_accumulated clears allocated/freed and the device
 *   counts; reset_peak re-bases peaks on the current values.  reserved_now is
 *   supplied by the caller so the stats lock is never held across a pool lock.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LGGPU_RT_MEM_API __attribute__((visibility("default")))
#else
#define LGGPU_RT_MEM_API
#endif

typedef struct lggpu_rt_mem_stat {
    int64_t current;
    int64_t peak;
    int64_t allocated;
    int64_t freed;
} lggpu_rt_mem_stat;

typedef struct lggpu_rt_mem_stats_view {
    lggpu_rt_mem_stat allocation;
    lggpu_rt_mem_stat active;
    lggpu_rt_mem_stat segment;
    lggpu_rt_mem_stat allocated_bytes;
    int64_t reserved_bytes;
    int64_t reserved_peak;
    int64_t num_device_alloc;
    int64_t num_device_free;
} lggpu_rt_mem_stats_view;

/* Opaque handle; one per client. */
typedef struct lggpu_rt_mem_stats lggpu_rt_mem_stats;

LGGPU_RT_MEM_API lggpu_rt_mem_stats* lggpu_rt_mem_stats_create(void);
LGGPU_RT_MEM_API void lggpu_rt_mem_stats_destroy(lggpu_rt_mem_stats* stats);

/* usable_bytes is the size the allocator hands to the client; device_backed
 * records whether the allocation came from a device BO or from host fallback. */
LGGPU_RT_MEM_API void lggpu_rt_mem_stats_on_alloc(
    lggpu_rt_mem_stats* stats,
    size_t usable_bytes,
    bool device_backed);
LGGPU_RT_MEM_API void lggpu_rt_mem_stats_on_free(
    lggpu_rt_mem_stats* stats,
    size_t usable_bytes,
    bool device_backed);

LGGPU_RT_MEM_API void lggpu_rt_mem_stats_reset_accumulated(lggpu_rt_mem_stats* stats);
LGGPU_RT_MEM_API void lggpu_rt_mem_stats_reset_peak(
    lggpu_rt_mem_stats* stats,
    int64_t reserved_now);

/* Returns 0 and fills *out.  reserved_now is the current reserved byte count
 * (the caller reads it before taking this call); the returned reserved_peak is
 * max(stored peak, reserved_now), matching the torch adapter's previous
 * snapshot semantics.  Returns -EINVAL for a NULL handle or output. */
LGGPU_RT_MEM_API int lggpu_rt_mem_stats_snapshot(
    lggpu_rt_mem_stats* stats,
    int64_t reserved_now,
    lggpu_rt_mem_stats_view* out);

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_RT_MEM_H */
