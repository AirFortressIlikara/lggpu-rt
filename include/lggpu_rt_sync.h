/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_SYNC_H
#define LGGPU_RT_SYNC_H

/*
 * Device, stream and event primitives for the single LG200 device.
 *
 * The hardware has one device, one queue/stream and no device timestamp.
 * A stream query/synchronize therefore drains the queue and reports done; an
 * event is a host-side marker whose optional timestamp is taken after a drain.
 *
 * Consumers that keep private deferred work (torch's deferred elementwise
 * bitmaps, for example) install a sync callback.  The stream and event
 * operations call it in addition to the runtime queue's own sync.  lggpu-rt
 * installs a callback that calls lggpu_rt_sync() during lggpu_rt_init();
 * another consumer may replace it with one that drains its own work first.
 */

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LGGPU_RT_SYNC_API __attribute__((visibility("default")))
#else
#define LGGPU_RT_SYNC_API
#endif

/* The LG200 exposes exactly one device (index 0). */
LGGPU_RT_SYNC_API int lggpu_rt_device_count(void);
LGGPU_RT_SYNC_API int lggpu_rt_get_device(void);
LGGPU_RT_SYNC_API int lggpu_rt_set_device(int device);

/* Drain the runtime queue and any consumer-private work.  NULL restores the
 * no-callback state.  Returns 0 on success. */
typedef int (*lggpu_rt_sync_callback)(void);
LGGPU_RT_SYNC_API void lggpu_rt_set_sync_callback(lggpu_rt_sync_callback callback);

/* One default stream.  query drains and returns 1 on success; sync returns 0
 * on success.  Both return a negative errno when the sync callback fails. */
LGGPU_RT_SYNC_API int lggpu_rt_stream_sync(void);
LGGPU_RT_SYNC_API int lggpu_rt_stream_query(void);

typedef struct lggpu_rt_event lggpu_rt_event;

/* Events are host-side markers.  record(timing=false) only records;
 * record(timing=true) drains first and stamps the host clock.  query and
 * synchronize drain for a recorded event (query returns 1), and are no-ops
 * for a NULL or unrecorded event.  elapsed_ms needs two recorded, timed
 * events.  Destroying an event never drains. */
LGGPU_RT_SYNC_API lggpu_rt_event* lggpu_rt_event_create(void);
LGGPU_RT_SYNC_API void lggpu_rt_event_destroy(lggpu_rt_event* event);
LGGPU_RT_SYNC_API int lggpu_rt_event_record(lggpu_rt_event* event, bool timing);
LGGPU_RT_SYNC_API int lggpu_rt_event_query(const lggpu_rt_event* event);
LGGPU_RT_SYNC_API int lggpu_rt_event_synchronize(const lggpu_rt_event* event);
LGGPU_RT_SYNC_API int lggpu_rt_event_elapsed_ms(
    const lggpu_rt_event* begin,
    const lggpu_rt_event* end,
    double* out_ms);

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_RT_SYNC_H */
