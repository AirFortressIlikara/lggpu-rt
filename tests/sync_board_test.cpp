/* SPDX-License-Identifier: MIT */
/* Board smoke test for the runtime's default stream sync and events.  The
 * host test uses a fake callback; this one exercises lggpu_rt_init()'s
 * installed callback and the real KCD queue. */

#include "lggpu_rt.h"
#include "lggpu_rt_sync.h"

#include <chrono>
#include <cstdio>
#include <thread>

int main(void) {
    if (lggpu_rt_init() != 0) {
        std::fprintf(stderr, "lggpu_rt_init failed\n");
        return 1;
    }
    if (lggpu_rt_device_count() != 1 || lggpu_rt_get_device() != 0 ||
        lggpu_rt_set_device(0) != 0) {
        std::fprintf(stderr, "device primitives failed\n");
        return 1;
    }
    if (lggpu_rt_stream_sync() != 0 || lggpu_rt_stream_query() != 1) {
        std::fprintf(stderr, "stream sync/query failed\n");
        return 1;
    }

    lggpu_rt_event* begin = lggpu_rt_event_create();
    lggpu_rt_event* end = lggpu_rt_event_create();
    if (begin == nullptr || end == nullptr) {
        std::fprintf(stderr, "event_create failed\n");
        return 1;
    }
    int rc = lggpu_rt_event_record(begin, true);
    if (rc != 0) {
        std::fprintf(stderr, "event_record(begin) failed: %d\n", rc);
        return 1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    rc = lggpu_rt_event_record(end, true);
    if (rc != 0) {
        std::fprintf(stderr, "event_record(end) failed: %d\n", rc);
        return 1;
    }
    double ms = -1.0;
    rc = lggpu_rt_event_elapsed_ms(begin, end, &ms);
    if (rc != 0 || ms < 0.5) {
        std::fprintf(stderr, "elapsed_ms failed: rc=%d ms=%.3f\n", rc, ms);
        return 1;
    }
    if (lggpu_rt_event_query(begin) != 1 ||
        lggpu_rt_event_synchronize(end) != 0) {
        std::fprintf(stderr, "event query/synchronize failed\n");
        return 1;
    }
    lggpu_rt_event_destroy(begin);
    lggpu_rt_event_destroy(end);
    std::printf("sync_board_test: PASS (elapsed %.3f ms)\n", ms);
    return 0;
}
