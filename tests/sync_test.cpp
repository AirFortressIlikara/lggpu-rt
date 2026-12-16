/* SPDX-License-Identifier: MIT */
/* Host test for the device / stream / event API.  No device is opened: the
 * stream sync is supplied by a fake callback. */

#include "lggpu_rt_sync.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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

std::atomic<int> g_sync_calls{0};

int good_sync(void) {
    g_sync_calls.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

int failing_sync(void) {
    g_sync_calls.fetch_add(1, std::memory_order_relaxed);
    return -EIO;
}

} // namespace

int main(void) {
    CHECK(lggpu_rt_device_count() == 1, "device_count is 1");
    CHECK(lggpu_rt_get_device() == 0, "get_device is 0");
    CHECK(lggpu_rt_set_device(0) == 0, "set_device(0) succeeds");
    CHECK(lggpu_rt_set_device(1) == -EINVAL, "set_device(1) is rejected");

    lggpu_rt_event* unrecorded = lggpu_rt_event_create();
    CHECK(unrecorded != nullptr, "event_create");
    if (unrecorded != nullptr) {
        g_sync_calls.store(0, std::memory_order_relaxed);
        CHECK(lggpu_rt_event_query(unrecorded) == 1, "unrecorded query is done");
        CHECK(g_sync_calls.load(std::memory_order_relaxed) == 0,
              "unrecorded query does not sync");
        CHECK(lggpu_rt_event_synchronize(unrecorded) == 0,
              "unrecorded synchronize succeeds");
        CHECK(g_sync_calls.load(std::memory_order_relaxed) == 0,
              "unrecorded synchronize does not sync");
    }
    CHECK(lggpu_rt_event_query(nullptr) == 1, "NULL query is done");
    CHECK(lggpu_rt_event_synchronize(nullptr) == 0, "NULL synchronize is a no-op");
    CHECK(lggpu_rt_event_record(nullptr, false) == -EINVAL,
          "NULL record is rejected");
    lggpu_rt_event_destroy(nullptr);

    lggpu_rt_set_sync_callback(&good_sync);

    g_sync_calls.store(0, std::memory_order_relaxed);
    CHECK(lggpu_rt_stream_sync() == 0, "stream_sync succeeds");
    CHECK(g_sync_calls.load(std::memory_order_relaxed) == 1,
          "stream_sync calls the callback");
    CHECK(lggpu_rt_stream_query() == 1, "stream_query reports done");
    CHECK(g_sync_calls.load(std::memory_order_relaxed) == 2,
          "stream_query calls the callback");

    g_sync_calls.store(0, std::memory_order_relaxed);
    CHECK(lggpu_rt_event_record(unrecorded, false) == 0,
          "record without timing");
    CHECK(g_sync_calls.load(std::memory_order_relaxed) == 0,
          "record without timing is cheap");
    CHECK(lggpu_rt_event_query(unrecorded) == 1, "recorded query is done");
    CHECK(g_sync_calls.load(std::memory_order_relaxed) == 1,
          "recorded query syncs");
    CHECK(lggpu_rt_event_synchronize(unrecorded) == 0,
          "recorded synchronize succeeds");
    CHECK(g_sync_calls.load(std::memory_order_relaxed) == 2,
          "recorded synchronize syncs");

    lggpu_rt_event* timed_begin = lggpu_rt_event_create();
    lggpu_rt_event* timed_end = lggpu_rt_event_create();
    CHECK(timed_begin != nullptr && timed_end != nullptr, "timed events");
    if (timed_begin != nullptr && timed_end != nullptr) {
        g_sync_calls.store(0, std::memory_order_relaxed);
        CHECK(lggpu_rt_event_record(timed_begin, true) == 0,
              "timed record (begin)");
        CHECK(g_sync_calls.load(std::memory_order_relaxed) == 1,
              "timed record syncs before stamping");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(lggpu_rt_event_record(timed_end, true) == 0,
              "timed record (end)");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        double elapsed = -1.0;
        CHECK(lggpu_rt_event_elapsed_ms(timed_begin, timed_end, &elapsed) == 0,
              "elapsed_time");
        CHECK(elapsed >= 0.5, "elapsed_time is positive");
        CHECK(lggpu_rt_event_elapsed_ms(timed_begin, unrecorded, &elapsed) ==
                  -EINVAL,
              "elapsed_time needs two recorded timed events");
    }
    lggpu_rt_event_destroy(timed_begin);
    lggpu_rt_event_destroy(timed_end);

    lggpu_rt_event* failed = lggpu_rt_event_create();
    CHECK(failed != nullptr, "failed-path event");
    if (failed != nullptr) {
        lggpu_rt_set_sync_callback(&failing_sync);
        CHECK(lggpu_rt_stream_sync() == -EIO, "sync callback error propagates");
        CHECK(lggpu_rt_event_record(failed, true) == -EIO,
              "timed record propagates sync error");
        CHECK(lggpu_rt_event_query(failed) == 1,
              "failed timed record leaves the event unrecorded");
        CHECK(lggpu_rt_event_synchronize(failed) == 0,
              "unrecorded event synchronize is a no-op");
    }
    lggpu_rt_event_destroy(failed);
    lggpu_rt_event_destroy(unrecorded);

    lggpu_rt_set_sync_callback(&good_sync);
    g_sync_calls.store(0, std::memory_order_relaxed);
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([] {
            for (int i = 0; i < 1000; ++i) (void)lggpu_rt_stream_sync();
        });
    }
    for (auto& t : threads) t.join();
    CHECK(g_sync_calls.load(std::memory_order_relaxed) == 4000,
          "concurrent stream_sync calls the callback every time");

    lggpu_rt_set_sync_callback(nullptr);
    CHECK(lggpu_rt_stream_sync() == 0, "no callback means no-op sync");

    if (g_failures != 0) {
        std::fprintf(stderr, "sync_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("sync_test: PASS\n");
    return 0;
}
