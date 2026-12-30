/* SPDX-License-Identifier: MIT */
/* Host test for the device / stream / event API.  No device is opened: the
 * stream sync is supplied by a fake callback. */

#include "lggpu_rt_sync.h"
#include "lggpu_rt_sync.hpp"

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

struct FakeRingLog {
    int acquires = 0;
    int releases = 0;
    unsigned cur_slot = 99u;
    std::vector<unsigned> submitted;
    std::vector<unsigned> waited;
    void reset() {
        acquires = 0;
        releases = 0;
        cur_slot = 99u;
        submitted.clear();
        waited.clear();
    }
};

FakeRingLog g_fake_ring;
bool g_fail_ring_wait = false;
bool g_fail_ring_submit = false;

struct FakeRingOps {
    static bool acquire() {
        ++g_fake_ring.acquires;
        return true;
    }
    static void release() {
        ++g_fake_ring.releases;
    }
    static void set_slot(unsigned slot) {
        g_fake_ring.cur_slot = slot;
    }
    static bool wait_slot(unsigned slot) {
        g_fake_ring.waited.push_back(slot);
        return !g_fail_ring_wait;
    }
    static bool submit(const int* arg) {
        if (!arg || g_fail_ring_submit) return false;
        g_fake_ring.submitted.push_back(g_fake_ring.cur_slot);
        return true;
    }
};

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

    g_fake_ring.reset();
    {
        ::lggpu::rt::sync::AsyncRingGuardT<FakeRingOps> ring;
        CHECK(!ring.held(), "ring starts unheld");
        CHECK(ring.acquire(), "ring acquire");
        CHECK(ring.held(), "ring is held");
        int arg = 1;
        CHECK(ring.submit_slot(2u, &arg), "submit slot 2");
        CHECK(ring.submit_slot(5u, &arg), "submit slot 5");
        CHECK(ring.submit_slot(1u, &arg), "submit slot 1");
        CHECK(!ring.submit_slot(5u, &arg), "double arm slot 5 rejected");
        CHECK(ring.is_armed(2u) && ring.is_armed(5u) && ring.is_armed(1u), "armed tracking");
        CHECK(ring.wait_slot(5u), "explicit wait slot 5");
        CHECK(!ring.is_armed(5u), "slot 5 disarmed");
        CHECK(ring.wait_slot(5u), "re-wait slot 5 is no-op");
    }
    CHECK(g_fake_ring.acquires == 1 && g_fake_ring.releases == 1, "balanced acquire/release");
    CHECK(g_fake_ring.cur_slot == 0u, "slot restored to 0 on exit");
    CHECK(g_fake_ring.waited.size() == 3u &&
              g_fake_ring.waited[0] == 5u &&
              g_fake_ring.waited[1] == 2u &&
              g_fake_ring.waited[2] == 1u,
          "FIFO wait order on destruction");

    g_fake_ring.reset();
    {
        ::lggpu::rt::sync::AsyncRingGuardT<FakeRingOps> ring;
        CHECK(ring.acquire(), "failure-path ring acquire");
        int arg = 1;
        CHECK(ring.submit_slot(3u, &arg), "submit slot 3");
        g_fail_ring_wait = true;
        CHECK(!ring.wait_slot(3u), "wait failure is reported");
        CHECK(ring.is_armed(3u), "wait failure keeps the slot armed");
        g_fail_ring_wait = false;
        CHECK(ring.wait_slot(3u), "retry wait succeeds");
        CHECK(!ring.is_armed(3u), "slot disarmed only after wait succeeds");
        g_fail_ring_submit = true;
        CHECK(!ring.submit_slot(4u, &arg), "submit failure is reported");
        CHECK(!ring.is_armed(4u), "failed submit leaves the slot unarmed");
        g_fail_ring_submit = false;
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "sync_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("sync_test: PASS\n");
    return 0;
}
