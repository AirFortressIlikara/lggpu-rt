/* SPDX-License-Identifier: MIT */
#include "lggpu_rt_sync.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <new>

struct lggpu_rt_event {
    bool recorded = false;
    bool timed = false;
    std::chrono::steady_clock::time_point stamp{};
};

namespace {

std::atomic<lggpu_rt_sync_callback> g_sync_callback{nullptr};

int sync_stream_impl(void) {
    const lggpu_rt_sync_callback callback =
        g_sync_callback.load(std::memory_order_acquire);
    if (callback == nullptr) return 0;
    return callback();
}

} // namespace

extern "C" {

int lggpu_rt_device_count(void) {
    return 1;
}

int lggpu_rt_get_device(void) {
    return 0;
}

int lggpu_rt_set_device(int device) {
    return device == 0 ? 0 : -EINVAL;
}

void lggpu_rt_set_sync_callback(lggpu_rt_sync_callback callback) {
    g_sync_callback.store(callback, std::memory_order_release);
}

int lggpu_rt_stream_sync(void) {
    return sync_stream_impl();
}

int lggpu_rt_stream_query(void) {
    const int rc = sync_stream_impl();
    return rc < 0 ? rc : 1;
}

lggpu_rt_event* lggpu_rt_event_create(void) {
    return new (std::nothrow) lggpu_rt_event();
}

void lggpu_rt_event_destroy(lggpu_rt_event* event) {
    delete event;
}

int lggpu_rt_event_record(lggpu_rt_event* event, bool timing) {
    if (event == nullptr) return -EINVAL;
    if (timing) {
        const int rc = sync_stream_impl();
        if (rc < 0) return rc;
    }
    event->recorded = true;
    event->timed = timing;
    if (timing) event->stamp = std::chrono::steady_clock::now();
    return 0;
}

int lggpu_rt_event_query(const lggpu_rt_event* event) {
    if (event == nullptr || !event->recorded) return 1;
    const int rc = sync_stream_impl();
    return rc < 0 ? rc : 1;
}

int lggpu_rt_event_synchronize(const lggpu_rt_event* event) {
    if (event == nullptr || !event->recorded) return 0;
    return sync_stream_impl();
}

int lggpu_rt_event_elapsed_ms(
    const lggpu_rt_event* begin,
    const lggpu_rt_event* end,
    double* out_ms) {
    if (begin == nullptr || end == nullptr || out_ms == nullptr) return -EINVAL;
    if (!begin->recorded || !end->recorded || !begin->timed || !end->timed) {
        return -EINVAL;
    }
    *out_ms = std::chrono::duration<double, std::milli>(
                  end->stamp - begin->stamp)
                  .count();
    return 0;
}

/* Internal: used by rt_core.cpp to make the runtime's own transport sync the
 * default.  A callback installed before lggpu_rt_init() wins. */
void lggpu_rt_sync_install_default(lggpu_rt_sync_callback callback);
void lggpu_rt_sync_install_default(lggpu_rt_sync_callback callback) {
    if (callback == nullptr) return;
    lggpu_rt_sync_callback expected = nullptr;
    g_sync_callback.compare_exchange_strong(
        expected, callback, std::memory_order_acq_rel);
}

} // extern "C"
