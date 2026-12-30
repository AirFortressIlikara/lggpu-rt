/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_SYNC_HPP
#define LGGPU_RT_SYNC_HPP

/*
 * Shared C++ FIFO multi-slot async ring tracker & RAII guard for LG200.
 *
 * Parameterised on an Ops policy so both lggpu-rt (lggpu_rt_* transport API)
 * and framework backends compiling KCD directly (PyTorch/ORT via
 * lggpu_kcd_launch_*) enforce identical slot arming, FIFO retirement ordering
 * on destruction/drain, and slot-0 restoration.
 *
 * Ops contract:
 *   static bool acquire();
 *   static void release();
 *   static void set_slot(unsigned slot);
 *   static bool wait_slot(unsigned slot);
 *   template <class LaunchArg> static bool submit(const LaunchArg* arg);
 */

#include <cstddef>

namespace lggpu {
namespace rt {
namespace sync {

inline constexpr size_t kDefaultRingSlots = 8u;

template <size_t Slots = kDefaultRingSlots>
struct AsyncSlotTrackerT {
    static_assert(Slots > 0u, "AsyncSlotTrackerT requires at least 1 slot");

    bool armed[Slots] = {};
    unsigned fifo[Slots] = {};
    unsigned head = 0u;
    unsigned count = 0u;

    bool is_armed(unsigned slot) const {
        return slot < Slots && armed[slot];
    }

    bool mark_armed(unsigned slot) {
        if (slot >= Slots || armed[slot] || count >= Slots) {
            return false;
        }
        armed[slot] = true;
        fifo[(head + count) % Slots] = slot;
        ++count;
        return true;
    }

    void mark_disarmed(unsigned slot) {
        if (slot >= Slots || !armed[slot]) return;
        armed[slot] = false;
        while (count > 0u && !armed[fifo[head]]) {
            head = (head + 1u) % Slots;
            --count;
        }
    }

    bool pop_oldest_armed(unsigned* out_slot) {
        while (count > 0u) {
            const unsigned s = fifo[head];
            head = (head + 1u) % Slots;
            --count;
            if (armed[s]) {
                armed[s] = false;
                if (out_slot) *out_slot = s;
                return true;
            }
        }
        return false;
    }

    bool peek_oldest_armed(unsigned* out_slot) const {
        for (unsigned i = 0u; i < count; ++i) {
            const unsigned s = fifo[(head + i) % Slots];
            if (armed[s]) {
                if (out_slot) *out_slot = s;
                return true;
            }
        }
        return false;
    }

    size_t active_count() const {
        size_t n = 0u;
        for (size_t i = 0u; i < Slots; ++i) {
            if (armed[i]) ++n;
        }
        return n;
    }

    void reset() {
        for (size_t i = 0u; i < Slots; ++i) {
            armed[i] = false;
            fifo[i] = 0u;
        }
        head = 0u;
        count = 0u;
    }
};

using AsyncSlotTracker = AsyncSlotTrackerT<kDefaultRingSlots>;

template <class Ops, size_t Slots = kDefaultRingSlots>
class AsyncRingGuardT {
public:
    AsyncRingGuardT() = default;
    AsyncRingGuardT(const AsyncRingGuardT&) = delete;
    AsyncRingGuardT& operator=(const AsyncRingGuardT&) = delete;

    ~AsyncRingGuardT() {
        release();
    }

    bool acquire() {
        if (held_) return true;
        if (!Ops::acquire()) return false;
        held_ = true;
        return true;
    }

    bool held() const {
        return held_;
    }

    bool is_armed(unsigned slot) const {
        return tracker_.is_armed(slot % Slots);
    }

    bool track_armed(unsigned slot) {
        return tracker_.mark_armed(slot % Slots);
    }

    bool wait_slot(unsigned slot) {
        const unsigned s = slot % Slots;
        if (!tracker_.is_armed(s)) return true;
        if (!Ops::wait_slot(s)) return false;
        tracker_.mark_disarmed(s);
        return true;
    }

    template <class LaunchArg>
    bool submit_slot(unsigned slot, const LaunchArg* arg) {
        const unsigned s = slot % Slots;
        if (!held_ || !arg) return false;
        if (!tracker_.mark_armed(s)) return false;
        Ops::set_slot(s);
        if (!Ops::submit(arg)) {
            tracker_.mark_disarmed(s);
            return false;
        }
        return true;
    }

    bool pop_oldest_armed(unsigned* out_slot) {
        return tracker_.pop_oldest_armed(out_slot);
    }

    bool peek_oldest_armed(unsigned* out_slot) const {
        return tracker_.peek_oldest_armed(out_slot);
    }

    void mark_disarmed(unsigned slot) {
        tracker_.mark_disarmed(slot % Slots);
    }

    bool wait_all() {
        bool ok = true;
        unsigned s = 0u;
        while (tracker_.peek_oldest_armed(&s)) {
            if (!held_ || !Ops::wait_slot(s)) {
                ok = false;
                break;
            }
            tracker_.mark_disarmed(s);
        }
        return ok;
    }

    void release() {
        (void)wait_all();
        if (held_) {
            Ops::set_slot(0u);
            Ops::release();
            held_ = false;
        }
    }

private:
    AsyncSlotTrackerT<Slots> tracker_;
    bool held_ = false;
};

} // namespace sync
} // namespace rt
} // namespace lggpu

#endif /* LGGPU_RT_SYNC_HPP */
