/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_MEM_HPP
#define LGGPU_RT_MEM_HPP

/*
 * C++ hot-path form of the per-client memory accounting.
 *
 * The C API in lggpu_rt_mem.h is the ABI for C consumers.  C++ consumers that
 * call on_alloc/on_free on every allocation (torch's allocator) use this header
 * instead, so the state machine is inlined into their translation unit and the
 * hot path does not pay a cross-TU function call.  The C API implementation
 * (rt_mem.cpp) wraps the same class, so the two forms stay one implementation.
 */

#include "lggpu_rt_mem.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace lggpu_rt {

class MemStats {
 public:
  void on_alloc(size_t usable_bytes, bool device_backed) {
    std::lock_guard<std::mutex> lock(mu_);
    const int64_t bytes = static_cast<int64_t>(usable_bytes);
    stat_increase(allocation_, 1);
    stat_increase(active_, 1);
    stat_increase(allocated_bytes_, bytes);
    if (device_backed) {
      stat_increase(segment_, 1);
      ++num_device_alloc_;
    }
  }

  void on_free(size_t usable_bytes, bool device_backed) {
    std::lock_guard<std::mutex> lock(mu_);
    const int64_t bytes = static_cast<int64_t>(usable_bytes);
    stat_decrease(allocation_, 1);
    stat_decrease(active_, 1);
    stat_decrease(allocated_bytes_, bytes);
    if (device_backed) {
      stat_decrease(segment_, 1);
      ++num_device_free_;
    }
  }

  void reset_accumulated() {
    std::lock_guard<std::mutex> lock(mu_);
    allocation_.allocated = 0;
    allocation_.freed = 0;
    active_.allocated = 0;
    active_.freed = 0;
    segment_.allocated = 0;
    segment_.freed = 0;
    allocated_bytes_.allocated = 0;
    allocated_bytes_.freed = 0;
    num_device_alloc_ = 0;
    num_device_free_ = 0;
  }

  void reset_peak(int64_t reserved_now) {
    std::lock_guard<std::mutex> lock(mu_);
    allocation_.peak = allocation_.current;
    active_.peak = active_.current;
    segment_.peak = segment_.current;
    allocated_bytes_.peak = allocated_bytes_.current;
    reserved_peak_ = reserved_now;
  }

  void snapshot(int64_t reserved_now, lggpu_rt_mem_stats_view* out) const {
    std::lock_guard<std::mutex> lock(mu_);
    out->allocation = allocation_;
    out->active = active_;
    out->segment = segment_;
    out->allocated_bytes = allocated_bytes_;
    out->reserved_bytes = reserved_now;
    out->reserved_peak = std::max(reserved_peak_, reserved_now);
    reserved_peak_ = out->reserved_peak;
    out->num_device_alloc = num_device_alloc_;
    out->num_device_free = num_device_free_;
  }

 private:
  static void stat_increase(lggpu_rt_mem_stat& stat, int64_t amount) {
    stat.current += amount;
    stat.peak = std::max(stat.peak, stat.current);
    stat.allocated += amount;
  }

  static void stat_decrease(lggpu_rt_mem_stat& stat, int64_t amount) {
    assert(stat.current >= amount);
    stat.current -= amount;
    stat.freed += amount;
  }

  mutable std::mutex mu_;
  lggpu_rt_mem_stat allocation_{};
  lggpu_rt_mem_stat active_{};
  lggpu_rt_mem_stat segment_{};
  lggpu_rt_mem_stat allocated_bytes_{};
  mutable int64_t reserved_peak_ = 0;
  int64_t num_device_alloc_ = 0;
  int64_t num_device_free_ = 0;
};

} // namespace lggpu_rt

#endif /* LGGPU_RT_MEM_HPP */
