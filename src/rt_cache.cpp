/* SPDX-License-Identifier: MIT */
#include "lggpu_rt_cache.h"

#include <mutex>
#include <utility>
#include <vector>

namespace {

std::mutex g_cache_mu;
std::vector<std::pair<lggpu_rt_cache_invalidate_fn, void*>> g_cache_hooks;
std::vector<std::pair<lggpu_rt_cache_trim_fn, void*>> g_trim_hooks;

} // namespace

extern "C" {

void lggpu_rt_cache_register(
    lggpu_rt_cache_invalidate_fn hook,
    void* user_data) {
    if (!hook) return;
    std::lock_guard<std::mutex> lock(g_cache_mu);
    for (const auto& existing : g_cache_hooks) {
        if (existing.first == hook && existing.second == user_data) return;
    }
    g_cache_hooks.push_back({hook, user_data});
}

void lggpu_rt_cache_notify(const void* cpu_lo, size_t size) {
    if (!cpu_lo || size == 0) return;
    std::vector<std::pair<lggpu_rt_cache_invalidate_fn, void*>> hooks;
    {
        std::lock_guard<std::mutex> lock(g_cache_mu);
        hooks = g_cache_hooks;
    }
    for (const auto& h : hooks) {
        h.first(cpu_lo, size, h.second);
    }
}

void lggpu_rt_cache_register_trim(
    lggpu_rt_cache_trim_fn fn,
    void* user_data) {
    if (!fn) return;
    std::lock_guard<std::mutex> lock(g_cache_mu);
    for (const auto& existing : g_trim_hooks) {
        if (existing.first == fn && existing.second == user_data) return;
    }
    g_trim_hooks.push_back({fn, user_data});
}

size_t lggpu_rt_cache_trim(
    size_t target_bytes,
    lggpu_rt_cache_trim_fn exclude_fn,
    void* exclude_user_data) {
    if (target_bytes == 0) return 0;
    std::vector<std::pair<lggpu_rt_cache_trim_fn, void*>> hooks;
    {
        std::lock_guard<std::mutex> lock(g_cache_mu);
        hooks = g_trim_hooks;
    }
    size_t freed = 0;
    for (const auto& h : hooks) {
        if (exclude_fn && h.first == exclude_fn && h.second == exclude_user_data) {
            continue;
        }
        if (freed >= target_bytes) break;
        freed += h.first(target_bytes - freed, h.second);
    }
    return freed;
}

} // extern "C"
