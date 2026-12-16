/* SPDX-License-Identifier: MIT */
#include "lggpu_rt_cache.h"

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

std::mutex g_cache_mu;
std::vector<std::pair<lggpu_rt_cache_invalidate_fn, void*>> g_cache_hooks;
std::vector<std::pair<lggpu_rt_cache_trim_fn, void*>> g_trim_hooks;
std::mutex g_ver_mu;
std::unordered_map<const void*, uint32_t> g_w_ver;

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

int lggpu_rt_cache_note_version(const void* ptr, uint32_t version) {
    if (!ptr) return 0;
    std::lock_guard<std::mutex> lock(g_ver_mu);
    auto it = g_w_ver.find(ptr);
    if (it == g_w_ver.end()) {
        g_w_ver.emplace(ptr, version);
        return 0;
    }
    if (it->second != version) {
        it->second = version;
        return 1;
    }
    return 0;
}

void lggpu_rt_cache_forget_version(const void* ptr) {
    if (!ptr) return;
    std::lock_guard<std::mutex> lock(g_ver_mu);
    g_w_ver.erase(ptr);
}

void lggpu_rt_cache_forget_versions_range(const void* cpu_lo, size_t size) {
    if (!cpu_lo || size == 0) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(cpu_lo);
    std::lock_guard<std::mutex> lock(g_ver_mu);
    for (auto it = g_w_ver.begin(); it != g_w_ver.end();) {
        const uintptr_t at = reinterpret_cast<uintptr_t>(it->first);
        if (at >= lo && (at - lo) < size) {
            it = g_w_ver.erase(it);
        } else {
            ++it;
        }
    }
}

void lggpu_rt_cache_clear_versions(void) {
    std::lock_guard<std::mutex> lock(g_ver_mu);
    g_w_ver.clear();
}

} // extern "C"
