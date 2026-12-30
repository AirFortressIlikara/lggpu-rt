/* SPDX-License-Identifier: MIT */
#include "lggpu_rt_outbo.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr uint64_t kDefaultAlign = 2ull << 20;
constexpr size_t kDefaultMaxBytes = 768ull << 20;
constexpr uint64_t kDriverVaLimit = 0x1000000000ull;

struct Entry {
    uint64_t va = 0;
    void* cpu = nullptr;
    size_t bytes = 0;
    void* handle = nullptr;
};

bool is_power_of_two(uint64_t v) {
    return v != 0 && (v & (v - 1)) == 0;
}

} // namespace

struct lggpu_rt_outbo_pool {
    lggpu_rt_outbo_config config{};
    lggpu_rt_outbo_ops ops{};
    mutable std::shared_mutex mu;
    std::unordered_map<void*, Entry> live;
    std::multimap<size_t, Entry> free_list;
    std::atomic<uint64_t> next_va{0};
};

extern "C" {

lggpu_rt_outbo_pool* lggpu_rt_outbo_pool_create(
    const lggpu_rt_outbo_config* config,
    const lggpu_rt_outbo_ops* ops) {
    if (config == nullptr || ops == nullptr || ops->alloc == nullptr ||
        ops->free_bo == nullptr) {
        return nullptr;
    }
    lggpu_rt_outbo_config cfg = *config;
    if (cfg.va_align == 0) cfg.va_align = kDefaultAlign;
    if (cfg.max_bytes == 0) cfg.max_bytes = kDefaultMaxBytes;
    if (cfg.va_base == 0 || cfg.va_base >= cfg.va_end ||
        cfg.va_end > kDriverVaLimit) {
        return nullptr;
    }
    if (!is_power_of_two(cfg.va_align) || cfg.va_align < 0x10000ull) {
        return nullptr;
    }
    if ((cfg.va_base % cfg.va_align) != 0) return nullptr;

    auto* pool = new (std::nothrow) lggpu_rt_outbo_pool();
    if (pool == nullptr) return nullptr;
    pool->config = cfg;
    pool->ops = *ops;
    pool->next_va.store(cfg.va_base, std::memory_order_relaxed);
    return pool;
}

void lggpu_rt_outbo_pool_destroy(lggpu_rt_outbo_pool* pool) {
    if (pool == nullptr) return;
    std::vector<Entry> entries;
    {
        std::unique_lock<std::shared_mutex> lock(pool->mu);
        entries.reserve(pool->live.size() + pool->free_list.size());
        for (auto& kv : pool->live) entries.push_back(kv.second);
        for (auto& kv : pool->free_list) entries.push_back(kv.second);
        pool->live.clear();
        pool->free_list.clear();
    }
    for (Entry& entry : entries) {
        pool->ops.free_bo(pool->ops.user_data, entry.handle);
    }
    delete pool;
}

bool lggpu_rt_outbo_alloc(
    lggpu_rt_outbo_pool* pool,
    size_t bytes,
    void** cpu_out,
    uint64_t* va_out) {
    if (pool == nullptr || cpu_out == nullptr || va_out == nullptr ||
        bytes == 0 || bytes > pool->config.max_bytes) {
        return false;
    }

    {
        std::unique_lock<std::shared_mutex> lock(pool->mu);
        auto reuse = pool->free_list.lower_bound(bytes);
        if (reuse != pool->free_list.end()) {
            Entry entry = reuse->second;
            pool->free_list.erase(reuse);
            pool->live[entry.cpu] = entry;
            *cpu_out = entry.cpu;
            *va_out = entry.va;
            return true;
        }
    }

    const uint64_t align = pool->config.va_align;
    const uint64_t stride = (static_cast<uint64_t>(bytes) + align - 1) & ~(align - 1);
    uint64_t va = pool->next_va.load(std::memory_order_relaxed);
    for (int attempt = 0; attempt < 256; ++attempt) {
        if (va >= pool->config.va_end ||
            static_cast<uint64_t>(bytes) > pool->config.va_end - va) {
            /* Wrap atomically; a plain store racing with another allocator's
             * fetched VA could hand out the same range twice. */
            if (pool->next_va.compare_exchange_weak(
                    va, pool->config.va_base, std::memory_order_relaxed)) {
                va = pool->config.va_base;
            }
            continue;
        }
        if (!pool->next_va.compare_exchange_weak(
                va, va + stride, std::memory_order_relaxed)) {
            continue; /* va now holds the competing allocator's value */
        }

        void* cpu = nullptr;
        uint64_t actual_va = 0;
        void* handle = nullptr;
        if (!pool->ops.alloc(
                pool->ops.user_data,
                va,
                bytes,
                &cpu,
                &actual_va,
                &handle)) {
            va = pool->next_va.load(std::memory_order_relaxed);
            continue;
        }
        if (cpu == nullptr || handle == nullptr || actual_va != va) {
            pool->ops.free_bo(pool->ops.user_data, handle);
            va = pool->next_va.load(std::memory_order_relaxed);
            continue;
        }
        Entry entry{actual_va, cpu, bytes, handle};
        {
            std::unique_lock<std::shared_mutex> lock(pool->mu);
            pool->live[cpu] = entry;
        }
        *cpu_out = cpu;
        *va_out = actual_va;
        return true;
    }
    return false;
}

bool lggpu_rt_outbo_lookup(
    const lggpu_rt_outbo_pool* pool,
    const void* cpu,
    uint64_t* va_out) {
    if (pool == nullptr || cpu == nullptr || va_out == nullptr) return false;
    std::shared_lock<std::shared_mutex> lock(pool->mu);
    auto it = pool->live.find(const_cast<void*>(cpu));
    if (it == pool->live.end()) return false;
    *va_out = it->second.va;
    return true;
}

void lggpu_rt_outbo_free(lggpu_rt_outbo_pool* pool, void* cpu) {
    if (pool == nullptr || cpu == nullptr) return;
    std::unique_lock<std::shared_mutex> lock(pool->mu);
    auto it = pool->live.find(cpu);
    if (it == pool->live.end()) return;
    Entry entry = it->second;
    pool->live.erase(it);
    pool->free_list.emplace(entry.bytes, entry);
}

} // extern "C"
