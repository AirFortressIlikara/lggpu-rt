/* SPDX-License-Identifier: MIT */
#include "lggpu_rt_pool.h"
#include "lggpu_rt_host.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

struct lggpu_rt_gtt_pool {
    std::mutex mu;
    lggpu_rt_pool_ops ops{};
    uint64_t align = 0x4000ull;
    size_t max_keep_bo = 64u << 20;
    size_t max_free_entries = 64u;
    size_t free_list_budget = SIZE_MAX;
    uint64_t gap_skip_bytes = 64ull << 20;
    uint64_t next_va = 0x900000000ull;
    std::vector<lggpu_rt_pool_bo*> free_bos;
    std::vector<std::pair<uint64_t, uint64_t>> va_free;
    size_t free_bytes = 0;
    size_t driver_bytes = 0;
    bool fail_logged = false;
};

struct lggpu_rt_vram_pool {
    struct Chunk {
        lggpu_rt_pool_bo bo{};
        size_t used = 0;
    };
    std::mutex mu;
    lggpu_rt_pool_ops ops{};
    uint64_t next_va = 0xD00000000ull;
    uint64_t end_va = 0xF00000000ull;
    uint64_t va_step = 256ull << 20;
    size_t sub_align = 4096u;
    size_t chunk_bytes = 256ull << 20;
    bool enabled = true;
    bool trace = false;
    std::vector<Chunk> chunks;
    std::vector<lggpu_rt_pool_bo*> free_slices;
    size_t chunk_bytes_total = 0;
    size_t used_bytes_total = 0;
};

namespace {

void return_va_locked(lggpu_rt_gtt_pool* p, uint64_t va, uint64_t size) {
    if (size == 0) return;
    size_t idx = 0;
    while (idx < p->va_free.size() && p->va_free[idx].first < va) ++idx;
    if (idx > 0 && p->va_free[idx - 1].first + p->va_free[idx - 1].second >= va) {
        const uint64_t end = std::max(
            p->va_free[idx - 1].first + p->va_free[idx - 1].second, va + size);
        p->va_free[idx - 1].second = end - p->va_free[idx - 1].first;
        --idx;
    } else {
        /* Insert unconditionally: silently dropping a full free list leaks VA. */
        p->va_free.insert(p->va_free.begin() + static_cast<long>(idx), {va, size});
    }
    while (idx + 1 < p->va_free.size() &&
           p->va_free[idx].first + p->va_free[idx].second >= p->va_free[idx + 1].first) {
        const uint64_t end = std::max(
            p->va_free[idx].first + p->va_free[idx].second,
            p->va_free[idx + 1].first + p->va_free[idx + 1].second);
        p->va_free[idx].second = end - p->va_free[idx].first;
        p->va_free.erase(p->va_free.begin() + static_cast<long>(idx + 1));
    }
    while (!p->va_free.empty() &&
           p->va_free.back().first + p->va_free.back().second == p->next_va) {
        p->next_va = p->va_free.back().first;
        p->va_free.pop_back();
    }
}

void unmap_free_bo_locked(lggpu_rt_gtt_pool* p, lggpu_rt_pool_bo* bo) {
    if (p->ops.free_bo) p->ops.free_bo(p->ops.user_data, bo);
    if (p->driver_bytes >= static_cast<size_t>(bo->size)) {
        p->driver_bytes -= static_cast<size_t>(bo->size);
    }
    return_va_locked(p, bo->va, bo->size);
    delete bo;
}

lggpu_rt_pool_bo* try_alloc_gtt_locked(
    lggpu_rt_gtt_pool* p,
    uint64_t sz,
    bool zero_init,
    int* out_rc) {
    size_t best_va = p->va_free.size();
    for (size_t i = 0; i < p->va_free.size(); ++i) {
        if (p->va_free[i].second >= sz &&
            (best_va == p->va_free.size() ||
             p->va_free[i].second < p->va_free[best_va].second)) {
            best_va = i;
        }
    }
    *out_rc = 0;
    if (best_va < p->va_free.size()) {
        const uint64_t va = p->va_free[best_va].first;
        const uint64_t win = p->va_free[best_va].second;
        p->va_free.erase(p->va_free.begin() + static_cast<long>(best_va));
        auto* bo = new (std::nothrow) lggpu_rt_pool_bo{};
        if (!bo) {
            return_va_locked(p, va, win);
            *out_rc = -ENOMEM;
            return nullptr;
        }
        const int rc = p->ops.alloc_bo(p->ops.user_data, va, sz, bo);
        if (rc == 0) {
            if (win > sz) return_va_locked(p, va + sz, win - sz);
            p->driver_bytes += static_cast<size_t>(sz);
            if (zero_init && bo->cpu) std::memset(bo->cpu, 0, static_cast<size_t>(sz));
            return bo;
        }
        delete bo;
        *out_rc = rc;
        /* Failed mapping consumed none of [va, va+win); return it in full. */
        return_va_locked(p, va, win);
    }
    if (*out_rc != -ENOMEM) {
        for (int attempt = 0; attempt < 2; ++attempt) {
            const uint64_t va = (p->next_va + p->align - 1ull) & ~(p->align - 1ull);
            auto* bo = new (std::nothrow) lggpu_rt_pool_bo{};
            if (!bo) {
                *out_rc = -ENOMEM;
                return nullptr;
            }
            const int rc = p->ops.alloc_bo(p->ops.user_data, va, sz, bo);
            if (rc == 0) {
                p->next_va = va + sz;
                p->driver_bytes += static_cast<size_t>(sz);
                if (zero_init && bo->cpu) std::memset(bo->cpu, 0, static_cast<size_t>(sz));
                return bo;
            }
            delete bo;
            *out_rc = rc;
            if (rc == -ENOMEM) break;
            p->next_va = va + sz + p->gap_skip_bytes;
        }
    }
    return nullptr;
}

} // namespace

struct lggpu_rt_gap_pool {
    struct Chunk {
        lggpu_rt_pool_bo bo{};
        uint64_t used = 0;
        bool is_vram = false;
    };

    std::mutex mu;
    lggpu_rt_pool_ops gtt_ops{};
    lggpu_rt_pool_ops vram_ops{};
    std::vector<lggpu_rt_va_gap> gaps;
    uint64_t default_chunk_bytes = 256ull << 20;
    uint64_t sub_align = 256ull;
    size_t max_chunks = 512;
    int max_attempts = 64;
    bool default_vram_first = true;
    size_t gap_idx = 0;
    uint64_t next_va = 0;
    uint64_t last_va = 0;
    int last_gtt_rc = 0;
    int last_vram_rc = 0;
    uint64_t chunk_bytes_total = 0;
    uint64_t used_bytes_total = 0;
    std::vector<Chunk> chunks;
};

namespace {

uint64_t align_up_u64(uint64_t v, uint64_t align) {
    if (align <= 1ull) return v;
    const uint64_t rem = v % align;
    return rem == 0ull ? v : (v + (align - rem));
}

void release_bo(const lggpu_rt_pool_ops* ops, lggpu_rt_pool_bo* bo) {
    if (bo && bo->cpu && ops && ops->free_bo) {
        ops->free_bo(ops->user_data, bo);
    }
    if (bo) std::memset(bo, 0, sizeof(*bo));
}

} // namespace

extern "C" {

lggpu_rt_gtt_pool* lggpu_rt_gtt_pool_create(
    const lggpu_rt_gtt_pool_config* config,
    const lggpu_rt_pool_ops* ops) {
    if (!ops || !ops->alloc_bo || !ops->free_bo) return nullptr;
    auto* p = new (std::nothrow) lggpu_rt_gtt_pool();
    if (!p) return nullptr;
    p->ops = *ops;
    if (config) {
        if (config->start_va != 0) p->next_va = config->start_va;
        if (config->align != 0) p->align = config->align;
        if (config->max_keep_bo != 0) p->max_keep_bo = config->max_keep_bo;
        if (config->max_free_entries != 0) p->max_free_entries = config->max_free_entries;
        if (config->free_list_budget != 0) p->free_list_budget = config->free_list_budget;
        if (config->gap_skip_bytes != 0) p->gap_skip_bytes = config->gap_skip_bytes;
    }
    return p;
}

void lggpu_rt_gtt_pool_destroy(lggpu_rt_gtt_pool* pool) {
    if (!pool) return;
    (void)lggpu_rt_gtt_pool_release_free_list(pool);
    delete pool;
}

lggpu_rt_pool_bo* lggpu_rt_gtt_pool_alloc(
    lggpu_rt_gtt_pool* pool,
    size_t bytes,
    bool zero_init) {
    if (!pool) return nullptr;
    std::lock_guard<std::mutex> lock(pool->mu);
    if (!pool->ops.alloc_bo) return nullptr;
    if (bytes == 0) bytes = 1;
    const uint64_t size = (static_cast<uint64_t>(bytes) + pool->align - 1ull) & ~(pool->align - 1ull);

    size_t best_free = pool->free_bos.size();
    const uint64_t max_reuse = std::max<uint64_t>(size * 4ull, 256ull << 10);
    for (size_t i = 0; i < pool->free_bos.size(); ++i) {
        const uint64_t fsz = pool->free_bos[i]->size;
        if (fsz >= size && fsz <= max_reuse &&
            (best_free == pool->free_bos.size() || fsz < pool->free_bos[best_free]->size)) {
            best_free = i;
        }
    }
    if (best_free < pool->free_bos.size()) {
        lggpu_rt_pool_bo* reuse = pool->free_bos[best_free];
        pool->free_bos.erase(pool->free_bos.begin() + static_cast<long>(best_free));
        pool->free_bytes -= static_cast<size_t>(reuse->size);
        /* zero_init covers the full reused BO so stale tails never leak. */
        if (zero_init && reuse->cpu) std::memset(reuse->cpu, 0, static_cast<size_t>(reuse->size));
        return reuse;
    }

    int last_rc = 0;
    if (lggpu_rt_pool_bo* bo = try_alloc_gtt_locked(pool, size, zero_init, &last_rc)) {
        return bo;
    }
    if (last_rc == -ENOMEM && !pool->free_bos.empty()) {
        for (lggpu_rt_pool_bo* v : pool->free_bos) {
            unmap_free_bo_locked(pool, v);
        }
        pool->free_bos.clear();
        pool->free_bytes = 0;
        if (lggpu_rt_pool_bo* bo = try_alloc_gtt_locked(pool, size, zero_init, &last_rc)) {
            return bo;
        }
    }
    if (!pool->fail_logged) {
        pool->fail_logged = true;
        lggpu_rt_log(
            LGGPU_RT_LOG_WARN,
            "lggpu-rt: GTT alloc failed size=%llu rc=%d next_va=0x%llx\n",
            (unsigned long long)size, last_rc, (unsigned long long)pool->next_va);
    }
    return nullptr;
}

void lggpu_rt_gtt_pool_free(lggpu_rt_gtt_pool* pool, lggpu_rt_pool_bo* bo) {
    if (!bo) return;
    if (!pool) {
        delete bo;
        return;
    }
    std::lock_guard<std::mutex> lock(pool->mu);
    if (pool->free_bos.size() < pool->max_free_entries && bo->size <= pool->max_keep_bo) {
        pool->free_bos.push_back(bo);
        pool->free_bytes += static_cast<size_t>(bo->size);
        while (pool->free_bytes > pool->free_list_budget && pool->free_bos.size() > 1) {
            lggpu_rt_pool_bo* v = pool->free_bos.front();
            pool->free_bos.erase(pool->free_bos.begin());
            pool->free_bytes -= static_cast<size_t>(v->size);
            unmap_free_bo_locked(pool, v);
        }
        return;
    }
    unmap_free_bo_locked(pool, bo);
}

size_t lggpu_rt_gtt_pool_release_free_list(lggpu_rt_gtt_pool* pool) {
    if (!pool) return 0;
    std::lock_guard<std::mutex> lock(pool->mu);
    const size_t released = pool->free_bytes;
    for (lggpu_rt_pool_bo* v : pool->free_bos) {
        unmap_free_bo_locked(pool, v);
    }
    pool->free_bos.clear();
    pool->free_bytes = 0;
    return released;
}

void lggpu_rt_gtt_pool_set_next_va(lggpu_rt_gtt_pool* pool, uint64_t next_va) {
    if (!pool) return;
    std::lock_guard<std::mutex> lock(pool->mu);
    pool->next_va = next_va;
}

void lggpu_rt_gtt_pool_stats(lggpu_rt_gtt_pool* pool, lggpu_rt_gtt_stats* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!pool) return;
    std::lock_guard<std::mutex> lock(pool->mu);
    out->driver_bytes = pool->driver_bytes;
    out->next_va = pool->next_va;
    out->free_bytes = pool->free_bytes;
    out->free_entries = pool->free_bos.size();
}

lggpu_rt_vram_pool* lggpu_rt_vram_pool_create(
    const lggpu_rt_vram_pool_config* config,
    const lggpu_rt_pool_ops* ops) {
    if (!ops || !ops->alloc_bo) return nullptr;
    auto* p = new (std::nothrow) lggpu_rt_vram_pool();
    if (!p) return nullptr;
    p->ops = *ops;
    if (config) {
        if (config->start_va != 0) p->next_va = config->start_va;
        if (config->end_va != 0) p->end_va = config->end_va;
        if (config->va_step != 0) p->va_step = config->va_step;
        if (config->sub_align != 0) p->sub_align = config->sub_align;
        if (config->chunk_bytes != 0) p->chunk_bytes = config->chunk_bytes;
        p->enabled = config->enabled;
        p->trace = config->trace;
    }
    return p;
}

void lggpu_rt_vram_pool_destroy(lggpu_rt_vram_pool* pool) {
    if (!pool) return;
    std::vector<lggpu_rt_pool_bo*> free_slices;
    std::vector<lggpu_rt_vram_pool::Chunk> chunks;
    {
        std::lock_guard<std::mutex> lock(pool->mu);
        free_slices.swap(pool->free_slices);
        chunks.swap(pool->chunks);
    }
    for (lggpu_rt_pool_bo* s : free_slices) {
        delete s;
    }
    if (pool->ops.free_bo) {
        for (auto& c : chunks) {
            pool->ops.free_bo(pool->ops.user_data, &c.bo);
        }
    }
    delete pool;
}

lggpu_rt_pool_bo* lggpu_rt_vram_pool_alloc(lggpu_rt_vram_pool* pool, size_t bytes) {
    if (!pool || !pool->enabled || bytes == 0) return nullptr;
    const size_t size = (bytes + pool->sub_align - 1u) & ~(pool->sub_align - 1u);
    const size_t kChunk = pool->chunk_bytes;
    if (size > kChunk) return nullptr;

    std::lock_guard<std::mutex> lock(pool->mu);
    for (size_t i = 0; i < pool->free_slices.size(); ++i) {
        if (pool->free_slices[i]->size >= size) {
            lggpu_rt_pool_bo* reuse = pool->free_slices[i];
            pool->free_slices.erase(pool->free_slices.begin() + static_cast<long>(i));
            pool->used_bytes_total += static_cast<size_t>(reuse->size);
            return reuse;
        }
    }
    for (auto& c : pool->chunks) {
        if (c.used + size <= c.bo.size) {
            auto* slice = new (std::nothrow) lggpu_rt_pool_bo{};
            if (!slice) return nullptr;
            slice->va = c.bo.va + c.used;
            slice->cpu = static_cast<uint8_t*>(c.bo.cpu) + c.used;
            slice->size = size;
            slice->handle = 0;
            slice->kind = LGGPU_RT_POOL_MEM_VRAM;
            slice->suballoc = true;
            c.used += size;
            pool->used_bytes_total += size;
            return slice;
        }
    }
    const size_t floor_chunk = kChunk < (64ull << 20) ? kChunk : (64ull << 20);
    const size_t try_sizes[3] = {kChunk, kChunk / 2, kChunk / 4};
    int last_rc = -ENOMEM;
    while (pool->next_va + pool->va_step <= pool->end_va) {
        const uint64_t va = pool->next_va;
        for (size_t want_chunk : try_sizes) {
            if (want_chunk < size || want_chunk < floor_chunk) continue;
            lggpu_rt_pool_bo cbo{};
            last_rc = pool->ops.alloc_bo(pool->ops.user_data, va, want_chunk, &cbo);
            if (last_rc == 0) {
                auto* slice = new (std::nothrow) lggpu_rt_pool_bo{};
                if (!slice) {
                    pool->ops.free_bo(pool->ops.user_data, &cbo);
                    return nullptr;
                }
                slice->va = cbo.va;
                slice->cpu = cbo.cpu;
                slice->size = size;
                slice->handle = 0;
                slice->kind = LGGPU_RT_POOL_MEM_VRAM;
                slice->suballoc = true;
                pool->next_va += pool->va_step;
                if (pool->trace) {
                    lggpu_rt_log(
                        LGGPU_RT_LOG_INFO,
                        "lggpu: VRAM_CHUNK va=0x%llx size=%zu MiB chunks=%zu\n",
                        (unsigned long long)cbo.va,
                        want_chunk >> 20,
                        pool->chunks.size() + 1);
                }
                pool->chunks.push_back(lggpu_rt_vram_pool::Chunk{cbo, size});
                pool->chunk_bytes_total += want_chunk;
                pool->used_bytes_total += size;
                return slice;
            }
            if (last_rc != -ENOMEM) break;
        }
        if (last_rc == -ENOMEM) {
            /* Transient: keep the VA slot for the next attempt so memory freed
             * by the caller can be reused instead of permanently falling back. */
            if (pool->trace) {
                lggpu_rt_log(
                    LGGPU_RT_LOG_WARN,
                    "lggpu: VRAM_POOL exhausted at %zu MiB (%zu chunks, want=%zu B, rc=%d); "
                    "remaining packs fall back to GTT\n",
                    pool->chunk_bytes_total >> 20,
                    pool->chunks.size(),
                    size,
                    last_rc);
            }
            break;
        }
        pool->next_va += pool->va_step;
    }
    return nullptr;
}

void lggpu_rt_vram_pool_free_slice(
    lggpu_rt_vram_pool* pool,
    lggpu_rt_pool_bo* slice) {
    if (!slice) return;
    if (!pool) {
        delete slice;
        return;
    }
    std::lock_guard<std::mutex> lock(pool->mu);
    if (pool->used_bytes_total >= slice->size) {
        pool->used_bytes_total -= static_cast<size_t>(slice->size);
    }
    pool->free_slices.push_back(slice);
}

void lggpu_rt_vram_pool_stats(
    lggpu_rt_vram_pool* pool,
    lggpu_rt_vram_stats* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!pool) return;
    std::lock_guard<std::mutex> lock(pool->mu);
    out->chunk_bytes = pool->chunk_bytes_total;
    out->used_bytes = pool->used_bytes_total;
    out->chunks = pool->chunks.size();
}

bool lggpu_rt_pool_ensure_bo(
    const lggpu_rt_pool_ops* ops,
    lggpu_rt_pool_bo* bo,
    uint64_t want,
    uint64_t va_hint,
    uint64_t step_bytes,
    uint64_t probe_span_bytes,
    uint64_t va_limit,
    bool strict_va) {
    if (!ops || !ops->alloc_bo || !bo || want == 0) return false;
    if (bo->cpu != nullptr && bo->size >= want && (!strict_va || bo->va == va_hint)) {
        return true;
    }
    release_bo(ops, bo);
    if (va_limit != 0 && va_hint >= va_limit) return false;

    if (strict_va) {
        lggpu_rt_pool_bo cand{};
        const int rc = ops->alloc_bo(ops->user_data, va_hint, want, &cand);
        if (rc == 0 && cand.va == va_hint) {
            *bo = cand;
            return true;
        }
        if (rc == 0) release_bo(ops, &cand);
        return false;
    }

    if (step_bytes == 0 || probe_span_bytes == 0) return false;
    uint64_t end = (UINT64_MAX - va_hint < probe_span_bytes)
        ? UINT64_MAX
        : (va_hint + probe_span_bytes);
    if (va_limit != 0 && va_limit < end) end = va_limit;

    for (uint64_t va = va_hint; va < end;) {
        lggpu_rt_pool_bo cand{};
        if (ops->alloc_bo(ops->user_data, va, want, &cand) == 0) {
            *bo = cand;
            return true;
        }
        if (UINT64_MAX - va < step_bytes) break;
        va += step_bytes;
    }
    return false;
}

bool lggpu_rt_pool_ensure_bo_scan(
    const lggpu_rt_pool_ops* ops,
    lggpu_rt_pool_bo* bo,
    uint64_t want,
    uint64_t base,
    uint64_t end,
    uint64_t outer_step,
    uint64_t inner_step,
    uint64_t inner_span,
    uint64_t va_limit) {
    if (!ops || !ops->alloc_bo || !bo || want == 0 || outer_step == 0 || base >= end) return false;
    if (bo->cpu != nullptr && bo->size >= want) return true;
    uint64_t scan_end = end;
    if (va_limit != 0 && va_limit < scan_end) scan_end = va_limit;
    for (uint64_t va = base; va < scan_end;) {
        if (lggpu_rt_pool_ensure_bo(ops, bo, want, va, inner_step, inner_span, va_limit, false)) {
            return true;
        }
        if (UINT64_MAX - va < outer_step) break;
        va += outer_step;
    }
    return false;
}

bool lggpu_rt_pool_ensure_bo_preferred(
    const lggpu_rt_pool_ops* gtt_ops,
    const lggpu_rt_pool_ops* vram_ops,
    lggpu_rt_pool_bo* bo,
    uint64_t want,
    uint64_t scan_base,
    uint64_t scan_end,
    uint64_t outer_step,
    uint64_t gtt_va_hint,
    uint64_t gtt_step_bytes,
    uint64_t gtt_probe_span_bytes,
    uint64_t va_limit) {
    if (!gtt_ops || !gtt_ops->alloc_bo || !bo || want == 0) return false;
    if (bo->cpu != nullptr && bo->size >= want) return true;
    // Free under gtt_ops/vram_ops (both route to driver free_unmap in KCD/transport).
    release_bo(bo->kind == LGGPU_RT_POOL_MEM_VRAM && vram_ops && vram_ops->free_bo ? vram_ops : gtt_ops, bo);
    if (vram_ops && vram_ops->alloc_bo && outer_step > 0 && scan_base < scan_end) {
        uint64_t end = scan_end;
        if (va_limit != 0 && va_limit < end) end = va_limit;
        for (uint64_t va = scan_base; va < end;) {
            lggpu_rt_pool_bo cand{};
            if (vram_ops->alloc_bo(vram_ops->user_data, va, want, &cand) == 0) {
                *bo = cand;
                return true;
            }
            if (UINT64_MAX - va < outer_step) break;
            va += outer_step;
        }
    }
    return lggpu_rt_pool_ensure_bo(
        gtt_ops, bo, want, gtt_va_hint, gtt_step_bytes, gtt_probe_span_bytes, va_limit, false);
}

lggpu_rt_gap_pool* lggpu_rt_gap_pool_create(
    const lggpu_rt_gap_pool_config* config,
    const lggpu_rt_pool_ops* gtt_ops,
    const lggpu_rt_pool_ops* vram_ops) {
    if (!config || !config->gaps || config->gap_count == 0 || !gtt_ops || !gtt_ops->alloc_bo) {
        return nullptr;
    }
    auto* p = new (std::nothrow) lggpu_rt_gap_pool();
    if (!p) return nullptr;
    p->gtt_ops = *gtt_ops;
    if (vram_ops) p->vram_ops = *vram_ops;
    p->gaps.assign(config->gaps, config->gaps + config->gap_count);
    if (config->default_chunk_bytes != 0) p->default_chunk_bytes = config->default_chunk_bytes;
    if (config->sub_align != 0) p->sub_align = config->sub_align;
    p->max_chunks = config->max_chunks;
    if (config->max_attempts > 0) p->max_attempts = config->max_attempts;
    p->default_vram_first = config->default_vram_first;
    return p;
}

void lggpu_rt_gap_pool_destroy(lggpu_rt_gap_pool* pool) {
    if (!pool) return;
    std::vector<lggpu_rt_gap_pool::Chunk> chunks;
    {
        std::lock_guard<std::mutex> lock(pool->mu);
        chunks.swap(pool->chunks);
    }
    for (auto& c : chunks) {
        const lggpu_rt_pool_ops* ops =
            (c.is_vram && pool->vram_ops.free_bo) ? &pool->vram_ops : &pool->gtt_ops;
        release_bo(ops, &c.bo);
    }
    delete pool;
}

bool lggpu_rt_gap_pool_set_gaps(
    lggpu_rt_gap_pool* pool,
    const lggpu_rt_va_gap* gaps,
    size_t gap_count) {
    if (!pool || !gaps || gap_count == 0) return false;
    std::vector<lggpu_rt_gap_pool::Chunk> old_chunks;
    {
        std::lock_guard<std::mutex> lock(pool->mu);
        old_chunks.swap(pool->chunks);
        pool->gaps.assign(gaps, gaps + gap_count);
        pool->gap_idx = 0;
        pool->next_va = 0;
        pool->chunk_bytes_total = 0;
        pool->used_bytes_total = 0;
    }
    for (auto& c : old_chunks) {
        const lggpu_rt_pool_ops* ops =
            (c.is_vram && pool->vram_ops.free_bo) ? &pool->vram_ops : &pool->gtt_ops;
        release_bo(ops, &c.bo);
    }
    return true;
}

bool lggpu_rt_gap_pool_alloc(
    lggpu_rt_gap_pool* pool,
    uint64_t bytes,
    uint64_t chunk_bytes_override,
    int vram_first_override,
    lggpu_rt_gap_slice* out_slice) {
    if (!pool || bytes == 0 || !out_slice) return false;
    std::memset(out_slice, 0, sizeof(*out_slice));
    std::lock_guard<std::mutex> lock(pool->mu);

    const uint64_t chunk_bytes =
        chunk_bytes_override != 0 ? chunk_bytes_override : pool->default_chunk_bytes;
    if (chunk_bytes == 0) return false;

    if (!pool->chunks.empty()) {
        auto& cur = pool->chunks.back();
        const uint64_t off = align_up_u64(cur.used, pool->sub_align);
        if (off <= cur.bo.size && cur.bo.size - off >= bytes) {
            out_slice->va = cur.bo.va + off;
            out_slice->cpu = cur.bo.cpu ? (static_cast<uint8_t*>(cur.bo.cpu) + off) : nullptr;
            out_slice->size = bytes;
            out_slice->chunk_va = cur.bo.va;
            out_slice->chunk_bytes = cur.bo.size;
            out_slice->is_vram = cur.is_vram ? 1 : 0;
            out_slice->chunk_new = 0;
            cur.used = off + bytes;
            pool->used_bytes_total += bytes;
            return true;
        }
    }

    if (pool->max_chunks != 0 && pool->chunks.size() >= pool->max_chunks) return false;

    const uint64_t want = bytes > chunk_bytes ? bytes : chunk_bytes;
    const bool vram_first =
        vram_first_override < 0 ? pool->default_vram_first : (vram_first_override != 0);
    const bool has_vram = pool->vram_ops.alloc_bo != nullptr;
    const int max_attempts = pool->max_attempts > 0 ? pool->max_attempts : 64;

    int attempts = 0;
    while (pool->gap_idx < pool->gaps.size()) {
        const lggpu_rt_va_gap& gap = pool->gaps[pool->gap_idx];
        if (gap.end <= gap.base) {
            ++pool->gap_idx;
            pool->next_va = 0;
            continue;
        }
        if (pool->next_va < gap.base) pool->next_va = gap.base;
        const uint64_t whole_end =
            gap.base + ((gap.end - gap.base) / chunk_bytes) * chunk_bytes;
        if (whole_end < gap.base || pool->next_va >= whole_end || whole_end - pool->next_va < want) {
            ++pool->gap_idx;
            pool->next_va = 0;
            continue;
        }

        const uint64_t try_va = pool->next_va;
        pool->last_va = try_va;
        const uint64_t step = want > chunk_bytes ? want : chunk_bytes;
        pool->next_va = (UINT64_MAX - try_va < step) ? whole_end : (try_va + step);
        ++attempts;
        if (attempts > max_attempts) {
            ++pool->gap_idx;
            pool->next_va = 0;
            attempts = 0;
            continue;
        }

        lggpu_rt_pool_bo cand{};
        bool got = false;
        bool is_vram = false;
        if (vram_first && has_vram) {
            pool->last_vram_rc = pool->vram_ops.alloc_bo(pool->vram_ops.user_data, try_va, want, &cand);
            if (pool->last_vram_rc == 0) {
                got = true;
                is_vram = true;
            } else {
                std::memset(&cand, 0, sizeof(cand));
            }
        }
        if (!got) {
            pool->last_gtt_rc = pool->gtt_ops.alloc_bo(pool->gtt_ops.user_data, try_va, want, &cand);
            if (pool->last_gtt_rc == 0) {
                got = true;
                is_vram = false;
            } else {
                std::memset(&cand, 0, sizeof(cand));
            }
        }
        if (!got && !vram_first && has_vram) {
            pool->last_vram_rc = pool->vram_ops.alloc_bo(pool->vram_ops.user_data, try_va, want, &cand);
            if (pool->last_vram_rc == 0) {
                got = true;
                is_vram = true;
            } else {
                std::memset(&cand, 0, sizeof(cand));
            }
        }
        if (got) {
            if (cand.size == 0) cand.size = want;
            pool->chunks.push_back(lggpu_rt_gap_pool::Chunk{cand, bytes, is_vram});
            pool->chunk_bytes_total += cand.size;
            pool->used_bytes_total += bytes;
            out_slice->va = cand.va;
            out_slice->cpu = cand.cpu;
            out_slice->size = bytes;
            out_slice->chunk_va = cand.va;
            out_slice->chunk_bytes = cand.size;
            out_slice->is_vram = is_vram ? 1 : 0;
            out_slice->chunk_new = 1;
            return true;
        }
    }
    return false;
}

void lggpu_rt_gap_pool_stats(
    lggpu_rt_gap_pool* pool,
    lggpu_rt_gap_stats* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!pool) return;
    std::lock_guard<std::mutex> lock(pool->mu);
    out->chunks = pool->chunks.size();
    out->chunk_bytes = pool->chunk_bytes_total;
    out->used_bytes = pool->used_bytes_total;
    out->last_va = pool->last_va;
    out->last_gtt_rc = pool->last_gtt_rc;
    out->last_vram_rc = pool->last_vram_rc;
}

} // extern "C"
