/* SPDX-License-Identifier: MIT */
#include "rt_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace {

static constexpr uint64_t kGttStartVa = 0x900000000ull; /* Above launcher fixed VAs (0x700000000..0x770000000) */
static constexpr uint64_t kGttAlign   = 0x4000ull;      /* 16 KiB KCD alignment */
static constexpr size_t   kMaxKeepBo  = 64u << 20;      /* Keep freed BOs <= 64 MiB for reuse */

static constexpr uint64_t kVramStartVa = 0xD00000000ull;
static constexpr uint64_t kVramEndVa   = 0xF00000000ull;
static constexpr uint64_t kVramVaStep  = 256ull << 20;  /* 256 MiB aligned slots */
static constexpr size_t   kVramSubAlign = 4096u;

static size_t gtt_free_list_budget() {
    static const size_t budget = []() -> size_t {
        const char* s = std::getenv("LGGPU_FREE_MB");
        if (!s || !*s) return SIZE_MAX;
        char* end = nullptr;
        long v = std::strtol(s, &end, 10);
        if (end && *end == '\0' && v > 0) return static_cast<size_t>(v) << 20;
        return SIZE_MAX;
    }();
    return budget;
}

static bool vram_enabled() {
    static const int cached = []() -> int {
        const char* s = std::getenv("LGGPU_VRAM");
        if (s && *s) return (s[0] != '0') ? 1 : 0;
        return 1;
    }();
    return cached != 0;
}

static size_t vram_chunk_bytes() {
    static const size_t cached = []() -> size_t {
        const char* s = std::getenv("LGGPU_VRAM_CHUNK_MB");
        if (s && *s) {
            char* end = nullptr;
            long mb = std::strtol(s, &end, 10);
            if (end && *end == '\0' && mb >= 16 && mb <= 256) {
                return static_cast<size_t>(mb) << 20;
            }
        }
        return 256ull << 20;
    }();
    return cached;
}

struct GttArena {
    std::mutex mu;
    const lggpu_transport_ops* tr = nullptr;
    uint64_t next_va = kGttStartVa;
    std::vector<lggpu_bo*> free_bos;
    std::vector<std::pair<uint64_t, uint64_t>> va_free;
    size_t free_bytes = 0;
    size_t driver_bytes = 0;

    void return_va_locked(uint64_t va, uint64_t size) {
        if (size == 0) return;
        size_t idx = 0;
        while (idx < va_free.size() && va_free[idx].first < va) ++idx;
        if (idx > 0 && va_free[idx - 1].first + va_free[idx - 1].second >= va) {
            uint64_t end = std::max(va_free[idx - 1].first + va_free[idx - 1].second, va + size);
            va_free[idx - 1].second = end - va_free[idx - 1].first;
            --idx;
        } else {
            /* Insert unconditionally: silently dropping a full free list would
             * leak the returned VA. */
            va_free.insert(va_free.begin() + static_cast<long>(idx), {va, size});
        }
        while (idx + 1 < va_free.size() &&
               va_free[idx].first + va_free[idx].second >= va_free[idx + 1].first) {
            uint64_t end = std::max(
                va_free[idx].first + va_free[idx].second,
                va_free[idx + 1].first + va_free[idx + 1].second);
            va_free[idx].second = end - va_free[idx].first;
            va_free.erase(va_free.begin() + static_cast<long>(idx + 1));
        }
        while (!va_free.empty() &&
               va_free.back().first + va_free.back().second == next_va) {
            next_va = va_free.back().first;
            va_free.pop_back();
        }
    }

    lggpu_bo* try_alloc_locked(uint64_t sz, bool zero_init, int* out_rc) {
        size_t best_va = va_free.size();
        for (size_t i = 0; i < va_free.size(); ++i) {
            if (va_free[i].second >= sz &&
                (best_va == va_free.size() || va_free[i].second < va_free[best_va].second)) {
                best_va = i;
            }
        }
        *out_rc = 0;
        if (best_va < va_free.size()) {
            const uint64_t va = va_free[best_va].first;
            const uint64_t win = va_free[best_va].second;
            va_free.erase(va_free.begin() + static_cast<long>(best_va));
            lggpu_bo* bo = new lggpu_bo{};
            int rc = tr->alloc_gtt(va, sz, bo);
            if (rc == 0) {
                if (win > sz) return_va_locked(va + sz, win - sz);
                driver_bytes += static_cast<size_t>(sz);
                if (zero_init) std::memset(bo->cpu, 0, static_cast<size_t>(sz));
                return bo;
            }
            delete bo;
            *out_rc = rc;
            /* The failed mapping consumed none of the interval; return all of
             * it, including the win == sz and non-ENOMEM cases. */
            return_va_locked(va, win);
        }
        if (*out_rc != -ENOMEM) {
            for (int attempt = 0; attempt < 2; ++attempt) {
                uint64_t va = (next_va + kGttAlign - 1) & ~(kGttAlign - 1);
                lggpu_bo* bo = new lggpu_bo{};
                int rc = tr->alloc_gtt(va, sz, bo);
                if (rc == 0) {
                    next_va = va + sz;
                    driver_bytes += static_cast<size_t>(sz);
                    if (zero_init) std::memset(bo->cpu, 0, static_cast<size_t>(sz));
                    return bo;
                }
                delete bo;
                *out_rc = rc;
                if (rc == -ENOMEM) break;
                next_va = va + sz + (64ull << 20);
            }
        }
        return nullptr;
    }

    lggpu_bo* alloc(size_t bytes, bool zero_init) {
        std::lock_guard<std::mutex> lock(mu);
        if (!tr) return nullptr;
        if (bytes == 0) bytes = 1;
        const uint64_t size = (static_cast<uint64_t>(bytes) + kGttAlign - 1) & ~(kGttAlign - 1);

        size_t best_free = free_bos.size();
        const uint64_t max_reuse = std::max<uint64_t>(size * 4, 256ull << 10);
        for (size_t i = 0; i < free_bos.size(); ++i) {
            if (free_bos[i]->size >= size && free_bos[i]->size <= max_reuse &&
                (best_free == free_bos.size() || free_bos[i]->size < free_bos[best_free]->size)) {
                best_free = i;
            }
        }
        if (best_free < free_bos.size()) {
            lggpu_bo* reuse = free_bos[best_free];
            free_bos.erase(free_bos.begin() + static_cast<long>(best_free));
            free_bytes -= static_cast<size_t>(reuse->size);
            /* zero_init covers the whole returned BO, not just the new request:
             * the cached BO may be larger than size. */
            if (zero_init) std::memset(reuse->cpu, 0, static_cast<size_t>(reuse->size));
            return reuse;
        }

        int last_rc = 0;
        if (lggpu_bo* bo = try_alloc_locked(size, zero_init, &last_rc)) {
            return bo;
        }
        if (last_rc == -ENOMEM && !free_bos.empty()) {
            for (lggpu_bo* v : free_bos) {
                tr->free_bo(v);
                if (driver_bytes >= static_cast<size_t>(v->size)) {
                    driver_bytes -= static_cast<size_t>(v->size);
                }
                return_va_locked(v->va, v->size);
                delete v;
            }
            free_bos.clear();
            free_bytes = 0;
            if (lggpu_bo* bo = try_alloc_locked(size, zero_init, &last_rc)) {
                return bo;
            }
        }
        static int fail_logged = 0;
        if (!fail_logged++) {
            std::fprintf(stderr,
                "lggpu-rt: GTT alloc failed size=%llu rc=%d next_va=0x%llx\n",
                (unsigned long long)size, last_rc, (unsigned long long)next_va);
        }
        return nullptr;
    }

    void free_bo(lggpu_bo* bo) {
        if (!bo) return;
        std::lock_guard<std::mutex> lock(mu);
        if (tr && free_bos.size() < 64 && bo->size <= kMaxKeepBo) {
            free_bos.push_back(bo);
            free_bytes += static_cast<size_t>(bo->size);
            const size_t budget = gtt_free_list_budget();
            while (free_bytes > budget && free_bos.size() > 1) {
                lggpu_bo* v = free_bos.front();
                free_bos.erase(free_bos.begin());
                free_bytes -= static_cast<size_t>(v->size);
                tr->free_bo(v);
                if (driver_bytes >= static_cast<size_t>(v->size)) {
                    driver_bytes -= static_cast<size_t>(v->size);
                }
                return_va_locked(v->va, v->size);
                delete v;
            }
            return;
        }
        if (tr) tr->free_bo(bo);
        if (driver_bytes >= static_cast<size_t>(bo->size)) {
            driver_bytes -= static_cast<size_t>(bo->size);
        }
        return_va_locked(bo->va, bo->size);
        delete bo;
    }

    size_t release_free() {
        std::lock_guard<std::mutex> lock(mu);
        size_t released = free_bytes;
        for (lggpu_bo* v : free_bos) {
            if (tr) tr->free_bo(v);
            if (driver_bytes >= static_cast<size_t>(v->size)) {
                driver_bytes -= static_cast<size_t>(v->size);
            }
            return_va_locked(v->va, v->size);
            delete v;
        }
        free_bos.clear();
        free_bytes = 0;
        return released;
    }
};

struct VramArena {
    struct Chunk {
        lggpu_bo bo{};
        size_t used = 0;
    };
    std::mutex mu;
    const lggpu_transport_ops* tr = nullptr;
    std::vector<Chunk> chunks;
    std::vector<lggpu_bo*> free_slices;
    uint64_t next_va = kVramStartVa;
    size_t chunk_bytes_total = 0;
    size_t used_bytes_total = 0;
    bool exhausted = false;

    lggpu_bo* alloc(size_t bytes) {
        if (!vram_enabled() || bytes == 0) return nullptr;
        const size_t size = (bytes + kVramSubAlign - 1) & ~(kVramSubAlign - 1);
        const size_t kChunk = vram_chunk_bytes();
        if (size > kChunk) return nullptr;

        std::lock_guard<std::mutex> lock(mu);
        if (!tr) return nullptr;

        for (size_t i = 0; i < free_slices.size(); ++i) {
            if (free_slices[i]->size >= size) {
                lggpu_bo* reuse = free_slices[i];
                free_slices.erase(free_slices.begin() + static_cast<long>(i));
                used_bytes_total += static_cast<size_t>(reuse->size);
                return reuse;
            }
        }
        for (Chunk& c : chunks) {
            if (c.used + size <= c.bo.size) {
                lggpu_bo* slice = new lggpu_bo{};
                slice->va = c.bo.va + c.used;
                slice->cpu = static_cast<uint8_t*>(c.bo.cpu) + c.used;
                slice->size = size;
                slice->handle = 0;
                slice->kind = LGGPU_MEM_VRAM;
                slice->suballoc = true;
                c.used += size;
                used_bytes_total += size;
                return slice;
            }
        }
        if (exhausted) return nullptr;

        const size_t floor_chunk = kChunk < (64ull << 20) ? kChunk : (64ull << 20);
        size_t try_sizes[3] = {kChunk, kChunk / 2, kChunk / 4};
        int last_rc = -ENOMEM;
        while (next_va + kVramVaStep <= kVramEndVa) {
            const uint64_t va = next_va;
            next_va += kVramVaStep;
            for (size_t want_chunk : try_sizes) {
                if (want_chunk < size || want_chunk < floor_chunk) continue;
                lggpu_bo cbo{};
                last_rc = tr->alloc_vram(va, want_chunk, &cbo);
                if (last_rc == 0) {
                    chunks.push_back(Chunk{cbo, size});
                    chunk_bytes_total += want_chunk;
                    used_bytes_total += size;
                    lggpu_bo* slice = new lggpu_bo{};
                    slice->va = cbo.va;
                    slice->cpu = cbo.cpu;
                    slice->size = size;
                    slice->handle = 0;
                    slice->kind = LGGPU_MEM_VRAM;
                    slice->suballoc = true;
                    return slice;
                }
                if (last_rc != -ENOMEM) break;
            }
            if (last_rc == -ENOMEM) {
                exhausted = true;
                break;
            }
        }
        return nullptr;
    }

    void free_slice(lggpu_bo* slice) {
        if (!slice) return;
        std::lock_guard<std::mutex> lock(mu);
        if (used_bytes_total >= slice->size) {
            used_bytes_total -= static_cast<size_t>(slice->size);
        }
        free_slices.push_back(slice);
    }
};

GttArena g_gtt;
VramArena g_vram;

} // namespace

int lggpu_pool_init(const lggpu_transport_ops* tr, int drm_fd) {
    (void)drm_fd;
    {
        std::lock_guard<std::mutex> lk(g_gtt.mu);
        g_gtt.tr = tr;
    }
    {
        std::lock_guard<std::mutex> lk(g_vram.mu);
        g_vram.tr = tr;
    }
    return 0;
}

lggpu_bo* lggpu_pool_alloc_gtt(size_t bytes, bool zero_init) {
    return g_gtt.alloc(bytes, zero_init);
}

void lggpu_pool_free_gtt(lggpu_bo* bo) {
    g_gtt.free_bo(bo);
}

size_t lggpu_pool_release_free_list(void) {
    return g_gtt.release_free();
}

void lggpu_pool_gtt_stats(uint64_t* driver_bytes, uint64_t* next_va, uint64_t* free_bytes) {
    std::lock_guard<std::mutex> lk(g_gtt.mu);
    if (driver_bytes) *driver_bytes = g_gtt.driver_bytes;
    if (next_va) *next_va = g_gtt.next_va;
    if (free_bytes) *free_bytes = g_gtt.free_bytes;
}

lggpu_bo* lggpu_vram_alloc(size_t bytes) {
    return g_vram.alloc(bytes);
}

void lggpu_vram_free_slice(lggpu_bo* bo) {
    g_vram.free_slice(bo);
}

void lggpu_vram_stats(uint64_t* chunk_bytes, uint64_t* used_bytes, size_t* n_chunks) {
    std::lock_guard<std::mutex> lk(g_vram.mu);
    if (chunk_bytes) *chunk_bytes = g_vram.chunk_bytes_total;
    if (used_bytes) *used_bytes = g_vram.used_bytes_total;
    if (n_chunks) *n_chunks = g_vram.chunks.size();
}
