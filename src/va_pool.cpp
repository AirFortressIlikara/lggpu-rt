/* SPDX-License-Identifier: MIT */
#include "rt_internal.h"
#include "lggpu_rt_pool.h"

#include <cstddef>
#include <cstdlib>
#include <mutex>

static_assert(sizeof(lggpu_bo) == sizeof(lggpu_rt_pool_bo), "lggpu_bo layout mismatch");
static_assert(offsetof(lggpu_bo, va) == offsetof(lggpu_rt_pool_bo, va), "va offset mismatch");
static_assert(offsetof(lggpu_bo, cpu) == offsetof(lggpu_rt_pool_bo, cpu), "cpu offset mismatch");
static_assert(offsetof(lggpu_bo, size) == offsetof(lggpu_rt_pool_bo, size), "size offset mismatch");
static_assert(offsetof(lggpu_bo, handle) == offsetof(lggpu_rt_pool_bo, handle), "handle offset mismatch");
static_assert(offsetof(lggpu_bo, kind) == offsetof(lggpu_rt_pool_bo, kind), "kind offset mismatch");
static_assert(offsetof(lggpu_bo, suballoc) == offsetof(lggpu_rt_pool_bo, suballoc), "suballoc offset mismatch");

namespace {

size_t gtt_free_list_budget() {
    static const size_t budget = []() -> size_t {
        return lggpu_rt_env_mb_bytes("LGGPU_FREE_MB", 10, 1, 1ll << 20, SIZE_MAX);
    }();
    return budget;
}

bool vram_enabled() {
    static const bool cached = lggpu_rt_env_on_unless_zero("LGGPU_VRAM", true);
    return cached;
}

size_t vram_chunk_bytes() {
    static const size_t cached =
        lggpu_rt_env_mb_bytes("LGGPU_VRAM_CHUNK_MB", 10, 16, 256, 256ull << 20);
    return cached;
}

std::mutex g_pool_mu;
const lggpu_transport_ops* g_tr = nullptr;
lggpu_rt_gtt_pool* g_gtt = nullptr;
lggpu_rt_vram_pool* g_vram = nullptr;

int tr_alloc_gtt(void*, uint64_t va, uint64_t size, lggpu_rt_pool_bo* out_bo) {
    const lggpu_transport_ops* tr = g_tr;
    if (!tr || !out_bo) return -ENODEV;
    return tr->alloc_gtt(va, size, reinterpret_cast<lggpu_bo*>(out_bo));
}

int tr_alloc_vram(void*, uint64_t va, uint64_t size, lggpu_rt_pool_bo* out_bo) {
    const lggpu_transport_ops* tr = g_tr;
    if (!tr || !out_bo) return -ENODEV;
    return tr->alloc_vram(va, size, reinterpret_cast<lggpu_bo*>(out_bo));
}

int tr_free_bo(void*, const lggpu_rt_pool_bo* bo) {
    const lggpu_transport_ops* tr = g_tr;
    if (!tr || !bo) return 0;
    return tr->free_bo(reinterpret_cast<const lggpu_bo*>(bo));
}

void ensure_pools_locked() {
    if (!g_gtt) {
        const lggpu_rt_gtt_pool_config cfg{
            0x900000000ull,
            0x4000ull,
            64u << 20,
            64u,
            gtt_free_list_budget(),
            64ull << 20,
        };
        const lggpu_rt_pool_ops ops{nullptr, &tr_alloc_gtt, &tr_free_bo};
        g_gtt = lggpu_rt_gtt_pool_create(&cfg, &ops);
    }
    if (!g_vram) {
        const lggpu_rt_vram_pool_config cfg{
            0xD00000000ull,
            0xF00000000ull,
            256ull << 20,
            4096u,
            vram_chunk_bytes(),
            vram_enabled(),
            false,
        };
        const lggpu_rt_pool_ops ops{nullptr, &tr_alloc_vram, &tr_free_bo};
        g_vram = lggpu_rt_vram_pool_create(&cfg, &ops);
    }
}

} // namespace

int lggpu_pool_init(const lggpu_transport_ops* tr, int drm_fd) {
    (void)drm_fd;
    std::lock_guard<std::mutex> lk(g_pool_mu);
    g_tr = tr;
    ensure_pools_locked();
    return 0;
}

lggpu_bo* lggpu_pool_alloc_gtt(size_t bytes, bool zero_init) {
    lggpu_rt_gtt_pool* pool = g_gtt;
    if (!pool) return nullptr;
    return reinterpret_cast<lggpu_bo*>(
        lggpu_rt_gtt_pool_alloc(pool, bytes, zero_init));
}

void lggpu_pool_free_gtt(lggpu_bo* bo) {
    lggpu_rt_gtt_pool_free(g_gtt, reinterpret_cast<lggpu_rt_pool_bo*>(bo));
}

size_t lggpu_pool_release_free_list(void) {
    return lggpu_rt_gtt_pool_release_free_list(g_gtt);
}

void lggpu_pool_gtt_stats(uint64_t* driver_bytes, uint64_t* next_va, uint64_t* free_bytes) {
    lggpu_rt_gtt_stats st{};
    lggpu_rt_gtt_pool_stats(g_gtt, &st);
    if (driver_bytes) *driver_bytes = st.driver_bytes;
    if (next_va) *next_va = st.next_va;
    if (free_bytes) *free_bytes = st.free_bytes;
}

lggpu_bo* lggpu_vram_alloc(size_t bytes) {
    lggpu_rt_vram_pool* pool = g_vram;
    if (!pool) return nullptr;
    return reinterpret_cast<lggpu_bo*>(lggpu_rt_vram_pool_alloc(pool, bytes));
}

void lggpu_vram_free_slice(lggpu_bo* bo) {
    lggpu_rt_vram_pool_free_slice(g_vram, reinterpret_cast<lggpu_rt_pool_bo*>(bo));
}

void lggpu_vram_stats(uint64_t* chunk_bytes, uint64_t* used_bytes, size_t* n_chunks) {
    lggpu_rt_vram_stats st{};
    lggpu_rt_vram_pool_stats(g_vram, &st);
    if (chunk_bytes) *chunk_bytes = st.chunk_bytes;
    if (used_bytes) *used_bytes = st.used_bytes;
    if (n_chunks) *n_chunks = st.chunks;
}
