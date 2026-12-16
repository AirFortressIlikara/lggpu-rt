/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_POOL_H
#define LGGPU_RT_POOL_H

/*
 * Shared GTT free-list / VA-coalescing arena and 256 MiB VRAM chunk
 * sub-allocator for LG200 consumers.
 *
 * The pool owns VA accounting, free-BO reuse, VA recycling and chunk slicing;
 * actual KCD/DRM BO allocation and unmapping are supplied by the caller via
 * lggpu_rt_pool_ops so consumers (lggpu-rt, torch c10) share one pool engine
 * while keeping their own KCD device ownership.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LGGPU_RT_POOL_API __attribute__((visibility("default")))
#else
#define LGGPU_RT_POOL_API
#endif

#define LGGPU_RT_POOL_MEM_GTT 0u
#define LGGPU_RT_POOL_MEM_VRAM 1u

/* Layout matches struct lggpu_bo in lggpu_rt.h. */
typedef struct lggpu_rt_pool_bo {
    uint64_t va;
    void* cpu;
    uint64_t size;
    uint64_t handle;
    uint32_t kind;
    bool suballoc;
} lggpu_rt_pool_bo;

typedef int (*lggpu_rt_pool_alloc_fn)(
    void* user_data,
    uint64_t va,
    uint64_t size,
    lggpu_rt_pool_bo* out_bo);

typedef int (*lggpu_rt_pool_free_fn)(
    void* user_data,
    const lggpu_rt_pool_bo* bo);

typedef struct lggpu_rt_pool_ops {
    void* user_data;
    lggpu_rt_pool_alloc_fn alloc_bo;
    lggpu_rt_pool_free_fn free_bo;
} lggpu_rt_pool_ops;

typedef struct lggpu_rt_gtt_pool_config {
    uint64_t start_va;       /* 0 -> 0x900000000 */
    uint64_t align;          /* 0 -> 0x4000 (16 KiB) */
    size_t max_keep_bo;      /* 0 -> 64 MiB */
    size_t max_free_entries; /* 0 -> 64 */
    size_t free_list_budget; /* 0 -> SIZE_MAX */
    uint64_t gap_skip_bytes; /* 0 -> 64 MiB */
} lggpu_rt_gtt_pool_config;

typedef struct lggpu_rt_gtt_stats {
    uint64_t driver_bytes;
    uint64_t next_va;
    uint64_t free_bytes;
    size_t free_entries;
} lggpu_rt_gtt_stats;

typedef struct lggpu_rt_vram_pool_config {
    uint64_t start_va;    /* 0 -> 0xD00000000 */
    uint64_t end_va;      /* 0 -> 0xF00000000 */
    uint64_t va_step;     /* 0 -> 256 MiB */
    size_t sub_align;     /* 0 -> 4096 */
    size_t chunk_bytes;   /* 0 -> 256 MiB */
    bool enabled;
    bool trace;
} lggpu_rt_vram_pool_config;

typedef struct lggpu_rt_vram_stats {
    uint64_t chunk_bytes;
    uint64_t used_bytes;
    size_t chunks;
} lggpu_rt_vram_stats;

typedef struct lggpu_rt_gtt_pool lggpu_rt_gtt_pool;
typedef struct lggpu_rt_vram_pool lggpu_rt_vram_pool;

LGGPU_RT_POOL_API lggpu_rt_gtt_pool* lggpu_rt_gtt_pool_create(
    const lggpu_rt_gtt_pool_config* config,
    const lggpu_rt_pool_ops* ops);
LGGPU_RT_POOL_API void lggpu_rt_gtt_pool_destroy(lggpu_rt_gtt_pool* pool);

LGGPU_RT_POOL_API lggpu_rt_pool_bo* lggpu_rt_gtt_pool_alloc(
    lggpu_rt_gtt_pool* pool,
    size_t bytes,
    bool zero_init);
LGGPU_RT_POOL_API void lggpu_rt_gtt_pool_free(
    lggpu_rt_gtt_pool* pool,
    lggpu_rt_pool_bo* bo);
LGGPU_RT_POOL_API size_t lggpu_rt_gtt_pool_release_free_list(
    lggpu_rt_gtt_pool* pool);
LGGPU_RT_POOL_API void lggpu_rt_gtt_pool_set_next_va(
    lggpu_rt_gtt_pool* pool,
    uint64_t next_va);
LGGPU_RT_POOL_API void lggpu_rt_gtt_pool_stats(
    lggpu_rt_gtt_pool* pool,
    lggpu_rt_gtt_stats* out);

LGGPU_RT_POOL_API lggpu_rt_vram_pool* lggpu_rt_vram_pool_create(
    const lggpu_rt_vram_pool_config* config,
    const lggpu_rt_pool_ops* ops);
LGGPU_RT_POOL_API void lggpu_rt_vram_pool_destroy(lggpu_rt_vram_pool* pool);

LGGPU_RT_POOL_API lggpu_rt_pool_bo* lggpu_rt_vram_pool_alloc(
    lggpu_rt_vram_pool* pool,
    size_t bytes);
LGGPU_RT_POOL_API void lggpu_rt_vram_pool_free_slice(
    lggpu_rt_vram_pool* pool,
    lggpu_rt_pool_bo* slice);
LGGPU_RT_POOL_API void lggpu_rt_vram_pool_stats(
    lggpu_rt_vram_pool* pool,
    lggpu_rt_vram_stats* out);

/* Fixed-window / bounded-step BO ensure helpers for ORT-style VA owners. */
LGGPU_RT_POOL_API bool lggpu_rt_pool_ensure_bo(
    const lggpu_rt_pool_ops* ops,
    lggpu_rt_pool_bo* bo,
    uint64_t want,
    uint64_t va_hint,
    uint64_t step_bytes,
    uint64_t probe_span_bytes,
    uint64_t va_limit,
    bool strict_va);

LGGPU_RT_POOL_API bool lggpu_rt_pool_ensure_bo_scan(
    const lggpu_rt_pool_ops* ops,
    lggpu_rt_pool_bo* bo,
    uint64_t want,
    uint64_t base,
    uint64_t end,
    uint64_t outer_step,
    uint64_t inner_step,
    uint64_t inner_span,
    uint64_t va_limit);

LGGPU_RT_POOL_API bool lggpu_rt_pool_ensure_bo_preferred(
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
    uint64_t va_limit);

/* Gap-walking chunked suballocator for multi-window weight pools (ORT GEMV i8/i4). */
typedef struct lggpu_rt_va_gap {
    uint64_t base;
    uint64_t end;
} lggpu_rt_va_gap;

typedef struct lggpu_rt_gap_pool lggpu_rt_gap_pool;

typedef struct lggpu_rt_gap_pool_config {
    const lggpu_rt_va_gap* gaps;
    size_t gap_count;
    uint64_t default_chunk_bytes;
    uint64_t sub_align;
    size_t max_chunks;
    int max_attempts;
    bool default_vram_first;
} lggpu_rt_gap_pool_config;

typedef struct lggpu_rt_gap_slice {
    uint64_t va;
    void* cpu;
    uint64_t size;
    uint64_t chunk_va;
    uint64_t chunk_bytes;
    int is_vram;
    int chunk_new;
} lggpu_rt_gap_slice;

typedef struct lggpu_rt_gap_stats {
    size_t chunks;
    uint64_t chunk_bytes;
    uint64_t used_bytes;
    uint64_t last_va;
    int last_gtt_rc;
    int last_vram_rc;
} lggpu_rt_gap_stats;

LGGPU_RT_POOL_API lggpu_rt_gap_pool* lggpu_rt_gap_pool_create(
    const lggpu_rt_gap_pool_config* config,
    const lggpu_rt_pool_ops* gtt_ops,
    const lggpu_rt_pool_ops* vram_ops);

LGGPU_RT_POOL_API void lggpu_rt_gap_pool_destroy(lggpu_rt_gap_pool* pool);

LGGPU_RT_POOL_API bool lggpu_rt_gap_pool_set_gaps(
    lggpu_rt_gap_pool* pool,
    const lggpu_rt_va_gap* gaps,
    size_t gap_count);

/* Suballocate `bytes` from the current gap chunk, or open a new chunk across
 * the ordered VA gaps.  `vram_first_override` < 0 uses config default;
 * `chunk_bytes_override` == 0 uses config default_chunk_bytes. */
LGGPU_RT_POOL_API bool lggpu_rt_gap_pool_alloc(
    lggpu_rt_gap_pool* pool,
    uint64_t bytes,
    uint64_t chunk_bytes_override,
    int vram_first_override,
    lggpu_rt_gap_slice* out_slice);

LGGPU_RT_POOL_API void lggpu_rt_gap_pool_stats(
    lggpu_rt_gap_pool* pool,
    lggpu_rt_gap_stats* out);

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_RT_POOL_H */
