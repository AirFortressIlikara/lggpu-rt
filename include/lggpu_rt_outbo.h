/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_OUTBO_H
#define LGGPU_RT_OUTBO_H

/*
 * Output-BO allocator for framework tensors that a kernel writes directly.
 *
 * The pool owns only the VA window, size-based reuse, the CPU->VA map and the
 * locking.  The actual fixed-VA BO allocation/free is supplied by the consumer
 * through lggpu_rt_outbo_ops: ORT already has a KCD device and must keep using
 * it, while standalone runtime users can use lggpu_rt_outbo_default_ops().
 *
 * The window is caller-provided and must not overlap anything else in the
 * process (runtime GTT/VRAM, launcher windows, other consumer windows).  The
 * runtime cannot know every consumer's map, so it does not guess a window.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LGGPU_RT_OUTBO_API __attribute__((visibility("default")))
#else
#define LGGPU_RT_OUTBO_API
#endif

typedef struct lggpu_rt_outbo_config {
    uint64_t va_base;
    uint64_t va_end; /* exclusive */
    uint64_t va_align; /* 0 -> 2 MiB; power of two, >= 64 KiB */
    size_t max_bytes; /* 0 -> 768 MiB; single allocation ceiling */
} lggpu_rt_outbo_config;

/*
 * Allocate a GTT BO at exactly `va` and return its CPU mapping, GPU VA and an
 * opaque handle.  Return false on failure.  `bytes` is the requested size, not
 * necessarily the rounded BO size.  The callback must be safe to call without
 * the pool lock held.
 */
typedef bool (*lggpu_rt_outbo_alloc_fn)(
    void* user_data,
    uint64_t va,
    size_t bytes,
    void** cpu_out,
    uint64_t* va_out,
    void** handle_out);

/* Free one BO created by the matching alloc callback.  Never called while the
 * pool lock is held. */
typedef void (*lggpu_rt_outbo_free_fn)(void* user_data, void* handle);

typedef struct lggpu_rt_outbo_ops {
    void* user_data;
    lggpu_rt_outbo_alloc_fn alloc;
    lggpu_rt_outbo_free_fn free_bo;
} lggpu_rt_outbo_ops;

typedef struct lggpu_rt_outbo_pool lggpu_rt_outbo_pool;

/* Ops that allocate through the active lggpu-rt GTT transport.  Useful for
 * standalone tests/programs; ORT should pass its own KCD-backed callbacks so
 * it does not open a second KCD device. */
LGGPU_RT_OUTBO_API const lggpu_rt_outbo_ops* lggpu_rt_outbo_default_ops(void);

/* `config` and `ops` must be valid and remain caller-owned for the call only.
 * The pool copies what it needs.  Returns NULL for an invalid config/ops. */
LGGPU_RT_OUTBO_API lggpu_rt_outbo_pool* lggpu_rt_outbo_pool_create(
    const lggpu_rt_outbo_config* config,
    const lggpu_rt_outbo_ops* ops);

LGGPU_RT_OUTBO_API void lggpu_rt_outbo_pool_destroy(lggpu_rt_outbo_pool* pool);

/* Return a fresh or reused output BO.  On failure returns false and leaves
 * *cpu_out and *va_out untouched. */
LGGPU_RT_OUTBO_API bool lggpu_rt_outbo_alloc(
    lggpu_rt_outbo_pool* pool,
    size_t bytes,
    void** cpu_out,
    uint64_t* va_out);

/* True if `cpu` is an output BO owned by this live pool; writes its VA. */
LGGPU_RT_OUTBO_API bool lggpu_rt_outbo_lookup(
    const lggpu_rt_outbo_pool* pool,
    const void* cpu,
    uint64_t* va_out);

/* Return an output BO to the size-reuse cache.  Unknown/NULL pointers are
 * ignored.  The BO is not unmapped until pool_destroy(). */
LGGPU_RT_OUTBO_API void lggpu_rt_outbo_free(
    lggpu_rt_outbo_pool* pool,
    void* cpu);

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_RT_OUTBO_H */
