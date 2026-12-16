/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_CACHE_H
#define LGGPU_RT_CACHE_H

/*
 * Cache invalidation protocol.
 *
 * Consumers keep their own weight/pack caches, but the owner of an allocation
 * tells those caches when a CPU range is freed or reused.  The protocol carries
 * only the range; a cache decides which keys inside it to drop.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LGGPU_RT_CACHE_API __attribute__((visibility("default")))
#else
#define LGGPU_RT_CACHE_API
#endif

typedef void (*lggpu_rt_cache_invalidate_fn)(
    const void* cpu_lo, size_t size, void* user_data);

/* Register a process-lifetime callback.  There is no unregister: the
 * allocator/cache objects live for the process, and a stale callback after a
 * dlclose would be a worse failure mode than keeping the slot. */
LGGPU_RT_CACHE_API void lggpu_rt_cache_register(
    lggpu_rt_cache_invalidate_fn hook, void* user_data);

/* Broadcast a range to all registered caches.  Callers must have quiesced the
 * range before announcing that its owner is gone. */
LGGPU_RT_CACHE_API void lggpu_rt_cache_notify(
    const void* cpu_lo, size_t size);

typedef size_t (*lggpu_rt_cache_trim_fn)(
    size_t target_bytes, void* user_data);

/* Register a process-lifetime memory-pressure trim hook (deduplicated by
 * (fn, user_data)).  Hooks must be reentrancy-safe (e.g. try_lock) and return
 * the number of bytes freed. */
LGGPU_RT_CACHE_API void lggpu_rt_cache_register_trim(
    lggpu_rt_cache_trim_fn fn, void* user_data);

/* Ask registered trim hooks (skipping exclude_fn/exclude_user_data when
 * non-NULL) to free up to `target_bytes`.  Returns total bytes freed. */
LGGPU_RT_CACHE_API size_t lggpu_rt_cache_trim(
    size_t target_bytes,
    lggpu_rt_cache_trim_fn exclude_fn,
    void* exclude_user_data);

/* Track per-address version stamps for caches whose backing memory can be
 * rewritten in place without changing address/shape.
 * Returns 1 if ptr was previously recorded with a different version (updates
 * stored version without firing notify hooks), 0 otherwise. */
LGGPU_RT_CACHE_API int lggpu_rt_cache_note_version(
    const void* ptr, uint32_t version);
LGGPU_RT_CACHE_API void lggpu_rt_cache_forget_version(const void* ptr);
LGGPU_RT_CACHE_API void lggpu_rt_cache_forget_versions_range(
    const void* cpu_lo, size_t size);
LGGPU_RT_CACHE_API void lggpu_rt_cache_clear_versions(void);

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_RT_CACHE_H */
