/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_HOST_H
#define LGGPU_RT_HOST_H

/*
 * Host-memory fallback service.
 *
 * The device allocators use this when a GTT/VRAM allocation cannot be made or
 * when a caller deliberately asks for host-backed memory.  The returned block
 * is ordinary process memory with at least the requested alignment; it is not
 * a GPU BO and must never be handed to the KCD launcher.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LGGPU_RT_HOST_API __attribute__((visibility("default")))
#else
#define LGGPU_RT_HOST_API
#endif

#define LGGPU_RT_HOST_DEFAULT_ALIGNMENT 64u

/* Allocate `bytes` of host memory with `alignment`.  A zero alignment means
 * LGGPU_RT_HOST_DEFAULT_ALIGNMENT.  Alignment must be a power of two and at
 * least sizeof(void*).  Returns NULL for bytes == 0, an invalid alignment, or
 * allocation failure. */
LGGPU_RT_HOST_API void* lggpu_rt_host_alloc(size_t bytes, size_t alignment);

LGGPU_RT_HOST_API void lggpu_rt_host_free(void* ptr);

/* Usable bytes for a pointer returned by lggpu_rt_host_alloc, or 0 for NULL / a
 * platform without a usable-size query.  Kept symmetric with alloc so memory
 * statistics do not need to know the allocator's rounding. */
LGGPU_RT_HOST_API size_t lggpu_rt_host_usable_size(const void* ptr);

/* Current MemAvailable from /proc/meminfo in bytes, or 0 if unavailable. */
LGGPU_RT_HOST_API size_t lggpu_rt_host_mem_available(void);

/* Query free and total system RAM bytes from sysinfo(2).  Returns false if
 * sysinfo fails or both output pointers are NULL. */
LGGPU_RT_HOST_API bool lggpu_rt_host_ram_info(
    size_t* out_free_bytes,
    size_t* out_total_bytes);

/* Regular file byte length from stdio fseek/ftell, or -1 if unreadable. */
LGGPU_RT_HOST_API long long lggpu_rt_host_file_size(const char* path);

/* Read the whole file at `path` into `dst` (capacity `dst_cap`).  Rejects
 * empty files, files larger than `max_bytes` (when max_bytes > 0), or files
 * larger than `dst_cap`.  Stores the byte count in `*out_bytes` if non-NULL. */
LGGPU_RT_HOST_API bool lggpu_rt_host_read_file_into(
    const char* path,
    void* dst,
    size_t dst_cap,
    size_t max_bytes,
    size_t* out_bytes);

/* Write `bytes` from `data` to `<path>.<pid>.tmp` and atomically rename onto
 * `path`, removing the temporary file if any write or close fails. */
LGGPU_RT_HOST_API bool lggpu_rt_host_write_file_atomic(
    const char* path,
    const void* data,
    size_t bytes);

/* Pure value parsers for environment/config switches.  NULL or empty strings
 * fall back to `default_val` / return false without mutating `*out`. */
LGGPU_RT_HOST_API bool lggpu_rt_parse_on_unless_zero(
    const char* val,
    bool default_val);

LGGPU_RT_HOST_API bool lggpu_rt_parse_first_is(const char* val, char ch);

LGGPU_RT_HOST_API bool lggpu_rt_parse_present_not_zero(const char* val);

/* Tri-state switch parser: NULL -> -1, '0'... -> 0, '1'... -> 1, else -1. */
LGGPU_RT_HOST_API int lggpu_rt_parse_tri(const char* val);

/* Strict full-string integer/floating parsers (base 0 accepts 0x hex). */
LGGPU_RT_HOST_API bool lggpu_rt_parse_i64(
    const char* val,
    int base,
    int64_t min_val,
    int64_t max_val,
    int64_t* out);

LGGPU_RT_HOST_API int64_t lggpu_rt_parse_i64_or(
    const char* val,
    int base,
    int64_t min_val,
    int64_t max_val,
    int64_t default_val);

LGGPU_RT_HOST_API bool lggpu_rt_parse_u64(
    const char* val,
    int base,
    uint64_t min_val,
    uint64_t max_val,
    uint64_t* out);

LGGPU_RT_HOST_API uint64_t lggpu_rt_parse_u64_or(
    const char* val,
    int base,
    uint64_t min_val,
    uint64_t max_val,
    uint64_t default_val);

LGGPU_RT_HOST_API size_t lggpu_rt_parse_mb_bytes(
    const char* val,
    int base,
    int64_t min_mb,
    int64_t max_mb,
    size_t default_bytes);

LGGPU_RT_HOST_API bool lggpu_rt_parse_double(
    const char* val,
    double min_val,
    double max_val,
    double* out);

/* Process-environment convenience wrappers around getenv + parsers above. */
LGGPU_RT_HOST_API const char* lggpu_rt_env_str(const char* name);
LGGPU_RT_HOST_API bool lggpu_rt_env_present(const char* name);
LGGPU_RT_HOST_API bool lggpu_rt_env_on_unless_zero(
    const char* name,
    bool default_val);
LGGPU_RT_HOST_API bool lggpu_rt_env_first_is(const char* name, char ch);
LGGPU_RT_HOST_API bool lggpu_rt_env_present_not_zero(const char* name);
LGGPU_RT_HOST_API int lggpu_rt_env_tri(const char* name);
LGGPU_RT_HOST_API int64_t lggpu_rt_env_i64(
    const char* name,
    int base,
    int64_t min_val,
    int64_t max_val,
    int64_t default_val);
LGGPU_RT_HOST_API uint64_t lggpu_rt_env_u64(
    const char* name,
    int base,
    uint64_t min_val,
    uint64_t max_val,
    uint64_t default_val);
LGGPU_RT_HOST_API size_t lggpu_rt_env_mb_bytes(
    const char* name,
    int base,
    int64_t min_mb,
    int64_t max_mb,
    size_t default_bytes);
LGGPU_RT_HOST_API double lggpu_rt_env_double(
    const char* name,
    double min_val,
    double max_val,
    double default_val);

/* Resolve the parent directory of the DSO/executable defining `symbol` via
 * dladdr.  Returns true and writes a NUL-terminated path into `out` when
 * successful and shorter than `out_cap`. */
LGGPU_RT_HOST_API bool lggpu_rt_host_module_dir(
    const void* symbol,
    char* out,
    size_t out_cap);

typedef enum lggpu_rt_log_level {
    LGGPU_RT_LOG_INFO = 0,
    LGGPU_RT_LOG_WARN = 1,
    LGGPU_RT_LOG_ERROR = 2,
} lggpu_rt_log_level;

typedef void (*lggpu_rt_log_fn)(
    int level,
    const char* message,
    void* user_data);

/* Install an optional process-wide diagnostic log callback.  Pass NULL to
 * restore default stderr output.  The callback can run while runtime internal
 * locks (including the pool mutex) are held; it must not re-enter allocation
 * or pool APIs. */
LGGPU_RT_HOST_API void lggpu_rt_set_log_fn(
    lggpu_rt_log_fn fn,
    void* user_data);

#if defined(__GNUC__) || defined(__clang__)
LGGPU_RT_HOST_API void lggpu_rt_log(int level, const char* fmt, ...)
    __attribute__((format(printf, 2, 3)));
#else
LGGPU_RT_HOST_API void lggpu_rt_log(int level, const char* fmt, ...);
#endif

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_RT_HOST_H */
