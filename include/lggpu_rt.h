/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_H
#define LGGPU_RT_H

/*
 * Thread-safety contract
 * ----------------------
 * - lggpu_rt_init() is idempotent and safe to call from several threads.  One
 *   caller performs the initialisation; concurrent callers wait for it and all
 *   observe the same result.  lggpu_rt_is_live() and lggpu_rt_get_info() wait
 *   for initialisation to finish.  Other entry points may report a not-ready
 *   result (0, false, -EINVAL or -ENODEV) while initialisation is in progress.
 * - lggpu_rt_last_error() returns an empty string until initialisation has
 *   finished.  Once finished, the returned string is immutable for the
 *   lifetime of the process; it is not freed or overwritten by later calls.
 * - The runtime-level and KCD-launch environment variables are sampled once:
 *   LGGPU_TRANSPORT and LGGPU_DRM_NODE at runtime initialisation, and the
 *   LGGPU_KCD_* / ORT_LGGPU_KCD_* launch tunables on first launch use.  Set
 *   them before the first use; changing them afterwards has no effect.
 * - Allocation, freeing, free-hook registration, the kernel-image registry and
 *   the per-call launch primitives are internally synchronised.  Loaded kernel
 *   image metadata is immutable.  lggpu_rt_set_kernel_dir() clears the lookup
 *   cache and changes the search path for future loads; already-returned image
 *   pointers remain valid (images are process-lifetime objects).
 * - The active KCD transport owns one process-wide launcher.  Launch_run,
 *   launch_submit, wait, wait_slot, sync, set_slot and bo_in_flight serialise
 *   themselves per call.  lggpu_rt_acquire()/lggpu_rt_release() are recursive
 *   per thread (release must be paired with acquire) and may be used to hold
 *   the launcher across a sequence.  A multi-call protocol that reuses kernarg
 *   slots or BOs (set_slot/submit/wait, or updating a shared BO between
 *   launches) must hold acquire()/release() across the whole sequence;
 *   otherwise another thread may interleave between calls.  A submit does not
 *   wait for completion.  High-level lggpu_blas.h functions acquire this lock
 *   after their per-operator mutex, so callers must not hold
 *   lggpu_rt_acquire() while calling them.
 * - lggpu_rt_free()/lggpu_rt_free_internal() refuse to unmap a BO when draining
 *   an in-flight dispatch fails (sync error) or when an untracked raw MCS
 *   submission is still outstanding; the BO is deliberately leaked in that
 *   case instead of being unmapped under the device.
 * - The single-device stream/event primitives live in lggpu_rt_sync.h.  Their
 *   sync/query paths call the installed sync callback; an event handle itself
 *   is not synchronized for concurrent use.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lggpu_rt_image.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Must match LGGPU_KCD_RING_SLOTS in lggpu-rt/src/kcd/lggpu_kcd_launch.h;
 * transport_kcd.c asserts equality. */
#define LGGPU_RT_RING_SLOTS 8u
#define LGGPU_RT_LGB_MAGIC 0x4c47434cu

typedef enum lggpu_transport_kind {
    LGGPU_TRANSPORT_KCD = 0,
    LGGPU_TRANSPORT_USERQ = 1, /* reserved for DRM_LOONGGPU_USERQ (0x1b) */
} lggpu_transport_kind;

typedef enum lggpu_mem_kind {
    LGGPU_MEM_GTT = 0,
    LGGPU_MEM_VRAM = 1,
} lggpu_mem_kind;

typedef struct lggpu_bo {
    uint64_t va;
    void* cpu;
    uint64_t size;
    uint64_t handle;
    lggpu_mem_kind kind;
    bool suballoc;
} lggpu_bo;

typedef struct lggpu_launch_params {
    uint64_t prog_va;
    uint32_t sgpr;
    uint32_t vgpr;
    uint32_t lds;
    uint32_t priv_bytes;
    uint32_t grid[3];
    uint32_t wg[3];
    const void* kernarg;
    uint32_t kernarg_size;
    bool skip_sm_zero;
} lggpu_launch_params;

typedef struct lggpu_kernel_arg_desc {
    uint32_t kind;
    uint32_t size;
    uint32_t off;
} lggpu_kernel_arg_desc;

typedef struct lggpu_kernel_image lggpu_kernel_image;

typedef struct lggpu_rt_info {
    lggpu_transport_kind transport;
    bool live;
    int drm_fd;
    uint32_t gpu_id;
    uint64_t gpuvm_base;
    uint64_t gtt_bytes;
    uint64_t gtt_next_va;
    uint64_t gtt_free_bytes;
    uint64_t vram_chunk_bytes;
    uint64_t vram_used_bytes;
    size_t vram_chunks;
    size_t embedded_kernel_count;
    const char* embedded_fingerprint;
} lggpu_rt_info;

/* ---- Lifecycle & Info --------------------------------------------------- */
int lggpu_rt_init(void);
bool lggpu_rt_is_live(void);
void lggpu_rt_get_info(lggpu_rt_info* out);
const char* lggpu_rt_last_error(void);
int lggpu_rt_prime(void);
void lggpu_rt_set_kernel_dir(const char* dir);

/* ---- Memory Allocation & VA Lifecycle ----------------------------------- */
/* zero_init: the whole returned BO (bo->size bytes) is zeroed, including any
 * alignment padding or reused-BO tail. */
lggpu_bo* lggpu_rt_alloc_gtt(size_t bytes, bool zero_init);
lggpu_bo* lggpu_rt_alloc_vram(size_t bytes);
/* Same zero_init contract as lggpu_rt_alloc_gtt. */
lggpu_bo* lggpu_rt_alloc_preferred(size_t bytes, bool prefer_vram, bool zero_init);
void lggpu_rt_free(lggpu_bo* bo);
size_t lggpu_rt_release_free_list(void);

typedef void (*lggpu_bo_free_hook)(const void* cpu_lo, size_t size, void* user_data);
void lggpu_rt_register_free_hook(lggpu_bo_free_hook hook, void* user_data);

/* Drain GPU if any armed slot references [cpu_ptr, cpu_ptr + size) or unconditionally. */
int lggpu_rt_sync(void);
bool lggpu_rt_async_enabled(void);

/* ---- Kernel Images (.lgb ABI v3..v6) ------------------------------------ */
const lggpu_kernel_image* lggpu_rt_load_kernel(const char* name_or_path);
uint32_t lggpu_rt_kernel_version(const lggpu_kernel_image* img);
uint32_t lggpu_rt_kernel_arg_count(const lggpu_kernel_image* img);
uint32_t lggpu_rt_kernel_kernarg_bytes(const lggpu_kernel_image* img);
uint32_t lggpu_rt_kernel_sgpr(const lggpu_kernel_image* img);
uint32_t lggpu_rt_kernel_vgpr(const lggpu_kernel_image* img);
bool lggpu_rt_kernel_arg(const lggpu_kernel_image* img, uint32_t idx, lggpu_kernel_arg_desc* out);
uint64_t lggpu_rt_kernel_prog_va(const lggpu_kernel_image* img, unsigned slot);
void* lggpu_rt_kernel_code_cpu(const lggpu_kernel_image* img, unsigned slot);
uint32_t lggpu_rt_kernel_code_bytes(const lggpu_kernel_image* img);

/* ---- Dispatch & 8-slot Async Ring --------------------------------------- */
int lggpu_rt_acquire(void);
void lggpu_rt_release(void);
int lggpu_rt_launch_run(const lggpu_launch_params* p);
void lggpu_rt_set_slot(unsigned slot);
int lggpu_rt_launch_submit(const lggpu_launch_params* p);
int lggpu_rt_wait(void);
int lggpu_rt_wait_slot(unsigned slot);
bool lggpu_rt_bo_in_flight(const lggpu_bo* bo);

/* ---- Out-of-process OpenCL -> .lgb JIT (content-addressed cache) ------- */
bool lggpu_rt_jit_available(void);
uint64_t lggpu_rt_jit_cache_key(
    const char* source,
    const char* kernel_name,
    const char* options,
    uint32_t abi_version);
/* Compiles OpenCL `source` out-of-process using LGGPU_JIT_COMPILER (a path to
 * compile_opencl.py or a compatible stdin->stdout .lgb compiler), caching the
 * validated .lgb under `cache_dir` (NULL = $HOME/.cache/lggpu-rt/jit). */
bool lggpu_rt_jit_compile_opencl(
    const char* source,
    const char* kernel_name,
    const char* options,
    uint32_t abi_version,
    const char* cache_dir,
    char* out_lgb_path,
    size_t out_lgb_path_cap,
    size_t* out_lgb_size,
    char* err_buf,
    size_t err_cap);
/* Convenience wrapper: compiles OpenCL (or hits disk cache) and loads the
 * resulting .lgb into the process kernel registry via lggpu_rt_load_kernel(). */
const lggpu_kernel_image* lggpu_rt_jit_load_opencl(
    const char* source,
    const char* kernel_name,
    const char* options,
    uint32_t abi_version,
    const char* cache_dir,
    char* err_buf,
    size_t err_cap);
/* Convenience 1D launcher for pointer-argument kernels (e.g. JIT OpenCL). */
int lggpu_rt_launch_ptrs_1d(
    const lggpu_kernel_image* img,
    const uint64_t* ptrs,
    uint32_t n_ptrs,
    uint64_t items,
    uint32_t wg,
    unsigned slot);
/* Convenience 1D launcher for mixed pointer (8 B) + scalar (4 B) arguments. */
int lggpu_rt_launch_typed_1d(
    const lggpu_kernel_image* img,
    const uint64_t* ptrs,
    uint32_t n_ptrs,
    const uint32_t* scalars,
    uint32_t n_scalars,
    uint64_t items,
    uint32_t wg,
    unsigned slot);

/* ---- Geometry Record Helper --------------------------------------------- */
static inline void lggpu_rt_write_record(
    uint8_t* base,
    uint32_t rec_off,
    uint64_t items,
    uint32_t groups,
    uint32_t wg) {
    lggpu_rt_write_geom_record(base, rec_off, items, groups, wg);
}

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_RT_H */
