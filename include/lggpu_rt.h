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
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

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

/* ---- Dispatch & 8-slot Async Ring --------------------------------------- */
int lggpu_rt_acquire(void);
void lggpu_rt_release(void);
int lggpu_rt_launch_run(const lggpu_launch_params* p);
void lggpu_rt_set_slot(unsigned slot);
int lggpu_rt_launch_submit(const lggpu_launch_params* p);
int lggpu_rt_wait(void);
int lggpu_rt_wait_slot(unsigned slot);
bool lggpu_rt_bo_in_flight(const lggpu_bo* bo);

/* ---- Geometry Record Helper --------------------------------------------- */
static inline void lggpu_rt_write_record(
    uint8_t* base,
    uint32_t rec_off,
    uint64_t items,
    uint32_t groups,
    uint32_t wg) {
    uint64_t v64;
    uint32_t v32;
    v64 = items; __builtin_memcpy(base + rec_off + 48, &v64, 8);
    v64 = 1;     __builtin_memcpy(base + rec_off + 56, &v64, 8);
    v64 = 1;     __builtin_memcpy(base + rec_off + 64, &v64, 8);
    v32 = groups; __builtin_memcpy(base + rec_off + 72, &v32, 4);
    v32 = 1;     __builtin_memcpy(base + rec_off + 76, &v32, 4);
    v32 = 1;     __builtin_memcpy(base + rec_off + 80, &v32, 4);
    v32 = 1u | ((groups & 0xffffu) << 8); __builtin_memcpy(base + rec_off + 84, &v32, 4);
    v32 = wg;    __builtin_memcpy(base + rec_off + 88, &v32, 4);
    v32 = 1;     __builtin_memcpy(base + rec_off + 92, &v32, 4);
    v32 = 1;     __builtin_memcpy(base + rec_off + 96, &v32, 4);
}

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_RT_H */
