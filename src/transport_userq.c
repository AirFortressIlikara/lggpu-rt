/* SPDX-License-Identifier: MIT */
#include "rt_internal.h"

#include <errno.h>

/* Clean transport boundary reserved for future DRM_LOONGGPU_USERQ (0x1b) migration. */
static int tr_userq_init(int drm_fd) {
    (void)drm_fd;
    return -ENOTSUP;
}

static int tr_userq_prime(void) { return -ENOTSUP; }
static int tr_userq_alloc_gtt(uint64_t va, uint64_t size, lggpu_bo* out_bo) {
    (void)va; (void)size; (void)out_bo;
    return -ENOTSUP;
}
static int tr_userq_alloc_vram(uint64_t va, uint64_t size, lggpu_bo* out_bo) {
    (void)va; (void)size; (void)out_bo;
    return -ENOTSUP;
}
static int tr_userq_free_bo(const lggpu_bo* bo) { (void)bo; return -ENOTSUP; }
static int tr_userq_acquire(void) { return -ENOTSUP; }
static void tr_userq_release(void) {}
static int tr_userq_launch_run(const lggpu_launch_params* p) { (void)p; return -ENOTSUP; }
static void tr_userq_set_slot(unsigned slot) { (void)slot; }
static int tr_userq_launch_submit(const lggpu_launch_params* p) { (void)p; return -ENOTSUP; }
static int tr_userq_wait(void) { return -ENOTSUP; }
static int tr_userq_wait_slot(unsigned slot) { (void)slot; return -ENOTSUP; }
static int tr_userq_sync(void) { return 0; }
static bool tr_userq_async_mode(void) { return false; }
static int tr_userq_bo_in_flight(uint64_t lo, uint64_t hi) { (void)lo; (void)hi; return 0; }
static uint32_t tr_userq_gpu_id(void) { return 0; }
static uint64_t tr_userq_gpuvm_base(void) { return 0; }
static uint64_t tr_userq_karg_va_slot(unsigned slot) { (void)slot; return 0; }

const lggpu_transport_ops g_lggpu_transport_userq = {
    .kind = LGGPU_TRANSPORT_USERQ,
    .name = "userq",
    .init = tr_userq_init,
    .prime = tr_userq_prime,
    .alloc_gtt = tr_userq_alloc_gtt,
    .alloc_vram = tr_userq_alloc_vram,
    .free_bo = tr_userq_free_bo,
    .acquire = tr_userq_acquire,
    .release = tr_userq_release,
    .launch_run = tr_userq_launch_run,
    .set_slot = tr_userq_set_slot,
    .launch_submit = tr_userq_launch_submit,
    .wait = tr_userq_wait,
    .wait_slot = tr_userq_wait_slot,
    .sync = tr_userq_sync,
    .async_mode = tr_userq_async_mode,
    .bo_in_flight = tr_userq_bo_in_flight,
    .gpu_id = tr_userq_gpu_id,
    .gpuvm_base = tr_userq_gpuvm_base,
    .karg_va_slot = tr_userq_karg_va_slot,
};
