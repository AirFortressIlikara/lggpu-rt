/* SPDX-License-Identifier: MIT */
#include "rt_internal.h"
#include "kcd/lggpu_kcd.h"
#include "kcd/lggpu_kcd_launch.h"

#include <errno.h>
#include <string.h>

_Static_assert(LGGPU_RT_RING_SLOTS == LGGPU_KCD_RING_SLOTS,
               "runtime and KCD launch ring-slot counts drifted");

static int g_kcd_drm_fd = -1;
static struct lggpu_kcd_device* g_kcd_dev = NULL;

static int tr_kcd_init(int drm_fd) {
    if (drm_fd < 0) return -EINVAL;
    g_kcd_drm_fd = drm_fd;
    if (lggpu_kcd_launch_prepare(drm_fd) != 0) {
        return errno ? -errno : -ENODEV;
    }
    g_kcd_dev = lggpu_kcd_launch_device();
    if (!g_kcd_dev) {
        return -ENODEV;
    }
    return 0;
}

static int tr_kcd_prime(void) {
    return lggpu_kcd_launch_prime();
}

static int tr_kcd_alloc_gtt(uint64_t va, uint64_t size, lggpu_bo* out_bo) {
    if (!g_kcd_dev || !out_bo) return -ENODEV;
    struct lggpu_kcd_bo kbo;
    memset(&kbo, 0, sizeof(kbo));
    int rc = lggpu_kcd_alloc_gtt(g_kcd_dev, &kbo, va, size);
    if (rc != 0) return rc;
    out_bo->va = kbo.gpu_va;
    out_bo->cpu = kbo.cpu;
    out_bo->size = size;
    out_bo->handle = kbo.alloc_handle;
    out_bo->kind = LGGPU_MEM_GTT;
    out_bo->suballoc = false;
    return 0;
}

static int tr_kcd_alloc_vram(uint64_t va, uint64_t size, lggpu_bo* out_bo) {
    if (!g_kcd_dev || !out_bo) return -ENODEV;
    struct lggpu_kcd_bo kbo;
    memset(&kbo, 0, sizeof(kbo));
    int rc = lggpu_kcd_alloc_vram(g_kcd_dev, &kbo, va, size);
    if (rc != 0) return rc;
    out_bo->va = kbo.gpu_va;
    out_bo->cpu = kbo.cpu;
    out_bo->size = size;
    out_bo->handle = kbo.alloc_handle;
    out_bo->kind = LGGPU_MEM_VRAM;
    out_bo->suballoc = false;
    return 0;
}

static int tr_kcd_free_bo(const lggpu_bo* bo) {
    if (!g_kcd_dev || !bo) return -EINVAL;
    struct lggpu_kcd_bo kbo;
    kbo.gpu_va = bo->va;
    kbo.cpu = bo->cpu;
    kbo.size = bo->size;
    kbo.alloc_handle = bo->handle;
    return lggpu_kcd_free_unmap(g_kcd_dev, &kbo);
}

static void fill_spec(struct lggpu_kcd_launch_spec* s, const lggpu_launch_params* p) {
    memset(s, 0, sizeof(*s));
    s->drm_fd = g_kcd_drm_fd;
    s->prog_va = p->prog_va;
    s->sgpr = p->sgpr;
    s->vgpr = p->vgpr;
    s->lds = p->lds;
    s->priv = p->priv_bytes;
    s->grid[0] = p->grid[0];
    s->grid[1] = p->grid[1];
    s->grid[2] = p->grid[2];
    s->wg[0] = p->wg[0];
    s->wg[1] = p->wg[1];
    s->wg[2] = p->wg[2];
    s->kernarg = p->kernarg;
    s->kernarg_size = p->kernarg_size;
    s->skip_sm_zero = p->skip_sm_zero ? 1u : 0u;
}

static int tr_kcd_acquire(void) {
    return lggpu_kcd_launch_acquire();
}

static void tr_kcd_release(void) {
    lggpu_kcd_launch_release();
}

static int tr_kcd_launch_run(const lggpu_launch_params* p) {
    struct lggpu_kcd_launch_spec s;
    fill_spec(&s, p);
    return lggpu_kcd_launch_run(&s);
}

static void tr_kcd_set_slot(unsigned slot) {
    lggpu_kcd_launch_set_slot(slot);
}

static int tr_kcd_launch_submit(const lggpu_launch_params* p) {
    struct lggpu_kcd_launch_spec s;
    fill_spec(&s, p);
    return lggpu_kcd_launch_submit(&s);
}

static int tr_kcd_wait(void) {
    return lggpu_kcd_launch_wait();
}

static int tr_kcd_wait_slot(unsigned slot) {
    return lggpu_kcd_launch_wait_slot(slot);
}

static int tr_kcd_sync(void) {
    return lggpu_kcd_launch_sync();
}

static bool tr_kcd_async_mode(void) {
    return lggpu_kcd_async_mode();
}

static int tr_kcd_bo_in_flight(uint64_t lo, uint64_t hi) {
    return lggpu_kcd_launch_bo_in_flight(lo, hi);
}

static uint32_t tr_kcd_gpu_id(void) {
    return g_kcd_dev ? g_kcd_dev->gpu_id : 0u;
}

static uint64_t tr_kcd_gpuvm_base(void) {
    return g_kcd_dev ? g_kcd_dev->gpuvm_base : 0ull;
}

static uint64_t tr_kcd_karg_va_slot(unsigned slot) {
    return lggpu_kcd_launch_karg_va_slot(slot);
}

const lggpu_transport_ops g_lggpu_transport_kcd = {
    .kind = LGGPU_TRANSPORT_KCD,
    .name = "kcd",
    .init = tr_kcd_init,
    .prime = tr_kcd_prime,
    .alloc_gtt = tr_kcd_alloc_gtt,
    .alloc_vram = tr_kcd_alloc_vram,
    .free_bo = tr_kcd_free_bo,
    .acquire = tr_kcd_acquire,
    .release = tr_kcd_release,
    .launch_run = tr_kcd_launch_run,
    .set_slot = tr_kcd_set_slot,
    .launch_submit = tr_kcd_launch_submit,
    .wait = tr_kcd_wait,
    .wait_slot = tr_kcd_wait_slot,
    .sync = tr_kcd_sync,
    .async_mode = tr_kcd_async_mode,
    .bo_in_flight = tr_kcd_bo_in_flight,
    .gpu_id = tr_kcd_gpu_id,
    .gpuvm_base = tr_kcd_gpuvm_base,
    .karg_va_slot = tr_kcd_karg_va_slot,
};
