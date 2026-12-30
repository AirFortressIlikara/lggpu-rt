/* SPDX-License-Identifier: MIT */
#include "rt_internal.h"
#include "lggpu_blas.h"
#include "lggpu_rt_cache.h"
#include "lggpu_rt_host.h"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

extern "C" {
struct lggpu_embedded_kernel_entry {
    const char* name;
    const unsigned char* data;
    size_t size;
};
const lggpu_embedded_kernel_entry* lggpu_rt_embedded_table(size_t* out_count);
}

size_t lggpu_rt_embedded_kernel_count(void) {
    size_t count = 0;
    (void)lggpu_rt_embedded_table(&count);
    return count;
}

namespace {

enum RtInitState {
    RT_INIT_UNSTARTED = 0,
    RT_INIT_IN_PROGRESS = 1,
    RT_INIT_READY = 2,
    RT_INIT_FAILED = 3,
};

std::mutex g_rt_mu;
/* The state is published after g_tr, g_drm_fd, the pools and g_last_err are
 * fully written.  Readers that need those fields take an acquire load (or wait
 * on g_rt_mu through lggpu_rt_init), so no field is read concurrently with the
 * one-time initialisation. */
std::atomic<int> g_init_state{RT_INIT_UNSTARTED};
int g_init_rc = -ENODEV;
int g_drm_fd = -1;
const lggpu_transport_ops* g_tr = &g_lggpu_transport_kcd;
std::string g_last_err;

int rt_sync_default_callback(void) {
    return lggpu_rt_sync();
}

bool rt_ready(void) {
    return g_init_state.load(std::memory_order_acquire) == RT_INIT_READY;
}

} // namespace

int lggpu_rt_init(void) {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    const int st = g_init_state.load(std::memory_order_acquire);
    if (st == RT_INIT_READY || st == RT_INIT_FAILED) return g_init_rc;
    g_init_state.store(RT_INIT_IN_PROGRESS, std::memory_order_relaxed);

    const char* tr_env = lggpu_rt_env_str("LGGPU_TRANSPORT");
    if (tr_env && std::strcmp(tr_env, "userq") == 0) {
        g_tr = &g_lggpu_transport_userq;
    } else {
        g_tr = &g_lggpu_transport_kcd;
    }

    const char* node = lggpu_rt_env_str("LGGPU_DRM_NODE");
    if (!node || !*node) node = "/dev/dri/renderD128";

    g_drm_fd = ::open(node, O_RDWR);
    if (g_drm_fd < 0) {
        const int err = errno ? errno : ENOENT;
        g_last_err = std::string("open(") + node + ") failed: " + std::strerror(err);
        g_init_rc = -err;
        g_init_state.store(RT_INIT_FAILED, std::memory_order_release);
        return g_init_rc;
    }

    int rc = g_tr->init(g_drm_fd);
    if (rc != 0) {
        /* NEVER close(g_drm_fd) on prepare failure: loonggpu_vm_fini can block forever. */
        g_last_err = std::string("transport(") + g_tr->name + ") init failed rc=" + std::to_string(rc);
        g_init_rc = rc;
        g_init_state.store(RT_INIT_FAILED, std::memory_order_release);
        return g_init_rc;
    }

    lggpu_pool_init(g_tr, g_drm_fd);
    /* Make the runtime's transport sync the default stream sync.  A callback
     * installed before init (torch installs one that also drains its deferred
     * elementwise work) is left alone. */
    lggpu_rt_sync_install_default(rt_sync_default_callback);
    g_init_rc = 0;
    g_init_state.store(RT_INIT_READY, std::memory_order_release);
    return 0;
}

bool lggpu_rt_is_live(void) {
    int st = g_init_state.load(std::memory_order_acquire);
    if (st != RT_INIT_READY && st != RT_INIT_FAILED) {
        (void)lggpu_rt_init();
        st = g_init_state.load(std::memory_order_acquire);
    }
    return st == RT_INIT_READY;
}

const char* lggpu_rt_last_error(void) {
    const int st = g_init_state.load(std::memory_order_acquire);
    if (st != RT_INIT_READY && st != RT_INIT_FAILED) return "";
    return g_last_err.c_str();
}

int lggpu_rt_prime(void) {
    int rc = lggpu_rt_init();
    if (rc != 0) return rc;
    return g_tr->prime();
}

void lggpu_rt_get_info(lggpu_rt_info* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->drm_fd = -1;
    int st = g_init_state.load(std::memory_order_acquire);
    if (st != RT_INIT_READY && st != RT_INIT_FAILED) {
        (void)lggpu_rt_init();
        st = g_init_state.load(std::memory_order_acquire);
    }
    const lggpu_transport_ops* tr = g_tr;
    out->transport = tr->kind;
    out->live = (st == RT_INIT_READY);
    out->drm_fd = g_drm_fd;
    out->gpu_id = out->live ? tr->gpu_id() : 0u;
    out->gpuvm_base = out->live ? tr->gpuvm_base() : 0ull;
    lggpu_pool_gtt_stats(&out->gtt_bytes, &out->gtt_next_va, &out->gtt_free_bytes);
    lggpu_vram_stats(&out->vram_chunk_bytes, &out->vram_used_bytes, &out->vram_chunks);
    out->embedded_kernel_count = lggpu_rt_embedded_kernel_count();
    out->embedded_fingerprint = lggpu_rt_embedded_fingerprint();
}

lggpu_bo* lggpu_rt_alloc_gtt(size_t bytes, bool zero_init) {
    if (lggpu_rt_init() != 0) return nullptr;
    return lggpu_pool_alloc_gtt(bytes, zero_init);
}

/* Fixed-VA GTT BO for the output-BO pool.  This deliberately bypasses the
 * runtime's GTT arena: the output pool owns its own caller-provided VA window
 * and its own reuse list. */
int lggpu_rt_alloc_gtt_at(uint64_t va, size_t bytes, lggpu_bo* out_bo) {
    if (!out_bo || bytes == 0) return -EINVAL;
    const int rc = lggpu_rt_init();
    if (rc != 0) return rc;
    std::memset(out_bo, 0, sizeof(*out_bo));
    return g_tr->alloc_gtt(va, bytes, out_bo);
}

int lggpu_rt_free_gtt_direct(lggpu_bo* bo) {
    if (!bo) return -EINVAL;
    if (!rt_ready()) return -ENODEV;
    return g_tr->free_bo(bo);
}

lggpu_bo* lggpu_rt_alloc_vram(size_t bytes) {
    if (lggpu_rt_init() != 0) return nullptr;
    return lggpu_vram_alloc(bytes);
}

lggpu_bo* lggpu_rt_alloc_preferred(size_t bytes, bool prefer_vram, bool zero_init) {
    if (prefer_vram) {
        if (lggpu_bo* v = lggpu_rt_alloc_vram(bytes)) {
            /* zero_init covers the whole returned BO; VRAM sizes are rounded to
             * the suballocation alignment and reused slices may be larger. */
            if (zero_init) std::memset(v->cpu, 0, static_cast<size_t>(v->size));
            return v;
        }
    }
    return lggpu_rt_alloc_gtt(bytes, zero_init);
}

void lggpu_rt_register_free_hook(lggpu_bo_free_hook hook, void* user_data) {
    lggpu_rt_cache_register(hook, user_data);
}

void lggpu_notify_bo_free(const void* cpu_lo, size_t size) {
    lggpu_rt_cache_notify(cpu_lo, size);
}

lggpu_bo* lggpu_rt_alloc_preferred_with_relief(
    size_t bytes,
    bool prefer_vram,
    lggpu_rt_cache_trim_fn exclude_trim,
    void* exclude_user_data) {
    if (lggpu_bo* bo = lggpu_rt_alloc_preferred(bytes, prefer_vram, false)) return bo;
    lggpu_rt_cache_trim(bytes, exclude_trim, exclude_user_data);
    lggpu_rt_release_free_list();
    return lggpu_rt_alloc_preferred(bytes, prefer_vram, false);
}

lggpu_bo* lggpu_rt_alloc_gtt_with_relief(
    size_t bytes,
    lggpu_rt_cache_trim_fn exclude_trim,
    void* exclude_user_data) {
    return lggpu_rt_alloc_preferred_with_relief(bytes, false, exclude_trim, exclude_user_data);
}

void lggpu_rt_free_internal(lggpu_bo* bo) {
    if (!bo) return;
    if (lggpu_rt_bo_in_flight(bo)) {
        const int rc = lggpu_rt_sync();
        if (rc != 0) {
            /* The device may still be reading this BO.  Leaking it is safer
             * than unmapping it while in flight; the caller keeps ownership. */
            lggpu_rt_log(LGGPU_RT_LOG_ERROR,
                         "lggpu-rt: refusing to free in-flight BO after sync rc=%d\n", rc);
            return;
        }
        if (lggpu_rt_bo_in_flight(bo)) {
            lggpu_rt_log(LGGPU_RT_LOG_ERROR,
                         "lggpu-rt: refusing to free BO still in flight after sync\n");
            return;
        }
    }
    if (bo->suballoc && bo->kind == LGGPU_MEM_VRAM) {
        lggpu_vram_free_slice(bo);
    } else {
        lggpu_pool_free_gtt(bo);
    }
}

void lggpu_rt_free(lggpu_bo* bo) {
    if (!bo) return;
    if (lggpu_rt_bo_in_flight(bo)) {
        const int rc = lggpu_rt_sync();
        if (rc != 0) {
            lggpu_rt_log(LGGPU_RT_LOG_ERROR,
                         "lggpu-rt: refusing to free in-flight BO after sync rc=%d\n", rc);
            return;
        }
        if (lggpu_rt_bo_in_flight(bo)) {
            lggpu_rt_log(LGGPU_RT_LOG_ERROR,
                         "lggpu-rt: refusing to free BO still in flight after sync\n");
            return;
        }
    }
    if (bo->cpu && bo->size) {
        lggpu_notify_bo_free(bo->cpu, static_cast<size_t>(bo->size));
    }
    if (bo->suballoc && bo->kind == LGGPU_MEM_VRAM) {
        lggpu_vram_free_slice(bo);
    } else {
        lggpu_pool_free_gtt(bo);
    }
}

size_t lggpu_rt_release_free_list(void) {
    return lggpu_pool_release_free_list();
}

int lggpu_rt_sync(void) {
    if (!rt_ready()) return 0;
    return g_tr->sync();
}

bool lggpu_rt_async_enabled(void) {
    if (!rt_ready()) return false;
    return g_tr->async_mode();
}

int lggpu_rt_acquire(void) {
    const int rc = lggpu_rt_init();
    if (rc != 0) return rc;
    return g_tr->acquire();
}

void lggpu_rt_release(void) {
    if (!rt_ready()) return;
    g_tr->release();
}

int lggpu_rt_launch_run(const lggpu_launch_params* p) {
    if (!rt_ready() || !p) return -EINVAL;
    return g_tr->launch_run(p);
}

void lggpu_rt_set_slot(unsigned slot) {
    if (!rt_ready()) return;
    g_tr->set_slot(slot);
}

int lggpu_rt_launch_submit(const lggpu_launch_params* p) {
    if (!rt_ready() || !p) return -EINVAL;
    return g_tr->launch_submit(p);
}

int lggpu_rt_wait(void) {
    if (!rt_ready()) return -ENODEV;
    return g_tr->wait();
}

int lggpu_rt_wait_slot(unsigned slot) {
    if (!rt_ready()) return -ENODEV;
    return g_tr->wait_slot(slot);
}

bool lggpu_rt_bo_in_flight(const lggpu_bo* bo) {
    if (!rt_ready() || !bo || bo->va == 0 || bo->size == 0) return false;
    return g_tr->bo_in_flight(bo->va, bo->va + bo->size) != 0;
}

uint64_t lggpu_rt_slot_karg_va(unsigned slot) {
    if (!rt_ready()) return 0ull;
    const lggpu_transport_ops* tr = g_tr;
    if (!tr->karg_va_slot) return 0ull;
    return tr->karg_va_slot(slot);
}

static int launch_1d_with_kernarg(
    const lggpu_kernel_image* img,
    const std::vector<uint8_t>& ka,
    uint64_t items,
    uint32_t wg,
    unsigned slot) {
    lggpu_launch_params lp{};
    lp.prog_va = lggpu_rt_kernel_prog_va(img, slot);
    if (lp.prog_va == 0u) return -EINVAL;
    lp.sgpr = lggpu_rt_kernel_sgpr(img);
    lp.vgpr = lggpu_rt_kernel_vgpr(img);
    lp.grid[0] = static_cast<uint32_t>(items);
    lp.grid[1] = 1u;
    lp.grid[2] = 1u;
    lp.wg[0] = wg;
    lp.wg[1] = 1u;
    lp.wg[2] = 1u;
    lp.kernarg = ka.data();
    lp.kernarg_size = static_cast<uint32_t>(ka.size());
    return lggpu_rt_launch_run(&lp);
}

int lggpu_rt_launch_ptrs_1d(
    const lggpu_kernel_image* img,
    const uint64_t* ptrs,
    uint32_t n_ptrs,
    uint64_t items,
    uint32_t wg,
    unsigned slot) {
    if (!rt_ready() || !img || wg == 0u || items == 0u || (items % wg) != 0u) return -EINVAL;
    if (n_ptrs > 0u && !ptrs) return -EINVAL;
    const uint32_t groups = static_cast<uint32_t>(items / wg);
    const uint32_t ka_bytes = lggpu_rt_kernel_kernarg_bytes(img);
    std::vector<uint8_t> ka(ka_bytes + 64u, 0);
    if (!lggpu_rt_kernel_build_kernarg(img, ptrs, n_ptrs, ka.data(), ka.size(), items, groups, wg)) {
        return -EINVAL;
    }
    return launch_1d_with_kernarg(img, ka, items, wg, slot);
}

int lggpu_rt_launch_typed_1d(
    const lggpu_kernel_image* img,
    const uint64_t* ptrs,
    uint32_t n_ptrs,
    const uint32_t* scalars,
    uint32_t n_scalars,
    uint64_t items,
    uint32_t wg,
    unsigned slot) {
    if (!rt_ready() || !img || wg == 0u || items == 0u || (items % wg) != 0u) return -EINVAL;
    if ((n_ptrs > 0u && !ptrs) || (n_scalars > 0u && !scalars)) return -EINVAL;
    const uint32_t arg_count = lggpu_rt_kernel_arg_count(img);
    if (arg_count != n_ptrs + n_scalars) return -EINVAL;
    const uint32_t ka_bytes = lggpu_rt_kernel_kernarg_bytes(img);
    std::vector<uint8_t> ka(ka_bytes + 64u, 0);
    uint32_t pi = 0u;
    uint32_t si = 0u;
    uint32_t args_end = 0u;
    for (uint32_t i = 0; i < arg_count; ++i) {
        lggpu_kernel_arg_desc desc{};
        if (!lggpu_rt_kernel_arg(img, i, &desc)) return -EINVAL;
        if (desc.size == 0u || desc.size > 8u ||
            static_cast<size_t>(desc.off) + desc.size > ka.size()) {
            return -EINVAL;
        }
        if (desc.kind == 1u) {
            if (pi >= n_ptrs || desc.size != 8u) return -EINVAL;
            std::memcpy(ka.data() + desc.off, &ptrs[pi++], 8u);
        } else {
            if (si >= n_scalars || desc.size != 4u) return -EINVAL;
            std::memcpy(ka.data() + desc.off, &scalars[si++], 4u);
        }
        if (desc.off + desc.size > args_end) args_end = desc.off + desc.size;
    }
    const uint32_t rec_off = (args_end + 7u) & ~7u;
    /* lggpu_rt_write_geom_record() writes the 100-byte record at rec_off. */
    if (static_cast<size_t>(rec_off) + 100u > ka.size()) return -EINVAL;
    const uint32_t groups = static_cast<uint32_t>(items / wg);
    lggpu_rt_write_record(ka.data(), rec_off, items, groups, wg);
    return launch_1d_with_kernarg(img, ka, items, wg, slot);
}
