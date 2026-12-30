/* Copyright (c) 2026 Ilikara <3435193369@qq.com>
 * SPDX-License-Identifier: MIT
 *
 * lggpu_kcd_launch.h -- pure glue: Mesa-compiled program -> KCD dispatch.
 * No Mesa types: the caller (lggpu_launch_grid) extracts fields. */
#ifndef LGGPU_KCD_LAUNCH_H
#define LGGPU_KCD_LAUNCH_H
#ifdef __cplusplus
extern "C" {
#endif
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#define LGGPU_KCD_KARG_VA 0x700010000ull
#define LGGPU_KCD_KI_COPY_OFF 0x800u
#define LGGPU_KCD_KI_SCRATCH_OFF 0x1000u
/* Native ABI 4 has no KI spill slots. Its optional logical-PC scheduler uses
 * 32 lanes * 32 bytes at KARG+0x1000: flag at +0, fallback memory at +16.
 * Both fit in the launcher's 8192-byte, fully zeroed argument allocation.
 * The narrow NIR route uses this region for KI slots instead; the routes
 * cannot share a dispatch. No application argument extends into this area. */
/* Software local storage is a distinct GTT allocation, not the experimental
 * SM window or hardware LDS. The shared launch lock owns reuse per group. */
#define LGGPU_KCD_LOCAL_VA 0x750000000ull
#define LGGPU_KCD_LOCAL_BYTES 32768u
#define LGGPU_KCD_MAX_KI_SLOTS 128u
/* Must match LGGPU_RT_RING_SLOTS in lggpu-rt/include/lggpu_rt.h;
 * transport_kcd.c asserts equality. */
#define LGGPU_KCD_RING_SLOTS 8u
struct lggpu_kcd_launch_spec {
  int drm_fd; /* Mesa screen fd: KCD must acquire its BO VM */
  uint64_t prog_va; /* shader->va */
  uint32_t sgpr, vgpr, priv, lds;
  const void* kernarg; /* info->input blob (copy is made) */
  uint32_t kernarg_size;
  uint32_t local_bytes;
  uint32_t ki_zext[LGGPU_KCD_MAX_KI_SLOTS];
  uint32_t ki_zext_count;
  uint32_t grid[3], wg[3]; /* items / threads per axis */
  /* Which 256-byte slot of the argument page this dispatch reads.  The vendor
   * kernel's whole argument set fits in 256 bytes (the page holds the m/n/k
   * words and two descriptor quads at 0x80/0x90), so several blocks can share
   * one page and go to the device in a single submission -- which is what the
   * 2048^3 shape needs: one submission per block measured 1.50 GFLOPS, and 704
   * blocks times 16.8 ms of submission latency accounts for all of it (journal
   * section 270). */
  uint32_t kernarg_slot;
  /* Queue this dispatch without submitting; the next call with defer_submit ==
   * 0 sends everything queued so far in one submission. */
  int defer_submit;
  /* 1 = the kernel provably never reads the group's shared-memory window, so
   * the launcher may skip zeroing the 128 KiB scratch object before this
   * dispatch.
   *
   * Why the zeroing exists: the vendor kernels stage operands through that
   * window and read them back with load_sm, so stale words from the previous
   * dispatch are visible to the next (journal section 502).  Why it is worth
   * skipping: the scratch is a private VRAM mapping written by the CPU at ~0.7
   * GB/s, so the 128 KiB memset costs ~190 us on EVERY dispatch -- measured
   * twice, with ORT_LGGPU_KCD_ZERO_SM=0 dropping one dispatch from 225 us to 35
   * us (work/gate0/G6-decode-gemv.md round 7).  Our own kernels (the gemv
   * family) declare no local memory and read only global pointers, so they can
   * say so.
   *
   * 0 keeps exactly the old behaviour, which is what every image we did not
   * write must keep -- the provider's gemm32/fgemm32 tiers do stage through SM.
   */
  uint32_t skip_sm_zero;
};
/* Convert the screen's still-empty DRM VM to KCD before Mesa maps any BO. */
int lggpu_kcd_launch_prepare(int drm_fd);
/* Open a KCD render node (preferred_node or "/dev/dri/renderD128", optionally
 * falling back to "/dev/kfd" when try_kfd_fallback != 0) and convert its
 * still-empty DRM VM to KCD via lggpu_kcd_launch_prepare(fd).
 * Returns the open fd (>= 0) on success, or -1 on failure (with positive errno
 * stored in *out_errno when non-NULL).  If lggpu_kcd_launch_prepare fails, the
 * opened fd is intentionally leaked for the process lifetime because closing it
 * there can block in loonggpu_vm_fini. */
int lggpu_kcd_launch_open_node(
    const char* preferred_node,
    int try_kfd_fallback,
    int* out_errno);
/* Lazily inits one device+queue; builds .kd + kernarg + the vendor's direct
 * (kernel_object) stream; submits.  Returns 0, or negative errno/status.  T1:
 * exactly one queue, ever.
 *
 * The launcher always builds the vendor's direct (kernel_object) shape: the
 * .kd BO holds the in-memory descriptor (absolute entry, geometry from the
 * packet), VDD's two config-word patches are applied, the 128 KiB private-VRAM
 * scratch object is referenced by the descriptor, and the 35-dword stream is
 * read straight out of that descriptor.  The agent-owned words are captured
 * inputs, not derivations, and are named together in the .c
 * (journal §167.2/§170/§171). */
int lggpu_kcd_launch_run(const struct lggpu_kcd_launch_spec* s);
/* Map the fixed-VA BOs and create the compute queue, without submitting work.
 *
 * Call it once every DRM mapping this process will make is done: the kernel's
 * restore worker can evict a queue created earlier.  Doing this at session
 * creation keeps the 250 ms settling interval out of the first inference call.
 * Idempotent; returns 0 when the device is ready. */
int lggpu_kcd_launch_prime(void);
/* Submit an arbitrary MCS stream through the launcher's own (driver-registered)
 * queue. A queue created outside this file is never consumed by the CP, which
 * is why a replay tool must use this rather than its own submit (journal
 * sections 460/461). */
int lggpu_kcd_launch_submit_raw(const uint32_t* stream, uint32_t ndwords);
/* The launcher's ring read pointer: 0 means the CP never fetched the stream. */
uint32_t lggpu_kcd_launch_rptr(void);
/* CPU pointers into the launcher's .kd and kernarg BOs, so a replay tool can
 * write a captured descriptor / argument block without mapping those fixed VAs
 * itself. */
void* lggpu_kcd_launch_kd_cpu(void);
void* lggpu_kcd_launch_karg_cpu(void);
uint64_t lggpu_kcd_launch_kd_va(void);
uint64_t lggpu_kcd_launch_karg_va(void);
uint64_t lggpu_kcd_launch_karg_va_slot(unsigned slot);
/* The device the launch path actually uses (NULL until launch_prepare).
 *
 * Buffers must be allocated through THIS device: initialising a second
 * lggpu_kcd_device on the same fd succeeds, but it is a different handle onto
 * the KCD side, and buffers allocated through it are not the ones the queue
 * resolves -- a launch whose arguments point at them completes only if the
 * kernel never touches the pointer (2026-11-07: a no-argument kernel completed
 * while the same kernel with one pointer argument timed out). */
struct lggpu_kcd_device* lggpu_kcd_launch_device(void);
/* Serialize program patching as well as submission on the shared KCD queue.
 * acquire waits for prior GPU completion before callers touch reusable BOs.
 *
 * The lock is recursive per thread: acquire/release may nest and release must
 * be paired with acquire.  A public launch primitive (run/submit/wait/sync/
 * set_slot/bo_in_flight) takes the lock for its own duration when the calling
 * thread does not already hold it.  A protocol that spans several calls
 * (set_slot + submit + wait, or patching reusable BOs) must hold
 * acquire()/release() across the whole sequence; otherwise another thread can
 * interleave between calls. */
int lggpu_kcd_launch_acquire(void);
void lggpu_kcd_launch_release(void);
/* Multi-slot submission ring.  LGGPU_KCD_RING_SLOTS (8) kernarg/descriptor
 * slots are available, each with its own completion page.  Slots 0 and 1 keep
 * the historical fixed VAs (slot 0 is the default; slot 1 is the second buffer
 * at 0x700080000 with completion page 0x700090000); slots 2..7 slice the ring
 * pools.  A caller selects a slot with lggpu_kcd_launch_set_slot() and must
 * not reuse it until the dispatch that used it has retired.
 *
 * The caller owns the protocol.  A chunked dispatch can alternate two or more
 * slots to write the next chunk's arguments while the previous one is still
 * executing, e.g.:
 *   acquire, slot 0 submit chunk 0, slot 1 submit chunk 1, wait_slot(0),
 *   slot 0 submit chunk 2, ...
 *
 * A submit does not wait.  The single queue retires in order, so when the
 * current slot is the most recently armed, lggpu_kcd_launch_wait() also covers
 * every earlier submit; lggpu_kcd_launch_wait_slot(slot) is the per-slot wait
 * needed before refilling a particular slot.  A caller that only uses
 * launch_run() keeps the old synchronous behaviour on slot 0
 * (work/lggpu-va-map.md, work/gemv-async-submit-design.md). */
void lggpu_kcd_launch_set_slot(unsigned slot);
int lggpu_kcd_launch_submit(const struct lggpu_kcd_launch_spec* s);
int lggpu_kcd_launch_wait(void);
/* Wait for the dispatch submitted through `slot` specifically.  Each slot owns
 * a completion page, because the arm value is a constant: two dispatches
 * writing the same word into one page cannot be told apart, so this is the only
 * way to ask whether the dispatch that used a slot has retired before refilling
 * it. */
int lggpu_kcd_launch_wait_slot(unsigned slot);
/* True when LGGPU_KCD_ASYNC is present in the environment.  The value is not
 * parsed (conventionally set to 1), so the switch is caught by presence, not by
 * its value.  Cached once; a caller uses it to decide whether a host-side read
 * needs a wait first. */
bool lggpu_kcd_async_mode(void);
/* Remaining launch tunables, sampled once with the rest of the table in
 * get_launch_env().  lggpu_kcd.c uses these accessors instead of calling
 * getenv() on every launch/allocation. */
int lggpu_kcd_launch_env_alloc_trace(void);
int lggpu_kcd_launch_env_stream_vendor(void);
int lggpu_kcd_launch_env_dump_stream(void);
const char* lggpu_kcd_launch_env_raw_packet(void);
const char* lggpu_kcd_launch_env_waves_per_group(void);
const char* lggpu_kcd_launch_env_cfg30(void);
const char* lggpu_kcd_launch_env_cfg34(void);
const char* lggpu_kcd_launch_env_prebuilt_kd(void);
/* Does any dispatch that could still be running reference [lo, hi)?  Scans the
 * argument pages of the armed ring slots; a raw submission makes the answer
 * "yes" for the rest of the process because its completion is not observable. */
int lggpu_kcd_launch_bo_in_flight(uint64_t lo, uint64_t hi);
/* Wait for the dispatch armed on the current slot, if it has not retired yet.
 * Returns 0 when nothing is in flight; cheap on the synchronous path because a
 * completed slot is recognised without touching the clock. */
int lggpu_kcd_launch_sync(void);
bool lggpu_kcd_primary_complete(const volatile uint64_t* word, uint64_t seq);

/* Completion state of the last armed dispatch.  The KCD completion word is a
 * RECORD whose word 0 goes 0 -> 0xffffffffffffffff only when the work is
 * FINISHED (journal 259), so a user fence must poll exactly this word; the CP's
 * fetch pointer is not a completion witness. */
/* Device time of the most recent submission, armed -> its completion word.
 * Zero before the first completion. */
int64_t lggpu_kcd_last_runtime_ns(void);

/* The completion-signal page: four free-running firmware counters at
 * +0x20/+0x28/+0x30/+0x38, with +0x38 - +0x30 the kernel's execution window
 * (journal 974).  NULL until the launch client has a device; only valid between
 * acquire and release. */
const volatile uint64_t* lggpu_kcd_launch_signal_cpu(void);

int lggpu_kcd_launch_completion(
    volatile uint64_t** word,
    uint64_t* before,
    int64_t* armed_ns,
    uint64_t* seq);

/* Initialize a KCD launch spec with zeroed optional fields and 1-D grid/wg
 * geometry (grid={grid_x,1,1}, wg={wg_x,1,1}). */
static inline void lggpu_kcd_launch_spec_init(
    struct lggpu_kcd_launch_spec* spec,
    int drm_fd,
    uint64_t prog_va,
    uint32_t sgpr,
    uint32_t vgpr,
    uint32_t lds,
    const void* kernarg,
    uint32_t kernarg_size,
    uint32_t grid_x,
    uint32_t wg_x) {
  if (!spec) return;
  memset(spec, 0, sizeof(*spec));
  spec->drm_fd = drm_fd;
  spec->prog_va = prog_va;
  spec->sgpr = sgpr;
  spec->vgpr = vgpr;
  spec->lds = lds;
  spec->kernarg = kernarg;
  spec->kernarg_size = kernarg_size;
  spec->grid[0] = grid_x;
  spec->grid[1] = 1u;
  spec->grid[2] = 1u;
  spec->wg[0] = wg_x;
  spec->wg[1] = 1u;
  spec->wg[2] = 1u;
}
#ifdef __cplusplus
}
#endif
#endif
