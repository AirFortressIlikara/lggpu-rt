/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_INTERNAL_H
#define LGGPU_RT_INTERNAL_H

#include "lggpu_rt.h"
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

struct lggpu_kcd_device;

typedef struct lggpu_transport_ops {
    lggpu_transport_kind kind;
    const char* name;
    int (*init)(int drm_fd);
    int (*prime)(void);
    int (*alloc_gtt)(uint64_t va, uint64_t size, lggpu_bo* out_bo);
    int (*alloc_vram)(uint64_t va, uint64_t size, lggpu_bo* out_bo);
    int (*free_bo)(const lggpu_bo* bo);
    int (*acquire)(void);
    void (*release)(void);
    int (*launch_run)(const lggpu_launch_params* p);
    void (*set_slot)(unsigned slot);
    int (*launch_submit)(const lggpu_launch_params* p);
    int (*wait)(void);
    int (*wait_slot)(unsigned slot);
    int (*sync)(void);
    bool (*async_mode)(void);
    int (*bo_in_flight)(uint64_t lo, uint64_t hi);
    uint32_t (*gpu_id)(void);
    uint64_t (*gpuvm_base)(void);
    uint64_t (*karg_va_slot)(unsigned slot);
} lggpu_transport_ops;

extern const lggpu_transport_ops g_lggpu_transport_kcd;
extern const lggpu_transport_ops g_lggpu_transport_userq;

const unsigned char* lggpu_rt_find_embedded_kernel(const char* name, size_t* out_size);
size_t lggpu_rt_embedded_kernel_count(void);
const char* lggpu_rt_embedded_fingerprint(void);

/* Pool & kernel registry internal entrypoints */
int lggpu_pool_init(const lggpu_transport_ops* tr, int drm_fd);
lggpu_bo* lggpu_pool_alloc_gtt(size_t bytes, bool zero_init);
void lggpu_pool_free_gtt(lggpu_bo* bo);
size_t lggpu_pool_release_free_list(void);
void lggpu_pool_gtt_stats(uint64_t* driver_bytes, uint64_t* next_va, uint64_t* free_bytes);

lggpu_bo* lggpu_vram_alloc(size_t bytes);
void lggpu_vram_free_slice(lggpu_bo* bo);
void lggpu_vram_stats(uint64_t* chunk_bytes, uint64_t* used_bytes, size_t* n_chunks);

void lggpu_notify_bo_free(const void* cpu_lo, size_t size);
void lggpu_rt_free_internal(lggpu_bo* bo);
uint64_t lggpu_rt_slot_karg_va(unsigned slot);

void lggpu_internal_invalidate_gemv_i8(uintptr_t lo, uintptr_t hi);
void lggpu_internal_invalidate_gemv_i4(uintptr_t lo, uintptr_t hi);
void lggpu_internal_invalidate_gemv_q4k(uintptr_t lo, uintptr_t hi);
void lggpu_internal_invalidate_gemv_q6k(uintptr_t lo, uintptr_t hi);
void lggpu_internal_invalidate_gemm_i8(uintptr_t lo, uintptr_t hi);
void lggpu_internal_clear_gemv_i8(void);
void lggpu_internal_clear_gemv_i4(void);
void lggpu_internal_clear_gemv_q4k(void);
void lggpu_internal_clear_gemv_q6k(void);
void lggpu_internal_clear_gemm_i8(void);
size_t lggpu_internal_trim_gemv_i8(size_t target_bytes);
size_t lggpu_internal_trim_gemv_i4(size_t target_bytes);
size_t lggpu_internal_trim_gemv_q4k(size_t target_bytes);
size_t lggpu_internal_trim_gemv_q6k(size_t target_bytes);
size_t lggpu_internal_trim_gemm_i8(size_t target_bytes);

/* Shared GEMM32 geometry helper used by gemm_i8 and gemm_f32 */
typedef struct lggpu_gemm32_geom {
    uint32_t rows_real;
    uint32_t cols;
    uint32_t blocks;
    uint32_t gmagic;
    uint32_t gshift;
    uint32_t groups;
    uint32_t items;
    uint32_t grid;
    uint32_t waves;
} lggpu_gemm32_geom;

static inline bool lggpu_gemm32_compute_geom(int64_t m, int64_t k, int64_t n, lggpu_gemm32_geom* g) {
    if (m <= 0 || n <= 0 || k <= 0) return false;
    if ((m % 64) != 0 || (n % 64) != 0 || (k % 16) != 0) return false;
    const uint32_t rows_real = (uint32_t)(m / 64);
    const uint32_t cols = (uint32_t)(n / 64);
    uint32_t gshift = 16;
    while ((1ull << gshift) < (unsigned long long)rows_real * 65536ull) {
        ++gshift;
    }
    const uint32_t gmagic = (uint32_t)(((1ull << gshift) + rows_real - 1u) / rows_real);
    const uint64_t blocks = (uint64_t)rows_real * cols;
    if (blocks == 0 || blocks > 2048 || blocks > 0xffffu) return false;
    uint32_t waves = 16;
    while (waves > 1 && (blocks % waves) != 0) {
        waves /= 2;
    }
    g->rows_real = rows_real;
    g->cols = cols;
    g->blocks = (uint32_t)blocks;
    g->gmagic = gmagic;
    g->gshift = gshift;
    g->groups = (uint32_t)(blocks / waves);
    g->items = (uint32_t)(blocks * 32);
    g->grid = 32u * waves;
    g->waves = waves;
    return true;
}

static inline bool lggpu_env_flag(const char* name, bool def_val) {
    if (!name) return def_val;
    const char* v = getenv(name);
    if (!v || !*v) return def_val;
    return v[0] != '0';
}

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_RT_INTERNAL_H */
