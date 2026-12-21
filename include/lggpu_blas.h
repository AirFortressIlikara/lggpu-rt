/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_BLAS_H
#define LGGPU_BLAS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lggpu_rt_pack.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Cache / Weight Invalidation ---------------------------------------- */
void lggpu_blas_note_weight_version(const void* ptr, uint32_t ver);
void lggpu_blas_forget_weight(const void* ptr);
void lggpu_blas_invalidate_range(const void* cpu_lo, size_t size);
void lggpu_blas_clear_caches(void);

/* Host LSX quantize / pack / dequant primitives live in lggpu_rt_pack.h. */

/* ---- Decode GEMV (m = 1): INT8 (v12u) & INT4 group_size=128 (v13u) ---- */
bool lggpu_gemv_i8_preferred(int64_t n, int64_t k);
bool lggpu_gemv_i8_geometry(int64_t n, int64_t k, int64_t* out_ktier, int64_t* out_npad);

/* Pre-pack weight into in-place BO (requires np==n and k_tier==k and k%32==0). */
bool lggpu_gemv_i8_register_inplace(const void* w_ptr, uint64_t w_va, size_t w_bytes);

/* Synchronous GEMV: y[n] = (W_i8[n, k] * x[k]) * scale[n] (+ bias[n] if non-NULL).
 * Optional direct VA (0 = copy through staging BOs). */
bool lggpu_gemv_i8(
    int64_t n,
    int64_t k,
    const int8_t* w_nk,
    const float* scale,
    const float* x,
    float* y,
    const float* bias,
    uint64_t scale_va,
    uint64_t y_va);
bool lggpu_gemv_i8_batch(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* w_nk,
    const float* scale,
    const float* x,
    int64_t x_stride,
    float* y,
    int64_t y_stride,
    const float* bias);

bool lggpu_gemv_i4_preferred(int64_t n, int64_t k);
bool lggpu_gemv_i4_geometry(int64_t n, int64_t k, int64_t* out_ktier, int64_t* out_npad);

/* Synchronous 4-bit GEMV: W_q4[n, k/2], scales[n, k/128], x[k] -> y[n] (+ bias). */
bool lggpu_gemv_i4(
    int64_t n,
    int64_t k,
    const uint8_t* w_q4,
    const float* scales,
    const float* x,
    float* y,
    const float* bias,
    uint64_t y_va);

/* Native Q4_K GEMV: w_q4k points to raw ggml block_q4_K rows [n][k/256] (144 B per 256 weights).
 * Requires k % 256 == 0. Optional y_va (0 = staging BO). */
bool lggpu_gemv_q4k_preferred(int64_t n, int64_t k);
bool lggpu_gemv_q4k(
    int64_t n,
    int64_t k,
    const void* w_q4k,
    const float* x,
    float* y,
    const float* bias,
    uint64_t y_va);
bool lggpu_gemv_q4k_multi(
    int count,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_q4k_list,
    const float* x,
    float* const* y_list,
    const float* const* bias_list);
bool lggpu_gemv_q4k_batch(
    int64_t m,
    int64_t n,
    int64_t k,
    const void* w_q4k,
    const float* x,
    int64_t x_stride,
    float* y,
    int64_t y_stride,
    const float* bias);
bool lggpu_gemv_q4k_multi_batch(
    int count,
    int64_t m,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_q4k_list,
    const float* x,
    int64_t x_stride,
    float* const* y_list,
    const int64_t* y_stride_list,
    const float* const* bias_list);

/* Native Q6_K GEMV: w_q6k points to raw ggml block_q6_K rows [n][k/256] (210 B per 256 weights).
 * Requires k % 256 == 0. Optional y_va (0 = staging BO). */
bool lggpu_gemv_q6k_preferred(int64_t n, int64_t k);
bool lggpu_gemv_q6k(
    int64_t n,
    int64_t k,
    const void* w_q6k,
    const float* x,
    float* y,
    const float* bias,
    uint64_t y_va);
bool lggpu_gemv_q6k_multi(
    int count,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_q6k_list,
    const float* x,
    float* const* y_list,
    const float* const* bias_list);
bool lggpu_gemv_q6k_batch(
    int64_t m,
    int64_t n,
    int64_t k,
    const void* w_q6k,
    const float* x,
    int64_t x_stride,
    float* y,
    int64_t y_stride,
    const float* bias);
bool lggpu_gemv_q6k_multi_batch(
    int count,
    int64_t m,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_q6k_list,
    const float* x,
    int64_t x_stride,
    float* const* y_list,
    const int64_t* y_stride_list,
    const float* const* bias_list);

/* ---- Prefill & General GEMM --------------------------------------------- */
bool lggpu_gemm_w8a8_preferred(int64_t m, int64_t k, int64_t n);
bool lggpu_gemm_f32_preferred(int64_t m, int64_t k, int64_t n);

/* Raw INT8 GEMM: A[m, k] x B[k, n] -> C_i32[m, n] (requires m%64==0, n%64==0, k%16==0). */
bool lggpu_gemm_i8_raw(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* a_mk,
    const int8_t* b_kn,
    int32_t* c_mn);

/* W8A8 Prefill GEMM: A_f32[m, k] x (W_nk[n, k] * w_scale[n]) -> out_f32[m, n] (+ bias[n]). */
bool lggpu_gemm_w8a8(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a_f32,
    const int8_t* w_nk,
    const float* w_scale,
    float* out_f32,
    const float* bias,
    uint64_t out_va,
    bool b_cache_ok);

typedef void (*lggpu_dequant_rows_f32_fn)(
    const void* user_ctx,
    int64_t row0,
    int64_t n_rows,
    int64_t k0,
    int64_t kc,
    float* dst_f32);

/* Lazy/streamed W8A8 Prefill GEMM: quantizes and packs B tile-by-tile directly
 * from dequant_fn on cache miss without retaining a dense [n, k] int8 array
 * on host.  `w_key` identifies the underlying weight buffer for caching and
 * invalidation; `w_scale[n]` is populated when `*w_scale_ready` is false. */
bool lggpu_gemm_w8a8_dequant(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a_f32,
    const void* w_key,
    lggpu_dequant_rows_f32_fn dequant_fn,
    const void* user_ctx,
    float* w_scale,
    bool* w_scale_ready,
    float* out_f32,
    const float* bias,
    uint64_t out_va,
    bool b_cache_ok);

/* W4A8 Prefill GEMM: A_f32[m, k] x (W_q4[n, k/2], w_scales[n, k/group_size]) -> out_f32[m, n] (+ bias[n]). */
bool lggpu_gemm_w4a8(
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size,
    const float* a_f32,
    const uint8_t* w_q4,
    const float* w_scales,
    float* out_f32,
    const float* bias,
    uint64_t out_va,
    bool b_cache_ok);

/* FP32 GEMM: A[m, k] (stride lda, 0=k) x B (row-major B[k, n] if !b_trans_nk else B[n, k]) -> C[m, n]. */
bool lggpu_gemm_f32(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a,
    int64_t lda,
    const float* b,
    bool b_trans_nk,
    float* c,
    const float* bias);

/* Extended FP32 GEMM: C_out = alpha * op(A) * op(B) + beta * C_in (+ bias).
 * Supports arbitrary lda/ldb/ldc (0 = tightly packed), A^T/B^T/C_in^T,
 * C_in == C_out aliasing, and optional B-tile LRU caching (b_cache_ok). */
bool lggpu_gemm_f32_ex(
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    const float* a,
    int64_t lda,
    bool a_trans_km,
    const float* b,
    int64_t ldb,
    bool b_trans_nk,
    float beta,
    const float* c_in,
    int64_t ldc_in,
    bool c_in_trans,
    float* c_out,
    int64_t ldc_out,
    const float* bias,
    bool b_cache_ok);

/* Batched FP32 GEMM: for each i in [0, batch),
 * C[c_offsets[i]] = alpha * op(A[a_offsets[i]]) * op(B[b_offsets[i]]) + beta * C[c_offsets[i]]. */
bool lggpu_gemm_f32_batch(
    int64_t batch,
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    const float* a,
    const size_t* a_offsets,
    int64_t lda,
    bool a_trans_km,
    const float* b,
    const size_t* b_offsets,
    int64_t ldb,
    bool b_trans_nk,
    float beta,
    float* c,
    const size_t* c_offsets,
    int64_t ldc,
    bool b_cache_ok);

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_BLAS_H */
