/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_BLAS_H
#define LGGPU_BLAS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Cache / Weight Invalidation ---------------------------------------- */
void lggpu_blas_note_weight_version(const void* ptr, uint32_t ver);
void lggpu_blas_forget_weight(const void* ptr);
void lggpu_blas_invalidate_range(const void* cpu_lo, size_t size);
void lggpu_blas_clear_caches(void);

/* ---- Host LSX Quantize / Pack / Dequant Primitives ---------------------- */
void lggpu_quant_rowwise_f32_i8(
    const float* x,
    int8_t* q_out,
    float* a_scale,
    int64_t m,
    int64_t k);

void lggpu_quant_rowwise_f32_i8_stats(
    const float* x,
    int8_t* q_out,
    float* a_scale,
    float* row_amax,
    float* row_sabs,
    int64_t m,
    int64_t k);

float lggpu_quant_row_f32_i8_clamped(
    const float* x_row,
    int8_t* q_row,
    int64_t k,
    float clamp_amax);

void lggpu_quant_rowwise_slice_f32_i8(
    const float* x,
    int8_t* q_out,
    float* a_scale,
    int64_t m,
    int64_t k_src,
    int64_t k_off,
    int64_t kc);

void lggpu_pack_a_i8(
    const int8_t* a,
    int64_t m_real,
    int64_t m_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed);

void lggpu_pack_b_nk_i8(
    const int8_t* w_nk,
    int64_t n_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed);

void lggpu_pack_b_nk_i4_to_i8(
    const uint8_t* w_packed,
    const float* scales,
    int64_t group_size,
    int64_t n_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed,
    float* w_chunk_scale);

void lggpu_dequant_c_i32_f32(
    const int32_t* acc,
    const float* a_scale,
    const float* w_scale,
    float* out,
    int64_t m,
    int64_t n_total,
    int64_t n_off,
    int64_t nc);

void lggpu_dequant_c_i32_f32_strided(
    const int32_t* acc,
    int64_t acc_stride,
    const float* a_scale,
    const float* w_scale_slice,
    float* out,
    int64_t m,
    int64_t n_total,
    int64_t n_off,
    int64_t nc);

void lggpu_add_i32_strided(
    int32_t* dst,
    const int32_t* src,
    int64_t m,
    int64_t nc_real,
    int64_t src_stride);

void lggpu_add_bias_rows_strided_f32(
    float* out,
    int64_t ldc,
    const float* bias,
    int64_t m,
    int64_t nc);

void lggpu_pack_gemv_i8_u4(
    const int8_t* w_nk,
    int64_t n,
    int64_t np,
    int64_t k,
    int64_t k_tier,
    uint8_t* dst);

void lggpu_unpack_gemv_i8_u4(
    const uint8_t* packed,
    int64_t n,
    int64_t k,
    int8_t* dst);

void lggpu_pack_gemv_i4_q4(
    const uint8_t* w_q4,
    const float* s,
    int64_t n,
    int64_t np,
    int64_t k,
    int64_t k_tier,
    uint8_t* w_dst,
    float* s_dst);

void lggpu_prepare_gemv_i4_x(
    int64_t k,
    int64_t k_tier,
    const float* x,
    float* x_dev);

float lggpu_lsx_sum_f32(const float* x, int64_t n);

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

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_BLAS_H */
