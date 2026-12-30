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
 * Requires k % 256 == 0. y_va is a hint: when non-zero, n == padded np and no K
 * split is used, the kernel writes y_va directly; otherwise a staging BO is
 * used and the result is copied to y. */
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
 * Requires k % 256 == 0. y_va is a hint: when non-zero, n == padded np and no K
 * split is used, the kernel writes y_va directly; otherwise a staging BO is
 * used and the result is copied to y. */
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

/* Native Strata S6_K GEMV: w_s6k points to raw S6_K rows [n][k/256] (198 B per 256 weights).
 * Requires k % 256 == 0. Activations are quantized per 64-element group matching BlockQ8_1_G64. */
bool lggpu_gemv_s6k_preferred(int64_t n, int64_t k);
bool lggpu_gemv_s6k(
    int64_t n,
    int64_t k,
    const void* w_s6k,
    const float* x,
    float* y,
    const float* bias,
    uint64_t y_va);
bool lggpu_gemv_s6k_multi(
    int count,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_s6k_list,
    const float* x,
    float* const* y_list,
    const float* const* bias_list);
bool lggpu_gemv_s6k_batch(
    int64_t m,
    int64_t n,
    int64_t k,
    const void* w_s6k,
    const float* x,
    int64_t x_stride,
    float* y,
    int64_t y_stride,
    const float* bias);
bool lggpu_gemv_s6k_multi_batch(
    int count,
    int64_t m,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_s6k_list,
    const float* x,
    int64_t x_stride,
    float* const* y_list,
    const int64_t* y_stride_list,
    const float* const* bias_list);

/* Native Strata S8_K GEMV: w_s8k points to raw S8_K rows [n][k/256] (262 B per 256 weights).
 * Requires k % 256 == 0. Activations are quantized per 64-element group matching BlockQ8_1_G64. */
bool lggpu_gemv_s8k_preferred(int64_t n, int64_t k);
bool lggpu_gemv_s8k(
    int64_t n,
    int64_t k,
    const void* w_s8k,
    const float* x,
    float* y,
    const float* bias,
    uint64_t y_va);
bool lggpu_gemv_s8k_multi(
    int count,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_s8k_list,
    const float* x,
    float* const* y_list,
    const float* const* bias_list);
bool lggpu_gemv_s8k_batch(
    int64_t m,
    int64_t n,
    int64_t k,
    const void* w_s8k,
    const float* x,
    int64_t x_stride,
    float* y,
    int64_t y_stride,
    const float* bias);
bool lggpu_gemv_s8k_multi_batch(
    int count,
    int64_t m,
    const int64_t* n_list,
    int64_t k,
    const void* const* w_s8k_list,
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

bool lggpu_gemm_w8a8_ex(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a_f32,
    const int8_t* w_nk,
    const float* w_scale,
    float* out_f32,
    const float* bias,
    uint64_t out_va,
    bool b_cache_ok,
    bool skip_outlier_guard);

/* W8A8 INT8 MMA GEMM taking pre-quantized row-major int8 activations and
 * per-row float scales (skips float->int8 quantization and outlier guard). */
bool lggpu_gemm_w8a8_prequant_a(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* a_i8,
    const float* a_scale,
    const int8_t* w_nk,
    const float* w_scale,
    float* out_f32,
    const float* bias,
    uint64_t out_va,
    bool b_cache_ok);

/* 3-stage W8A8 INT8 MMA GQA/MHA prefill attention:
 * Stacks each KV head's query group (group * seq) into big GEMMs for Q*K^T
 * and P*V, using LSX masked softmax in between.  P*V internally disables the
 * activation outlier guard because softmax probabilities in [0,1] are bounded
 * and peaked on causal rows.  Strides are in bytes. */
bool lggpu_attn_prefill_w8a8(
    int64_t seq,
    int64_t n_kv,
    int64_t n_q_heads,
    int64_t n_kv_heads,
    int64_t head_dim,
    float scale,
    const float* q,
    size_t q_nb1,
    size_t q_nb2,
    const void* k,
    size_t k_nb1,
    size_t k_nb2,
    bool k_is_f16,
    const void* v,
    size_t v_nb1,
    size_t v_nb2,
    bool v_is_f16,
    const uint16_t* mask_f16,
    size_t mask_nb1,
    float* out,
    size_t out_nb1,
    size_t out_nb2);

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

/* W4A8 Prefill GEMM: A_f32[m, k] x (W_q4[n, k/2], w_scales[n, k/group_size]) -> out_f32[m, n] (+ bias[n]).
 * Requires group_size to be a multiple of 16 and to divide k. */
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
 * C_in == C_out aliasing, and optional B-tile LRU caching (b_cache_ok).
 * A NULL c_in is treated as zero C regardless of beta. */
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

/* ---- FP32 Math / NN Primitives (LSX + scalar fallback) ----------------- */
bool lggpu_add_f32(float* dst, const float* a, const float* b, int64_t n);
bool lggpu_mul_f32(float* dst, const float* a, const float* b, int64_t n);
/* BLAS Level-1: y[i] += alpha * x[i]. */
bool lggpu_axpy_f32(float* y, const float* x, float alpha, int64_t n);
/* BLAS Level-1: dot product sum_i a[i] * b[i]. */
bool lggpu_dot_f32(float* out, const float* a, const float* b, int64_t n);
/* BLAS Level-1: dst[i] = alpha * src[i]. */
bool lggpu_scale_f32(float* dst, const float* src, float alpha, int64_t n);
/* Adds bias[r] to every element of row r in dst[rows, cols] in-place. */
bool lggpu_bias_add_f32(float* dst, const float* bias, int64_t rows, int64_t cols);
bool lggpu_relu_f32(float* dst, const float* src, int64_t n);
bool lggpu_sigmoid_f32(float* dst, const float* src, int64_t n);
bool lggpu_tanh_f32(float* dst, const float* src, int64_t n);
bool lggpu_silu_f32(float* dst, const float* src, int64_t n);
bool lggpu_gelu_f32(float* dst, const float* src, int64_t n);
bool lggpu_swiglu_f32(float* dst, const float* gate, const float* up, int64_t n);
bool lggpu_softmax_f32(float* dst, const float* src, int64_t rows, int64_t cols);
bool lggpu_rmsnorm_f32(
    float* dst,
    const float* src,
    const float* weight,
    int64_t rows,
    int64_t cols,
    float eps);
bool lggpu_layernorm_f32(
    float* dst,
    const float* src,
    const float* weight,
    const float* bias,
    int64_t rows,
    int64_t cols,
    float eps);
/* In-place NeoX/half-split RoPE for [n_heads, head_dim] at token position `pos`. */
bool lggpu_rope_f32(
    float* x,
    int64_t pos,
    int64_t n_heads,
    int64_t head_dim,
    int64_t rope_dim,
    float freq_base);
/* In-place interleaved RoPE (pairs (x[2i], x[2i+1])) for [n_heads, head_dim] at `pos`. */
bool lggpu_rope_interleaved_f32(
    float* x,
    int64_t pos,
    int64_t n_heads,
    int64_t head_dim,
    int64_t rope_dim,
    float freq_base);
/* Scaled Dot-Product Attention (online softmax, GQA/MQA, optional causal/additive mask).
 * Layout: Q[batch, n_q_heads, q_len, head_dim], K/V[batch, n_kv_heads, kv_len, head_dim],
 *         out[batch, n_q_heads, q_len, head_dim].
 * mask (nullable): additive float mask of shape [q_len, kv_len] broadcast over batch/head.
 * scale <= 0.0f defaults to 1 / sqrt(head_dim).
 * causal uses lower-right alignment: mask out k_pos > (kv_len - q_len) + q_pos. */
bool lggpu_sdpa_f32(
    float* out,
    const float* q,
    const float* k,
    const float* v,
    const float* mask,
    int64_t batch,
    int64_t n_q_heads,
    int64_t n_kv_heads,
    int64_t q_len,
    int64_t kv_len,
    int64_t head_dim,
    float scale,
    bool causal);
/* GQA-fused single-token KV-cache decode attention (FP32 KV).
 * Layout: Q[n_q_heads, head_dim], K/V[n_kv_heads, max_kv_len, head_dim], out[n_q_heads, head_dim].
 * kv_stride_head is elements per KV head (0 defaults to kv_len * head_dim).
 * window > 0 restricts attention to [max(0, kv_len - window), kv_len). */
bool lggpu_gqa_decode_f32(
    float* out,
    const float* q,
    const float* k_cache,
    const float* v_cache,
    int64_t n_q_heads,
    int64_t n_kv_heads,
    int64_t kv_len,
    int64_t kv_stride_head,
    int64_t head_dim,
    float scale,
    int64_t window);
/* GQA-fused single-token KV-cache decode attention with IEEE FP16 K/V cache. */
bool lggpu_gqa_decode_f16kv_f32(
    float* out,
    const float* q,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
    int64_t n_q_heads,
    int64_t n_kv_heads,
    int64_t kv_len,
    int64_t kv_stride_head,
    int64_t head_dim,
    float scale,
    int64_t window);
/* Append [n_kv_heads, seq_len, head_dim] FP32 K/V into [n_kv_heads, max_kv_len, head_dim] cache at pos_offset. */
bool lggpu_kv_append_f32(
    float* k_cache,
    float* v_cache,
    const float* k_new,
    const float* v_new,
    int64_t n_kv_heads,
    int64_t seq_len,
    int64_t pos_offset,
    int64_t max_kv_len,
    int64_t head_dim);
/* Convert and append [n_kv_heads, seq_len, head_dim] FP32 K/V into IEEE FP16 KV cache at pos_offset. */
bool lggpu_kv_append_f16_from_f32(
    uint16_t* k_cache_f16,
    uint16_t* v_cache_f16,
    const float* k_new,
    const float* v_new,
    int64_t n_kv_heads,
    int64_t seq_len,
    int64_t pos_offset,
    int64_t max_kv_len,
    int64_t head_dim);
/* Scaled Dot-Product Attention reading IEEE FP16 K/V cache directly (same layout as lggpu_sdpa_f32). */
bool lggpu_sdpa_f16kv_f32(
    float* out,
    const float* q,
    const uint16_t* k_f16,
    const uint16_t* v_f16,
    const float* mask,
    int64_t batch,
    int64_t n_q_heads,
    int64_t n_kv_heads,
    int64_t q_len,
    int64_t kv_len,
    int64_t head_dim,
    float scale,
    bool causal);
/* In-place per-head RMSNorm for [n_heads, head_dim] (Qwen3/Qwen4/Gemma QK-norm).
 * If weight != nullptr, scales by (add_one ? 1.0f + weight[i] : weight[i]). */
bool lggpu_qk_norm_f32(
    float* x,
    const float* weight,
    int64_t n_heads,
    int64_t head_dim,
    float eps,
    bool add_one);
/* Token embedding lookup: ids[seq_len] into table[vocab, dim] -> out[seq_len, dim]. */
bool lggpu_embedding_f32(
    float* out,
    const float* table,
    const int32_t* ids,
    int64_t seq_len,
    int64_t vocab,
    int64_t dim);
/* Fused GeGLU activation: dst[i] = GELU_tanh(gate[i]) * up[i]. */
bool lggpu_geglu_f32(float* dst, const float* gate, const float* up, int64_t n);

/* ---- Training Operators (Loss, Backward, Optimizer) --------------------- */
/* Fused Cross-Entropy loss (+ optional gradient w.r.t. logits) for logits[rows, cols].
 * Targets with value == ignore_index are skipped; mean is over valid rows. */
bool lggpu_cross_entropy_f32(
    float* out_loss,
    float* grad_logits,
    const float* logits,
    const int32_t* targets,
    int64_t rows,
    int64_t cols,
    int32_t ignore_index);
/* SiLU backward: dx[i] = dy[i] * d/dx(silu(x[i])). */
bool lggpu_silu_backward_f32(float* dx, const float* dy, const float* x, int64_t n);
/* GELU (tanh approx) backward: dx[i] = dy[i] * d/dx(gelu_tanh(x[i])). */
bool lggpu_gelu_backward_f32(float* dx, const float* dy, const float* x, int64_t n);
/* RMSNorm backward: computes dx[rows, cols] and optionally accumulates dw[cols]. */
bool lggpu_rmsnorm_backward_f32(
    float* dx,
    float* dw,
    const float* dy,
    const float* x,
    const float* weight,
    int64_t rows,
    int64_t cols,
    float eps);
/* Fused AdamW step (in-place update of param, m, v with bias correction and decoupled weight decay). */
bool lggpu_adamw_step_f32(
    float* param,
    float* m,
    float* v,
    const float* grad,
    int64_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int64_t step);
/* LayerNorm backward: computes dx[rows, cols] and optionally accumulates dw[cols], db[cols]. */
bool lggpu_layernorm_backward_f32(
    float* dx,
    float* dw,
    float* db,
    const float* dy,
    const float* x,
    const float* weight,
    int64_t rows,
    int64_t cols,
    float eps);
/* Softmax backward (takes forward softmax output y[rows, cols]). */
bool lggpu_softmax_backward_f32(
    float* dx,
    const float* dy,
    const float* y,
    int64_t rows,
    int64_t cols);
/* SwiGLU backward: forward y = silu(gate) * up. */
bool lggpu_swiglu_backward_f32(
    float* dgate,
    float* dup,
    const float* dy,
    const float* gate,
    const float* up,
    int64_t n);
/* GeGLU backward: forward y = gelu_tanh(gate) * up. */
bool lggpu_geglu_backward_f32(
    float* dgate,
    float* dup,
    const float* dy,
    const float* gate,
    const float* up,
    int64_t n);
/* Embedding backward: accumulates dy[seq_len, dim] into dtable[vocab, dim] at indices ids[seq_len]. */
bool lggpu_embedding_backward_f32(
    float* dtable,
    const float* dy,
    const int32_t* ids,
    int64_t seq_len,
    int64_t vocab,
    int64_t dim);
/* SGD step (matches torch.optim.SGD with optional momentum, dampening, weight decay, nesterov). */
bool lggpu_sgd_step_f32(
    float* param,
    float* momentum_buf,
    const float* grad,
    int64_t n,
    float lr,
    float momentum,
    float dampening,
    float weight_decay,
    bool nesterov);
/* Fused MSE loss (+ optional gradient w.r.t. pred): mean((pred - target)^2). */
bool lggpu_mse_loss_f32(
    float* out_loss,
    float* grad_pred,
    const float* pred,
    const float* target,
    int64_t n);
/* Fused numerically-stable BCEWithLogits loss (+ optional gradient w.r.t. logits). */
bool lggpu_bce_with_logits_f32(
    float* out_loss,
    float* grad_logits,
    const float* logits,
    const float* target,
    int64_t n);
/* Inverted Dropout forward (mask[i] is 0.0f or 1.0f; uses deterministic seed). */
bool lggpu_dropout_f32(
    float* dst,
    float* mask,
    const float* src,
    int64_t n,
    float p,
    uint64_t seed);
/* Inverted Dropout backward: dx[i] = dy[i] * mask[i] / (1 - p). */
bool lggpu_dropout_backward_f32(
    float* dx,
    const float* dy,
    const float* mask,
    int64_t n,
    float p);
/* NCHW MaxPool2d backward (accumulates into dx using forward argmax indices from input). */
bool lggpu_maxpool2d_backward_f32(
    float* dx,
    const float* dy,
    const float* input,
    int64_t n,
    int64_t c,
    int64_t h_in,
    int64_t w_in,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w);
/* NCHW Global Average Pool backward: [n, c] -> [n, c, h, w]. */
bool lggpu_global_avgpool2d_backward_f32(
    float* dx,
    const float* dy,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w);
/* NCHW Conv2d input backward (groups == 1, reuses col2im). */
bool lggpu_conv2d_backward_input_f32(
    float* dinput,
    const float* doutput,
    const float* weight,
    int64_t n,
    int64_t c_in,
    int64_t h_in,
    int64_t w_in,
    int64_t c_out,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w);
/* NCHW Conv2d weight (+ optional bias) backward (groups == 1, reuses im2col). */
bool lggpu_conv2d_backward_weight_f32(
    float* dweight,
    float* dbias,
    const float* doutput,
    const float* input,
    int64_t n,
    int64_t c_in,
    int64_t h_in,
    int64_t w_in,
    int64_t c_out,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w);
/* GPU-accelerated NCHW Conv2d input backward (uses lggpu_gemm_f32_ex + col2im, falls back to CPU). */
bool lggpu_conv2d_backward_input_gpu_f32(
    float* dinput,
    const float* doutput,
    const float* weight,
    int64_t n,
    int64_t c_in,
    int64_t h_in,
    int64_t w_in,
    int64_t c_out,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w);
/* GPU-accelerated NCHW Conv2d weight (+ optional bias) backward (uses im2col + lggpu_gemm_f32_ex, falls back to CPU). */
bool lggpu_conv2d_backward_weight_gpu_f32(
    float* dweight,
    float* dbias,
    const float* doutput,
    const float* input,
    int64_t n,
    int64_t c_in,
    int64_t h_in,
    int64_t w_in,
    int64_t c_out,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w);

/* ---- Additional CV Operators -------------------------------------------- */
/* NCHW 2D padding: mode 0 = constant(value), 1 = reflect, 2 = replicate. */
bool lggpu_pad2d_f32(
    float* dst,
    const float* src,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w,
    int64_t pad_top,
    int64_t pad_bottom,
    int64_t pad_left,
    int64_t pad_right,
    int mode,
    float value);
/* NCHW nearest-neighbor resize. */
bool lggpu_resize_nearest_f32(
    float* dst,
    const float* src,
    int64_t n,
    int64_t c,
    int64_t h_in,
    int64_t w_in,
    int64_t h_out,
    int64_t w_out);
/* NCHW -> NHWC layout transpose. */
bool lggpu_transpose_nchw_nhwc_f32(
    float* dst,
    const float* src,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w);
/* NHWC -> NCHW layout transpose. */
bool lggpu_transpose_nhwc_nchw_f32(
    float* dst,
    const float* src,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w);
/* Single-image CHW -> [c*kh*kw, h_out*w_out] im2col. */
bool lggpu_im2col_f32(
    float* col,
    const float* im,
    int64_t c,
    int64_t h,
    int64_t w,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w);
/* Single-image [c*kh*kw, h_out*w_out] -> CHW col2im (zeroes im then scatter-adds). */
bool lggpu_col2im_f32(
    float* im,
    const float* col,
    int64_t c,
    int64_t h,
    int64_t w,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w);
/* NCHW GroupNorm: optional weight[c] and bias[c] (nullable). Requires c % num_groups == 0. */
bool lggpu_groupnorm_f32(
    float* dst,
    const float* src,
    const float* weight,
    const float* bias,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w,
    int64_t num_groups,
    float eps);
/* NCHW bilinear resize (supports align_corners). */
bool lggpu_resize_bilinear_f32(
    float* dst,
    const float* src,
    int64_t n,
    int64_t c,
    int64_t h_in,
    int64_t w_in,
    int64_t h_out,
    int64_t w_out,
    bool align_corners);
/* Specialized NCHW depthwise conv2d (groups == c, optional bias). */
bool lggpu_depthwise_conv2d_f32(
    float* dst,
    const float* input,
    const float* weight,
    const float* bias,
    int64_t n,
    int64_t c,
    int64_t h_in,
    int64_t w_in,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w);
/* NCHW Global Average Pool: [n, c, h, w] -> [n, c]. */
bool lggpu_global_avgpool2d_f32(
    float* dst,
    const float* input,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w);
/* General NCHW FP32 Conv2d (supports stride, pad, dilation, groups, optional bias). */
bool lggpu_conv2d_f32(
    float* dst,
    const float* input,
    const float* weight,
    const float* bias,
    int64_t n,
    int64_t c_in,
    int64_t h_in,
    int64_t w_in,
    int64_t c_out,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w,
    int64_t groups);
/* GPU-accelerated NCHW FP32 Conv2d (im2col + lggpu_gemm_f32_ex, with automatic
 * fallback to lggpu_conv2d_f32 when small or declined). */
bool lggpu_conv2d_gpu_f32(
    float* dst,
    const float* input,
    const float* weight,
    const float* bias,
    int64_t n,
    int64_t c_in,
    int64_t h_in,
    int64_t w_in,
    int64_t c_out,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dil_h,
    int64_t dil_w,
    int64_t groups);
/* NCHW FP32 MaxPool2d. */
bool lggpu_maxpool2d_f32(
    float* dst,
    const float* input,
    int64_t n,
    int64_t c,
    int64_t h_in,
    int64_t w_in,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w);
/* NCHW FP32 AvgPool2d (count_include_pad=false: averages valid elements only). */
bool lggpu_avgpool2d_f32(
    float* dst,
    const float* input,
    int64_t n,
    int64_t c,
    int64_t h_in,
    int64_t w_in,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w);
/* Inference NCHW FP32 BatchNorm2d:
 * dst[n,c,h,w] = (input[n,c,h,w] - mean[c]) / sqrt(var[c] + eps) * gamma[c] + beta[c].
 * gamma and beta are optional (nullable). */
bool lggpu_batchnorm2d_f32(
    float* dst,
    const float* input,
    const float* mean,
    const float* var,
    const float* gamma,
    const float* beta,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w,
    float eps);

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_BLAS_H */
