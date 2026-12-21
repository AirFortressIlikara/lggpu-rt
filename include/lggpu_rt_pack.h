/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_PACK_H
#define LGGPU_RT_PACK_H

/*
 * Shared host LSX quantize, tile-pack, GEMV-pack and accumulator-dequantize
 * primitives implementing the LG200 .lgb kernel data contracts.
 *
 * Consumers (lggpu_blas and PyTorch aten/native/lggpu) compile
 * lggpu-rt/src/pack_lsx.cpp directly against this header so packing layouts and
 * LSX/OpenMP fast paths have a single source of truth.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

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

void lggpu_dequant_tp_i8_f32(
    const int8_t* w,
    const float* scale,
    float* b_dst,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int64_t n_off,
    int64_t nc);

void lggpu_dequant_tp_i4_f32(
    const uint8_t* w_packed,
    const float* scales,
    float* b_dst,
    int64_t k_src,
    int64_t group_size,
    int64_t k_off,
    int64_t kc,
    int64_t n_off,
    int64_t nc);

void lggpu_w4_column_f32(
    const uint8_t* w_packed,
    const float* scales,
    int64_t n,
    int64_t k_src,
    int64_t group_size,
    int64_t k_col,
    float* out);

void lggpu_dequant_c_i32_f32_acc(
    const int32_t* c_dev,
    int64_t c_stride,
    const float* a_scale,
    const float* w_scale,
    float* out,
    int64_t m,
    int64_t n_total,
    int64_t n_off,
    int64_t nc,
    int accumulate);

void lggpu_col_to_nchw_bias_f32(
    const float* gemm_out,
    const float* bias,
    float* out,
    int64_t oc,
    int64_t ohw,
    int64_t row_start,
    int64_t row_count);

void lggpu_pack_b_kn_i4_to_i8(
    const uint8_t* w_packed,
    const float* scales,
    int64_t group_size,
    int64_t col_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t row_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed,
    float* w_chunk_scale);

void lggpu_pack_b_kn_i8(
    const int8_t* w_i8,
    int64_t col_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t row_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed);

void lggpu_quant_rowwise_scaled_slice_f32_i8(
    const float* dy,
    const float* w_scale,
    int8_t* q_out,
    float* a_scale,
    int64_t m,
    int64_t n_src,
    int64_t n_off,
    int64_t nc);

void lggpu_im2col_quant_2d_dil_i8(
    const float* in,
    int8_t* q_out,
    float* a_scale,
    int64_t ic,
    int64_t H,
    int64_t W,
    int64_t kh,
    int64_t kw,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t oh,
    int64_t ow,
    int64_t row_start,
    int64_t row_count);

void lggpu_dequant_c_i32_to_nchw_bias_f32(
    const int32_t* acc,
    const int32_t* c_dev,
    int64_t c_stride,
    const float* a_scale,
    const float* w_scale,
    const float* bias,
    float* out,
    int64_t oc,
    int64_t ohw,
    int64_t row_start,
    int64_t row_count,
    int add_acc);

void lggpu_f32_to_nchw_f32(
    const float* src,
    float* out,
    int64_t c_stride,
    int64_t oc,
    int64_t ohw,
    int64_t row_start,
    int64_t row_count);

void lggpu_pack_a_i8_range(
    const int8_t* a,
    int64_t k_src,
    int kb_stride,
    int kb_begin,
    int kb_count,
    int tr_begin,
    int tr_end,
    int32_t* packed);

void lggpu_pack_b_kn_i8_range(
    const int8_t* b_kn,
    int64_t n_stride,
    int kb_stride,
    int kb_begin,
    int kb_count,
    int tc_begin,
    int tc_end,
    int32_t* packed);

void lggpu_pack_gemv_i8(
    const int8_t* w_nk,
    int64_t n,
    int64_t np,
    int64_t k,
    int64_t k_tier,
    uint8_t* dst);

void lggpu_unpack_gemv_i8(
    const uint8_t* packed,
    int64_t n,
    int64_t k,
    int8_t* dst);

void lggpu_pack_gemv_kn_i8(
    const int8_t* w_kn,
    int64_t n,
    int64_t layout_n,
    int64_t k,
    int64_t pad_blocks,
    int flip_sign,
    int32_t* dst);

void lggpu_pack_nbits_chunk(
    const uint8_t* packed,
    const float* scales,
    const uint8_t* zero_points,
    int zp_packed,
    int bits,
    int blocks,
    int chunk,
    int n,
    int col_base,
    uint8_t* w_plane,
    float* s_plane,
    uint8_t* z_plane);

void lggpu_dequant_nbits_strip_f32(
    const uint8_t* packed,
    const float* scales,
    const uint8_t* zero_points,
    int zp_packed,
    int64_t k_blocks,
    int64_t bits,
    int64_t block_size,
    int64_t col0,
    int64_t strip_n,
    float* out_kn);

void lggpu_dequant_nbits_f32(
    const uint8_t* packed,
    const float* scales,
    const uint8_t* zero_points,
    int64_t n,
    int64_t k_blocks,
    int64_t bits,
    int64_t block_size,
    float* out_kn);

void lggpu_unpack_gemv_i4_q4(
    const uint8_t* packed,
    int64_t n,
    int64_t k,
    uint8_t* dst);

void lggpu_unpack_gemv_scales_f32(
    const float* packed,
    int64_t n,
    int64_t groups,
    float* dst);

void lggpu_pack_fgemm32_a_k_major(
    const float* a,
    int64_t m,
    int64_t m_pad,
    int64_t kc,
    int64_t lda,
    float* dst);

void lggpu_pack_fgemm32_b(
    const float* b,
    int64_t kc,
    int64_t nc,
    int64_t n_pad,
    int64_t ldb,
    int b_trans_nk,
    float* dst);

void lggpu_writeback_fgemm32_tile(
    const float* c_src,
    int64_t m,
    int64_t nc,
    int64_t n_pad,
    float* c_dst,
    int64_t ldc,
    int accumulate,
    const float* bias_row);

void lggpu_quant_nbits_a_i32(
    const float* a,
    int blocks,
    int32_t* a32_out,
    float* scales_out,
    float* sum_out,
    int dp4a,
    uint8_t* dp4a_out);

void lggpu_xor_u8_to_i8(
    const uint8_t* src,
    size_t count,
    int8_t* dst);

void lggpu_col_sum_i8(
    const int8_t* b,
    int64_t k,
    int64_t n,
    int64_t* sum_b);

void lggpu_add_i32_zp_bias_row(
    int32_t* y_row,
    const int64_t* sum_b,
    int64_t n,
    int64_t za0,
    int64_t zbk,
    int32_t rb);

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_RT_PACK_H */
