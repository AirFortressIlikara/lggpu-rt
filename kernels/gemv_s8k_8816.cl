#ifndef MAXCLAIM
#define MAXCLAIM 16384u
#endif
#ifndef ENABLE_SPLIT_K
#define ENABLE_SPLIT_K 0
#endif

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);
extern unsigned __lggpu_first_lane(unsigned);
extern int4 __lggpu_mma_8816_u8_i8_zero(int4, int4);

/* Native Strata S8_K x Q8_1_G64 GEMV using v_mma_8816_u8_i8_zero (N=32 cols/wave, dynamic sbs=K/256).
 * Single-buffer interleaved per (sbk, tile): 528 uint4 = 8448 B (1.008x raw S8_K 8384 B):
 *     [0..511]   Wp4[4 groups][4][32 lanes] uint4   (4 = q0, q1, q2, q3 shifted by +128 -> u8; x,y,z,w = 4 rows r0..r3)
 *     [512..519] Sc4[32] uint                       (4 uint8 sub-scales sc[0..3] packed per row)
 *     [520..527] D[32] float                        (fp16 D converted to float * (1/255))
 *
 * Activation layout per (sbk, g in 0..3):
 *     Xq64[sbk * 16 + g * 4 + k4] = ulong2 (q0, q1, q2, q3 packed int8x4; linear within 64-elem group)
 *     Xsd[sbk * 4 + g]            = float2 (-128.0f * sum_x_g, xd_g)
 */
__kernel void gemv_s8k_8816(
    __global const uint4* Wp4,
    __global const uint* Sc4,
    __global const float* D,
    __global const ulong* Xq64,
    __global const float2* Xsd,
    __global const float* Xd_unused,
    __global float* Y,
    __global unsigned* cnt,
    uint N,
    uint NP,
    uint sbs,
    uint split_shift) {
  (void)Sc4;
  (void)D;
  (void)Xd_unused;
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const uint claim = __lggpu_first_lane(__lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM));
  const uint row8 = lane >> 2;
  const uint k4 = lane & 3u;

#if ENABLE_SPLIT_K
  const uint split_k = 1u << split_shift;
  const uint part = claim & (split_k - 1u);
  const uint tile = claim >> split_shift;
  const uint chunk = (sbs + split_k - 1u) >> split_shift;
  const uint sb_beg = part * chunk;
  const uint sb_end_raw = sb_beg + chunk;
  const uint sb_end = (sb_end_raw < sbs) ? sb_end_raw : sbs;
  const size_t tile_sb_stride = ((size_t)NP >> 5) * 528u;
  const __global uint4* tp = Wp4 + (size_t)sb_beg * tile_sb_stride + (size_t)tile * 528u;
  const __global ulong* xqp = Xq64 + (size_t)sb_beg * 32u + k4;
  const __global float2* xsp = Xsd + (size_t)sb_beg * 4u;
#else
  (void)split_shift;
  const uint tile = claim;
  const uint part = 0u;
  const uint sb_beg = 0u;
  const uint sb_end = sbs;
  const size_t tile_sb_stride = ((size_t)NP >> 5) * 528u;
  const __global uint4* tp = Wp4 + (size_t)tile * 528u;
  const __global ulong* xqp = Xq64 + k4;
  const __global float2* xsp = Xsd;
#endif

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (uint sbk = sb_beg; sbk < sb_end; ++sbk) {
    const __global uint4* wg = tp + lane;
    const __global uint* scp = (const __global uint*)(tp + 512u) + row8;
    const __global float* dp = (const __global float*)(tp + 520u) + row8;
    uint s0 = scp[0u], s1 = scp[8u], s2 = scp[16u], s3 = scp[24u];
    const float d0 = dp[0u], d1 = dp[8u], d2 = dp[16u], d3 = dp[24u];

    float fs0 = 0.0f, fs1 = 0.0f, fs2 = 0.0f, fs3 = 0.0f;
    #pragma unroll 1
    for (uint g = 0u; g < 4u; ++g) {
      const uint4 q0 = wg[0u] ^ (uint4)(0x80808080u);
      const uint4 q1 = wg[32u] ^ (uint4)(0x80808080u);
      const uint4 q2 = wg[64u] ^ (uint4)(0x80808080u);
      const uint4 q3 = wg[96u] ^ (uint4)(0x80808080u);
      const ulong xp01 = xqp[0u];
      const ulong xp23 = xqp[4u];
      const float2 xsd = xsp[0u];
      const float xs  = xsd.x;
      const float xd  = xsd.y;

      int du0 = 0, du1 = 0, du2 = 0, du3 = 0;
      {
        const int4 x = (int4)((int)xp01, 0, 0, 0);
        du0 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q0.x, 0, 0, 0), x).x;
        du1 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q0.y, 0, 0, 0), x).x;
        du2 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q0.z, 0, 0, 0), x).x;
        du3 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q0.w, 0, 0, 0), x).x;
      }
      {
        const int4 x = (int4)((int)(xp01 >> 32), 0, 0, 0);
        du0 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q1.x, 0, 0, 0), x).x;
        du1 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q1.y, 0, 0, 0), x).x;
        du2 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q1.z, 0, 0, 0), x).x;
        du3 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q1.w, 0, 0, 0), x).x;
      }
      {
        const int4 x = (int4)((int)xp23, 0, 0, 0);
        du0 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q2.x, 0, 0, 0), x).x;
        du1 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q2.y, 0, 0, 0), x).x;
        du2 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q2.z, 0, 0, 0), x).x;
        du3 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q2.w, 0, 0, 0), x).x;
      }
      {
        const int4 x = (int4)((int)(xp23 >> 32), 0, 0, 0);
        du0 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q3.x, 0, 0, 0), x).x;
        du1 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q3.y, 0, 0, 0), x).x;
        du2 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q3.z, 0, 0, 0), x).x;
        du3 += __lggpu_mma_8816_u8_i8_zero((int4)((int)q3.w, 0, 0, 0), x).x;
      }

      fs0 = fma((float)(s0 & 0xffu), fma((float)du0, xd, xs), fs0);
      fs1 = fma((float)(s1 & 0xffu), fma((float)du1, xd, xs), fs1);
      fs2 = fma((float)(s2 & 0xffu), fma((float)du2, xd, xs), fs2);
      fs3 = fma((float)(s3 & 0xffu), fma((float)du3, xd, xs), fs3);
      s0 >>= 8; s1 >>= 8; s2 >>= 8; s3 >>= 8;
      wg += 128u;
      xqp += 8u;
      xsp += 1u;
    }

    acc0 = fma(fs0, d0, acc0);
    acc1 = fma(fs1, d1, acc1);
    acc2 = fma(fs2, d2, acc2);
    acc3 = fma(fs3, d3, acc3);

    tp += tile_sb_stride;
  }

  const uint c0 = part * NP + tile * 32u + row8;
  const ulong m = -(ulong)(k4 == 0u);
  const ulong py = (ulong)(Y + c0);
  const ulong pd = (ulong)(cnt + 16u + lane);
  __global float* yp = (__global float*)((py & m) | (pd & ~m));
  const uint step = (k4 == 0u) ? 8u : 0u;
  yp[0u] = acc0;
  yp[step] = acc1;
  yp[step * 2u] = acc2;
  yp[step * 3u] = acc3;
}
