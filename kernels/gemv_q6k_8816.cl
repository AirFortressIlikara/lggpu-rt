#ifndef MAXCLAIM
#define MAXCLAIM 16384u
#endif
#ifndef ENABLE_SPLIT_K
#define ENABLE_SPLIT_K 0
#endif

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);
extern unsigned __lggpu_first_lane(unsigned);
extern int4 __lggpu_mma_8816_u8_i8_zero(int4, int4);

/* Native Q6_K x Q8_K GEMV using v_mma_8816_u8_i8_zero (N=32 cols/wave, dynamic sbs=K/256):
 * Single-buffer interleaved per (sbk, tile): 424 uint4 = 6784 B
 *     [0..383]   Wp4[4][3*32] uint4
 *     [384..399] Sc64_h0[32] ulong
 *     [400..415] Sc64_h1[32] ulong
 *     [416..423] D[32] float
 */
__kernel void gemv_q6k_8816(
    __global const uint4* Wp4,
    __global const ulong* Sc64,
    __global const float* D,
    __global const ulong* Xq64,
    __global const ulong* Xsum64,
    __global const float* Xd,
    __global float* Y,
    __global unsigned* cnt,
    uint N,
    uint NP,
    uint sbs,
    uint split_shift) {
  (void)Sc64;
  (void)D;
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
  const size_t tile_sb_stride = ((size_t)NP >> 5) * 424u;
  const __global uint4* tp = Wp4 + (size_t)sb_beg * tile_sb_stride + (size_t)tile * 424u;
  const __global ulong* xqp = Xq64 + (size_t)sb_beg * 32u + k4;
  const __global ulong* xsp = Xsum64 + (size_t)sb_beg * 8u;
#else
  (void)split_shift;
  const uint tile = claim;
  const uint part = 0u;
  const uint sb_beg = 0u;
  const uint sb_end = sbs;
  const size_t tile_sb_stride = ((size_t)NP >> 5) * 424u;
  const __global uint4* tp = Wp4 + (size_t)tile * 424u;
  const __global ulong* xqp = Xq64 + k4;
  const __global ulong* xsp = Xsum64;
#endif

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (uint sbk = sb_beg; sbk < sb_end; ++sbk) {
    int ad0 = 0, ad1 = 0, ad2 = 0, ad3 = 0;
    const __global uint4* wg = tp + lane;
    const __global ulong* sch = (const __global ulong*)(tp + 384u) + row8;

    #pragma unroll 1
    for (uint h = 0; h < 2u; ++h) {
      ulong s0 = sch[0u], s1 = sch[8u], s2 = sch[16u], s3 = sch[24u];
      #pragma unroll 1
      for (uint q = 0; q < 2u; ++q) {
        const uint4 ql01 = wg[0u];
        const uint4 ql23 = wg[32u];
        const uint4 qh03 = wg[64u];
        const ulong xp01 = xqp[0u];
        const ulong xp23 = xqp[4u];
        const ulong xs01 = xsp[0u];
        const ulong xs23 = xsp[1u];
        {
          const int xs0 = (int)xs01, xs1 = (int)(xs01 >> 32);
          {
            const int4 x = (int4)((int)xp01, 0, 0, 0);
            const int4 r0 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((ql01.x & 0x0f0f0f0fu) | ((qh03.x << 4) & 0x30303030u)), 0, 0, 0), x);
            const int4 r1 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((ql01.y & 0x0f0f0f0fu) | ((qh03.y << 4) & 0x30303030u)), 0, 0, 0), x);
            const int4 r2 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((ql01.z & 0x0f0f0f0fu) | ((qh03.z << 4) & 0x30303030u)), 0, 0, 0), x);
            const int4 r3 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((ql01.w & 0x0f0f0f0fu) | ((qh03.w << 4) & 0x30303030u)), 0, 0, 0), x);
            ad0 += (int)(char)(s0 & 0xffu) * (r0.x + xs0);
            ad1 += (int)(char)(s1 & 0xffu) * (r1.x + xs0);
            ad2 += (int)(char)(s2 & 0xffu) * (r2.x + xs0);
            ad3 += (int)(char)(s3 & 0xffu) * (r3.x + xs0);
          }
          s0 >>= 8; s1 >>= 8; s2 >>= 8; s3 >>= 8;
          {
            const int4 x = (int4)((int)(xp01 >> 32), 0, 0, 0);
            const int4 r0 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(((ql01.x >> 4) & 0x0f0f0f0fu) | ((qh03.x << 2) & 0x30303030u)), 0, 0, 0), x);
            const int4 r1 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(((ql01.y >> 4) & 0x0f0f0f0fu) | ((qh03.y << 2) & 0x30303030u)), 0, 0, 0), x);
            const int4 r2 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(((ql01.z >> 4) & 0x0f0f0f0fu) | ((qh03.z << 2) & 0x30303030u)), 0, 0, 0), x);
            const int4 r3 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(((ql01.w >> 4) & 0x0f0f0f0fu) | ((qh03.w << 2) & 0x30303030u)), 0, 0, 0), x);
            ad0 += (int)(char)(s0 & 0xffu) * (r0.x + xs1);
            ad1 += (int)(char)(s1 & 0xffu) * (r1.x + xs1);
            ad2 += (int)(char)(s2 & 0xffu) * (r2.x + xs1);
            ad3 += (int)(char)(s3 & 0xffu) * (r3.x + xs1);
          }
          s0 >>= 8; s1 >>= 8; s2 >>= 8; s3 >>= 8;
        }
        {
          const int xs2 = (int)xs23, xs3 = (int)(xs23 >> 32);
          {
            const int4 x = (int4)((int)xp23, 0, 0, 0);
            const int4 r0 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((ql23.x & 0x0f0f0f0fu) | (qh03.x & 0x30303030u)), 0, 0, 0), x);
            const int4 r1 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((ql23.y & 0x0f0f0f0fu) | (qh03.y & 0x30303030u)), 0, 0, 0), x);
            const int4 r2 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((ql23.z & 0x0f0f0f0fu) | (qh03.z & 0x30303030u)), 0, 0, 0), x);
            const int4 r3 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((ql23.w & 0x0f0f0f0fu) | (qh03.w & 0x30303030u)), 0, 0, 0), x);
            ad0 += (int)(char)(s0 & 0xffu) * (r0.x + xs2);
            ad1 += (int)(char)(s1 & 0xffu) * (r1.x + xs2);
            ad2 += (int)(char)(s2 & 0xffu) * (r2.x + xs2);
            ad3 += (int)(char)(s3 & 0xffu) * (r3.x + xs2);
          }
          s0 >>= 8; s1 >>= 8; s2 >>= 8; s3 >>= 8;
          {
            const int4 x = (int4)((int)(xp23 >> 32), 0, 0, 0);
            const int4 r0 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(((ql23.x >> 4) & 0x0f0f0f0fu) | ((qh03.x >> 2) & 0x30303030u)), 0, 0, 0), x);
            const int4 r1 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(((ql23.y >> 4) & 0x0f0f0f0fu) | ((qh03.y >> 2) & 0x30303030u)), 0, 0, 0), x);
            const int4 r2 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(((ql23.z >> 4) & 0x0f0f0f0fu) | ((qh03.z >> 2) & 0x30303030u)), 0, 0, 0), x);
            const int4 r3 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(((ql23.w >> 4) & 0x0f0f0f0fu) | ((qh03.w >> 2) & 0x30303030u)), 0, 0, 0), x);
            ad0 += (int)(char)(s0 & 0xffu) * (r0.x + xs3);
            ad1 += (int)(char)(s1 & 0xffu) * (r1.x + xs3);
            ad2 += (int)(char)(s2 & 0xffu) * (r2.x + xs3);
            ad3 += (int)(char)(s3 & 0xffu) * (r3.x + xs3);
          }
          s0 >>= 8; s1 >>= 8; s2 >>= 8; s3 >>= 8;
        }
        wg += 96u;
        xqp += 8u;
        xsp += 2u;
      }
      sch += 32u;
    }

    const __global float* dp = (const __global float*)(tp + 416u) + row8;
    const float dx = Xd[sbk];
    acc0 = fma((float)ad0 * dx, dp[0u], acc0);
    acc1 = fma((float)ad1 * dx, dp[8u], acc1);
    acc2 = fma((float)ad2 * dx, dp[16u], acc2);
    acc3 = fma((float)ad3 * dx, dp[24u], acc3);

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
  yp[2u * step] = acc2;
  yp[3u * step] = acc3;
  (void)N;
}
