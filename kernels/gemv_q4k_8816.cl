#ifndef MAXCLAIM
#define MAXCLAIM 16384u
#endif
#ifndef ENABLE_SPLIT_K
#define ENABLE_SPLIT_K 0
#endif

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);
extern unsigned __lggpu_first_lane(unsigned);
extern int4 __lggpu_mma_8816_u8_i8_zero(int4, int4);

/* Native Q4_K x Q8_K GEMV using v_mma_8816_u8_i8_zero (N=32 cols/wave, dynamic sbs=K/256):
 *   Single-buffer contiguous per (sbk, tile): 304 uint4 = 4864 B
 *     [0..255]   Wp4[8][32] uint4 (lane: row8=lane>>2, k4=lane&3; 4 col-tiles in .xyzw)
 *     [256..287] ScM[32] uint4 (sc0..3, sc4..7, m0..3, m4..7)
 *     [288..303] DmF[32] float2 (d_w, -dmin_w)
 *   Xq64  [sbs*32] ulong (lo32=x_lo[0..15], hi32=x_hi[16..31] per subblock s=0..7, k4=0..3)
 *   Xsum  [sbs*8] int32 (sum of q8 quants per subblock s=0..7)
 *   Xd    [sbs] float (q8_K scale)
 */
__kernel void gemv_q4k_8816(
    __global const uint4* Wp4,
    __global const uint4* ScM,
    __global const float2* DmF,
    __global const ulong* Xq64,
    __global const int* Xsum,
    __global const float* Xd,
    __global float* Y,
    __global unsigned* cnt,
    uint N,
    uint NP,
    uint sbs,
    uint split_shift) {
  (void)ScM;
  (void)DmF;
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
  const size_t tile_sb_stride = ((size_t)NP >> 5) * 304u;
  const __global uint4* tp = Wp4 + (size_t)sb_beg * tile_sb_stride + (size_t)tile * 304u;
  const __global ulong* xp_base = Xq64 + (size_t)sb_beg * 32u + k4;
  const __global int2* xs_base = (const __global int2*)(Xsum + (size_t)sb_beg * 8u);
#else
  (void)split_shift;
  const uint tile = claim;
  const uint part = 0u;
  const uint sb_beg = 0u;
  const uint sb_end = sbs;
  const size_t tile_sb_stride = ((size_t)NP >> 5) * 304u;
  const __global uint4* tp = Wp4 + (size_t)tile * 304u;
  const __global ulong* xp_base = Xq64 + k4;
  const __global int2* xs_base = (const __global int2*)Xsum;
#endif

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (uint sbk = sb_beg; sbk < sb_end; ++sbk) {
    const __global uint4* wp = tp + lane;
    const __global uint4* scmp = tp + 256u + row8;
    const uint4 scm0 = scmp[0u];
    const uint4 scm1 = scmp[8u];
    const uint4 scm2 = scmp[16u];
    const uint4 scm3 = scmp[24u];

    int ad0 = 0, ad1 = 0, ad2 = 0, ad3 = 0;
    int am0 = 0, am1 = 0, am2 = 0, am3 = 0;

    uint sc_lo0 = scm0.x, m_lo0 = scm0.z;
    uint sc_lo1 = scm1.x, m_lo1 = scm1.z;
    uint sc_lo2 = scm2.x, m_lo2 = scm2.z;
    uint sc_lo3 = scm3.x, m_lo3 = scm3.z;

    #pragma unroll 1
    for (uint p = 0; p < 2u; ++p) {
      const uint4 w4_a = wp[p * 64u];
      const uint4 w4_b = wp[p * 64u + 32u];
      const ulong xp_a = xp_base[p * 8u];
      const ulong xp_b = xp_base[p * 8u + 4u];
      const int2 xs_ab = xs_base[p];
      {
        const int4 x_lo = (int4)((int)xp_a, 0, 0, 0);
        const int4 x_hi = (int4)((int)(xp_a >> 32), 0, 0, 0);
        const int4 r00 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_a.x & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r10 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_a.y & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r20 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_a.z & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r30 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_a.w & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r01 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_a.x >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        const int4 r11 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_a.y >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        const int4 r21 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_a.z >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        const int4 r31 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_a.w >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        ad0 += (int)(sc_lo0 & 0xffu) * (r00.x + r01.x); am0 += (int)(m_lo0 & 0xffu) * xs_ab.x;
        ad1 += (int)(sc_lo1 & 0xffu) * (r10.x + r11.x); am1 += (int)(m_lo1 & 0xffu) * xs_ab.x;
        ad2 += (int)(sc_lo2 & 0xffu) * (r20.x + r21.x); am2 += (int)(m_lo2 & 0xffu) * xs_ab.x;
        ad3 += (int)(sc_lo3 & 0xffu) * (r30.x + r31.x); am3 += (int)(m_lo3 & 0xffu) * xs_ab.x;
      }
      {
        const int4 x_lo = (int4)((int)xp_b, 0, 0, 0);
        const int4 x_hi = (int4)((int)(xp_b >> 32), 0, 0, 0);
        const int4 r00 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_b.x & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r10 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_b.y & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r20 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_b.z & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r30 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_b.w & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r01 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_b.x >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        const int4 r11 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_b.y >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        const int4 r21 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_b.z >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        const int4 r31 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_b.w >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        ad0 += (int)((sc_lo0 >> 8) & 0xffu) * (r00.x + r01.x); am0 += (int)((m_lo0 >> 8) & 0xffu) * xs_ab.y;
        ad1 += (int)((sc_lo1 >> 8) & 0xffu) * (r10.x + r11.x); am1 += (int)((m_lo1 >> 8) & 0xffu) * xs_ab.y;
        ad2 += (int)((sc_lo2 >> 8) & 0xffu) * (r20.x + r21.x); am2 += (int)((m_lo2 >> 8) & 0xffu) * xs_ab.y;
        ad3 += (int)((sc_lo3 >> 8) & 0xffu) * (r30.x + r31.x); am3 += (int)((m_lo3 >> 8) & 0xffu) * xs_ab.y;
      }
      sc_lo0 >>= 16; m_lo0 >>= 16; sc_lo1 >>= 16; m_lo1 >>= 16;
      sc_lo2 >>= 16; m_lo2 >>= 16; sc_lo3 >>= 16; m_lo3 >>= 16;
    }

    uint sc_hi0 = scm0.y, m_hi0 = scm0.w;
    uint sc_hi1 = scm1.y, m_hi1 = scm1.w;
    uint sc_hi2 = scm2.y, m_hi2 = scm2.w;
    uint sc_hi3 = scm3.y, m_hi3 = scm3.w;

    #pragma unroll 1
    for (uint p = 2u; p < 4u; ++p) {
      const uint4 w4_a = wp[p * 64u];
      const uint4 w4_b = wp[p * 64u + 32u];
      const ulong xp_a = xp_base[p * 8u];
      const ulong xp_b = xp_base[p * 8u + 4u];
      const int2 xs_ab = xs_base[p];
      {
        const int4 x_lo = (int4)((int)xp_a, 0, 0, 0);
        const int4 x_hi = (int4)((int)(xp_a >> 32), 0, 0, 0);
        const int4 r00 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_a.x & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r10 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_a.y & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r20 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_a.z & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r30 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_a.w & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r01 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_a.x >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        const int4 r11 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_a.y >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        const int4 r21 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_a.z >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        const int4 r31 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_a.w >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        ad0 += (int)(sc_hi0 & 0xffu) * (r00.x + r01.x); am0 += (int)(m_hi0 & 0xffu) * xs_ab.x;
        ad1 += (int)(sc_hi1 & 0xffu) * (r10.x + r11.x); am1 += (int)(m_hi1 & 0xffu) * xs_ab.x;
        ad2 += (int)(sc_hi2 & 0xffu) * (r20.x + r21.x); am2 += (int)(m_hi2 & 0xffu) * xs_ab.x;
        ad3 += (int)(sc_hi3 & 0xffu) * (r30.x + r31.x); am3 += (int)(m_hi3 & 0xffu) * xs_ab.x;
      }
      {
        const int4 x_lo = (int4)((int)xp_b, 0, 0, 0);
        const int4 x_hi = (int4)((int)(xp_b >> 32), 0, 0, 0);
        const int4 r00 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_b.x & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r10 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_b.y & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r20 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_b.z & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r30 = __lggpu_mma_8816_u8_i8_zero((int4)((int)(w4_b.w & 0x0f0f0f0fu), 0, 0, 0), x_lo);
        const int4 r01 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_b.x >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        const int4 r11 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_b.y >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        const int4 r21 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_b.z >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        const int4 r31 = __lggpu_mma_8816_u8_i8_zero((int4)((int)((w4_b.w >> 4) & 0x0f0f0f0fu), 0, 0, 0), x_hi);
        ad0 += (int)((sc_hi0 >> 8) & 0xffu) * (r00.x + r01.x); am0 += (int)((m_hi0 >> 8) & 0xffu) * xs_ab.y;
        ad1 += (int)((sc_hi1 >> 8) & 0xffu) * (r10.x + r11.x); am1 += (int)((m_hi1 >> 8) & 0xffu) * xs_ab.y;
        ad2 += (int)((sc_hi2 >> 8) & 0xffu) * (r20.x + r21.x); am2 += (int)((m_hi2 >> 8) & 0xffu) * xs_ab.y;
        ad3 += (int)((sc_hi3 >> 8) & 0xffu) * (r30.x + r31.x); am3 += (int)((m_hi3 >> 8) & 0xffu) * xs_ab.y;
      }
      sc_hi0 >>= 16; m_hi0 >>= 16; sc_hi1 >>= 16; m_hi1 >>= 16;
      sc_hi2 >>= 16; m_hi2 >>= 16; sc_hi3 >>= 16; m_hi3 >>= 16;
    }

    const __global float2* dmp = (const __global float2*)(tp + 288u) + row8;
    const float2 dm0 = dmp[0u];
    const float2 dm1 = dmp[8u];
    const float2 dm2 = dmp[16u];
    const float2 dm3 = dmp[24u];
    const float dx = Xd[sbk];

    acc0 = fma((float)ad0 * dx, dm0.x, fma((float)am0 * dx, dm0.y, acc0));
    acc1 = fma((float)ad1 * dx, dm1.x, fma((float)am1 * dx, dm1.y, acc1));
    acc2 = fma((float)ad2 * dx, dm2.x, fma((float)am2 * dx, dm2.y, acc2));
    acc3 = fma((float)ad3 * dx, dm3.x, fma((float)am3 * dx, dm3.y, acc3));

    tp += tile_sb_stride;
    xp_base += 32u;
    xs_base += 4u;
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
