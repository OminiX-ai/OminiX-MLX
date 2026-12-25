// v2 Vectorized FP8 E4M3 [128, 128] block-scaled matvec for M = 1..8 tokens (decode & MTP verify).
// When VEC16 == true (K % 512 == 0, 100% of GLM-5.3 matrices):
//   - 32 lanes x 16 bytes (uint4) = 512 bytes = 4 FP8 scale blocks per single 128-bit load!
//   - Unpacks each row's 16 weights ONCE, scales by block scale, dots against all BM tokens from L1
//     (zero register spilling up to BM = 8!).
// When VEC16 == false (K % 128 == 0 fallback for synthetic tests):
//   - 32 lanes x 4 bytes (uint) = 128 bytes = 1 FP8 scale block per load.
// Inputs:  x [M, K] (T), w [N, K] (uchar), s [N_blk, K_blk] (float)
// Output:  y [M, N] (T)
// Templates: T, BM (1..8), NR (2 or 4), VEC16 (bool)
// Threadgroup: [32, 4, 1], Grid: [num_n_tg * 32, 4, 1]

const int N = w_shape[0];
const int K = w_shape[1];
const int K_blk = K >> 7;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int tg_x = int(threadgroup_position_in_grid.x);
const int r0 = (tg_x * 4 + int(sg)) * NR;
if (r0 >= N) return;

const int rb = r0 >> 7;
const size_t s_base = size_t(rb) * size_t(K_blk);

float acc[BM][NR];
_Pragma("clang loop unroll(full)")
for (int m = 0; m < BM; ++m)
  _Pragma("clang loop unroll(full)")
  for (int rr = 0; rr < NR; ++rr)
    acc[m][rr] = 0.0f;

if constexpr (VEC16) {
  const int n512 = K >> 9;
  const size_t k_u16 = size_t(K) >> 4;
  const device uint4* w_v4 = (const device uint4*)w;
  const int sub_blk = int(lane >> 3); // 0..3 within each 512-wide chunk

  for (int c = 0; c < n512; ++c) {
    const float sc = s[s_base + size_t(c * 4 + sub_blk)] * 256.0f;
    const size_t k_off = size_t(c) * 512u + size_t(lane) * 16u;
    const size_t wv_off = size_t(c) * 32u + size_t(lane);

    if constexpr (BM == 1) {
      // Single token: pre-scale x once in registers and reuse across all NR rows
      const vec<T, 8> xa = *(const device vec<T, 8>*)(x + k_off);
      const vec<T, 8> xb = *(const device vec<T, 8>*)(x + k_off + 8u);
      const float2 x02_0 = float2(float(xa[0]), float(xa[2])) * sc;
      const float2 x13_0 = float2(float(xa[1]), float(xa[3])) * sc;
      const float2 x02_1 = float2(float(xa[4]), float(xa[6])) * sc;
      const float2 x13_1 = float2(float(xa[5]), float(xa[7])) * sc;
      const float2 x02_2 = float2(float(xb[0]), float(xb[2])) * sc;
      const float2 x13_2 = float2(float(xb[1]), float(xb[3])) * sc;
      const float2 x02_3 = float2(float(xb[4]), float(xb[6])) * sc;
      const float2 x13_3 = float2(float(xb[5]), float(xb[7])) * sc;

      _Pragma("clang loop unroll(full)")
      for (int rr = 0; rr < NR; ++rr) {
        const int r = r0 + rr;
        if (r < N) {
          const uint4 w16 = w_v4[size_t(r) * k_u16 + wv_off];
          float a = acc[0][rr];
          {
            const float2 u0 = glm53_e4m3x2(w16.x), u1 = glm53_e4m3x2(w16.x >> 8);
            a = fma(u0.x, x02_0.x, fma(u0.y, x02_0.y, fma(u1.x, x13_0.x, fma(u1.y, x13_0.y, a))));
          }
          {
            const float2 u0 = glm53_e4m3x2(w16.y), u1 = glm53_e4m3x2(w16.y >> 8);
            a = fma(u0.x, x02_1.x, fma(u0.y, x02_1.y, fma(u1.x, x13_1.x, fma(u1.y, x13_1.y, a))));
          }
          {
            const float2 u0 = glm53_e4m3x2(w16.z), u1 = glm53_e4m3x2(w16.z >> 8);
            a = fma(u0.x, x02_2.x, fma(u0.y, x02_2.y, fma(u1.x, x13_2.x, fma(u1.y, x13_2.y, a))));
          }
          {
            const float2 u0 = glm53_e4m3x2(w16.w), u1 = glm53_e4m3x2(w16.w >> 8);
            a = fma(u0.x, x02_3.x, fma(u0.y, x02_3.y, fma(u1.x, x13_3.x, fma(u1.y, x13_3.y, a))));
          }
          acc[0][rr] = a;
        }
      }
    } else {
      // BM = 2..8: unpack W row ONCE and stream x[m] from L1 cache -> zero register spill!
      _Pragma("clang loop unroll(full)")
      for (int rr = 0; rr < NR; ++rr) {
        const int r = r0 + rr;
        if (r < N) {
          const uint4 w16 = w_v4[size_t(r) * k_u16 + wv_off];
          const float2 w0a = glm53_e4m3x2(w16.x) * sc, w0b = glm53_e4m3x2(w16.x >> 8) * sc;
          const float2 w1a = glm53_e4m3x2(w16.y) * sc, w1b = glm53_e4m3x2(w16.y >> 8) * sc;
          const float2 w2a = glm53_e4m3x2(w16.z) * sc, w2b = glm53_e4m3x2(w16.z >> 8) * sc;
          const float2 w3a = glm53_e4m3x2(w16.w) * sc, w3b = glm53_e4m3x2(w16.w >> 8) * sc;
          _Pragma("clang loop unroll(full)")
          for (int m = 0; m < BM; ++m) {
            const device T* xm = x + size_t(m) * size_t(K) + k_off;
            const vec<T, 8> xa = *(const device vec<T, 8>*)(xm);
            const vec<T, 8> xb = *(const device vec<T, 8>*)(xm + 8u);
            float a = acc[m][rr];
            a = fma(w0a.x, float(xa[0]), fma(w0b.x, float(xa[1]), fma(w0a.y, float(xa[2]), fma(w0b.y, float(xa[3]), a))));
            a = fma(w1a.x, float(xa[4]), fma(w1b.x, float(xa[5]), fma(w1a.y, float(xa[6]), fma(w1b.y, float(xa[7]), a))));
            a = fma(w2a.x, float(xb[0]), fma(w2b.x, float(xb[1]), fma(w2a.y, float(xb[2]), fma(w2b.y, float(xb[3]), a))));
            a = fma(w3a.x, float(xb[4]), fma(w3b.x, float(xb[5]), fma(w3a.y, float(xb[6]), fma(w3b.y, float(xb[7]), a))));
            acc[m][rr] = a;
          }
        }
      }
    }
  }
} else {
  const device uint* w_u32 = (const device uint*)w;
  const size_t k_u32 = size_t(K) >> 2;
  for (int kb = 0; kb < K_blk; ++kb) {
    const float sc = s[s_base + size_t(kb)] * 256.0f;
    const size_t k_off = size_t(kb) * 128u + size_t(lane) * 4u;
    const size_t wu_off = size_t(kb) * 32u + size_t(lane);

    float2 x02[BM];
    float2 x13[BM];
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < BM; ++m) {
      const vec<T, 4> xv = *(const device vec<T, 4>*)(x + size_t(m) * size_t(K) + k_off);
      x02[m] = float2(float(xv[0]), float(xv[2])) * sc;
      x13[m] = float2(float(xv[1]), float(xv[3])) * sc;
    }

    _Pragma("clang loop unroll(full)")
    for (int rr = 0; rr < NR; ++rr) {
      const int r = r0 + rr;
      if (r < N) {
        const uint w4 = w_u32[size_t(r) * k_u32 + wu_off];
        const float2 w02 = glm53_e4m3x2(w4);
        const float2 w13 = glm53_e4m3x2(w4 >> 8);
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < BM; ++m) {
          acc[m][rr] = fma(w02.x, x02[m].x,
                       fma(w02.y, x02[m].y,
                       fma(w13.x, x13[m].x,
                       fma(w13.y, x13[m].y, acc[m][rr]))));
        }
      }
    }
  }
}

_Pragma("clang loop unroll(full)")
for (int m = 0; m < BM; ++m) {
  _Pragma("clang loop unroll(full)")
  for (int rr = 0; rr < NR; ++rr) {
    const float sum = simd_sum(acc[m][rr]);
    if (lane == 0u && (r0 + rr) < N) {
      y[size_t(m) * size_t(N) + size_t(r0 + rr)] = T(sum);
    }
  }
}
