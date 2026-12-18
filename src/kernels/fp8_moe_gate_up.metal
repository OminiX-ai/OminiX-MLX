// v2 Vectorized uint4 (16-byte) Fused Top-K Routed + 1 Shared Expert FP8 gate_proj + up_proj + SwiGLU.
// Supports BOTH M = 1 (direct) AND M = 2..8 (deduplicated: reads each unique active expert AND
// shared_experts ONCE across all M tokens!).
// Inputs:
//   x       [M, K] (T)
//   u_exp   [MAX_U] (int32)    (-1 = shared, >=0 = routed, -2 = skip)
//   u_mask  [MAX_U] (uint32)   (bitmask of tokens using this expert)
//   u_slots [MAX_U, 8] (int32) (output slot per token)
//   wg [E, N, K] (uchar), sg [E, N_blk, K_blk] (float)
//   wu [E, N, K] (uchar), su [E, N_blk, K_blk] (float)
//   wsg [N, K] (uchar),   ssg [N_blk, K_blk] (float)
//   wsu [N, K] (uchar),   ssu [N_blk, K_blk] (float)
// Output:
//   out [M, EK + 1, N] (T)
// Templates: T, BM (1..8), EK (8), NR (2)
// Threadgroup: [32, 4, 1], Grid: [num_n_tg * 32, 4, MAX_U]

const int u = int(threadgroup_position_in_grid.z);
const int e = u_exp[u];
if (e == -2) return; // Empty duplicate slot -> instant exit!

const int N = wg_shape[1];
const int K = wg_shape[2];
const int N_blk = sg_shape[1];
const int K_blk = K >> 7;
const uint lane = thread_index_in_simdgroup;
const uint sg_id = simdgroup_index_in_threadgroup;
const int tg_x = int(threadgroup_position_in_grid.x);

const int r0 = (tg_x * 4 + int(sg_id)) * NR;
if (r0 >= N) return;

const int rb = r0 >> 7;
const bool is_routed = (e >= 0);
const size_t k_v4 = size_t(K) >> 4;
const device uint4* g_w;
const device uint4* u_w;
size_t s_base = 0;

if (is_routed) {
  const size_t eu = size_t(e);
  const size_t w_stride = size_t(N) * k_v4;
  const size_t s_stride = size_t(N_blk) * size_t(K_blk);
  g_w = ((const device uint4*)wg) + eu * w_stride;
  u_w = ((const device uint4*)wu) + eu * w_stride;
  s_base = eu * s_stride + size_t(rb) * size_t(K_blk);
} else {
  g_w = (const device uint4*)wsg;
  u_w = (const device uint4*)wsu;
  s_base = size_t(rb) * size_t(K_blk);
}

const uint mask0 = u_mask[u];
const int n512 = K >> 9;
const int sub_blk = int(lane >> 3);
const int slots = EK + 1;

if constexpr (BM == 1) {
  const int tok = 0;
  const int slot = u_slots[u * 8 + 0];
  const device T* x_tok = x;
  float acc_g[NR];
  float acc_u[NR];
  _Pragma("clang loop unroll(full)")
  for (int rr = 0; rr < NR; ++rr) {
    acc_g[rr] = 0.0f;
    acc_u[rr] = 0.0f;
  }

  for (int c = 0; c < n512; ++c) {
    const size_t sb = s_base + size_t(c * 4 + sub_blk);
    const float scg = (is_routed ? sg[sb] : ssg[sb]) * 256.0f;
    const float scu = (is_routed ? su[sb] : ssu[sb]) * 256.0f;
    const size_t k_off = size_t(c) * 512u + size_t(lane) * 16u;
    const size_t wv_off = size_t(c) * 32u + size_t(lane);

    const vec<T, 8> xa = *(const device vec<T, 8>*)(x_tok + k_off);
    const vec<T, 8> xb = *(const device vec<T, 8>*)(x_tok + k_off + 8u);
    const float2 x0a = float2(float(xa[0]), float(xa[2])), x0b = float2(float(xa[1]), float(xa[3]));
    const float2 x1a = float2(float(xa[4]), float(xa[6])), x1b = float2(float(xa[5]), float(xa[7]));
    const float2 x2a = float2(float(xb[0]), float(xb[2])), x2b = float2(float(xb[1]), float(xb[3]));
    const float2 x3a = float2(float(xb[4]), float(xb[6])), x3b = float2(float(xb[5]), float(xb[7]));

    _Pragma("clang loop unroll(full)")
    for (int rr = 0; rr < NR; ++rr) {
      const int r = r0 + rr;
      if (r < N) {
        const size_t idx = size_t(r) * k_v4 + wv_off;
        const uint4 wg16 = g_w[idx];
        const uint4 wu16 = u_w[idx];
        float ag = 0.0f, au = 0.0f;
        {
          const float2 g0 = glm53_e4m3x2(wg16.x), g1 = glm53_e4m3x2(wg16.x >> 8);
          const float2 u0 = glm53_e4m3x2(wu16.x), u1 = glm53_e4m3x2(wu16.x >> 8);
          ag = fma(g0.x, x0a.x, fma(g0.y, x0a.y, fma(g1.x, x0b.x, g1.y * x0b.y)));
          au = fma(u0.x, x0a.x, fma(u0.y, x0a.y, fma(u1.x, x0b.x, u1.y * x0b.y)));
        }
        {
          const float2 g0 = glm53_e4m3x2(wg16.y), g1 = glm53_e4m3x2(wg16.y >> 8);
          const float2 u0 = glm53_e4m3x2(wu16.y), u1 = glm53_e4m3x2(wu16.y >> 8);
          ag = fma(g0.x, x1a.x, fma(g0.y, x1a.y, fma(g1.x, x1b.x, fma(g1.y, x1b.y, ag))));
          au = fma(u0.x, x1a.x, fma(u0.y, x1a.y, fma(u1.x, x1b.x, fma(u1.y, x1b.y, au))));
        }
        {
          const float2 g0 = glm53_e4m3x2(wg16.z), g1 = glm53_e4m3x2(wg16.z >> 8);
          const float2 u0 = glm53_e4m3x2(wu16.z), u1 = glm53_e4m3x2(wu16.z >> 8);
          ag = fma(g0.x, x2a.x, fma(g0.y, x2a.y, fma(g1.x, x2b.x, fma(g1.y, x2b.y, ag))));
          au = fma(u0.x, x2a.x, fma(u0.y, x2a.y, fma(u1.x, x2b.x, fma(u1.y, x2b.y, au))));
        }
        {
          const float2 g0 = glm53_e4m3x2(wg16.w), g1 = glm53_e4m3x2(wg16.w >> 8);
          const float2 u0 = glm53_e4m3x2(wu16.w), u1 = glm53_e4m3x2(wu16.w >> 8);
          ag = fma(g0.x, x3a.x, fma(g0.y, x3a.y, fma(g1.x, x3b.x, fma(g1.y, x3b.y, ag))));
          au = fma(u0.x, x3a.x, fma(u0.y, x3a.y, fma(u1.x, x3b.x, fma(u1.y, x3b.y, au))));
        }
        acc_g[rr] = fma(ag, scg, acc_g[rr]);
        acc_u[rr] = fma(au, scu, acc_u[rr]);
      }
    }
  }

  const size_t out_base = size_t(tok * slots + slot) * size_t(N);
  _Pragma("clang loop unroll(full)")
  for (int rr = 0; rr < NR; ++rr) {
    const float gv = simd_sum(acc_g[rr]);
    const float uv = simd_sum(acc_u[rr]);
    if (lane == 0u && (r0 + rr) < N) {
      out[out_base + size_t(r0 + rr)] = T((gv / (1.0f + metal::exp(-gv))) * uv);
    }
  }
} else {
  // Deduplicated multi-token path (BM = 2..8): read weights ONCE for all active tokens in mask0!
  float acc_g[BM][NR];
  float acc_u[BM][NR];
  _Pragma("clang loop unroll(full)")
  for (int m = 0; m < BM; ++m)
    _Pragma("clang loop unroll(full)")
    for (int rr = 0; rr < NR; ++rr) {
      acc_g[m][rr] = 0.0f;
      acc_u[m][rr] = 0.0f;
    }

  for (int c = 0; c < n512; ++c) {
    const size_t sb = s_base + size_t(c * 4 + sub_blk);
    const float scg = (is_routed ? sg[sb] : ssg[sb]) * 256.0f;
    const float scu = (is_routed ? su[sb] : ssu[sb]) * 256.0f;
    const size_t k_off = size_t(c) * 512u + size_t(lane) * 16u;
    const size_t wv_off = size_t(c) * 32u + size_t(lane);

    _Pragma("clang loop unroll(full)")
    for (int rr = 0; rr < NR; ++rr) {
      const int r = r0 + rr;
      if (r < N) {
        const size_t idx = size_t(r) * k_v4 + wv_off;
        const uint4 wg16 = g_w[idx];
        const uint4 wu16 = u_w[idx];
        const float2 g0a = glm53_e4m3x2(wg16.x) * scg, g0b = glm53_e4m3x2(wg16.x >> 8) * scg;
        const float2 g1a = glm53_e4m3x2(wg16.y) * scg, g1b = glm53_e4m3x2(wg16.y >> 8) * scg;
        const float2 g2a = glm53_e4m3x2(wg16.z) * scg, g2b = glm53_e4m3x2(wg16.z >> 8) * scg;
        const float2 g3a = glm53_e4m3x2(wg16.w) * scg, g3b = glm53_e4m3x2(wg16.w >> 8) * scg;

        const float2 u0a = glm53_e4m3x2(wu16.x) * scu, u0b = glm53_e4m3x2(wu16.x >> 8) * scu;
        const float2 u1a = glm53_e4m3x2(wu16.y) * scu, u1b = glm53_e4m3x2(wu16.y >> 8) * scu;
        const float2 u2a = glm53_e4m3x2(wu16.z) * scu, u2b = glm53_e4m3x2(wu16.z >> 8) * scu;
        const float2 u3a = glm53_e4m3x2(wu16.w) * scu, u3b = glm53_e4m3x2(wu16.w >> 8) * scu;

        uint mm = mask0;
        while (mm != 0u) {
          const int m = int(metal::ctz(mm));
          mm &= (mm - 1u);
          const device T* xm = x + size_t(m) * size_t(K) + k_off;
          const vec<T, 8> xa = *(const device vec<T, 8>*)(xm);
          const vec<T, 8> xb = *(const device vec<T, 8>*)(xm + 8u);
          float ag = acc_g[m][rr], au = acc_u[m][rr];
          ag = fma(g0a.x, float(xa[0]), fma(g0b.x, float(xa[1]), fma(g0a.y, float(xa[2]), fma(g0b.y, float(xa[3]), ag))));
          ag = fma(g1a.x, float(xa[4]), fma(g1b.x, float(xa[5]), fma(g1a.y, float(xa[6]), fma(g1b.y, float(xa[7]), ag))));
          ag = fma(g2a.x, float(xb[0]), fma(g2b.x, float(xb[1]), fma(g2a.y, float(xb[2]), fma(g2b.y, float(xb[3]), ag))));
          ag = fma(g3a.x, float(xb[4]), fma(g3b.x, float(xb[5]), fma(g3a.y, float(xb[6]), fma(g3b.y, float(xb[7]), ag))));
          au = fma(u0a.x, float(xa[0]), fma(u0b.x, float(xa[1]), fma(u0a.y, float(xa[2]), fma(u0b.y, float(xa[3]), au))));
          au = fma(u1a.x, float(xa[4]), fma(u1b.x, float(xa[5]), fma(u1a.y, float(xa[6]), fma(u1b.y, float(xa[7]), au))));
          au = fma(u2a.x, float(xb[0]), fma(u2b.x, float(xb[1]), fma(u2a.y, float(xb[2]), fma(u2b.y, float(xb[3]), au))));
          au = fma(u3a.x, float(xb[4]), fma(u3b.x, float(xb[5]), fma(u3a.y, float(xb[6]), fma(u3b.y, float(xb[7]), au))));
          acc_g[m][rr] = ag;
          acc_u[m][rr] = au;
        }
      }
    }
  }

  uint mm = mask0;
  while (mm != 0u) {
    const int m = int(metal::ctz(mm));
    mm &= (mm - 1u);
    const int slot = u_slots[u * 8 + m];
    const size_t out_base = size_t(m * slots + slot) * size_t(N);
    _Pragma("clang loop unroll(full)")
    for (int rr = 0; rr < NR; ++rr) {
      const float gv = simd_sum(acc_g[m][rr]);
      const float uv = simd_sum(acc_u[m][rr]);
      if (lane == 0u && (r0 + rr) < N) {
        out[out_base + size_t(r0 + rr)] = T((gv / (1.0f + metal::exp(-gv))) * uv);
      }
    }
  }
}
