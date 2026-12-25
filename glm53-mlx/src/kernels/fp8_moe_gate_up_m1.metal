// Direct M=1 uint4 (16-byte) Fused Top-K Routed + 1 Shared Expert gate_proj + up_proj + SwiGLU.
// ZERO moe_dedup launch! Reads inds[8] directly; NR=4 halves x loads & loop overhead!
// Inputs: x [1, K], inds [1, EK], wg, sg, wu, su, wsg, ssg, wsu, ssu
// Output: out [1, EK + 1, N]
// Templates: T, EK (8), NR (4)
// Threadgroup: [32, 4, 1], Grid: [ceil(N/(NR*4)) * 32, 4, EK + 1]

const int N = wg_shape[1];
const int K = wg_shape[2];
const int N_blk = sg_shape[1];
const int K_blk = K >> 7;
const uint lane = thread_index_in_simdgroup;
const uint sg_id = simdgroup_index_in_threadgroup;
const int tg_x = int(threadgroup_position_in_grid.x);
const int slot = int(threadgroup_position_in_grid.z);

const int r0 = (tg_x * 4 + int(sg_id)) * NR;
if (r0 >= N) return;

const int rb = r0 >> 7;
const bool is_routed = (slot < EK);
const size_t k_v4 = size_t(K) >> 4;
const device uint4* g_w;
const device uint4* u_w;
size_t s_base = 0;

if (is_routed) {
  const size_t eu = size_t(inds[slot]);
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

const int n512 = K >> 9;
const int sub_blk = int(lane >> 3);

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

  const vec<T, 8> xa = *(const device vec<T, 8>*)(x + k_off);
  const vec<T, 8> xb = *(const device vec<T, 8>*)(x + k_off + 8u);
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
      float ag, au;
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

const size_t out_base = size_t(slot) * size_t(N);
_Pragma("clang loop unroll(full)")
for (int rr = 0; rr < NR; ++rr) {
  const float gv = simd_sum(acc_g[rr]);
  const float uv = simd_sum(acc_u[rr]);
  if (lane == 0u && (r0 + rr) < N) {
    out[out_base + size_t(r0 + rr)] = T((gv / (1.0f + metal::exp(-gv))) * uv);
  }
}
