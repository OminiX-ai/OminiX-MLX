// Direct M=1 uint4 (16-byte) ZERO-TG-MEM Fused Top-K Routed + 1 Shared Expert down_proj + combine.
// ZERO moe_dedup launch! Reads inds[8] & scores[8] directly into registers; for K_DIM==512 (GLM-5.3),
// 32 lanes x 16 bytes = entire K=512 row in ONE uint4 load per row per expert!
// Inputs: h [1, EK + 1, K], inds [1, EK], scores [1, EK], wd, sd, wsd, ssd
// Output: y [1, N]
// Templates: T, EK (8), K_DIM (512 or 256), NR (4)
// Threadgroup: [32, 4, 1], Grid: [ceil(N/(NR*4)) * 32, 4, 1]

const int N = wd_shape[1];
const int N_blk = sd_shape[1];
const int K_blk = K_DIM >> 7;
const uint lane = thread_index_in_simdgroup;
const uint sg_id = simdgroup_index_in_threadgroup;
const int tg_x = int(threadgroup_position_in_grid.x);
const int r0 = (tg_x * 4 + int(sg_id)) * NR;
if (r0 >= N) return;

const int rb = r0 >> 7;
const size_t s_stride = size_t(N_blk) * size_t(K_blk);

float acc[NR];
_Pragma("clang loop unroll(full)")
for (int rr = 0; rr < NR; ++rr) acc[rr] = 0.0f;

if constexpr (K_DIM == 512) {
  const size_t k_v4 = 32u;
  const size_t w_stride = size_t(N) * k_v4;
  const device uint4* wd_v4 = (const device uint4*)wd;
  const device uint4* wsd_v4 = (const device uint4*)wsd;
  const int sub_blk = int(lane >> 3);
  const size_t k_off = size_t(lane) * 16u;

  for (int slot = 0; slot <= EK; ++slot) {
    const bool is_routed = (slot < EK);
    const int e = is_routed ? inds[slot] : -1;
    const float rsc = is_routed ? scores[slot] : 1.0f;
    const device uint4* w_base = is_routed ? (wd_v4 + size_t(e) * w_stride) : wsd_v4;
    const size_t s_idx = is_routed
        ? (size_t(e) * s_stride + size_t(rb) * size_t(K_blk) + size_t(sub_blk))
        : (size_t(rb) * size_t(K_blk) + size_t(sub_blk));
    const float sc = (is_routed ? sd[s_idx] : ssd[s_idx]) * (256.0f * rsc);

    const device T* h_ptr = h + size_t(slot) * 512u + k_off;
    const vec<T, 8> ha = *(const device vec<T, 8>*)(h_ptr);
    const vec<T, 8> hb = *(const device vec<T, 8>*)(h_ptr + 8u);
    const float2 x0a = float2(float(ha[0]), float(ha[2])) * sc, x0b = float2(float(ha[1]), float(ha[3])) * sc;
    const float2 x1a = float2(float(ha[4]), float(ha[6])) * sc, x1b = float2(float(ha[5]), float(ha[7])) * sc;
    const float2 x2a = float2(float(hb[0]), float(hb[2])) * sc, x2b = float2(float(hb[1]), float(hb[3])) * sc;
    const float2 x3a = float2(float(hb[4]), float(hb[6])) * sc, x3b = float2(float(hb[5]), float(hb[7])) * sc;

    _Pragma("clang loop unroll(full)")
    for (int rr = 0; rr < NR; ++rr) {
      const int r = r0 + rr;
      if (r < N) {
        const uint4 w16 = w_base[size_t(r) * k_v4 + size_t(lane)];
        float a = acc[rr];
        {
          const float2 u0 = glm53_e4m3x2(w16.x), u1 = glm53_e4m3x2(w16.x >> 8);
          a = fma(u0.x, x0a.x, fma(u0.y, x0a.y, fma(u1.x, x0b.x, fma(u1.y, x0b.y, a))));
        }
        {
          const float2 u0 = glm53_e4m3x2(w16.y), u1 = glm53_e4m3x2(w16.y >> 8);
          a = fma(u0.x, x1a.x, fma(u0.y, x1a.y, fma(u1.x, x1b.x, fma(u1.y, x1b.y, a))));
        }
        {
          const float2 u0 = glm53_e4m3x2(w16.z), u1 = glm53_e4m3x2(w16.z >> 8);
          a = fma(u0.x, x2a.x, fma(u0.y, x2a.y, fma(u1.x, x2b.x, fma(u1.y, x2b.y, a))));
        }
        {
          const float2 u0 = glm53_e4m3x2(w16.w), u1 = glm53_e4m3x2(w16.w >> 8);
          a = fma(u0.x, x3a.x, fma(u0.y, x3a.y, fma(u1.x, x3b.x, fma(u1.y, x3b.y, a))));
        }
        acc[rr] = a;
      }
    }
  }
} else {
  const size_t k_u32 = size_t(K_DIM) >> 2;
  const size_t w_stride = size_t(N) * k_u32;
  const device uint* wd_u32 = (const device uint*)wd;
  const device uint* wsd_u32 = (const device uint*)wsd;

  for (int slot = 0; slot <= EK; ++slot) {
    const bool is_routed = (slot < EK);
    const int e = is_routed ? inds[slot] : -1;
    const float rsc = is_routed ? scores[slot] : 1.0f;
    const device uint* w_base = is_routed ? (wd_u32 + size_t(e) * w_stride) : wsd_u32;
    const size_t s_base = is_routed
        ? (size_t(e) * s_stride + size_t(rb) * size_t(K_blk))
        : (size_t(rb) * size_t(K_blk));

    for (int kb = 0; kb < K_blk; ++kb) {
      const float sc = (is_routed ? sd[s_base + size_t(kb)] : ssd[s_base + size_t(kb)]) * (256.0f * rsc);
      const size_t k_off = size_t(kb) * 128u + size_t(lane) * 4u;
      const size_t wu_off = size_t(kb) * 32u + size_t(lane);
      const vec<T, 4> hv = *(const device vec<T, 4>*)(h + size_t(slot) * size_t(K_DIM) + k_off);
      const float2 x02 = float2(float(hv[0]), float(hv[2])) * sc;
      const float2 x13 = float2(float(hv[1]), float(hv[3])) * sc;

      _Pragma("clang loop unroll(full)")
      for (int rr = 0; rr < NR; ++rr) {
        const int r = r0 + rr;
        if (r < N) {
          const uint w4 = w_base[size_t(r) * k_u32 + wu_off];
          const float2 w02 = glm53_e4m3x2(w4);
          const float2 w13 = glm53_e4m3x2(w4 >> 8);
          acc[rr] = fma(w02.x, x02.x, fma(w02.y, x02.y, fma(w13.x, x13.x, fma(w13.y, x13.y, acc[rr]))));
        }
      }
    }
  }
}

_Pragma("clang loop unroll(full)")
for (int rr = 0; rr < NR; ++rr) {
  const float sum = simd_sum(acc[rr]);
  if (lane == 0u && (r0 + rr) < N) {
    y[size_t(r0 + rr)] = T(sum);
  }
}
