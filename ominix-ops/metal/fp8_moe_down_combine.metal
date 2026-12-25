// v2 Vectorized uint4 (16-byte) ZERO-TG-MEM Deduplicated FP8 down_proj + FP32 weighted combine.
// - For K_DIM == 512 (real GLM-5.3 TP=4!): 32 lanes x 16 bytes = 512 bytes = ONE SINGLE uint4 load
//   per output row per expert, ZERO threadgroup memory, ZERO barriers, 100% max GPU occupancy!
// - For M = 2..8 (MTP verify): loops over deduplicated unique active experts (0..u_count-1),
//   reading every shared routed expert AND shared_experts ONCE from DRAM across all M tokens!
// - For K_DIM % 128 == 0 && K_DIM != 512 (synthetic tests): clean 4-byte uint fallback.
// Inputs:
//   h       [M, EK + 1, K] (T)
//   u_exp   [MAX_U] (int32)
//   u_mask  [MAX_U] (uint32)
//   u_slots [MAX_U, 8] (int32)
//   u_sc    [MAX_U, 8] (float)
//   u_count [1] (int32)
//   wd [E, N, K] (uchar), sd [E, N_blk, K_blk] (float)
//   wsd [N, K] (uchar),   ssd [N_blk, K_blk] (float)
// Output:
//   y [M, N] (T)
// Templates: T, BM (1..8), EK (8), K_DIM (512 or 256), NR (4)
// Threadgroup: [32, 4, 1], Grid: [num_n_tg * 32, 4, 1]

const int N = wd_shape[1];
const int N_blk = sd_shape[1];
const int K_blk = K_DIM >> 7;
const uint lane = thread_index_in_simdgroup;
const uint sg_id = simdgroup_index_in_threadgroup;
const int tg_x = int(threadgroup_position_in_grid.x);
const int r0 = (tg_x * 4 + int(sg_id)) * NR;
if (r0 >= N) return;

const int rb = r0 >> 7;
const int slots = EK + 1;
const int cnt = u_count[0];
const size_t s_stride = size_t(N_blk) * size_t(K_blk);

float acc[BM][NR];
_Pragma("clang loop unroll(full)")
for (int m = 0; m < BM; ++m)
  _Pragma("clang loop unroll(full)")
  for (int rr = 0; rr < NR; ++rr)
    acc[m][rr] = 0.0f;

if constexpr (K_DIM == 512) {
  const size_t k_v4 = 32u; // 512 / 16
  const size_t w_stride = size_t(N) * k_v4;
  const device uint4* wd_v4 = (const device uint4*)wd;
  const device uint4* wsd_v4 = (const device uint4*)wsd;
  const int sub_blk = int(lane >> 3); // 0..3
  const size_t k_off = size_t(lane) * 16u;

  for (int u = 0; u < cnt; ++u) {
    const int e = u_exp[u];
    const bool is_routed = (e >= 0);
    const device uint4* w_base = is_routed ? (wd_v4 + size_t(e) * w_stride) : wsd_v4;
    const size_t s_idx = is_routed
        ? (size_t(e) * s_stride + size_t(rb) * size_t(K_blk) + size_t(sub_blk))
        : (size_t(rb) * size_t(K_blk) + size_t(sub_blk));
    const float sc_blk = (is_routed ? sd[s_idx] : ssd[s_idx]) * 256.0f;
    const uint mask0 = u_mask[u];

    if constexpr (BM == 1) {
      const int sl = u_slots[u * 8 + 0];
      const float sc = sc_blk * u_sc[u * 8 + 0];
      const device T* h_ptr = h + size_t(sl) * 512u + k_off;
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
          float a = acc[0][rr];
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
          acc[0][rr] = a;
        }
      }
    } else {
      // Deduplicated BM = 2..8: load w_down row ONCE, dot against every active token in mask0!
      _Pragma("clang loop unroll(full)")
      for (int rr = 0; rr < NR; ++rr) {
        const int r = r0 + rr;
        if (r < N) {
          const uint4 w16 = w_base[size_t(r) * k_v4 + size_t(lane)];
          const float2 w0a = glm53_e4m3x2(w16.x) * sc_blk, w0b = glm53_e4m3x2(w16.x >> 8) * sc_blk;
          const float2 w1a = glm53_e4m3x2(w16.y) * sc_blk, w1b = glm53_e4m3x2(w16.y >> 8) * sc_blk;
          const float2 w2a = glm53_e4m3x2(w16.z) * sc_blk, w2b = glm53_e4m3x2(w16.z >> 8) * sc_blk;
          const float2 w3a = glm53_e4m3x2(w16.w) * sc_blk, w3b = glm53_e4m3x2(w16.w >> 8) * sc_blk;

          uint mm = mask0;
          while (mm != 0u) {
            const int m = int(metal::ctz(mm));
            mm &= (mm - 1u);
            const int sl = u_slots[u * 8 + m];
            const float rsc = u_sc[u * 8 + m];
            const device T* h_ptr = h + size_t(m * slots + sl) * 512u + k_off;
            const vec<T, 8> ha = *(const device vec<T, 8>*)(h_ptr);
            const vec<T, 8> hb = *(const device vec<T, 8>*)(h_ptr + 8u);
            float d = fma(w0a.x, float(ha[0]), fma(w0b.x, float(ha[1]), fma(w0a.y, float(ha[2]), w0b.y * float(ha[3]))));
            d = fma(w1a.x, float(ha[4]), fma(w1b.x, float(ha[5]), fma(w1a.y, float(ha[6]), fma(w1b.y, float(ha[7]), d))));
            d = fma(w2a.x, float(hb[0]), fma(w2b.x, float(hb[1]), fma(w2a.y, float(hb[2]), fma(w2b.y, float(hb[3]), d))));
            d = fma(w3a.x, float(hb[4]), fma(w3b.x, float(hb[5]), fma(w3a.y, float(hb[6]), fma(w3b.y, float(hb[7]), d))));
            acc[m][rr] = fma(d, rsc, acc[m][rr]);
          }
        }
      }
    }
  }
} else {
  // General K_DIM % 128 == 0 fallback (e.g. K_DIM = 256 in synthetic parity tests)
  const size_t k_u32 = size_t(K_DIM) >> 2;
  const size_t w_stride = size_t(N) * k_u32;
  const device uint* wd_u32 = (const device uint*)wd;
  const device uint* wsd_u32 = (const device uint*)wsd;

  for (int u = 0; u < cnt; ++u) {
    const int e = u_exp[u];
    const bool is_routed = (e >= 0);
    const device uint* w_base = is_routed ? (wd_u32 + size_t(e) * w_stride) : wsd_u32;
    const size_t s_base = is_routed
        ? (size_t(e) * s_stride + size_t(rb) * size_t(K_blk))
        : (size_t(rb) * size_t(K_blk));
    const uint mask0 = u_mask[u];

    for (int kb = 0; kb < K_blk; ++kb) {
      const float sc_blk = (is_routed ? sd[s_base + size_t(kb)] : ssd[s_base + size_t(kb)]) * 256.0f;
      const size_t k_off = size_t(kb) * 128u + size_t(lane) * 4u;
      const size_t wu_off = size_t(kb) * 32u + size_t(lane);

      _Pragma("clang loop unroll(full)")
      for (int rr = 0; rr < NR; ++rr) {
        const int r = r0 + rr;
        if (r < N) {
          const uint w4 = w_base[size_t(r) * k_u32 + wu_off];
          const float2 w02 = glm53_e4m3x2(w4) * sc_blk;
          const float2 w13 = glm53_e4m3x2(w4 >> 8) * sc_blk;
          uint mm = mask0;
          while (mm != 0u) {
            const int m = int(metal::ctz(mm));
            mm &= (mm - 1u);
            const int sl = u_slots[u * 8 + m];
            const float rsc = u_sc[u * 8 + m];
            const device T* h_ptr = h + size_t(m * slots + sl) * size_t(K_DIM) + k_off;
            const vec<T, 4> hv = *(const device vec<T, 4>*)(h_ptr);
            const float d = fma(w02.x, float(hv[0]), fma(w13.x, float(hv[1]), fma(w02.y, float(hv[2]), w13.y * float(hv[3]))));
            acc[m][rr] = fma(d, rsc, acc[m][rr]);
          }
        }
      }
    }
  }
}

_Pragma("clang loop unroll(full)")
for (int m = 0; m < BM; ++m) {
  const size_t y_base = size_t(m) * size_t(N);
  _Pragma("clang loop unroll(full)")
  for (int rr = 0; rr < NR; ++rr) {
    const float sum = simd_sum(acc[m][rr]);
    if (lane == 0u && (r0 + rr) < N) {
      y[y_base + size_t(r0 + rr)] = T(sum);
    }
  }
}
