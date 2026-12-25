// Expert-deduplicated dec_moe_fp4_up: identical arithmetic to dec_moe_fp4_up.metal (100% bit-exact),
// except routed simdgroups iterate over unique active expert buckets (1..4 rows/bucket) produced on GPU by
// route_dedup.metal, early-exiting unused simdgroups (u >= uniq_cnt[0]) and decoding each MXFP4 weight ONCE per bucket.
const uint lane = thread_index_in_simdgroup;
const uint sg = thread_position_in_grid.x / 32u;
const uint u = sg % uint(TOPK * R + 1);
const uint n_col = sg / uint(TOPK * R + 1);
if (n_col >= uint(N)) return;

if (u == uint(TOPK * R)) {
  float acc[R][2];
  dec_up_shared<R, K, N, T>(sw, sscales, n_col, x, lane, acc);
  if (lane == 0u) {
#pragma unroll
    for (int r = 0; r < R; ++r) out[(r * (TOPK + 1) + TOPK) * N + n_col] = dec_up_act<T>(acc[r][0], acc[r][1], lim[0], 1.0f);
  }
  return;
}

if (u >= uniq_cnt[0]) return;

const uint exp_id = uniq_exp[u];
const uint cnt = uniq_len[u];
uint r_idx[4], p_idx[4];
for (uint j = 0u; j < cnt; ++j) {
  const uint pk = uniq_slots[u * 4u + j];
  r_idx[j] = pk >> 4u;
  p_idx[j] = pk & 15u;
}

constexpr uint KW = K / 8, KG = K / 32, UPL = K / 1024;
const size_t row = size_t(exp_id) * size_t(2 * N) + size_t(n_col);
const device uint4* w0 = (const device uint4*)(w + row * KW) + lane;
const device uint4* w1 = (const device uint4*)(w + (row + N) * KW) + lane;
const device uint8_t* s0 = scales + row * KG + lane;
const device uint8_t* s1 = scales + (row + N) * KG + lane;

float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
for (uint k = 0u; k < UPL; ++k) {
  const uint4 q0 = w0[32u * k];
  const uint4 q1 = w1[32u * k];
  const float f0 = dec_fp4_scale(uint(s0[32u * k]));
  const float f1 = dec_fp4_scale(uint(s1[32u * k]));
  float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float wv0[8], wv1[8];
    dec_fp4_word(q0[c], wv0);
    dec_fp4_word(q1[c], wv1);
    const size_t xoff = size_t(32u * k + lane) * 4u + size_t(c);
    for (uint j = 0u; j < cnt; ++j) {
      const uint4 xq = ((const device uint4*)(x + size_t(r_idx[j]) * size_t(K)))[xoff];
      const float xf[8] = {
        dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
        dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
      };
      float a0 = d0[j], a1 = d1[j];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        a0 = fma(xf[e], wv0[e], a0);
        a1 = fma(xf[e], wv1[e], a1);
      }
      d0[j] = a0;
      d1[j] = a1;
    }
  }
  for (uint j = 0u; j < cnt; ++j) {
    acc0[j] = fma(f0, d0[j], acc0[j]);
    acc1[j] = fma(f1, d1[j], acc1[j]);
  }
}

for (uint j = 0u; j < cnt; ++j) {
  const float g = simd_sum(acc0[j]);
  const float up = simd_sum(acc1[j]);
  if (lane == 0u) {
    const uint r = r_idx[j];
    const uint p = p_idx[j];
    out[(r * uint(TOPK + 1) + p) * uint(N) + n_col] = dec_up_act<T>(g, up, lim[0], wts[r * uint(TOPK) + p]);
  }
}
