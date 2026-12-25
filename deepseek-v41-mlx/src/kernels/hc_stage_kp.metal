// hc_stage_kp: mlx-serve's fused mHC stage with expand (`hc_stage_head` + `hc_stage_load_expand` + `hc_stage_tail`,
// MIT License, Copyright (c) 2026 David Dalcu) with ONE change: a projection threadgroup takes KP mix logits instead
// of one, so a row needs 1 + MIX / KP threadgroups instead of 1 + MIX. Every threadgroup rebuilds the expanded stream
// for its columns (that is the kernel's design), so 25 threadgroups a row rebuild it 25 times; with KP = 4 seven do.
// Each logit's products are still summed in the original order (a thread's copies and columns, `simd_sum`, then the
// simdgroups in turn), so the values are the original kernel's bit for bit.
const uint role = threadgroup_position_in_grid.x;
const int l = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int D = x_shape[2], N = fn_shape[1];
threadgroup float t_a[KP][TG / 32], t_b[TG / 32];
const device auto* xr = x + size_t(l) * HC * D;
float v[HC][ND];
for (int c = 0; c < ND; ++c) {
  const int d = int(tid) + c * TG;
  for (int i = 0; i < HC; ++i) v[i][c] = 0.0f;
  if (d < D) {
    const auto pr = spost + l * HC;
    const auto cb = scomb + l * HC * HC;
    float sv[HC];
    for (int j = 0; j < HC; ++j) sv[j] = float(xr[j * D + d]);
    const float yv = float(y[size_t(l) * D + d]);
    for (int i = 0; i < HC; ++i) {
      float acc = 0.0f;
      for (int j = 0; j < HC; ++j) acc = metal::fma(cb[j * HC + i], sv[j], acc);
      const T o = T(metal::fma(pr[i], yv, acc));
      v[i][c] = float(o);
      if (role == 0) x1[(size_t(l) * HC + i) * D + d] = o;
    }
  }
}
if (role == 0) {
  float cp[HC];
  for (int j = 0; j < HC; ++j) cp[j] = cpre[l * HC + j];
  float ss = 0.0f;
  T hv[ND];
  #pragma clang loop unroll(full)
  for (int c = 0; c < ND; ++c) {
    float h = 0.0f;
    for (int j = 0; j < HC; ++j) h += cp[j] * v[j][c];
    hv[c] = T(h);
    ss += float(hv[c]) * float(hv[c]);
  }
  ss = metal::simd_sum(ss);
  if (lane == 0) t_b[sg] = ss;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int g = 0; g < TG / 32; ++g) tot += t_b[g];
  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
  #pragma clang loop unroll(full)
  for (int c = 0; c < ND; ++c) {
    const int d = int(tid) + c * TG;
    if (d < D) h_out[size_t(l) * D + d] = w[d] * T(float(hv[c]) * inv);
  }
  return;
}
const int m0 = (int(role) - 1) * KP;
float dd[KP];
#pragma clang loop unroll(full)
for (int k = 0; k < KP; ++k) dd[k] = 0.0f;
float sq = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < HC; ++i)
  #pragma clang loop unroll(full)
  for (int c = 0; c < ND; ++c) {
    const int d = int(tid) + c * TG;
    const float u = v[i][c];
    if (d < D) {
      #pragma clang loop unroll(full)
      for (int k = 0; k < KP; ++k) dd[k] += u * fn[size_t(m0 + k) * N + i * D + d];
    }
    sq += u * u;
  }
#pragma clang loop unroll(full)
for (int k = 0; k < KP; ++k) {
  const float s = metal::simd_sum(dd[k]);
  if (lane == 0) t_a[k][sg] = s;
}
sq = metal::simd_sum(sq);
if (lane == 0) t_b[sg] = sq;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (tid < uint(KP)) {
  float a = 0.0f, b = 0.0f;
  for (int g = 0; g < TG / 32; ++g) { a += t_a[tid][g]; b += t_b[g]; }
  const int m = m0 + int(tid);
  z[l * ((2 + HC) * HC) + m] = a * metal::precise::rsqrt(b / float(N) + eps[0]) * scale[m] + base[m];
}
