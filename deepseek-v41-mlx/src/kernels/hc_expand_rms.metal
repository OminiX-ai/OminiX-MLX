// Stage 1 of hc_stage_v2: expands (x, y) ONCE per row into x1 [R, HC, D], computes RMS-normed h_out [R, D],
// and precomputes inv_rms_x [R] = rsqrt(sum(x1^2) / (HC*D) + eps) so hc_fn_sk reads fn_rows ONCE for all R rows.
const int l = int(threadgroup_position_in_grid.y);
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int D = x_shape[2];
const int N = HC * D;
threadgroup float t_a[TG / 32], t_b[TG / 32];
const device T* xr = x + size_t(l) * size_t(N);
const device float* pr = spost + l * HC;
const device float* cb = scomb + l * HC * HC;
float cp[HC];
for (int j = 0; j < HC; ++j) cp[j] = cpre[l * HC + j];

float ss_h = 0.0f, ss_x = 0.0f;
T hv[ND];
#pragma clang loop unroll(full)
for (int c = 0; c < ND; ++c) {
  const int d = int(tid) + c * TG;
  hv[c] = T(0.0f);
  if (d < D) {
    float sv[HC];
    for (int j = 0; j < HC; ++j) sv[j] = float(xr[j * D + d]);
    const float yv = float(y[size_t(l) * size_t(D) + d]);
    float h = 0.0f;
    for (int i = 0; i < HC; ++i) {
      float acc = 0.0f;
      for (int j = 0; j < HC; ++j) acc = metal::fma(cb[j * HC + i], sv[j], acc);
      const T o = T(metal::fma(pr[i], yv, acc));
      x1[(size_t(l) * HC + i) * size_t(D) + d] = o;
      const float fo = float(o);
      ss_x += fo * fo;
      h += cp[i] * fo;
    }
    hv[c] = T(h);
    const float fh = float(hv[c]);
    ss_h += fh * fh;
  }
}
ss_h = metal::simd_sum(ss_h);
ss_x = metal::simd_sum(ss_x);
if (lane == 0u) {
  t_a[sg] = ss_h;
  t_b[sg] = ss_x;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float tot_h = 0.0f, tot_x = 0.0f;
for (int g = 0; g < TG / 32; ++g) {
  tot_h += t_a[g];
  tot_x += t_b[g];
}
const float inv_h = metal::precise::rsqrt(tot_h / float(D) + eps[0]);
if (tid == 0u) {
  inv_rms_x[l] = metal::precise::rsqrt(tot_x / float(N) + eps[0]);
}
#pragma clang loop unroll(full)
for (int c = 0; c < ND; ++c) {
  const int d = int(tid) + c * TG;
  if (d < D) h_out[size_t(l) * size_t(D) + d] = w[d] * T(float(hv[c]) * inv_h);
}
