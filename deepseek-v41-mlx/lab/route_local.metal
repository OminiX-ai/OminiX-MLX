// route with local rounds (lab variant of mlx-serve 26.11.3's route.metal, MIT): the same scores, picks, order and
// weights. Every simdgroup first takes its own K best with simdgroup reductions alone (no barrier); the K best of all
// are then ranked among those candidates (at most 32 x K) in one pass. Two barriers in place of 2 K.
const int e = thread_position_in_threadgroup.x, l = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int E = logits_shape[1];
threadgroup float t_s[1024], c_v[32 * K];
threadgroup int c_i[32 * K], t_pick[K];
float s = 0.0f, v = -INFINITY;
if (e < E) {
  const float z = logits[size_t(l) * E + e];
  const float y = metal::exp(-metal::abs(z));
  const float lp = y < 1e-4f ? y * (1.0f - y * (0.5f - y / 3.0f)) : metal::log(1.0f + y);
  s = metal::sqrt(metal::max(z, 0.0f) + lp);
  v = s + bias[(bias_shape[0] == 1 ? 0 : l) * E + e];
  t_s[e] = s;
}
for (int r = 0; r < K; ++r) {
  const float bv = metal::simd_max(v);
  const int bi = metal::simd_min(v == bv && e < E ? e : 0x7fffffff);
  if (lane == 0) {
    c_v[sg * K + r] = bv;
    c_i[sg * K + r] = bv == -INFINITY ? 0x7fffffff : bi;
  }
  if (e == bi) v = -INFINITY;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const int nc = int((threads_per_threadgroup.x + 31) / 32) * K;
if (e < nc) {
  const float mv = c_v[e];
  const int mi = c_i[e];
  int rank = 0;
  for (int j = 0; j < nc; ++j) {
    const float ov = c_v[j];
    rank += (ov > mv || (ov == mv && c_i[j] < mi)) ? 1 : 0;
  }
  if (rank < K && mi != 0x7fffffff) t_pick[rank] = mi;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (e == 0) {
  float sum = 0.0f;
  for (int r = 0; r < K; ++r) sum += t_s[t_pick[r]];
  const float div = NORM ? sum + 1e-20f : 1.0f;
  for (int r = 0; r < K; ++r) {
    idx[l * K + r] = uint(t_pick[r]);
    wts[l * K + r] = t_s[t_pick[r]] / div * scal[0];
  }
}
