// route by rank (lab variant of mlx-serve 26.11.3's route.metal, MIT): the same scores, the same K picks in the same
// order and the same weights, but each thread finds its own place among the E experts in one pass over the scores
// (larger value first, lower index on a tie) instead of K rounds of "largest remaining" with two barriers each.
const int e = thread_position_in_threadgroup.x, l = threadgroup_position_in_grid.y;
const int E = logits_shape[1];
threadgroup float t_s[1024], t_v[1024];
threadgroup int t_pick[K];
float s = 0.0f, v = -INFINITY;
if (e < E) {
  const float z = logits[size_t(l) * E + e];
  const float y = metal::exp(-metal::abs(z));
  const float lp = y < 1e-4f ? y * (1.0f - y * (0.5f - y / 3.0f)) : metal::log(1.0f + y);
  s = metal::sqrt(metal::max(z, 0.0f) + lp);
  v = s + bias[(bias_shape[0] == 1 ? 0 : l) * E + e];
  t_s[e] = s;
}
t_v[e] = v;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (e < E) {
  int rank = 0;
  for (int j = 0; j < E; ++j) {
    const float o = t_v[j];
    rank += (o > v || (o == v && j < e)) ? 1 : 0;
  }
  if (rank < K) t_pick[rank] = e;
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
