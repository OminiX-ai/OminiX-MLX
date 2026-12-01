// The output head (or any [E, D] weight times rows) over 2 to 16 rows in ONE pass over the weights: a simdgroup per
// weight row accumulates every input row's dot product (gate.metal, one row a threadgroup row, read the head once per
// row: a draft's 5 rows read a rank's 331 MB share five times). Each row's sum runs in gate.metal's order (8 products
// a lane step added one by one, then the simdgroup sum), so the logits are the one-row launch's bit for bit.
const uint lane = thread_index_in_simdgroup;
const int e = threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup;
const int E = w_shape[0], D = w_shape[1];
if (e >= E) return;
const device auto* wr = w + size_t(e) * D;
float acc[R];
for (int r = 0; r < R; ++r) acc[r] = 0.0f;
for (int k = lane * 8; k < D; k += 256) {
  float wv[8];
  for (int j = 0; j < 8; ++j) wv[j] = float(wr[k + j]);
  for (int r = 0; r < R; ++r) {
    const device auto* xr = x + size_t(r) * D + k;
    for (int j = 0; j < 8; ++j) acc[r] += float(xr[j]) * wv[j];
  }
}
for (int r = 0; r < R; ++r) {
  const float t = metal::simd_sum(acc[r]);
  if (lane == 0) logits[size_t(r) * E + e] = t;
}
