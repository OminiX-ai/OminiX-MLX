// hc_pre: the stream copies x [rows, N, D] collapsed into one sublayer input, sum_i x[r, i, d] * pre[r, i], in float32
// in the copies' order (as `hc::hc_pre` computes it with a multiply and a sum over the copies), rounded to T.
const uint d = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
float acc = 0.0f;
for (int i = 0; i < N; ++i) {
  const float p = float(x[(size_t(r) * N + i) * D + d]) * pre[r * N + i];
  acc = acc + p;
}
out[size_t(r) * D + d] = T(acc);
