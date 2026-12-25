// hc_post: a sublayer's output y [rows, D] written back into the stream [rows, N, D]:
// out[r, j, d] = post[r, j] * y[r, d] + sum_i comb[r, i, j] * res[r, i, d], in float32, rounded to T
// (`hc::hc_post`: a product, a [N, N] x [N, D] matmul and an add). ORDER picks how the sum of the four products is
// built: 0 = in order, 1 = in reverse, 2 = in pairs, 3 = fused multiply-adds in order (N is 4 for the paired form).
const uint d = thread_position_in_grid.x;
const uint j = thread_position_in_grid.y;
const uint r = thread_position_in_grid.z;
float p[N];
for (int i = 0; i < N; ++i) p[i] = comb[(r * N + i) * N + j] * float(res[(size_t(r) * N + i) * D + d]);
float acc;
if (ORDER == 1) {
  acc = p[N - 1];
  for (int i = N - 2; i >= 0; --i) acc = acc + p[i];
} else if (ORDER == 2) {
  acc = (p[0] + p[1]) + (p[2] + p[3]);
} else if (ORDER == 3) {
  acc = comb[(r * N) * N + j] * float(res[(size_t(r) * N) * D + d]);
  for (int i = 1; i < N; ++i) acc = metal::fma(comb[(r * N + i) * N + j], float(res[(size_t(r) * N + i) * D + d]), acc);
} else {
  acc = p[0];
  for (int i = 1; i < N; ++i) acc = acc + p[i];
}
const float w = post[r * N + j] * float(y[size_t(r) * D + d]);
out[(size_t(r) * N + j) * D + d] = T(w + acc);
