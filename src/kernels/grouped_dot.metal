// Grouped row dots: out[l, e] = sum_i x[l, g, i] * w[e, i] with g = e / (rows of w a group), float32 sums.
// Adapted from mlx-serve 26.11.3's gate.metal (MIT License, Copyright (c) 2026 David Dalcu): the same simdgroup-a-row
// dot, with the activation row chosen by the output row's group. Template: SGS (simdgroups a threadgroup), G (groups).
const uint lane = thread_index_in_simdgroup;
const int e = threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup;
const int l = threadgroup_position_in_grid.y;
const int E = w_shape[0], D = w_shape[1];
if (e >= E) return;
const int g = e / (E / G);
const device auto* wr = w + size_t(e) * D;
const device auto* xr = x + (size_t(l) * G + g) * D;
float acc = 0.0f;
for (int k = lane * 8; k < D; k += 256)
  for (int j = 0; j < 8; ++j) acc += float(xr[k + j]) * float(wr[k + j]);
acc = metal::simd_sum(acc);
if (lane == 0) out[size_t(l) * E + e] = acc;
