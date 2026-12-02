// From mlx-serve 26.11.3 (MIT License, Copyright (c) 2026 David Dalcu), src/plugins/deepseek_v41/kernels/dec_moe_fp4_up.metal, unchanged below this line.
// dec_moe_fp4_up: routed (mxfp4) and shared (mxfp8) gate and up, clamped SwiGLU times the routing weight. One simdgroup
// per (output column, slot): slots 0 .. TOPK * R - 1 are the (row, pick) pairs, slot TOPK * R the shared expert (every
// row). A column's slots are adjacent in the grid, which spreads the heavy shared tiles over the launch.
const uint lane = thread_index_in_simdgroup;
const uint sg = thread_position_in_grid.x / 32;
if constexpr (DO_SHARED) {
  const uint u = sg % uint(TOPK * R + 1);
  const uint n_col = sg / uint(TOPK * R + 1);
  if (n_col >= uint(N)) return;
  if (u == uint(TOPK * R)) {
    float acc[R][2];
    dec_up_shared<R, K, N, T>(sw, sscales, n_col, x, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r) out[(r * (TOPK + 1) + TOPK) * N + n_col] = dec_up_act<T>(acc[r][0], acc[r][1], lim[0], 1.0f);
    }
    return;
  }
  const uint r = u / TOPK;
  float acc[2];
  dec_fp4_up_pair<K, N, T>(w, scales, size_t(inds[u]) * (2 * N) + n_col, x + size_t(r) * K, lane, acc);
  if (lane == 0) out[(r * (TOPK + 1) + u % TOPK) * N + n_col] = dec_up_act<T>(acc[0], acc[1], lim[0], wts[u]);
} else {
  const uint n_rows = uint(x_shape[0]);
  const uint total_u = uint(TOPK) * n_rows;
  const uint u = sg % total_u;
  const uint n_col = sg / total_u;
  if (n_col >= uint(N)) return;
  const uint r = u / uint(TOPK);
  float acc[2];
  dec_fp4_up_pair<K, N, T>(w, scales, size_t(inds[u]) * (2 * N) + n_col, x + size_t(r) * K, lane, acc);
  if (lane == 0) out[size_t(u) * size_t(N) + n_col] = dec_up_act<T>(acc[0], acc[1], lim[0], wts[u]);
}
