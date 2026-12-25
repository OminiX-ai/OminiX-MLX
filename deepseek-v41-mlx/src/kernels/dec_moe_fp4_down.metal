// From mlx-serve 26.11.3 (MIT License, Copyright (c) 2026 David Dalcu), src/plugins/deepseek_v41/kernels/dec_moe_fp4_down.metal, unchanged below this line.
// dec_moe_fp4_down: the routed (mxfp4) and shared (mxfp8) down projections of the decode rows, the combine and the hc
// expand into the next stream. A threadgroup is 2 NC adjacent output columns of one row, the R rows of a column group
// adjacent in the grid (threadgroup t is row t % R of columns t / R * 2 NC ..) so the rows' reads of the shared expert
// and of the experts they share come from the cache. Simdgroup j < TOPK reads the row's j-th pick for both column
// halves (dec_fp4_down_rows); simdgroups TOPK and TOPK + 1 the shared expert (twice the bytes a unit), a half each. The
// slot sums are added in that order and rounded to T where `hcExpand` reads y.
const uint t = threadgroup_position_in_grid.x;
const uint n_rows = uint(x_shape[0]);
const uint r = t % n_rows;
const uint d0 = t / n_rows * (2 * NC);
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint c = lane % NC;
constexpr int PSTRIDE = DO_SHARED ? (TOPK + 1) : TOPK;
constexpr int NSGS = DO_SHARED ? (TOPK + 2) : TOPK;
threadgroup float part[2 * NC * PSTRIDE];
if constexpr (DO_SHARED) {
  if (sgi >= uint(TOPK)) {
    const uint hf = sgi - TOPK;
    float a = dec_fp4_down_shared<K, T>(sw, sscales, d0 + hf * NC + c, x + size_t(r * (TOPK + 1) + TOPK) * K, lane / NC, 32 / NC);
#pragma unroll
    for (uint o = 16; o >= uint(NC); o >>= 1) a += simd_shuffle_xor(a, o);
    if (lane < uint(NC)) part[(hf * NC + lane) * PSTRIDE + TOPK] = a;
  } else {
    float acc[2];
    dec_fp4_down_rows<K, 2, T>(w, scales, size_t(inds[r * TOPK + sgi]) * N + d0 + c, NC, x + size_t(r * (TOPK + 1) + sgi) * K, lane / NC, 32 / NC, acc);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
      for (uint o = 16; o >= uint(NC); o >>= 1) acc[hf] += simd_shuffle_xor(acc[hf], o);
      if (lane < uint(NC)) part[(hf * NC + lane) * PSTRIDE + sgi] = acc[hf];
    }
  }
} else {
  float acc[2];
  dec_fp4_down_rows<K, 2, T>(w, scales, size_t(inds[r * TOPK + sgi]) * N + d0 + c, NC, x + size_t(r * TOPK + sgi) * K, lane / NC, 32 / NC, acc);
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
    for (uint o = 16; o >= uint(NC); o >>= 1) acc[hf] += simd_shuffle_xor(acc[hf], o);
    if (lane < uint(NC)) part[(hf * NC + lane) * PSTRIDE + sgi] = acc[hf];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = sgi * 32 + lane; i < uint(2 * NC * HC); i += 32 * NSGS) {
  const uint cc = i / HC;
  const uint h = i % HC;
  const uint d = d0 + cc;
  float s = 0.0f;
  for (int j = 0; j < PSTRIDE; ++j) s += part[cc * PSTRIDE + j];
  if constexpr (!DO_SHARED) {
    s += float(((const device T*)sw)[size_t(r) * size_t(N) + d]);
  }
  const float y = float(T(s));
  if constexpr (DO_POST) {
    float a = 0.0f;
    for (int j = 0; j < HC; ++j) a = metal::fma(comb[(r * HC + j) * HC + h], float(res[(r * HC + j) * N + d]), a);
    out[(r * HC + h) * N + d] = T(metal::fma(post[r * HC + h], y, a));
  } else {
    out[r * N + d] = T(y);
  }
}
