// Fused MoE restore + weighted combine + shared-expert residual add for prefill (M >= 9):
//   out[m, h] = bf16(sum_{k=0}^{EK-1} f32(d_sorted[inv_perm[m, k], h]) * scores[m, k] + f32(shared[m, h]))
// Replaces 7 stock MLX ops (take_axis, 2x cast, mul, sum_axis, cast, add) with 1 Metal launch
// and eliminates the entire [M, EK, H] BF16+FP32 intermediate (~144 MiB/layer at M=512, EK=8, H=6144).
// Inputs:
//   d_sorted [M*EK, H] (bfloat)
//   inv_perm [M, EK]   (int32)
//   scores   [M, EK]   (float)
//   shared   [M, H]    (bfloat)
// Output:
//   out      [M, H]    (bfloat)
// Threadgroup: [256, 1, 1], Grid: [ceil(ceil(H / 4) / 256) * 256, M, 1]
// Strictly bounds-checked and alignment-safe for arbitrary (M, EK, H).

const int M = inv_perm_shape[0];
const int EK = inv_perm_shape[1];
const int H = shared_shape[1];
const int m = int(threadgroup_position_in_grid.y);
const uint tid = thread_position_in_threadgroup.x;
if (m >= M) return;

// Cache this token's EK row indices & routing weights once per threadgroup (all threads share m).
threadgroup int tg_row[64];
threadgroup float tg_sc[64];
const int cached_ek = min(EK, 64);
if (int(tid) < cached_ek) {
  const size_t p_idx = size_t(m) * size_t(EK) + size_t(tid);
  tg_row[tid] = inv_perm[p_idx];
  tg_sc[tid] = scores[p_idx];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int h0 = int(thread_position_in_grid.x) * 4;
if (h0 >= H) return;

const size_t h_stride = size_t(H);
const size_t m_off = size_t(m) * h_stride + size_t(h0);

// Vectorized 4-wide path only when every row is 8-byte aligned ((H & 3) == 0) and 4 elems remain.
if ((H & 3) == 0 && h0 + 4 <= H) {
  float4 acc = float4(0.0f);
  for (int k = 0; k < cached_ek; ++k) {
    const size_t r_off = size_t(tg_row[k]) * h_stride + size_t(h0);
    const float4 dv = float4(
        float(d_sorted[r_off]),
        float(d_sorted[r_off + 1u]),
        float(d_sorted[r_off + 2u]),
        float(d_sorted[r_off + 3u]));
    acc = fma(dv, float4(tg_sc[k]), acc);
  }
  for (int k = cached_ek; k < EK; ++k) {
    const size_t p_idx = size_t(m) * size_t(EK) + size_t(k);
    const size_t r_off = size_t(inv_perm[p_idx]) * h_stride + size_t(h0);
    const float4 dv = float4(
        float(d_sorted[r_off]),
        float(d_sorted[r_off + 1u]),
        float(d_sorted[r_off + 2u]),
        float(d_sorted[r_off + 3u]));
    acc = fma(dv, float4(scores[p_idx]), acc);
  }
  const float4 sh = float4(
      float(shared[m_off]),
      float(shared[m_off + 1u]),
      float(shared[m_off + 2u]),
      float(shared[m_off + 3u]));
  *(device vec<bfloat, 4>*)(out + m_off) = vec<bfloat, 4>(acc + sh);
} else {
  const int lim = min(h0 + 4, H);
  for (int h = h0; h < lim; ++h) {
    float acc = 0.0f;
    for (int k = 0; k < cached_ek; ++k) {
      acc = fma(float(d_sorted[size_t(tg_row[k]) * h_stride + size_t(h)]), tg_sc[k], acc);
    }
    for (int k = cached_ek; k < EK; ++k) {
      const size_t p_idx = size_t(m) * size_t(EK) + size_t(k);
      acc = fma(float(d_sorted[size_t(inv_perm[p_idx]) * h_stride + size_t(h)]), scores[p_idx], acc);
    }
    out[size_t(m) * h_stride + size_t(h)] = bfloat(acc + float(shared[size_t(m) * h_stride + size_t(h)]));
  }
}
