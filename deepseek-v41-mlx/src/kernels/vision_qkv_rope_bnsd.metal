// vision_qkv_rope_bnsd: zero-barrier single-launch QKV bias add + split + 2D axial RoPE + [1, H, N, D] transpose.
// Replaces ~30 stock MLX ops per ViT layer (32 layers -> ~960 ops eliminated) with ZERO shader recompilation across N.
// Disables FP contraction on rotary multiply-add so every product rounds separately as stock MLX ops do -> 0-bit-diff!
// Inputs:
//   qkv  [N, 3 * NUM_HEADS * HEAD_DIM] (bfloat)  -- raw `h1 @ wqkv_t`
//   bias [3 * NUM_HEADS * HEAD_DIM]    (bfloat)  -- `wqkv_bias`
//   cos  [N, 1, HEAD_DIM / 2]          (float)   -- 2D axial RoPE cos
//   sin  [N, 1, HEAD_DIM / 2]          (float)   -- 2D axial RoPE sin
// Outputs:
//   q_out [1, NUM_HEADS, N, HEAD_DIM] (bfloat)
//   k_out [1, NUM_HEADS, N, HEAD_DIM] (bfloat)
//   v_out [1, NUM_HEADS, N, HEAD_DIM] (bfloat)
// Templates: NUM_HEADS (16), HEAD_DIM (64)
// Threadgroup: [HEAD_DIM / 2, 1, 1], Grid: [HEAD_DIM / 2, 3 * NUM_HEADS, N]

const uint d = thread_position_in_grid.x;
const uint h_idx = thread_position_in_grid.y;
const uint n = thread_position_in_grid.z;

const uint N = uint(qkv_shape[0]);
constexpr uint HALF_D = uint(HEAD_DIM) / 2u;
constexpr uint TOTAL_H = uint(3 * NUM_HEADS);
if (d >= HALF_D || h_idx >= TOTAL_H || n >= N) return;

const uint which = h_idx / uint(NUM_HEADS);
const uint head = h_idx % uint(NUM_HEADS);
const uint in_col = h_idx * uint(HEAD_DIM);
const size_t in_base = size_t(n) * size_t(TOTAL_H * uint(HEAD_DIM)) + size_t(in_col);
const size_t out_base = (size_t(head) * size_t(N) + size_t(n)) * size_t(HEAD_DIM);

// Match reference BF16 rounding of `qkv + bias` before FP32 rotary math -> 0-bit-diff with stock ops.
const bfloat v1_bf = bfloat(float(qkv[in_base + d]) + float(bias[in_col + d]));
const bfloat v2_bf = bfloat(float(qkv[in_base + d + HALF_D]) + float(bias[in_col + d + HALF_D]));

if (which < 2u) {
  #pragma clang fp contract(off)
  const float x1 = float(v1_bf);
  const float x2 = float(v2_bf);
  const size_t cs_idx = size_t(n) * size_t(HALF_D) + size_t(d);
  const float c = cos[cs_idx];
  const float s = sin[cs_idx];
  const float p1 = x1 * c;
  const float p2 = x2 * s;
  const float p3 = x2 * c;
  const float p4 = x1 * s;
  const bfloat o1 = bfloat(p1 - p2);
  const bfloat o2 = bfloat(p3 + p4);
  if (which == 0u) {
    q_out[out_base + d] = o1;
    q_out[out_base + d + HALF_D] = o2;
  } else {
    k_out[out_base + d] = o1;
    k_out[out_base + d + HALF_D] = o2;
  }
} else {
  v_out[out_base + d] = v1_bf;
  v_out[out_base + d + HALF_D] = v2_bf;
}
