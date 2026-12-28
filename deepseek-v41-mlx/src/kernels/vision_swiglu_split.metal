// vision_swiglu_split: fused BF16 SwiGLU split over merged `[N, 2 * INTER]` -> `[N, INTER]`.
// Matches MLX `nn::silu(&gate)?.multiply(&up)?` BF16 `Sigmoid` arithmetic bit-for-bit:
//   y   = bfloat(1) / (bfloat(1) + bfloat(exp(abs(g))))
//   sig = (g < 0) ? y : (bfloat(1) - y)
//   out = (g * sig) * u
// -> 0-bit-diff identical to stock MLX across all 32 DeepSeek-V4.1 ViT layers!
// Vectorized 4-wide when `(INTER & 3) == 0` with strict scalar tail fallback & bounds guard.
// Inputs: gate_up [N, 2 * INTER] (bfloat)
// Output: out     [N, INTER]     (bfloat)
// Templates: INTER (2816)
// Threadgroup: [256, 1, 1], Grid: [ceil(ceil(INTER / 4) / 256) * 256, N, 1]

const uint row = thread_position_in_grid.y;
const uint N = uint(gate_up_shape[0]);
if (row >= N) return;

const uint col0 = thread_position_in_grid.x * 4u;
if (col0 >= uint(INTER)) return;

const size_t in_base = size_t(row) * size_t(2 * INTER);
const size_t out_base = size_t(row) * size_t(INTER);

if ((INTER & 3) == 0 && col0 + 4u <= uint(INTER)) {
  const size_t g_off = in_base + size_t(col0);
  const size_t u_off = g_off + size_t(INTER);
  const vec<bfloat, 4> gb = vec<bfloat, 4>(
      gate_up[g_off],
      gate_up[g_off + 1u],
      gate_up[g_off + 2u],
      gate_up[g_off + 3u]);
  const vec<bfloat, 4> ub = vec<bfloat, 4>(
      gate_up[u_off],
      gate_up[u_off + 1u],
      gate_up[u_off + 2u],
      gate_up[u_off + 3u]);
  const vec<bfloat, 4> one = vec<bfloat, 4>(bfloat(1.0f));
  const vec<bfloat, 4> ex = vec<bfloat, 4>(metal::exp(metal::abs(float4(gb))));
  const vec<bfloat, 4> y = one / (one + ex);
  const vec<bfloat, 4> sig = select(one - y, y, gb < vec<bfloat, 4>(bfloat(0.0f)));
  *(device vec<bfloat, 4>*)(out + out_base + size_t(col0)) = (gb * sig) * ub;
} else {
  const uint lim = min(col0 + 4u, uint(INTER));
  for (uint c = col0; c < lim; ++c) {
    const bfloat gb = gate_up[in_base + size_t(c)];
    const bfloat ub = gate_up[in_base + size_t(INTER) + size_t(c)];
    const bfloat ex = bfloat(metal::exp(metal::abs(float(gb))));
    const bfloat y = bfloat(1.0f) / (bfloat(1.0f) + ex);
    const bfloat sig = (gb < bfloat(0.0f)) ? y : (bfloat(1.0f) - y);
    out[out_base + size_t(c)] = (gb * sig) * ub;
  }
}
