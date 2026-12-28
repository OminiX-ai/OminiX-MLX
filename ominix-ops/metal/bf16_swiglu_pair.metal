// Fused BF16 SwiGLU over two separate inputs: out[i] = bf16(silu_f32(g[i]) * f32(u[i])).
// Replaces 5 stock MLX ops (2x cast F32, sigmoid, 2x mul, cast BF16) with 1 Metal launch and
// eliminates 4x intermediate DRAM traffic across GLM-5.4/GLM-5.3 MoE prefill and DenseMlp layers.
// Inputs: g [N] (bfloat), u [N] (bfloat) (flattened 1D contiguous views)
// Output: out [N] (bfloat)
// Threadgroup: [256, 1, 1], Grid: [ceil(ceil(N / 4) / 256) * 256, 1, 1]
// Strictly bounds-checked for arbitrary (including unaligned/prime) element counts N.

const size_t total = size_t(g_shape[0]);
const size_t base = size_t(thread_position_in_grid.x) * 4u;
if (base >= total) return;

if (base + 4u <= total) {
  const float4 gf = float4(float(g[base]), float(g[base + 1u]), float(g[base + 2u]), float(g[base + 3u]));
  const float4 uf = float4(float(u[base]), float(u[base + 1u]), float(u[base + 2u]), float(u[base + 3u]));
  const float4 act = (gf / (1.0f + metal::exp(-gf))) * uf;
  *(device vec<bfloat, 4>*)(out + base) = vec<bfloat, 4>(act);
} else {
  for (size_t i = base; i < total; ++i) {
    const float gf = float(g[i]);
    const float uf = float(u[i]);
    out[i] = bfloat((gf / (1.0f + metal::exp(-gf))) * uf);
  }
}
