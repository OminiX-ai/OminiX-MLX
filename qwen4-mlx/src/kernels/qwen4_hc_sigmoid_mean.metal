// Fused Hyper-Connection sigmoid stream-weight mixing and mean-pooling across HC streams.
// Computes: mixed[b, l, d] = (1 / HC) * sum_{s=0..HC-1} sigmoid(up_out[b, l, s*D + d]) * normed[b, l, s*D + d]
//
// Inputs:
//   up_out: [B, L, HC * D] (T)
//   normed: [B, L, HC * D] (T)
// Output:
//   mixed:  [B, L, D]      (T)
//
// Template params: T (dtype), HC (int), D (int)
// Grid: [D, B * L, 1], threadgroup: [min(256, D), 1, 1]

uint d  = thread_position_in_grid.x;
uint bl = thread_position_in_grid.y;

uint B = up_out_shape[0];
uint L = up_out_shape[1];
if (d >= uint(D) || bl >= B * L) return;

uint hc_dim = uint(HC) * uint(D);
uint base = bl * hc_dim + d;
float acc = 0.0f;
#pragma unroll
for (uint s = 0u; s < uint(HC); ++s) {
    uint idx = base + s * uint(D);
    float u = float(up_out[idx]);
    float w = 1.0f / (1.0f + exp(-u));
    acc += w * float(normed[idx]);
}
mixed[bl * uint(D) + d] = T(acc / float(HC));
