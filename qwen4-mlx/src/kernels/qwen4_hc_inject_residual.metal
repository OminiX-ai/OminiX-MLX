// Fused Hyper-Connection residual stream injection.
// Computes: out[b, l, s*D + d] = hyper_in[b, l, s*D + d] + block_out[b, l, d] * inject_w[b, l, s]
//
// Inputs:
//   hyper_in:  [B, L, HC * D] (T)
//   block_out: [B, L, D]      (T)
//   inject_w:  [B, L, HC]     (T)
// Output:
//   out:       [B, L, HC * D] (T)
//
// Template params: T (dtype), HC (int), D (int)
// Grid: [D, B * L, 1], threadgroup: [min(256, D), 1, 1]

uint d  = thread_position_in_grid.x;
uint bl = thread_position_in_grid.y;

uint B = block_out_shape[0];
uint L = block_out_shape[1];
if (d >= uint(D) || bl >= B * L) return;

float bo = float(block_out[bl * uint(D) + d]);
uint hc_dim = uint(HC) * uint(D);
uint h_base = bl * hc_dim + d;
uint w_base = bl * uint(HC);

#pragma unroll
for (uint s = 0u; s < uint(HC); ++s) {
    float iw = float(inject_w[w_base + s]);
    uint idx = h_base + s * uint(D);
    out[idx] = T(float(hyper_in[idx]) + bo * iw);
}
