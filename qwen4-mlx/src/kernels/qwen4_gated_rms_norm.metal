// Fused Gated RMSNorm for Qwen4 Gated DeltaNet output gate.
// Computes: y[b, l, h, d] = rms_norm(x[b, l, h, :], w[:], eps) * act(z_src[b, l, Z_OFF + h*D + d])
// Output y is written directly as flat [B, L, H_V * D] (T), ready for out_proj.
//
// Inputs:
//   x:      [B, L, H_V, D]   (T)
//   z_src:  [B, L, Z_STRIDE] (T) - z sits at Z_OFF..Z_OFF + H_V*D
//   weight: [D]              (W_T)
// Output:
//   y:      [B, L, H_V * D]  (T)
//
// Template params: T (dtype), W_T (dtype), H_V (int), D (int), Z_STRIDE (int), Z_OFF (int), USE_SILU (int)
// Grid: [32 * H_V, B * L, 1], threadgroup: [32, 1, 1] (1 simdgroup per (b, l, h))

uint lane = thread_position_in_threadgroup.x; // 0..31
uint h    = threadgroup_position_in_grid.x;   // 0..H_V-1
uint bl   = threadgroup_position_in_grid.y;   // 0..B*L-1

uint B = x_shape[0];
uint L = x_shape[1];
if (h >= uint(H_V) || bl >= B * L) return;

uint x_base = (bl * uint(H_V) + h) * uint(D);
uint z_base = bl * uint(Z_STRIDE) + uint(Z_OFF) + h * uint(D);

float ss = 0.0f;
for (uint d = lane; d < uint(D); d += 32u) {
    float xv = float(x[x_base + d]);
    ss += xv * xv;
}
float inv_rms = rsqrt(simd_sum(ss) / float(D) + 1e-6f);

for (uint d = lane; d < uint(D); d += 32u) {
    float xv = float(x[x_base + d]);
    float wv = float(weight[d]);
    float zv = float(z_src[z_base + d]);
    float g  = (USE_SILU != 0) ? (zv / (1.0f + exp(-zv))) : (1.0f / (1.0f + exp(-zv)));
    y[x_base + d] = T(xv * inv_rms * wv * g);
}
