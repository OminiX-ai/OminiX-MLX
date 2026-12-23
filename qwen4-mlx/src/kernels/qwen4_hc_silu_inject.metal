// Fused Hyper-Connection bottleneck activation + injection weight activation.
// Reads fused down_out [B, L, LOWRANK + HC]:
//   mix_hidden[b, l, r] = silu(down_out[b, l, r] / HC)                 for r in 0..LOWRANK
//   inject_w[b, l, s]   = 2.0 * sigmoid(down_out[b, l, LOWRANK+s] / HC) for s in 0..HC
//
// Template params: T (dtype), LOWRANK (int), HC (int)
// Grid: [LOWRANK + HC, B * L, 1], threadgroup: [min(256, LOWRANK + HC), 1, 1]

uint col = thread_position_in_grid.x;
uint bl  = thread_position_in_grid.y;

uint total_w = uint(LOWRANK) + uint(HC);
uint B = down_out_shape[0];
uint L = down_out_shape[1];
if (col >= total_w || bl >= B * L) return;

float inv_hc = 1.0f / float(HC);
float x = float(down_out[bl * total_w + col]) * inv_hc;

if (col < uint(LOWRANK)) {
    float s = x / (1.0f + exp(-x));
    mix_hidden[bl * uint(LOWRANK) + col] = T(s);
} else {
    uint s_idx = col - uint(LOWRANK);
    float inj = 2.0f / (1.0f + exp(-x));
    inject_w[bl * uint(HC) + s_idx] = T(inj);
}
