// Fused SwiGLU directly on super-fused gate_up output [..., 2 * INTER] -> [..., INTER].
// Computes: out[row, i] = silu(gate_up[row, i]) * gate_up[row, INTER + i]
// Works for both SharedMlp ([B, L, 1024] -> [B, L, 512]) and SwitchGlu ([N, 1, 1024] -> [N, 1, 512]).
//
// Template params: T (dtype), INTER (int)
// Grid: [INTER, NUM_ROWS, 1], threadgroup: [min(256, INTER), 1, 1]

uint i   = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
if (i >= uint(INTER)) return;

uint base = row * (2u * uint(INTER));
float g = float(gate_up[base + i]);
float u = float(gate_up[base + uint(INTER) + i]);
float sg = g / (1.0f + exp(-g));
out[row * uint(INTER) + i] = T(sg * u);
