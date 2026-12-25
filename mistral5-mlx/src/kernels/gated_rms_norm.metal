// Fused Gated RMSNorm (group_size = 64, norm_before_gate = false, activation = silu).
// Matches vLLM RMSNormGated: out = rms_norm(x * silu(gate), eps) * weight.
// Inputs:
//   x: [T, H, 64] BF16
//   gate: [T, H, 64] BF16
//   weight: [H * 64] BF16
//   eps_buf: [1] F32
// Output:
//   out: [T, H, 64] BF16
// Grid: [32 * H, T, 1], Threadgroup: [32, 1, 1]
uint lane = thread_position_in_threadgroup.x;
uint h = threadgroup_position_in_grid.x;
uint t = threadgroup_position_in_grid.y;
uint H = x_shape[1];
uint base = (t * H + h) * 64u;
uint wbase = h * 64u;
uint gbase = GATE_PACKED ? (t * gate_shape[1] + 704u * H + h * 64u) : base;

float x0 = float(x[base + lane]);
float x1 = float(x[base + lane + 32u]);
float g0 = float(gate[gbase + lane]);
float g1 = float(gate[gbase + lane + 32u]);

float s0 = g0 / (1.0f + exp(-g0));
float s1 = g1 / (1.0f + exp(-g1));

float y0 = x0 * s0;
float y1 = x1 * s1;

float ss = simd_sum(y0 * y0 + y1 * y1);
float rstd = rsqrt(ss * (1.0f / 64.0f) + eps_buf[0]);

out[base + lane]       = bfloat(y0 * rstd * float(weight[wbase + lane]));
out[base + lane + 32u] = bfloat(y1 * rstd * float(weight[wbase + lane + 32u]));
