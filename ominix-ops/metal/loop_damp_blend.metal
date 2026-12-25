// Fused GLM-5.4 Loop Damp Blend:
//   out[r, d] = bf16(cycle_input[r, d] + beta[r, 0] * bf16(h[r, d] - cycle_input[r, d]))
//
// Inputs:
//   ci   [M, D] (bfloat16, contiguous)
//   h    [M, D] (bfloat16, contiguous)
//   beta [M, 1] (bfloat16, contiguous)
// Output:
//   out  [M, D] (bfloat16)
// Grid: [M * ((D + 255) / 256 * 256) or 2D: (ceil(D/256)*256, M, 1)], TG: [256, 1, 1]
const int d   = int(thread_position_in_grid.x);
const int row = int(thread_position_in_grid.y);
const int M   = ci_shape[0];
const int D   = ci_shape[1];
if (row >= M || d >= D) return;

const size_t idx = size_t(row) * size_t(D) + size_t(d);
const float c = float(ci[idx]);
const float v = float(h[idx]);
const float b = float(beta[row]);
const float diff = float(bfloat(v - c));
out[idx] = bfloat(c + b * diff);
