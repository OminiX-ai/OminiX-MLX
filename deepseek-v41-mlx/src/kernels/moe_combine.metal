// From mlx-serve 26.11.3 (MIT License, Copyright (c) 2026 David Dalcu), src/plugins/deepseek_v41/kernels/moe_combine.metal, unchanged below this line.
const uint i = thread_position_in_grid.x;
const uint row = i / D, c = i % D;
if (row >= uint(sh_shape[0])) return;
float acc = 0.0f;
for (int j = 0; j < K; ++j) acc += float(dn[size_t(inv[row * K + j]) * D + c]);
out[i] = T(acc + float(sh[i]));
