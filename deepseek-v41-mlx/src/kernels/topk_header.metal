// From mlx-serve 26.11.3 (MIT License, Copyright (c) 2026 David Dalcu), src/plugins/deepseek_v41/kernels/topk_header.metal, unchanged below this line.
inline uint dsv41_key(float f) {
  const uint u = as_type<uint>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
