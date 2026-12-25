// Reduces SK_OUT partials from dec_shared_up_sk ([SK_OUT, R, 2*N] f32), applies exact clamped SwiGLU,
// and optionally fuses MXFP8 activation rounding (exact match to act_quant.metal; N % 32 == 0 -> each
// simdgroup of 32 threads is one exact quantization group).
const uint col = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const int N2 = parts_shape[2];
const int N = N2 >> 1;
const int R = parts_shape[1];
if (int(col) >= N || int(r) >= R) return;

float g = 0.0f, u = 0.0f;
const size_t stride = size_t(R) * size_t(N2);
const size_t roff = size_t(r) * size_t(N2);
for (int s = 0; s < SK_OUT; ++s) {
  const device float* p = parts + size_t(s) * stride + roff;
  g += p[col];
  u += p[uint(N) + col];
}
const float l = lim[0];
float gf = float(T(g)), uf = float(T(u));
if (l > 0.0f) {
  gf = metal::isnan(gf) ? gf : metal::min(gf, l);
  uf = metal::isnan(uf) ? uf : metal::clamp(uf, -l, l);
}
const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gf)));
float v = float(T((gf * (gf < 0.0f ? y : 1.0f - y)) * uf));
if constexpr (DO_QUANT) {
  const float amax = metal::max(metal::simd_max(metal::abs(v)), 1e-4f);
  const float sc = dsv41_pow2ceil(amax * (1.0f / 448.0f));
  const float q = metal::clamp(v / sc, -448.0f, 448.0f);
  v = dsv41_fp8_roundtrip(q) * sc;
}
out[size_t(r) * size_t(N) + col] = T(v);
