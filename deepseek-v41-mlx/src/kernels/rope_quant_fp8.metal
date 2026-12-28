// rope_quant_fp8: single-launch fused partial RoPE (last R channels) + FP8 E4M3 activation rounding
// (1 pow2 scale per 32 channels). Preserves the exact intermediate T(...) rounding of `dsv41_rope` before
// `dsv41_act_quant` -> 0-bit-diff identical to `dsv41_act_quant(dsv41_rope(x, cs, sn, INV))` across all
// 40 layers' SWA kv_new and unrope(o) paths while cutting launches & DRAM traffic 2x.
// Preconditions: D % 32 == 0, R % 32 == 0, (D - R) % 32 == 0, threadgroup = [32, 1, 1], grid = [D, M, T].
const uint e = thread_position_in_grid.x;
const uint v = thread_position_in_grid.y;
const uint t = thread_position_in_grid.z;
const size_t at = (size_t(t) * M + v) * D + e;
float val;
if (e < uint(D - R)) {
  val = float(x[at]);
} else {
  const uint k = (e - uint(D - R)) >> 1;
  const bool second = ((e - uint(D - R)) & 1u) != 0u;
  const size_t first = at - (second ? 1 : 0);
  const float a = float(x[first]);
  const float b = float(x[first + 1]);
  const float c = cs[size_t(t) * uint(R / 2) + k];
  const float s0 = sn[size_t(t) * uint(R / 2) + k];
  const float s = INV ? -s0 : s0;
  const float ac = a * c;
  const float bs = b * s;
  const float as_ = a * s;
  const float bc = b * c;
  val = float(T(second ? (as_ + bc) : (ac - bs)));
}
const float amax = metal::max(metal::simd_max(metal::abs(val)), 1e-4f);
const float sc = dsv41_pow2ceil(amax * (1.0f / 448.0f));
const float q = metal::clamp(val / sc, -448.0f, 448.0f);
out[at] = T(dsv41_fp8_roundtrip(q) * sc);
