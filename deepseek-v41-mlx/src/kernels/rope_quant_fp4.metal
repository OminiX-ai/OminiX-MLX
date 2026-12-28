// rope_quant_fp4: single-launch fused partial RoPE (last R channels) + 4-bit E2M1 activation rounding
// (GS=16 with E4M3 scale for compressed KV latents, or GS=32 with pow2 scale for indexer keys/queries).
// Preserves the exact intermediate T(...) rounding of `dsv41_rope` before FP4 quantization -> 0-bit-diff
// identical to `dsv41_act_quant_fp4(dsv41_rope(x, cs, sn, INV))` while cutting launches & DRAM traffic 2x.
// Preconditions: D % GS == 0, R % GS == 0, (D - R) % GS == 0, threadgroup = [GS, 1, 1], grid = [D, M, T].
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
const float lowest = E4M3 ? as_type<float>(0x3C400000u) : as_type<float>(0x01C00000u);
const float amax = metal::max(metal::simd_max(metal::abs(val)), lowest);
const float sc = E4M3 ? dsv41_fp8_roundtrip(amax / 6.0f) : dsv41_pow2ceil(amax * (1.0f / 6.0f));
const float q = metal::clamp(val / sc, -6.0f, 6.0f);
out[at] = T(dsv41_e2m1(q) * sc);
