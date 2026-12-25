// act_quant: the FP8 (E4M3) rounding of activations with one power-of-two scale per 32 adjacent values, as
// `quant::quantize_activation` computes it with stock ops. A simdgroup is one group of 32: its largest magnitude
// (at least 1e-4) picks the scale 2^ceil(log2(amax / 448)), each lane rounds its own value on the scaled grid.
const uint i = thread_position_in_grid.x;
const float v = float(x[i]);
const float amax = metal::max(metal::simd_max(metal::abs(v)), 1e-4f);
const float s = dsv41_pow2ceil(amax * (1.0f / 448.0f));
const float q = metal::clamp(v / s, -448.0f, 448.0f);
out[i] = T(dsv41_fp8_roundtrip(q) * s);
