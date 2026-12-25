// act_quant_fp4: the 4-bit (E2M1) rounding of activations with one scale per GS adjacent values, as
// `quant::quantize_activation_fp4` computes it with stock ops. A threadgroup is one group: its largest magnitude
// (floored) divided by 6 gives the scale, rounded to the E4M3 grid (E4M3) or up to a power of two; each lane rounds
// its own value on the scaled E2M1 grid, midpoints to the code with an even low bit.
const uint i = thread_position_in_grid.x;
const float v = float(x[i]);
const float lowest = E4M3 ? as_type<float>(0x3C400000u) : as_type<float>(0x01C00000u);  // 6 * 2^-9, 6 * 2^-126
const float amax = metal::max(metal::simd_max(metal::abs(v)), lowest);
const float s = E4M3 ? dsv41_fp8_roundtrip(amax / 6.0f) : dsv41_pow2ceil(amax * (1.0f / 6.0f));
const float q = metal::clamp(v / s, -6.0f, 6.0f);
out[i] = T(dsv41_e2m1(q) * s);
