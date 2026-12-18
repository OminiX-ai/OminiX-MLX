// Shared Metal 4 FP8 E4M3 [128, 128] block-scaled unpack & NAX helpers for OminiX GLM-5.3.
#include <metal_stdlib>
using namespace metal;

// Bit-exact 2-instruction E4M3 -> half2 * 2^(-8) unpack (normal, subnormal, +/-0 exact for 0x00..0xFE).
// Pre-multiply the block's weight_scale_inv by 256.0f to recover the exact float32 weight.
inline float2 glm53_e4m3x2(uint w) {
  const uint v = w & 0x00FF00FFu;
  return float2(as_type<half2>(((v & 0x007F007Fu) << 7) | ((v & 0x00800080u) << 8)));
}

inline half2 glm53_e4m3x2_h(uint w) {
  const uint v = w & 0x00FF00FFu;
  return as_type<half2>(((v & 0x007F007Fu) << 7) | ((v & 0x00800080u) << 8));
}
