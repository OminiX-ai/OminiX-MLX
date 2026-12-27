// Shared ADR 0007 NVFP4 gs=16 (E4M3FN scale + E2M1 nibbles, 9 bytes / 16 elems) pack, unpack,
// and fused hybrid active sparse-gather Metal kernels.
//
// Bit-exact match of `dsv41_fp8_roundtrip` and `quantize_activation_fp4(..., 16, true)`:
// - Every 16 elements along D share 1 FP8 E4M3FN positive scale byte followed by 8 nibble-packed bytes
//   (low nibble = even element, high nibble = odd element; bit 3 = sign, bits 2..0 = magnitude index).
// - Zero-bit-diff roundtrip for DeepSeek-V4.1-Flash `TAG_SPARSE_KV` (already NVFP4-quantized in forward)
//   and 3.556x active KV compression (`288 B/row` vs `1,024 B/row` BF16 for D=512).

constant float kE2M1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline float ominix_fp8_e4m3_to_float(uchar b) {
    uint sign = uint(b & 0x80u) << 24;
    uint exp  = (uint(b) >> 3) & 0x0Fu;
    uint man  = uint(b) & 0x07u;
    if (exp == 0u) {
        if (man == 0u) {
            return as_type<float>(sign);
        }
        // Subnormal: (-1)^s * 2^-6 * (man / 8) = (-1)^s * man * 2^-9
        float v = float(man) * (1.0f / 512.0f);
        return (sign != 0u) ? -v : v;
    }
    if (exp == 15u && man == 7u) {
        return 0.0f; // NaN guard (never emitted by scale encoder)
    }
    // Normal: bias 7 -> f32 bias 127 (+120)
    uint fbits = sign | ((exp + 120u) << 23) | (man << 20);
    return as_type<float>(fbits);
}

inline uchar ominix_f32_to_fp8_e4m3(float f) {
    uint fb = as_type<uint>(f);
    uint sign = fb & 0x80000000u;
    fb ^= sign;
    uchar bits;
    if (fb >= (543u << 21)) {
        bits = 0x7Eu;
    } else if (fb < (121u << 23)) {
        const uint dm = 141u << 23;
        bits = uchar(as_type<uint>(as_type<float>(fb) + as_type<float>(dm)) - dm);
    } else {
        uint odd = (fb >> 20) & 1u;
        fb = fb + (uint(7 - 127) << 23) + 0x7FFFFu + odd;
        bits = uchar(fb >> 20);
    }
    return bits | uchar(sign >> 24);
}

inline uchar ominix_encode_e2m1(float q, ushort bf16_bits) {
    float m = metal::fabs(q);
    uchar mag = uchar(m > 0.25f)
              + uchar(m >= 0.75f)
              + uchar(m > 1.25f)
              + uchar(m >= 1.75f)
              + uchar(m > 2.5f)
              + uchar(m >= 3.5f)
              + uchar(m > 5.0f);
    uchar sign = uchar((bf16_bits >> 15) & 1u) << 3;
    return mag | sign;
}

inline float ominix_decode_e2m1(uchar nib, float sc) {
    float v = kE2M1Mag[nib & 7u] * sc;
    return ((nib & 8u) != 0u) ? -v : v;
}
