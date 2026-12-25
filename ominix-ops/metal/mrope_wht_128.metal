// Fused GLM-5.4 Indexer Interleaved MRoPE (first 64 dims) + 128-dim Orthonormal WHT.
// 1 simdgroup (32 lanes) per (bh, tok) row, 512 bytes threadgroup scratch, zero DRAM round-trip.
// Exact BF16 intermediate rounding between RoPE and WHT matches HuggingFace `GlmLoopIndexer`.
//
// Inputs:
//   x        [BH, L, 128]   (bfloat16, contiguous)
//   pos_ids  [3, L]         (int32, contiguous)
//   inv_freq [32]           (float32, contiguous)
//   axis_map [32]           (int32, contiguous)
// Output:
//   y        [BH, L, 128]   (bfloat16)
// Grid: [L * 32, BH, 1], TG: [32, 1, 1]
const int tok = int(threadgroup_position_in_grid.x);
const int bh  = int(threadgroup_position_in_grid.y);
const int BH  = x_shape[0];
const int L   = x_shape[1];
if (tok >= L || bh >= BH) return;

const uint tid = thread_index_in_simdgroup; // 0..31
const size_t base = (size_t(bh) * size_t(L) + size_t(tok)) * 128u;
const device bfloat* src = x + base;

threadgroup float basis[128];

// 1. Interleaved MRoPE on [0..64) -> de-interleaved [0..32) real, [32..64) imag
{
    const int ax = axis_map[tid];
    const int pos = pos_ids[ax * L + tok];
    const float angle = float(pos) * inv_freq[tid];
    const float c = precise::cos(angle);
    const float s = precise::sin(angle);
    const float even = float(src[2u * tid]);
    const float odd  = float(src[2u * tid + 1u]);
    basis[tid]       = float(bfloat(fma(even, c, -(odd * s))));
    basis[32u + tid] = float(bfloat(fma(odd, c, even * s)));
}
// Pass-through [64..128)
basis[64u + 2u * tid]      = float(src[64u + 2u * tid]);
basis[64u + 2u * tid + 1u] = float(src[64u + 2u * tid + 1u]);

simdgroup_barrier(mem_flags::mem_threadgroup);

// 2. 128-dim orthonormal WHT in FP32 registers + simd_shuffle_xor
float v0 = basis[tid * 4u + 0u];
float v1 = basis[tid * 4u + 1u];
float v2 = basis[tid * 4u + 2u];
float v3 = basis[tid * 4u + 3u];

float a0 = v0 + v1;
float a1 = v0 - v1;
float a2 = v2 + v3;
float a3 = v2 - v3;

float b0 = a0 + a2;
float b1 = a1 + a3;
float b2 = a0 - a2;
float b3 = a1 - a3;

#pragma unroll
for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
    const bool is_right = (tid & mask) != 0u;
    const float p0 = simd_shuffle_xor(b0, mask);
    const float p1 = simd_shuffle_xor(b1, mask);
    const float p2 = simd_shuffle_xor(b2, mask);
    const float p3 = simd_shuffle_xor(b3, mask);
    b0 = is_right ? (p0 - b0) : (b0 + p0);
    b1 = is_right ? (p1 - b1) : (b1 + p1);
    b2 = is_right ? (p2 - b2) : (b2 + p2);
    b3 = is_right ? (p3 - b3) : (b3 + p3);
}

const float inv_sqrt128 = 0.08838834764831845f;
device bfloat* dst = y + base + tid * 4u;
dst[0] = bfloat(b0 * inv_sqrt128);
dst[1] = bfloat(b1 * inv_sqrt128);
dst[2] = bfloat(b2 * inv_sqrt128);
dst[3] = bfloat(b3 * inv_sqrt128);
