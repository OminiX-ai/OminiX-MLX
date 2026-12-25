// Zero-shared-memory 1-simdgroup-per-row 128-dim orthonormal Walsh-Hadamard Transform (FP32 butterflies).
// Input:  x [rows, 128] (bfloat16, contiguous)
// Output: y [rows, 128] (bfloat16) = WHT(x) / sqrt(128)
const int row = int(threadgroup_position_in_grid.x);
const int rows = x_shape[0];
if (row >= rows) return;

const uint tid = thread_index_in_simdgroup; // 0..31, owns 4 consecutive elements [4*tid .. 4*tid+3]
const device bfloat* src = x + size_t(row) * 128u + tid * 4u;
float v0 = float(src[0]);
float v1 = float(src[1]);
float v2 = float(src[2]);
float v3 = float(src[3]);

// Stage 1: stride = 1 (in-register)
float a0 = v0 + v1;
float a1 = v0 - v1;
float a2 = v2 + v3;
float a3 = v2 - v3;

// Stage 2: stride = 2 (in-register)
float b0 = a0 + a2;
float b1 = a1 + a3;
float b2 = a0 - a2;
float b3 = a1 - a3;

// Stages 3..7: stride = 4, 8, 16, 32, 64 via simd_shuffle_xor (mask = 1, 2, 4, 8, 16)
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

const float inv_sqrt128 = 0.08838834764831845f; // 1.0f / sqrt(128.0f)
device bfloat* dst = y + size_t(row) * 128u + tid * 4u;
dst[0] = bfloat(b0 * inv_sqrt128);
dst[1] = bfloat(b1 * inv_sqrt128);
dst[2] = bfloat(b2 * inv_sqrt128);
dst[3] = bfloat(b3 * inv_sqrt128);
