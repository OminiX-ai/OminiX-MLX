// Multi-row TG-shared NAX indexer scoring (AVSG intra-step key-reuse optimization):
// Each threadgroup holds G simdgroups (G in {2, 3, 4}), one simdgroup per query row of the same session.
// All G simdgroups cooperatively load each 16-key tile (4 KB) into threadgroup memory ONCE and score all G rows
// against it in lockstep, cutting global/L2 index_keys reads by 3-4x with 100% bit-exact f32 outputs.
constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroup> op;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
const int R = w_shape[0];
const int nkeys = keys_shape[0];
const int ratio = meta[1];
const int ng = (R + G - 1) / G;
const int rg = int(threadgroup_position_in_grid.x) % ng;
const int range_id = int(threadgroup_position_in_grid.x) / ng;
const int nranges = int(threadgroups_per_grid.x) / ng;
const int row = rg * G + int(sg);
const bool live = row < R;
const int srow = live ? row : 0;

const ushort qid = lane >> 2;
const ushort fm = (qid & 4) | ((lane >> 1) & 3);
const ushort f4 = (qid & 2) | (lane & 1);

auto ct_a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b0 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b1 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b2 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b3 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b4 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b5 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b6 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b7 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b0)>, float>();

#define LOAD_B(KS, CT) { \
  const int d0_ = ((KS) >> 1) * 32 + f4 * 8 + ((KS) & 1) * 4; \
  _Pragma("unroll") for (ushort tn = 0; tn < 2; ++tn) _Pragma("unroll") for (ushort i = 0; i < 2; ++i) { \
    const vec<float, 4> v = vec<float, 4>(*(const device vec<QT, 4>*)(q + (size_t(srow) * 32 + tn * 16 + fm + i * 8) * 128 + d0_)); \
    _Pragma("unroll") for (ushort j = 0; j < 4; ++j) CT[tn * 8 + i * 4 + j] = bfloat(v[j]); } }
LOAD_B(0, ct_b0) LOAD_B(1, ct_b1) LOAD_B(2, ct_b2) LOAD_B(3, ct_b3) LOAD_B(4, ct_b4) LOAD_B(5, ct_b5) LOAD_B(6, ct_b6) LOAD_B(7, ct_b7)
#undef LOAD_B

float wv[8];
#pragma unroll
for (ushort tn = 0; tn < 2; ++tn)
  #pragma unroll
  for (ushort j = 0; j < 4; ++j) wv[tn * 4 + j] = float(w[srow * 32 + tn * 16 + f4 * 4 + j]) * wsc[0];
const int seen = min((meta[0] + srow + 1) / ratio, nkeys);
device float* out_row = scores + size_t(srow) * size_t(nkeys);

threadgroup vec<bfloat, 8> ktile[256]; // 16 keys x 16 vec<bfloat,8> = 4 KB
const int ntiles = (nkeys + 15) / 16;
for (int tile = range_id; tile < ntiles; tile += nranges) {
  for (int idx = int(tid); idx < 256; idx += G * 32) {
    const int ki = idx >> 4;
    const int ci = idx & 15;
    const int kn = min(tile * 16 + ki, nkeys - 1);
    ktile[idx] = ((const device vec<bfloat, 8>*)(keys + size_t(kn) * 128))[ci];
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (live) {
    vec<bfloat, 8> a0[4], a1[4];
    #pragma unroll
    for (ushort c = 0; c < 4; ++c) {
      a0[c] = ktile[fm * 16 + c * 4 + f4];
      a1[c] = ktile[(fm + 8) * 16 + c * 4 + f4];
    }
    #pragma unroll
    for (short e = 0; e < 16; ++e) ct_c[e] = 0.0f;
#define STEP(KS, CT_B) { \
    _Pragma("unroll") for (ushort j = 0; j < 4; ++j) { ct_a[j] = a0[(KS) >> 1][((KS) & 1) * 4 + j]; ct_a[4 + j] = a1[(KS) >> 1][((KS) & 1) * 4 + j]; } \
    op.run(ct_a, CT_B, ct_c); }
    STEP(0, ct_b0) STEP(1, ct_b1) STEP(2, ct_b2) STEP(3, ct_b3) STEP(4, ct_b4) STEP(5, ct_b5) STEP(6, ct_b6) STEP(7, ct_b7)
#undef STEP
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (ushort tn = 0; tn < 2; ++tn)
      #pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        s0 += metal::max(ct_c[tn * 8 + j], 0.0f) * wv[tn * 4 + j];
        s1 += metal::max(ct_c[tn * 8 + 4 + j], 0.0f) * wv[tn * 4 + j];
      }
    s0 += simd_shuffle_xor(s0, 1);
    s0 += simd_shuffle_xor(s0, 8);
    s1 += simd_shuffle_xor(s1, 1);
    s1 += simd_shuffle_xor(s1, 8);
    if (f4 == 0) {
      const int n0 = tile * 16 + fm, n1 = n0 + 8;
      if (n0 < nkeys) out_row[n0] = (n0 < seen) ? s0 : -INFINITY;
      if (n1 < nkeys) out_row[n1] = (n1 < seen) ? s1 : -INFINITY;
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
