// Split-K (SK=4, NSG=1) RM-bucketed NAX lm_head kernel for bf16 [R, D] x bf16 [E, D]^T -> f32 [R, E]:
// Launches E/32 = 1,010 threadgroups x 4 simdgroups (eliminating the 253%80 = 13 wave tail of NSG=4),
// skips xp1 loads when RM <= 8 to cut register pressure, and eliminates all per-R JIT PSO compilations.
const int R = x_shape[0], E = w_shape[0], D = w_shape[1];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
const uint tile = threadgroup_position_in_grid.x;
const uint row0 = tile * 32u;
if (int(row0) >= E) return;

const short qid = short(lane >> 2);
const short fm = (qid & 4) | short((lane >> 1) & 3);
const short f4 = (qid & 2) | short(lane & 1);
const bool live0 = int(fm) < R;
const bool live1 = int(fm) + 8 < R;

constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroup> op;
auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
for (short i = 0; i < 16; ++i) ct_c[i] = 0.0f;
for (short i = 0; i < 8; ++i) ct_a[i] = bfloat(0.0f);

const int nch_sg = (D / 64) / SK;
const int c0 = int(sg) * nch_sg;
const device uint4* wp[4];
for (int j = 0; j < 4; ++j) {
  wp[j] = (const device uint4*)(w + size_t(row0 + uint(fm) + 8u * uint(j)) * size_t(D)) + c0 * 8 + f4 * 2;
}
const device uint4* xp0 = (const device uint4*)(x + size_t(live0 ? int(fm) : 0) * size_t(D)) + c0 * 8 + f4 * 2;
const device uint4* xp1 = (const device uint4*)(x + size_t(live1 ? int(fm) + 8 : 0) * size_t(D)) + c0 * 8 + f4 * 2;

uint4 w0[4], w1[4], xv0[2], xv1[2];
for (int j = 0; j < 4; ++j) { w0[j] = wp[j][0]; w1[j] = wp[j][1]; }
xv0[0] = xp0[0]; xv0[1] = xp0[1];
if constexpr (RM > 8) { xv1[0] = xp1[0]; xv1[1] = xp1[1]; }

for (int c = 0; c < nch_sg; ++c) {
  uint4 wn0[4], wn1[4], xn0[2], xn1[2];
  if (c + 1 < nch_sg) {
    const int off = (c + 1) * 8;
    for (int j = 0; j < 4; ++j) { wn0[j] = wp[j][off]; wn1[j] = wp[j][off + 1]; }
    xn0[0] = xp0[off]; xn0[1] = xp0[off + 1];
    if constexpr (RM > 8) { xn1[0] = xp1[off]; xn1[1] = xp1[off + 1]; }
  }
  for (int t = 0; t < 4; ++t) {
    if (live0) {
      const uint4 xx = xv0[t >> 1];
      const uint2 xw = (t & 1) ? uint2(xx.z, xx.w) : uint2(xx.x, xx.y);
      ct_a[0] = as_type<bfloat>(ushort(xw.x & 0xFFFFu));
      ct_a[1] = as_type<bfloat>(ushort(xw.x >> 16));
      ct_a[2] = as_type<bfloat>(ushort(xw.y & 0xFFFFu));
      ct_a[3] = as_type<bfloat>(ushort(xw.y >> 16));
    }
    if constexpr (RM > 8) {
      if (live1) {
        const uint4 xx = xv1[t >> 1];
        const uint2 xw = (t & 1) ? uint2(xx.z, xx.w) : uint2(xx.x, xx.y);
        ct_a[4] = as_type<bfloat>(ushort(xw.x & 0xFFFFu));
        ct_a[5] = as_type<bfloat>(ushort(xw.x >> 16));
        ct_a[6] = as_type<bfloat>(ushort(xw.y & 0xFFFFu));
        ct_a[7] = as_type<bfloat>(ushort(xw.y >> 16));
      }
    }
    for (int j = 0; j < 4; ++j) {
      const uint4 ww = (t >> 1) ? w1[j] : w0[j];
      const uint2 kw = (t & 1) ? uint2(ww.z, ww.w) : uint2(ww.x, ww.y);
      ct_b[4 * j + 0] = as_type<bfloat>(ushort(kw.x & 0xFFFFu));
      ct_b[4 * j + 1] = as_type<bfloat>(ushort(kw.x >> 16));
      ct_b[4 * j + 2] = as_type<bfloat>(ushort(kw.y & 0xFFFFu));
      ct_b[4 * j + 3] = as_type<bfloat>(ushort(kw.y >> 16));
    }
    op.run(ct_a, ct_b, ct_c);
  }
  if (c + 1 < nch_sg) {
    for (int j = 0; j < 4; ++j) { w0[j] = wn0[j]; w1[j] = wn1[j]; }
    xv0[0] = xn0[0]; xv0[1] = xn0[1];
    if constexpr (RM > 8) { xv1[0] = xn1[0]; xv1[1] = xn1[1]; }
  }
}

threadgroup float part[SK * 8 * 32]; // 4 KB for SK=4
const int c4 = int(f4) * 4;
if (live0) {
  const int b0 = (int(sg) * 8 + int(fm)) * 32 + c4;
  for (int i = 0; i < 4; ++i) { part[b0 + i] = ct_c[i]; part[b0 + 16 + i] = ct_c[8 + i]; }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const int r0_n = R < 8 ? R : 8;
for (int it = int(tid); it < r0_n * 32; it += SK * 32) {
  const int r = it >> 5, c = it & 31;
  float s = 0.0f;
  for (int k = 0; k < SK; ++k) s += part[(k * 8 + r) * 32 + c];
  logits[size_t(r) * size_t(E) + row0 + uint(c)] = s;
}
if constexpr (RM > 8) {
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (live1) {
    const int b1 = (int(sg) * 8 + int(fm)) * 32 + c4;
    for (int i = 0; i < 4; ++i) { part[b1 + i] = ct_c[4 + i]; part[b1 + 16 + i] = ct_c[12 + i]; }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const int r1_n = R - 8;
  for (int it = int(tid); it < r1_n * 32; it += SK * 32) {
    const int r = it >> 5, c = it & 31;
    float s = 0.0f;
    for (int k = 0; k < SK; ++k) s += part[(k * 8 + r) * 32 + c];
    logits[size_t(r + 8) * size_t(E) + row0 + uint(c)] = s;
  }
}
