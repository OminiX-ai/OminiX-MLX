// Multi-TG all-80-core exact FP32 MoE router projection + sigmoid + bias for E <= 256, K % 256 == 0.
// Uses 2 simdgroups/TG -> ceil(E/2) Threadgroups (128 TGs for E=256) saturating all M5 Ultra cores!
// Processes BM tokens (1..8) in a SINGLE DRAM read of w [E, K] (bfloat)!
// Inputs:  x [BM, K] (bfloat), w [E, K] (bfloat), bias [E] (float)
// Outputs: orig [BM, E] (float), biased [BM, E] (float)
// Templates: BM (1..8), E (16 or 256)
// Threadgroup: [32, 2, 1], Grid: [ceil(E/2) * 32, 2, 1]

const int K = x_shape[1];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int e = int(threadgroup_position_in_grid.x) * 2 + int(sg);
if (e >= E) return;

const device bfloat* w_row = w + size_t(e) * size_t(K);
const int n256 = K >> 8;

float dot[BM];
_Pragma("clang loop unroll(full)")
for (int m = 0; m < BM; ++m) dot[m] = 0.0f;

for (int c = 0; c < n256; ++c) {
  const size_t off = size_t(c) * 256u + size_t(lane) * 8u;
  const vec<bfloat, 8> wv = *(const device vec<bfloat, 8>*)(w_row + off);
  const float w0 = float(wv[0]), w1 = float(wv[1]), w2 = float(wv[2]), w3 = float(wv[3]);
  const float w4 = float(wv[4]), w5 = float(wv[5]), w6 = float(wv[6]), w7 = float(wv[7]);

  _Pragma("clang loop unroll(full)")
  for (int m = 0; m < BM; ++m) {
    const vec<bfloat, 8> xv = *(const device vec<bfloat, 8>*)(x + size_t(m) * size_t(K) + off);
    dot[m] = fma(float(xv[0]), w0,
             fma(float(xv[1]), w1,
             fma(float(xv[2]), w2,
             fma(float(xv[3]), w3,
             fma(float(xv[4]), w4,
             fma(float(xv[5]), w5,
             fma(float(xv[6]), w6,
             fma(float(xv[7]), w7, dot[m]))))))));
  }
}

const float bval = bias[e];
_Pragma("clang loop unroll(full)")
for (int m = 0; m < BM; ++m) {
  const float sum = simd_sum(dot[m]);
  if (lane == 0u) {
    const float sig = 1.0f / (1.0f + metal::exp(-sum));
    const size_t oidx = size_t(m) * size_t(E) + size_t(e);
    orig[oidx] = sig;
    biased[oidx] = sig + bval;
  }
}
