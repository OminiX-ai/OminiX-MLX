// Zero-TG-memory pure-register warp Top-EK selector for exact noaux_tc MoE routing.
// Reads only 1 KB (256 floats) from L1/L2 cache per token!
// Inputs:  orig [M, E] (float), biased [M, E] (float), scale_buf [1] (float)
// Outputs: inds [M, EK] (int32), scores [M, EK] (float)
// Templates: E (16 or 256), EK (4 or 8), NORM (bool)
// Threadgroup: [32, 1, 1], Grid: [32, 1, M]

const int tok = int(threadgroup_position_in_grid.z);
const uint lane = thread_index_in_simdgroup;
constexpr int PER_LANE = (E + 31) / 32;

const size_t row_off = size_t(tok) * size_t(E);
float vals[PER_LANE];
_Pragma("clang loop unroll(full)")
for (int j = 0; j < PER_LANE; ++j) {
  const int e = j * 32 + int(lane);
  vals[j] = (e < E) ? biased[row_off + size_t(e)] : -INFINITY;
}

int chosen[EK];
float chosen_orig[EK];
float denom = 0.0f;

for (int k = 0; k < EK; ++k) {
  float best_v = -INFINITY;
  int best_i = int(lane);
  _Pragma("clang loop unroll(full)")
  for (int j = 0; j < PER_LANE; ++j) {
    const float v = vals[j];
    const int e = j * 32 + int(lane);
    if (v > best_v) {
      best_v = v;
      best_i = e;
    }
  }
  // Full butterfly warp argmax (every lane gets identical winning best_v, best_i)
  for (ushort off = 16; off >= 1; off >>= 1) {
    const float ov = simd_shuffle_xor(best_v, off);
    const int oi = simd_shuffle_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if ((best_i & 31) == int(lane)) {
    const int j_win = best_i >> 5;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < PER_LANE; ++j) {
      if (j == j_win) vals[j] = -INFINITY;
    }
  }
  if (lane == 0u) {
    chosen[k] = best_i;
    const float os = orig[row_off + size_t(best_i)];
    chosen_orig[k] = os;
    denom += os;
  }
}

if (lane == 0u) {
  const float rscale = scale_buf[0];
  const float inv = (NORM && EK > 1) ? (rscale / denom) : rscale;
  const size_t base = size_t(tok) * size_t(EK);
  _Pragma("clang loop unroll(full)")
  for (int k = 0; k < EK; ++k) {
    inds[base + size_t(k)] = chosen[k];
    scores[base + size_t(k)] = chosen_orig[k] * inv;
  }
}
