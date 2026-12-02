// Fused distributed residual resampling for speculative ratio testing:
// For each rejected row r in 0..nr, evaluates over local vocab columns c in 0..C:
//   diff = exp(p_mat[r, c] * inv_t[r] - lse[r]) - exp(q_mat[r, c])
//   if diff > 0: score = log(max(diff, 1e-30)) + keyed_gumbel(keys[r], LO + c)
// Reduces (max_score, best_abs_token) across 1024 threads (32 simdgroups) in one threadgroup per row,
// outputting pair[r, 0] = best_score, pair[r, 1] = float(best_token) ready for cross-rank all_gather.
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint r = threadgroup_position_in_grid.y;
const int C = p_mat_shape[1];

const float inv = inv_t[r];
const float lse_r = lse[r];
const uint k_lo = keys[3u * r];
const uint k_hi = keys[3u * r + 1u];
const uint k_on = keys[3u * r + 2u];
const ulong key = (ulong(k_hi) << 32) | ulong(k_lo);

const device float* pr = p_mat + size_t(r) * size_t(C);
const device float* qr = q_mat + size_t(r) * size_t(C);

float best_v = -INFINITY;
int best_c = 0;

for (int c = int(tid); c < C; c += 1024) {
  const float pv = metal::exp(pr[c] * inv - lse_r);
  const float qv = metal::exp(qr[c]);
  const float diff = pv - qv;
  if (diff > 0.0f) {
    float g = 0.0f;
    if (k_on != 0u) {
      ulong z = key ^ (ulong(uint(LO) + uint(c)) * 0xD1B54A32D192ED03UL);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
      z = z ^ (z >> 31);
      float u = (float(uint(z >> 41)) + 0.5f) * (1.0f / 8388608.0f);
      g = -metal::precise::log(-metal::precise::log(u));
    }
    const float sc = metal::log(metal::max(diff, 1e-30f)) + g;
    if (sc > best_v || (sc == best_v && c < best_c)) {
      best_v = sc;
      best_c = c;
    }
  }
}

// Simdgroup reduction (strictly greater, ties to lower column index matching argmax_axis)
for (ushort off = 16; off > 0; off >>= 1) {
  const float ov = simd_shuffle_down(best_v, off);
  const int oc = simd_shuffle_down(best_c, off);
  if (ov > best_v || (ov == best_v && oc < best_c)) {
    best_v = ov;
    best_c = oc;
  }
}

threadgroup float sg_v[32];
threadgroup int sg_c[32];
if (lane == 0) {
  sg_v[sg] = best_v;
  sg_c[sg] = best_c;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

if (sg == 0) {
  float v = sg_v[lane];
  int c = sg_c[lane];
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(v, off);
    const int oc = simd_shuffle_down(c, off);
    if (ov > v || (ov == v && oc < c)) {
      v = ov;
      c = oc;
    }
  }
  if (lane == 0) {
    out[2u * r] = v;
    out[2u * r + 1u] = float(LO + c);
  }
}
