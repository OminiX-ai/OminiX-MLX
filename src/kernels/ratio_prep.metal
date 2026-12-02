// Single-pass fused verify_ratio_start reduction:
// Reads raw logits [R, C] f32 ONCE in registers without allocating p_scaled [R, C] or noise [R, C]:
//   - computes online lse_loc = logsumexp(logits[r] * inv_t[r])
//   - reads p_at_d = p_own[r] != 0 ? logits[r, p_idx[r]] * inv_t[r] : 0
//   - ONLY on rows with keys[4*r + 3] != 0 (bonus/copy/greedy rows), computes inline keyed Gumbel + (best_v, best_tok)
// Outputs pack4 [R, 4] = [best_v, float(best_tok), lse_loc, p_at_d].
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint r = threadgroup_position_in_grid.y;
const int C = logits_shape[1];

const float inv = inv_t[r];
const uint k_lo = keys[4u * r];
const uint k_hi = keys[4u * r + 1u];
const uint k_gumbel = keys[4u * r + 2u];
const uint k_need_best = keys[4u * r + 3u];
const ulong key = (ulong(k_hi) << 32) | ulong(k_lo);

const device float* lr = logits + size_t(r) * size_t(C);

float best_v = -INFINITY;
int best_c = 0;
float m_i = -INFINITY;
float s_i = 0.0f;

for (int c = int(tid); c < C; c += 1024) {
  const float sc = lr[c] * inv;
  if (sc > m_i) {
    s_i = (m_i > -INFINITY ? s_i * metal::exp(m_i - sc) : 0.0f) + 1.0f;
    m_i = sc;
  } else if (sc > -INFINITY) {
    s_i += metal::exp(sc - m_i);
  }
  if (k_need_best != 0u) {
    float g = 0.0f;
    if (k_gumbel != 0u) {
      ulong z = key ^ (ulong(uint(LO) + uint(c)) * 0xD1B54A32D192ED03UL);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
      z = z ^ (z >> 31);
      float u = (float(uint(z >> 41)) + 0.5f) * (1.0f / 8388608.0f);
      g = -metal::precise::log(-metal::precise::log(u));
    }
    const float rw = sc + g;
    if (rw > best_v || (rw == best_v && c < best_c)) {
      best_v = rw;
      best_c = c;
    }
  }
}

for (ushort off = 16; off > 0; off >>= 1) {
  if (k_need_best != 0u) {
    const float ov = simd_shuffle_down(best_v, off);
    const int oc = simd_shuffle_down(best_c, off);
    if (ov > best_v || (ov == best_v && oc < best_c)) {
      best_v = ov;
      best_c = oc;
    }
  }
  const float om = simd_shuffle_down(m_i, off);
  const float os = simd_shuffle_down(s_i, off);
  const float nm = metal::max(m_i, om);
  if (nm > -INFINITY) {
    s_i = (m_i > -INFINITY ? s_i * metal::exp(m_i - nm) : 0.0f) + (om > -INFINITY ? os * metal::exp(om - nm) : 0.0f);
    m_i = nm;
  }
}

threadgroup float sg_v[32], sg_m[32], sg_s[32];
threadgroup int sg_c[32];
if (lane == 0u) {
  sg_v[sg] = best_v;
  sg_c[sg] = best_c;
  sg_m[sg] = m_i;
  sg_s[sg] = s_i;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

if (sg == 0u) {
  float v = sg_v[lane];
  int c = sg_c[lane];
  float m = sg_m[lane];
  float s = sg_s[lane];
  for (ushort off = 16; off > 0; off >>= 1) {
    if (k_need_best != 0u) {
      const float ov = simd_shuffle_down(v, off);
      const int oc = simd_shuffle_down(c, off);
      if (ov > v || (ov == v && oc < c)) {
        v = ov;
        c = oc;
      }
    }
    const float om = simd_shuffle_down(m, off);
    const float os = simd_shuffle_down(s, off);
    const float nm = metal::max(m, om);
    if (nm > -INFINITY) {
      s = (m > -INFINITY ? s * metal::exp(m - nm) : 0.0f) + (om > -INFINITY ? os * metal::exp(om - nm) : 0.0f);
      m = nm;
    }
  }
  if (lane == 0u) {
    out[4u * r + 0u] = k_need_best != 0u ? v : 0.0f;
    out[4u * r + 1u] = k_need_best != 0u ? float(LO + c) : 0.0f;
    out[4u * r + 2u] = m + metal::log(s);
    out[4u * r + 3u] = p_own[r] != 0.0f ? (lr[p_idx[r]] * inv) : 0.0f;
  }
}
