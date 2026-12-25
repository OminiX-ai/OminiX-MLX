// Single-pass fused Markov step reduction for sharded or whole drafting:
// Reads contiguous logits [n * B, C] f32 at step K and bias [n, C] bf16 ONCE in registers, computes:
//   sc = (logits[r * B + K, c] + float(bias[r, c])) * inv_t[r]
//   inline keyed Gumbel noise, argmax + max, and (when SAVE_SC) online logsumexp + local sc_out [n, SC_LEN].
// Outputs triple [n, 3] = [best_gumbel, float(best_tok), lse_loc] and sc_out ([n, SC_LEN] if SAVE_SC else [1]).
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint r = threadgroup_position_in_grid.y;
const int C = logits_shape[1];

const float inv = inv_t[r];
const uint k_lo = keys[3u * r];
const uint k_hi = keys[3u * r + 1u];
const uint k_on = keys[3u * r + 2u];
const ulong key = (ulong(k_hi) << 32) | ulong(k_lo);

const device float* lr = logits + (size_t(r) * size_t(B) + size_t(K)) * size_t(C);
const device bfloat16_t* br = bias + size_t(r) * size_t(C);

float best_v = -INFINITY;
int best_c = 0;
float m_i = -INFINITY;
float s_i = 0.0f;

for (int c = int(tid); c < C; c += 1024) {
  const float sc = (lr[c] + float(br[c])) * inv;
  if constexpr (SAVE_SC) {
    if (c >= SC_LO && c < SC_LO + SC_LEN) {
      sc_out[size_t(r) * size_t(SC_LEN) + size_t(c - SC_LO)] = sc;
    }
    if (sc > m_i) {
      s_i = (m_i > -INFINITY ? s_i * metal::exp(m_i - sc) : 0.0f) + 1.0f;
      m_i = sc;
    } else if (sc > -INFINITY) {
      s_i += metal::exp(sc - m_i);
    }
  }
  float g = 0.0f;
  if (k_on != 0u) {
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

for (ushort off = 16; off > 0; off >>= 1) {
  const float ov = simd_shuffle_down(best_v, off);
  const int oc = simd_shuffle_down(best_c, off);
  if (ov > best_v || (ov == best_v && oc < best_c)) {
    best_v = ov;
    best_c = oc;
  }
  if constexpr (SAVE_SC) {
    const float om = simd_shuffle_down(m_i, off);
    const float os = simd_shuffle_down(s_i, off);
    const float nm = metal::max(m_i, om);
    if (nm > -INFINITY) {
      s_i = (m_i > -INFINITY ? s_i * metal::exp(m_i - nm) : 0.0f) + (om > -INFINITY ? os * metal::exp(om - nm) : 0.0f);
      m_i = nm;
    }
  }
}

threadgroup float sg_v[32], sg_m[32], sg_s[32];
threadgroup int sg_c[32];
if (lane == 0u) {
  sg_v[sg] = best_v;
  sg_c[sg] = best_c;
  if constexpr (SAVE_SC) {
    sg_m[sg] = m_i;
    sg_s[sg] = s_i;
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

if (sg == 0u) {
  float v = sg_v[lane];
  int c = sg_c[lane];
  float m = SAVE_SC ? sg_m[lane] : 0.0f;
  float s = SAVE_SC ? sg_s[lane] : 0.0f;
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(v, off);
    const int oc = simd_shuffle_down(c, off);
    if (ov > v || (ov == v && oc < c)) {
      v = ov;
      c = oc;
    }
    if constexpr (SAVE_SC) {
      const float om = simd_shuffle_down(m, off);
      const float os = simd_shuffle_down(s, off);
      const float nm = metal::max(m, om);
      if (nm > -INFINITY) {
        s = (m > -INFINITY ? s * metal::exp(m - nm) : 0.0f) + (om > -INFINITY ? os * metal::exp(om - nm) : 0.0f);
        m = nm;
      }
    }
  }
  if (lane == 0u) {
    triple[3u * r + 0u] = v;
    triple[3u * r + 1u] = float(LO + c);
    triple[3u * r + 2u] = SAVE_SC ? (m + metal::log(s)) : 0.0f;
  }
}
