// Stage 2 of hc_stage_v2: reads fn_rows [NMIX, HC*D] f32 ONCE across all R <= 16 rows using SK=8 simdgroups/TG
// (24 TGs x 8 SGs = 192 SGs, RM in {8, 16}), eliminating ~0.8-1.27 GB/step of redundant fn_rows DRAM reads.
constexpr int NMIX = (2 + HC) * HC;
const int R = x1_shape[0];
const int N = fn_shape[1];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
const int m = int(threadgroup_position_in_grid.x);
if (m >= NMIX) return;

const device float* fr = fn + size_t(m) * size_t(N);
float dd[RM];
for (int r = 0; r < RM; ++r) dd[r] = 0.0f;

for (int k = int(tid) * 8; k < N; k += SK * 256) {
  const float4 f0 = *(const device float4*)(fr + k);
  const float4 f1 = *(const device float4*)(fr + k + 4);
  for (int r = 0; r < RM; ++r) {
    if (r < R) {
      const uint4 xv = *(const device uint4*)(x1 + size_t(r) * size_t(N) + k);
      const float2 u0 = float2(as_type<float>(xv.x << 16), as_type<float>(xv.x & 0xFFFF0000u));
      const float2 u1 = float2(as_type<float>(xv.y << 16), as_type<float>(xv.y & 0xFFFF0000u));
      const float2 u2 = float2(as_type<float>(xv.z << 16), as_type<float>(xv.z & 0xFFFF0000u));
      const float2 u3 = float2(as_type<float>(xv.w << 16), as_type<float>(xv.w & 0xFFFF0000u));
      dd[r] += u0.x * f0.x + u0.y * f0.y + u1.x * f0.z + u1.y * f0.w
             + u2.x * f1.x + u2.y * f1.y + u3.x * f1.z + u3.y * f1.w;
    }
  }
}

threadgroup float part[SK * RM];
for (int r = 0; r < RM; ++r) {
  if (r < R) {
    const float a = metal::simd_sum(dd[r]);
    if (lane == 0u) part[int(sg) * RM + r] = a;
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (int(tid) < R) {
  const int r = int(tid);
  float tot = 0.0f;
  for (int s = 0; s < SK; ++s) tot += part[s * RM + r];
  z[r * NMIX + m] = tot * inv_rms_x[r] * scale[m] + base[m];
}
