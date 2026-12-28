// vision_res_rmsnorm: fused optional bias_add + residual_add + RMSNorm using simd_sum (2 barriers total).
// Replaces 3 separate passes over [N, D] (64x per image across 32 ViT blocks) with ZERO recompilation across N.
// Uses `metal::precise::rsqrt` and non-contracted square accumulation to match `hc::rms_norm` accurately.
// Inputs:
//   proj   [N, D] (bfloat)
//   bias   [D]    (bfloat) -- ignored when !DO_BIAS
//   res    [N, D] (bfloat)
//   norm_w [D]    (bfloat)
// Outputs:
//   x_out      [N, D] (bfloat) -- exact BF16 `res + (proj + bias)`
//   normed_out [N, D] (bfloat) -- RMSNorm(x_out, norm_w, eps)
// Templates: D (1024), DO_BIAS (bool), EPS_BITS (int)
// Threadgroup: [256, 1, 1], Grid: [N * 256, 1, 1]

const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
constexpr uint THREADS = 256u;
constexpr uint NSG = 8u;

const uint N = uint(proj_shape[0]);
if (row >= N) return;

const float eps = as_type<float>(int(EPS_BITS));
const size_t base = size_t(row) * size_t(D);

float local_sq = 0.0f;
{
  #pragma clang fp contract(off)
  for (uint i = tid; i < uint(D); i += THREADS) {
    float p = float(proj[base + i]);
    if (DO_BIAS) {
      p = float(bfloat(p + float(bias[i])));
    }
    const bfloat xv = bfloat(float(res[base + i]) + p);
    x_out[base + i] = xv;
    const float xvf = float(xv);
    local_sq += xvf * xvf;
  }
}

const float sg_sq = simd_sum(local_sq);
threadgroup float sh[NSG];
if (lane == 0u) {
  sh[sg] = sg_sq;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
  const float v = (lane < NSG) ? sh[lane] : 0.0f;
  const float tot = simd_sum(v);
  if (lane == 0u) sh[0] = tot;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float inv_rms = metal::precise::rsqrt(sh[0] / float(D) + eps);
for (uint i = tid; i < uint(D); i += THREADS) {
  normed_out[base + i] = bfloat((float(x_out[base + i]) * inv_rms) * float(norm_w[i]));
}
