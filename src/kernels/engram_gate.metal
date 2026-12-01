// The Engram lookup's gate and write-back for decode rows in one launch (this crate's, after the op chain in
// `Engram::forward_rows`): for stream copy c of row r, inv = rsqrt(mean(x^2) + eps) * rsqrt(mean(k^2) + eps),
// dot = sum(x * w * k) * inv / sqrt(D), gate = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))) (sigmoid(0.001) at dot = 0),
// out = x + gate * v. x [R, N, D] and kv [R, (N + 1) D] (keys of the N copies, then the value) in T, w [N, D] f32.
// A threadgroup of TG threads a (row, copy); float32 throughout, the sums in another order than MLX's reductions.
const uint tid = thread_position_in_threadgroup.x;
const uint c = threadgroup_position_in_grid.y, r = threadgroup_position_in_grid.z;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const device T* xr = x + (size_t(r) * N + c) * D;
const device T* kr = kv + size_t(r) * (N + 1) * D + size_t(c) * D;
const device T* vr = kv + size_t(r) * (N + 1) * D + size_t(N) * D;
const device float* wr = w + size_t(c) * D;
float sx = 0.0f, sk = 0.0f, sd = 0.0f;
for (uint i = tid; i < uint(D); i += TG) {
  const float xv = float(xr[i]), kv_ = float(kr[i]);
  sx += xv * xv;
  sk += kv_ * kv_;
  sd += xv * wr[i] * kv_;
}
threadgroup float part[3][TG / 32];
sx = metal::simd_sum(sx);
sk = metal::simd_sum(sk);
sd = metal::simd_sum(sd);
if (lane == 0) { part[0][sg] = sx; part[1][sg] = sk; part[2][sg] = sd; }
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float tx = 0.0f, tk = 0.0f, td = 0.0f;
for (uint g = 0; g < TG / 32; ++g) { tx += part[0][g]; tk += part[1][g]; td += part[2][g]; }
const float eps = scal[0];
const float inv = metal::precise::rsqrt(tx / float(D) + eps) * metal::precise::rsqrt(tk / float(D) + eps);
const float dot = td * inv * scal[1];
const float root = metal::precise::sqrt(metal::max(metal::abs(dot), 1e-6f));
const float s = dot > 0.0f ? root : -root;
const float gate = dot == 0.0f ? 1.0f / (1.0f + metal::precise::exp(-0.001f)) : 1.0f / (1.0f + metal::precise::exp(-s));
device T* yr = y + (size_t(r) * N + c) * D;
for (uint i = tid; i < uint(D); i += TG) yr[i] = T(float(xr[i]) + gate * float(vr[i]));
