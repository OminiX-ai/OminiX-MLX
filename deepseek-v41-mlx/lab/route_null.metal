// lab only (WRONG output): the route kernel's inputs, outputs and launch geometry with no work in it, to see what the
// launch costs by itself.
const int e = thread_position_in_threadgroup.x, l = threadgroup_position_in_grid.y;
const int E = logits_shape[1];
if (e == 0) {
  for (int r = 0; r < K; ++r) {
    idx[l * K + r] = uint(r);
    wts[l * K + r] = scal[0] * (NORM ? 0.25f : 0.25f) + logits[size_t(l) * E + r] * 0.0f + bias[r] * 0.0f;
  }
}
