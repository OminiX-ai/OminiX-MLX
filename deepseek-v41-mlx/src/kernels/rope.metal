// rope: rotates the last R values of every vector of x [tokens, M, D] by its token's angles (cs and sn [tokens, R / 2],
// float32), as `attn::Rope::apply` computes it with stock ops: re = a cs - b sn and im = a sn + b cs in float32, then
// rounded to x's dtype; INV turns the other way (sn negated). The first D - R values pass through. One thread a value.
const uint e = thread_position_in_grid.x;
const uint v = thread_position_in_grid.y;
const uint t = thread_position_in_grid.z;
const size_t at = (size_t(t) * M + v) * D + e;
if (e < uint(D - R)) {
  out[at] = x[at];
  return;
}
const uint k = (e - uint(D - R)) >> 1;
const bool second = ((e - uint(D - R)) & 1u) != 0u;
const size_t first = at - (second ? 1 : 0);
const float a = float(x[first]);
const float b = float(x[first + 1]);
const float c = cs[size_t(t) * uint(R / 2) + k];
const float s0 = sn[size_t(t) * uint(R / 2) + k];
const float s = INV ? -s0 : s0;
// Each product is its own float32 value before the sum, as two stock ops leave it.
const float ac = a * c;
const float bs = b * s;
const float as_ = a * s;
const float bc = b * c;
out[at] = T(second ? (as_ + bc) : (ac - bs));
