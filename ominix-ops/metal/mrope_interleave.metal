// Interleaved MRoPE (GLM-5.4 `apply_rotary_pos_emb_interleave`):
// Reads interleaved pairs (x[2i], x[2i+1]) for i in 0..ROPE_DIM/2, rotates using
// pos_ids[axis_map[i], tok] * inv_freq[i], writes de-interleaved [real_0..H-1, imag_0..H-1]
// followed by pass-through dims [ROPE_DIM..D).
//
// Inputs:
//   x        [BH, L, D]     (bfloat16, contiguous)
//   pos_ids  [3, L]         (int32, contiguous)
//   inv_freq [ROPE_DIM/2]   (float32, contiguous)
//   axis_map [ROPE_DIM/2]   (int32, contiguous, values in {0, 1, 2})
// Output:
//   y        [BH, L, D]     (bfloat16)
// Grid: [L * (ROPE_DIM/2), BH, 1], TG: [ROPE_DIM/2, 1, 1] (1 TG per (bh, tok) row).
const int tok = int(threadgroup_position_in_grid.x);
const int bh  = int(threadgroup_position_in_grid.y);
const int BH  = x_shape[0];
const int L   = x_shape[1];
const int D   = x_shape[2];
if (tok >= L || bh >= BH) return;

const int i = int(thread_position_in_threadgroup.x);
const int half_r = ROPE_DIM >> 1;
const size_t base = (size_t(bh) * size_t(L) + size_t(tok)) * size_t(D);
const device bfloat* src = x + base;
device bfloat* dst = y + base;

if (i < half_r) {
    const int ax = axis_map[i];
    const int pos = pos_ids[ax * L + tok];
    const float angle = float(pos) * inv_freq[i];
    const float c = precise::cos(angle);
    const float s = precise::sin(angle);
    const float even = float(src[2 * i]);
    const float odd  = float(src[2 * i + 1]);
    dst[i]          = bfloat(fma(even, c, -(odd * s)));
    dst[half_r + i] = bfloat(fma(odd, c, even * s));
}

// Pass-through dims [ROPE_DIM .. D)
for (int d = ROPE_DIM + i; d < D; d += half_r) {
    dst[d] = src[d];
}
