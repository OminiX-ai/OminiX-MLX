// vision_downsample_3x3: single-launch channel-major r x r spatial downsample with implicit zero right/bottom pad.
// Matches PyTorch `F.unfold` / reference `pad -> reshape([n_llm_h, r, n_llm_w, r, C]) -> transpose([0,2,4,1,3])`
// bit for bit without allocating the intermediate padded grid.
// Inputs:
//   x    [n_h * n_w, C] (bfloat)
//   meta [5]            (int32): [n_h, n_w, n_llm_h, n_llm_w, r]
// Output:
//   out  [n_llm_h * n_llm_w, C * r * r] (bfloat)
// Templates: C (1024)
// Threadgroup: [256, 1, 1], Grid: [ceil(C / 256) * 256, n_llm_h * n_llm_w, 1]

const uint c = thread_position_in_grid.x;
const uint cell = thread_position_in_grid.y;

const uint n_h = uint(meta[0]);
const uint n_w = uint(meta[1]);
const uint n_llm_h = uint(meta[2]);
const uint n_llm_w = uint(meta[3]);
const uint r = uint(meta[4]);

if (c >= uint(C) || cell >= n_llm_h * n_llm_w) return;

const uint ly = cell / n_llm_w;
const uint lx = cell % n_llm_w;
const uint rr = r * r;
const size_t out_base = (size_t(cell) * size_t(C) + size_t(c)) * size_t(rr);

for (uint ry = 0u; ry < r; ++ry) {
  const uint sy = ly * r + ry;
  for (uint rx = 0u; rx < r; ++rx) {
    const uint sx = lx * r + rx;
    const bfloat val = (sy < n_h && sx < n_w)
        ? x[(size_t(sy) * size_t(n_w) + size_t(sx)) * size_t(C) + size_t(c)]
        : bfloat(0.0f);
    out[out_base + size_t(ry * r + rx)] = val;
  }
}
