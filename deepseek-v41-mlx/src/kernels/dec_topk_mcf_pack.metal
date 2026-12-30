// MCF query-centric sharded top-k packer: packs each rank's local top-K picks (and optionally Layer-20
// top-KB candidate blocks with pinned newest block) into [R, total, 2] int32 pairs of (dec_key_bits, global_id)
// so a single compact TB5 RDMA all_gather across ranks feeds dec_topk_mcf_merge with 100% bit-exact parity.
const int j = int(thread_position_in_grid.x);
const int row = int(thread_position_in_grid.y);
const int total = PACK_CAND ? (K + KB) : K;
if (j >= total) return;

const int n = scores_shape[1];
const int lens = (meta[0] + row + 1) / meta[1];
const int row_start = meta[2];
const int blk_start = meta[3];
const int local_nblk = meta[4];
const int has_cand_ids = meta[5];
const device float* sr = scores + size_t(row) * size_t(n);
device int* dst = out + (size_t(row) * size_t(total) + size_t(j)) * 2;

if (j < K) {
  const int lid = picks[size_t(row) * size_t(K) + size_t(j)];
  if (lid >= 0 && lid < n && lid < lens) {
    const uint key = dec_key(sr[lid]);
    if (key > DEC_KEY_NINF) {
      dst[0] = as_type<int>(key);
      dst[1] = row_start + lid;
    } else {
      dst[0] = 0;
      dst[1] = -1;
    }
  } else {
    dst[0] = 0;
    dst[1] = -1;
  }
} else if (PACK_CAND) {
  const int cj = j - K;
  const int lb = has_cand_ids ? cand[size_t(row) * size_t(KB) + size_t(cj)] : (cj < local_nblk ? cj : -1);
  const int pinned = lens > 0 ? (lens - 1) / BS : -1;
  if (lb >= 0 && lb < local_nblk) {
    const uint bk = (lb == pinned) ? DEC_KEY_PINF : dec_block_key<BS>(sr, n, lb);
    if (bk > DEC_KEY_NINF) {
      dst[0] = as_type<int>(bk);
      dst[1] = blk_start + lb;
    } else {
      dst[0] = 0;
      dst[1] = -1;
    }
  } else {
    dst[0] = 0;
    dst[1] = -1;
  }
}
