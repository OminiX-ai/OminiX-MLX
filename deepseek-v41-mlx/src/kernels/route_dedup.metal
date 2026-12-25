// O(R * TOPK) 1-simdgroup GPU expert bucketing for decode MoE deduplication (no host sync, ~0.2 us):
// Groups (row, pick) slots targeting the same expert into buckets of at most 4 rows each so dec_moe_fp4_up_dedup
// loads & unpacks each active expert's MXFP4 weights ONCE for up to 4 rows in fixed 8-float register accumulators.
const uint lane = thread_index_in_simdgroup;
constexpr int TOTAL = R * TOPK;
threadgroup short last_b[512];
threadgroup uint b_exp[TOTAL];
threadgroup uint b_len[TOTAL];
threadgroup uint b_slots[TOTAL * 4];
threadgroup uint b_nb;

for (int i = int(lane); i < 512; i += 32) {
  last_b[i] = -1;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

if (lane == 0u) {
  uint nb = 0u;
  for (int i = 0; i < TOTAL; ++i) {
    const uint e = inds[i];
    const uint r = uint(i / TOPK);
    const uint slot = uint(i % TOPK);
    const uint packed = (r << 4u) | slot;
    const short cur = (e < 512u) ? last_b[e] : -1;
    if (cur >= 0 && b_len[cur] < 4u) {
      const uint pos = b_len[cur];
      b_slots[uint(cur) * 4u + pos] = packed;
      b_len[cur] = pos + 1u;
    } else {
      const uint b = nb++;
      b_exp[b] = e;
      b_len[b] = 1u;
      b_slots[b * 4u] = packed;
      if (e < 512u) last_b[e] = short(b);
    }
  }
  b_nb = nb;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

const uint nb = b_nb;
if (lane == 0u) uniq_cnt[0] = nb;
for (uint b = lane; b < nb; b += 32u) {
  uniq_exp[b] = b_exp[b];
  uniq_len[b] = b_len[b];
  for (uint j = 0u; j < 4u; ++j) {
    uniq_slots[b * 4u + j] = b_slots[b * 4u + j];
  }
}
