// On-GPU 1-threadgroup expert deduplicator for M = 2..8 MTP speculative verify (< 2 us, zero CPU sync!).
// Groups identical routed experts across all M tokens + puts shared_expert in slot 0 so every
// active expert weight tensor is loaded from DRAM EXACTLY ONCE across the entire verify batch!
// Inputs:  inds [M, EK] (int32), scores [M, EK] (float)
// Outputs:
//   u_exp   [MAX_U] (int32): unique expert id (-1 = shared expert, >=0 = routed, -2 = unused padding)
//   u_mask  [MAX_U] (uint32): bitmask of tokens [0..M-1] activating this expert
//   u_slots [MAX_U, 8] (int32): for each token m in bitmask, which output slot (0..EK-1 or EK=shared)
//   u_sc    [MAX_U, 8] (float): routing score for each token m (1.0f for shared)
//   u_count [1] (int32): total number of active unique experts (including slot 0 = shared)
// Templates: BM (2..8), EK (8), MAX_U (BM * EK + 1)
// Threadgroup: [32, 1, 1], Grid: [32, 1, 1]

if (thread_index_in_simdgroup != 0u) return;

// Slot 0 = shared expert active for ALL BM tokens!
u_exp[0] = -1;
u_mask[0] = (1u << uint(BM)) - 1u;
for (int m = 0; m < 8; ++m) {
  u_slots[m] = (m < BM) ? EK : 0;
  u_sc[m] = (m < BM) ? 1.0f : 0.0f;
}
int cnt = 1;

// Deduplicate routed experts across all (tok, slot) pairs
for (int tok = 0; tok < BM; ++tok) {
  for (int s = 0; s < EK; ++s) {
    const int e = inds[tok * EK + s];
    const float sc = scores[tok * EK + s];
    int found = -1;
    for (int u = 1; u < cnt; ++u) {
      if (u_exp[u] == e) {
        found = u;
        break;
      }
    }
    if (found < 0) {
      found = cnt++;
      u_exp[found] = e;
      u_mask[found] = 0u;
      for (int m = 0; m < 8; ++m) {
        u_slots[found * 8 + m] = 0;
        u_sc[found * 8 + m] = 0.0f;
      }
    }
    u_mask[found] |= (1u << uint(tok));
    u_slots[found * 8 + tok] = s;
    u_sc[found * 8 + tok] = sc;
  }
}

for (int u = cnt; u < MAX_U; ++u) {
  u_exp[u] = -2;
  u_mask[u] = 0u;
}
u_count[0] = cnt;
