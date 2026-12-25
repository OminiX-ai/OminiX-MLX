# ADR 0006: Unified Cross-Pair RAM + NVMe KV Cache Pool for `2× TP=2` and Topology-Agnostic MLA Serving

> **Related Docs:** [ARCHITECTURE.md](../ARCHITECTURE.md) | [ADR 0001: RDMA Networking](0001-rdma-dynamic-networking.md) | [ADR 0003: OASP/1.0](0003-open-agentic-session-protocol.md) | [ADR 0004: Heterogeneous CPU Utilization](0004-heterogeneous-cpu-utilization-on-unified-memory-clusters.md) | [ADR 0005: Dynamic Multi-Model Scheduling](0005-dynamic-multimodel-load-scheduling-and-elastic-placement.md)

- **Status:** Proposed
- **Date:** 2026-12-04
- **Scope:** `ominix-ds4f-cluster` (`deepseek-v41-mlx/src/kv_disk.rs`, `serve.rs`) + `OminiX-API` cluster router (`4× Mac Studio M5 Ultra`, `2× TP=2` pairs and `1× TP=4` ↔ `2× TP=2` topology transitions)

---

## 1. Context & Problem Statement

In `1× TP=4` (`e24`), all four Macs share a single 3-tier striped KV cache (`L1 Hot GPU RAM → L1.5 4× Striped Host RAM → L2 4× Striped NVMe`) reconstructed via one JACCL `all_gather` at up to `18.2 GB/s` (RAM) / `13.4 GB/s` (NVMe).

When the same 4-Mac cluster runs in **`2× TP=2` mode** (Pair A = `ms001 + ms002`, Pair B = `ms003 + ms004` — proven in Terminal-Bench 2.1 to match `1× TP=4` at `52/87` while doubling independent batch concurrency):

1. **KV caches are currently siloed per pair:** Pair A stores L2 NVMe snapshots in `dsv41-kv-tp2-a` and Pair B in `dsv41-kv-tp2-b`. Neither pair can read L1.5 RAM or L2 NVMe entries cached by the other pair.
2. **Overflow routing pays full prefill penalties (or wastes GPU on mirroring):** When Pair A is saturated (`8/8` slots or deep prefill queue) and a multi-turn agent request with a `100K`-token prefix cached on Pair A overflows to Pair B, Pair B must either re-prefill `100K` tokens (`~10–15 s` of GPU compute) or rely on speculative prompt mirroring (which doubles prefill GPU work and wastes `2×` RAM/SSD capacity storing duplicate copies).
3. **Topology switches cold-start the NVMe cache:** Switching between `1× TP=4` (`stripe_world=4`) and `2× TP=2` (`stripe_world=2`) currently rejects existing `VERSION_STRIPED=2` `.kv` files on `stripe_world` mismatch (`kv_disk.rs:1304`), discarding terabytes of warm L2 prefix snapshots.

Yet **three physical properties of our cluster** make a unified cross-pair RAM + NVMe KV pool uniquely cheap and fast:

### 1.1 MLA KV Is 100% TP-Invariant & Ultra-Compact
- DeepSeek-V4.1-Flash's MLA + sparse-pooled FP8/FP4 KV cache is **not sharded by attention heads** — it is **bit-identical** on every rank regardless of whether the model runs on `TP=1`, `TP=2` (Pair A or Pair B), or `TP=4`.
- Footprint is only **`~3.125–4.0 KiB/token`** (`~320–400 MB` for a full **`100K`-token** conversation).

### 1.2 All Four Cross-Pair Thunderbolt 5 Links Are 100% Idle During `2× TP=2`
Per `mesh-devices.json`, the 4-Mac cluster is wired as a full all-to-all TB5 mesh (6 bidirectional 80 Gbps links):
- **Active intra-pair links (2 links):** `ms001 ↔ ms002` (`rdma_en2`, Pair A collectives) and `ms003 ↔ ms004` (`rdma_en3`, Pair B collectives).
- **Completely idle cross-pair links (4 links):** `ms001 ↔ ms003` (`rdma_en14`), `ms002 ↔ ms004` (`rdma_en3`), `ms001 ↔ ms004` (`rdma_en3`), and `ms002 ↔ ms003` (`rdma_en13`).
- Two parallel direct links (`ms001 ↔ ms003` + `ms002 ↔ ms004`) provide **`~10–16 GB/s`** of completely isolated cross-pair bandwidth — zero contention with either pair's decode `all_sum`.

### 1.3 ~110 Idle CPU Cores Can Serve Cross-Pair KV Reads With Zero GPU Stall
Per [ADR 0004](0004-heterogeneous-cpu-utilization-on-unified-memory-clusters.md), `~27–28` of `30` CPU cores per Mac sit idle during decode. Serving L1.5 host-RAM or L2 NVMe stripe reads over the idle TB5 links runs purely on host CPUs and DMA — **never touching the source pair's Metal GPU command queue**.

---

## 2. Decisions

### Decision 1: Unified Deduplicated 4-Mac `L1.5` RAM + `L2` NVMe KV Pool

Unify Pair A (`ms001+ms002`) and Pair B (`ms003+ms004`) into a **single logical cluster KV pool** indexed by the existing content-addressed `KV ObjectID` (`SHA-256(magic, model_id, num_blocks, prefix_tokens)` from `kv_disk.rs`):

- **Global Prefix Directory (`OminiX-API` control plane on `ms001:8000`):**
  - Each pair's Rank 0 pushes compact async delta notifications (`KVPut(hash, tokens, tier, bytes)`, `KVEvict(hash)`) on turn commit / demotion / eviction.
  - Directory maps `prefix_hash → { owner_pair: A | B, tier: L1 | L1.5 | L2, token_len, payload_bytes, epoch }`.
  - L7 router still prefers **local sticky routing first** (zero transfer when the owner pair has free capacity), and triggers cross-pair fetch only on load overflow, preemption rebalance, or OASP `ctx.fork` across pairs.
- **Deduplicated storage (no 2× mirroring):**
  - A given `prefix_hash` has **one authoritative home owner pair** (or HRW consistent-hash owner across all 4 Macs in Phase 3), doubling effective cluster RAM and NVMe KV capacity (`~128–256 GiB` L1.5 host RAM + `~2.0 TB` L2 NVMe unique prefixes) and eliminating duplicate NVMe writes and speculative GPU mirror prefills.

---

### Decision 2: Parallel Striped Cross-Pair Pull Over Idle TB5 Links (`~20–40 ms` for `100K` Tokens)

When Pair B (`ms003 + ms004`) receives a request whose prefix is owned by Pair A (`ms001 + ms002`) in `L1.5` RAM or `L2` NVMe:

```
Pair A (Source — GPU decode uninterrupted)       Pair B (Target — avoids 10-15s prefill)
┌──────────────────────┐   TB5 idle link #1      ┌──────────────────────┐
│ ms001 (stripe 0/2)   │ ═══ 160 MB (~20ms) ═══► │ ms003 (receives 0/2) │
│ L1.5 RAM / L2 NVMe   │     (CPU + TB5 DMA)     └──────────┬───────────┘
└──────────────────────┘                                    │ intra-pair JACCL
┌──────────────────────┐   TB5 idle link #2                 │ all_gather (~10ms)
│ ms002 (stripe 1/2)   │ ═══ 160 MB (~20ms) ═══► ┌──────────▼───────────┐
│ L1.5 RAM / L2 NVMe   │     (CPU + TB5 DMA)     │ ms004 (receives 1/2) │
└──────────────────────┘                         └──────────────────────┘
```

1. **Zero-copy stripe alignment:** Because Pair A already stores `VERSION_STRIPED=2` with `stripe_world=2` (`rank 0` on `ms001` = even half, `rank 1` on `ms002` = odd half), `ms003` fetches Pair A's `stripe 0/2` from `ms001` **in parallel** with `ms004` fetching Pair A's `stripe 1/2` from `ms002` over the dedicated idle TB5 links (`ms001↔ms003` and `ms002↔ms004`).
2. **Local reconstruction:** Pair B runs one intra-pair `all_gather` over `rdma_en3` (`ms003↔ms004`) — reusing the exact `reconstruct_from_stripe` code path already verified bit-exact in `kv_disk.rs:1236`.
3. **End-to-end latency budget for `100K` tokens (`320 MB` KV):**
   - Cross-pair parallel pull (`160 MB/link` at `~6–8 GB/s` per TB5 link): **`~20–27 ms`** (from L1.5 RAM) or **`~25–40 ms`** (from L2 NVMe).
   - Intra-pair `all_gather`: **`~10–15 ms`**.
   - **Total restore:** **`~30–55 ms`** vs. **`~10,000–15,000 ms`** to re-prefill — **`~200–350×` faster**, saving 100% of Pair B's prefill GPU cycles.

---

### Decision 3: Non-Blocking Turn-Boundary `L1 → L1.5` Snapshotting

Active `L1` KV tensors live inside the Metal GPU decode loop and must **never** be synchronously blocked by remote peers:
- At turn completion (and every `save_stride` tokens on long generations), each rank asynchronously copies its `1/2` byte-stripe from evaluated `L1` into its bounded `L1.5` host-RAM slab (`kv_ram_stripe_mb`, e.g., `32–48 GiB/Mac`) and queues async `L2` NVMe persistence.
- Cross-pair pull workers read **only** immutable snapshots from `L1.5` host RAM (lock-free `Arc<Vec<u32>>`) or `L2` NVMe (`pread` with `F_NOCACHE`), guaranteeing **zero Metal GPU synchronization and `< 1 ms` ITL impact** on the source pair's active decoders.
- If a cross-pair request arrives mid-turn while the latest delta is still `L1`-only, Pair B pulls the latest `L1.5` prefix checkpoint (`N - Δ` tokens) in `~30 ms` and prefills only the tiny uncached tail `Δ`!

---

### Decision 4: Topology-Agnostic L2 Block Layout (`2× TP=2` ↔ `1× TP=4` Reuse)

Today, `kv_disk.rs` writes `VERSION_STRIPED=2` files stamped with `(stripe_rank, stripe_world)` so a `stripe_world=2` file cannot be loaded under `1× TP=4` (`stripe_world=4`) and vice versa.

To support **zero-cold-start topology switching** ([ADR 0005](0005-dynamic-multimodel-load-scheduling-and-elastic-placement.md) Mode B: `1× TP=4 ↔ 2× TP=2`):

- Adopt **4-way canonical striping (`canonical_stripes = 4`, fixed at physical cluster width `N=4`)** for `L2` NVMe files (`VERSION_CANONICAL = 3`):
  - Every `KV ObjectID` payload is logically split into 4 equal 4-byte-aligned chunks `[C0, C1, C2, C3]` mapped deterministically to `ms001..ms004`.
  - **Under `1× TP=4`:** each Mac reads its 1 local chunk (`C_r`, `1/4` of payload) and runs one 4-rank `all_gather` (identical to today's `e24` fast path!).
  - **Under `2× TP=2`:**
    - Pair A (`ms001+ms002`) reads local `[C0, C1]` from NVMe and pulls `[C2, C3]` from `ms003`/`ms004` over the two idle TB5 links (`~15 ms` for 100K tokens!), then runs one intra-pair `all_gather` — **OR** stores local 2-chunk halves `[C0|C1]` on `ms001`, `[C2|C3]` on `ms002` when writing in `TP=2` and transparently splits/re-gathers on `TP=4` boot.
    - Either way, **100% of cached NVMe prefixes remain immediately readable across `1× TP=4` and `2× TP=2` restarts** with zero cache invalidation.

---

### Decision 5: Two-Stage Transport Rollout (Pragmatic TCP-over-TB5 First → One-Sided RDMA Second)

Rather than blocking unified `2× TP=2` KV sharing on exposing secondary async RDMA QPs inside MLX JACCL, ship in two clean stages:

1. **Stage 1 — Framed Binary TCP over Idle TB5 Link-Local IPs (`169.254.x.x`, CPU-served):**
   - Each node runs a lightweight `kv-peer` Tokio/std TCP listener bound to its cross-pair TB5 link-local IP (`SO_RCVBUF`/`SO_SNDBUF = 16 MiB`, `TCP_NODELAY`, zero-copy slice writes from `L1.5` `Arc<Vec<u32>>` or `L2` `pread`).
   - Two parallel TB5 TCP streams (`ms001↔ms003`, `ms002↔ms004`) saturate **`~6–10 GB/s`** using idle CPU cores (`~35–55 ms` for `100K` tokens) with **zero MLX/JACCL driver changes** and full epoch fencing (`ADR 0001`).
2. **Stage 2 — One-Sided `RDMA_READ` Over Pinned L1.5 MRs (ADR 0001 Phase 3):**
   - Swap the transport trait from TB5 TCP to one-sided `RDMA_READ` referencing `(rkey, vaddr, len)` on pre-registered `L1.5` host-RAM slabs, pushing `100K`-token cross-pair latency down to **`~20–25 ms`** with near-zero remote CPU utilization.

---

## 3. Phased Implementation Plan

### Phase 1 — Global Prefix Directory + Cross-Pair TB5 TCP Pull (`2× TP=2`)
- Add `kv_peer.rs` to `deepseek-v41-mlx` exposing `GET_STRIPE(hash, stripe_rank, epoch)` on each node's cross-pair TB5 interface, reading lock-free from `L1.5` host RAM or `L2` NVMe.
- Add prefix-index sync (`POST /internal/kv/events`) between Pair A / Pair B Rank 0s and `OminiX-API` (`ms001:8000`).
- Update `serve.rs` cache-miss path: on local `L1`/`L1.5`/`L2` miss, query peer pair; on hit, parallel-pull stripes (`ms003←ms001`, `ms004←ms002`) + local `all_gather`.
- **Exit Gate:** In `2× TP=2`, warm a `64K`-token prefix on Pair A, force the next turn onto Pair B, and verify: (a) bit-exact SHA-256 KV match, (b) `< 60 ms` restore latency (vs. `> 6 s` prefill), and (c) `< 1 ms` ITL impact on an active decode stream running simultaneously on Pair A.

### Phase 2 — Topology-Agnostic `VERSION_CANONICAL=3` L2 NVMe Format
- Upgrade `kv_disk.rs` header/reader to support 4-way canonical stripes readable under both `1× TP=4` and `2× TP=2`.
- **Exit Gate:** Warm 10 agent sessions in `1× TP=4`, switch cluster layout to `2× TP=2`, replay those sessions on both Pair A and Pair B with `> 95%` L2 KV hit rate and zero cold prefill.

### Phase 3 — One-Sided `RDMA_READ` Transport Upgrade
- Implement the ADR 0001 Phase 3 RDMA verbs transport behind the same `KvPeerTransport` trait, cutting `64K`-token cross-pair restore to `< 20 ms` with zero source CPU load.

---

## 4. Consequences & Risks

- **Positive:** Eliminates the main weakness of `2× TP=2` (split KV pools and wasteful prompt mirroring), doubles unique cluster KV capacity, enables zero-cold-start `1× TP=4 ↔ 2× TP=2` elastic rebalancing (ADR 0005), and puts idle cross-pair TB5 links + idle CPUs (ADR 0004) to direct productive use.
- **Tradeoff — Cross-pair TCP CPU bandwidth on unified memory:** At `8 GB/s` across two links (`4 GB/s` per source node), reading `L1.5` RAM consumes `< 0.5%` of a Mac Studio M5 Ultra's `819 GB/s` LPDDR5X bandwidth — negligible impact on source decode ITL.
- **Risk — Stale directory entries / eviction races:** A target pair may request a hash just evicted on the source pair. **Mitigation:** `GET_STRIPE` returns a fast `MISS` (`< 0.2 ms`), upon which the target pair falls back cleanly to the longest shorter prefix checkpoint or standard prefill — always fail-safe, never hangs.
- **Risk — Epoch skew after single-pair restart:** Every `GET_STRIPE` carries `(model_id, epoch, expected_hash)` and verifies magic + payload checksum before `all_gather` admission (fenced per ADR 0001 Decision 2).
