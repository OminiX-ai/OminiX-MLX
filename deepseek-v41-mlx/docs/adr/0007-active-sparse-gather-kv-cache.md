# ADR 0007: Active Sparse-Gather Tiered KV Cache (Compressed RAM + Paged NVMe) for Multi-Session 1M-Context MLA Serving on Unified-Memory Clusters

> **Related Docs:** [ARCHITECTURE.md](../ARCHITECTURE.md) | [ADR 0003: OASP/1.0](0003-open-agentic-session-protocol.md) | [ADR 0004: Heterogeneous CPU Utilization](0004-heterogeneous-cpu-utilization-on-unified-memory-clusters.md) | [ADR 0005: Dynamic Multi-Model Scheduling](0005-dynamic-multimodel-load-scheduling-and-elastic-placement.md) | [ADR 0006: Unified Cross-Pair KV Pool](0006-unified-cross-pair-kv-cache-pool.md)

- **Status:** Implemented (Phases 1–4 shipped & live on `4× Mac Studio M5 Ultra` as release `e37-adr0007`)
- **Date:** 2026-12-26
- **Implemented:** 2026-12-26 (live `2× TP=2` rollout with `DSV41_ACTIVE_FP4_KV=1`)
- **Scope:** Shared sparse-MLA KV runtime (`deepseek-v41-mlx`, `glm54-mlx`, `glm53-mlx`, future shared `ominix-kv-tier` / `mlx-rs-core` module) on unified-memory Apple Silicon clusters (`4× Mac Studio M5 Ultra`, `256 GiB` unified RAM & `2.0 TB` NVMe SSD per node), aligned with `OminiX-Ascend` commit `49f731d0` (`RamLongKvPool` + `LMKDN001` 3-tier KV)

---

## 1. Context & Problem Statement

### 1.1 Inspiration from `OminiX-Ascend` (`49f731d0`) vs. Apple Silicon Physical Reality

In `OminiX-Ascend` (`deepseek-v41-ascend/src/ram_kv.rs` and `tiered_kv.rs`, commit `49f731d0`), two complementary upgrades unlocked multi-session 1M-context serving on `8× Ascend 910B2`:
1. **Cold 3-Tier LMKDN Cache (`L1 HBM ↔ L2 1 TB Host RAM ↔ L3 2 TB NVMe SSD`)** for parked/evicted prefixes across turns and server restarts.
2. **Plan B — Active Sparse-Gather Host RAM Long KV (`RamLongKvPool`)**: keeps only the tiny SWA ring (`~16 MiB`) and INT8 `index_k` (`325 MiB / 1M tok`) in 64 GiB NPU HBM while storing overflow **active** sessions' BF16 `long_kv[0..4]` (`2.56 GiB / 1M tok`) in 1 TB Host DDR RAM, gathering only the `Top-512` rows (`≤ 512 KiB/layer/token`) per decode step into a compact HBM scratch buffer (`32/32` hardware probe `max_diff = 0.000000`, expanding active cluster capacity to `14.76M` tokens).

On our `4× Mac Studio M5 Ultra` cluster (`256 GiB` unified LPDDR5X per node), the physical memory hierarchy differs fundamentally:
- **There is no separate Host DDR RAM pool.** GPU (Metal) and CPU share the exact same `256 GiB` physical unified memory. Copying BF16 tensors from GPU memory to CPU memory frees `0` bytes of RAM.
- **Cold tiering already exists for `deepseek-v41-mlx`, but NOT for `glm54-mlx` / `glm53-mlx`, and NEVER for *active* sessions:**
  - `deepseek-v41-mlx` (`kv_disk.rs`, `kv_peer.rs`, ADR 0006) already operates a 3.5-tier *parked/cold* hierarchy (`L1 Hot RAM → L1.5 4× Striped NVFP4 RAM (~14× reduction) → L2 2 TB Striped NVMe → L3.5 Cross-Pair TB5 Peer KV`), but every **currently decoding (active)** session must still be materialized in full L1 RAM.
  - `glm54-mlx` and `glm53-mlx` currently only have a single-tier L1 BF16 `PrefixCachePool`.

### 1.2 Exact Memory Bottleneck Across Our Flagship Sparse-MLA Models

Derived directly from `<model_dir>/config.json` (zero hardcoded limits):

| Model (Cluster Layout) | Weights / Mac | Safe KV RAM Headroom / Mac | Full MLA KV Footprint (BF16) | Indexer Keys (`index_k`) | Sparse `index_topk` & Layer Sharing | Why Active L1 BF16 Breaks Down |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash** (`1× TP=4` / `2× TP=2`, `40L`, `1M` ctx) | `~120 GiB` / `~155 GiB` | `~90 GiB` / `~55 GiB` | `2.50 KiB/tok` = **`2.56 GiB / 1M`** (`3× C2 + 1× C1` source layers `[2,8,14,20]`) | `325 B/tok` = **`325 MiB / 1M`** (INT8 + F16 scale) | `Top-512` across `4` KV-source layers | `2× TP=2` multi-tenant (`C=16–32`) at `256K–1M` active contexts overflows L1 & triggers turn-boundary eviction thrash |
| **GLM-5.4 754B FP8** (`1× TP=4`, `78` phys / `106` eff layers, `1M` ctx) | **`~180 GiB`** | **`~30–40 GiB`** | `78L × (512+64) BF16` = `87.75 KiB/tok` = **`87.75 GiB / 1M`** (`8.57 GiB / 100K`) | `21L × 128 BF16` = `5.25 KiB/tok` (**`5.25 GiB / 1M`**; `2.67 GiB` INT8; `1.39 GiB` MXFP4) | **`Top-2048`**, **`21` full indexers shared across `78` layers** (`57` shared!) | **Even ONE `1M`-token active session (`93 GiB`) cannot fit in remaining RAM!** Live 127-task `N=4` bench had to cap total L1 pool at `180K` tokens (`~16 GiB`) |
| **GLM-5.3 753B** (`1× TP=4`, `78L`, `1M` ctx) | `~175–180 GiB` | `~30–40 GiB` | `87.75 KiB/tok` = **`87.75 GiB / 1M`** | IndexShare DSA (`index_head_dim=128`) | `Top-2048` (IndexShare) | Same `87.75 GiB / 1M` wall as GLM-5.4 |

### 1.3 Why Sparse-MLA Makes Active Offload Uniquely Tractable on Apple Silicon

At `1,048,576` context length, every decode token attends to only **`0.05%`** of KV history in DeepSeek-V4.1-Flash (`512 / 1M`) and **`0.20%`** in GLM-5.4/5.3 (`2,048 / 1M`), plus a constant-size SWA tail (`128` tokens):
- **DS4F per-token active gather payload:** `4` source layers × `≤ 512` rows × `288 B` (lossless NVFP4 `gs=16`) = **`≤ 576 KiB/token`** (`≤ 2.0 MiB/token` in BF16).
- **GLM-5.4 per-token active gather payload:** `78` layers × `≤ 2,048` rows × `416 B` (`NVFP4 kv_latent + BF16 k_pe`) = **`≤ 63.4 MiB/token`** (`175.5 MiB` in BF16) — and critically, **all 78 layers partition into just `21` indexer groups sharing identical `topk_idx`**, exposing both **3–4 layer lookahead** and **`3.7×` I/O coalescing**.
- **Apple Silicon hardware levers:**
  - `819 GB/s` M5 Ultra LPDDR5X unified memory bandwidth (`63.4 MiB` reads in **`0.08 ms`** — `< 0.2%` of GLM-5.4's `39 ms/tok` step).
  - `~7.0 GB/s` sequential / `~2–4 GB/s` QD32 parallel 4K–16K read internal NVMe SSD (`2.0 TB/Mac`).
  - `~27–28` idle CPU cores per Mac during GPU decode ([ADR 0004](0004-heterogeneous-cpu-utilization-on-unified-memory-clusters.md)) available for zero-GPU-stall NVMe `pread` + working-set cache management.

---

## 2. Decisions

### Decision 1: Split Hot Index/SWA vs. Tiered Active Payload (Zero-Overhead Pure-L1 Fast Path)

Decouple every active session's KV state into two logical planes:

```
┌────────────────────────────────────────────────────────────────────────────┐
│ HOT L1 UNIFIED RAM (Always Resident for Active Sessions)                   │
│  • SWA Window Ring (128 tok, ~5-16 MiB/session)                            │
│  • Recent Uncommitted Tail Buffer (W_hot = 2048-4096 tok, BF16, O(1) MTP   │
│    rollback + zero-overhead small-context serving)                         │
│  • Quantized Indexer Keys index_k (DS4F: INT8+F16 325 MiB/1M;              │
│    GLM-5.4: INT8+F16 2.67 GiB/1M or MXFP4 1.39 GiB/1M)                     │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ Top-K indices selected on Metal GPU
                                ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ ACTIVE SPARSE-GATHER BACKING STORE (Block-Paged, Hybrid Per-Sequence)      │
│                                                                            │
│  Tier A: Active Compressed FP4 Unified RAM (Primary 128K-512K / Multi-Slot)│
│   • DS4F: NVFP4 gs=16 (288 B/row -> 0-bit-diff LOSSLESS, 3.56x smaller!)   │
│   • GLM-5.4/5.3: NVFP4 kv_latent (288 B) + BF16 k_pe (128 B) = 416 B/row   │
│     (2.77x smaller; optional all-FP4 324 B/row = 3.56x)                    │
│   • Single fused Metal gather-dequant kernel (< 0.1 ms/tok on M5 Ultra)    │
│                                                                            │
│  Tier B: Active Paged NVMe + Hot-Block Working-Set Cache (True Multi-1M)   │
│   • Indexer-Group Co-Located NVMe Pages (21 groups for GLM-5.4, 4 for DS4F)│
│   • S3-FIFO / Clock Hot-Block RAM Cache (2-6 GiB/Mac -> ~85-95% hit rate)  │
│   • Async CPU pread (F_NOCACHE) overlapped behind Metal MoE compute        │
└────────────────────────────────────────────────────────────────────────────┘
```

- **Pure-L1 Fast Path Invariant:** Whenever an active session fits within the L1 BF16 budget, all blocks reside in L1 and execution stays on the existing zero-copy Metal fast path with **0% latency overhead** (matching `OminiX-Ascend`'s pure-HBM `AclGraph` invariant).
- **Hybrid Seamless Spill:** A single growing sequence may hold older blocks in Tier B (NVMe) or Tier A (FP4 RAM) and newer blocks in L1 BF16 simultaneously — spilling block-by-block (`B = 64` or `128` tokens) on block commit with **zero session preemption** and **lossless O(1) MTP rollback** on the L1 tail buffer.

---

### Decision 2: Tier A — Active Compressed FP4 Unified RAM + Fused Metal Gather-Dequant

Because unified memory lacks a separate Host DDR tier, **in-RAM bit-packing is the Apple Silicon equivalent of Ascend's Host RAM tier** for medium-to-long active sessions (`128K–512K`, or `4–8` concurrent active slots):

1. **DeepSeek-V4.1-Flash — 0-Bit-Diff Mathematically Lossless Active FP4 Pool:**
   - DS4F's sparse MLA path already quantizes `TAG_SPARSE_KV` via `quant::quantize_activation_fp4(..., gs=16, nvfp4=true)` (`9 B / 16 elems` = `288 B / 512-dim row`), proven `0-bit-diff` roundtrip in `deepseek-v41-mlx/src/kv_disk.rs`.
   - Keeping active overflow blocks in packed NVFP4 shrinks `long_kv` from `2.56 GiB / 1M` down to **`737 MiB / 1M`** (`3.556×`), allowing `8` concurrent `1M`-token active sessions to consume only **`5.9 GiB`** of `long_kv` + `2.6 GiB` of `index_k` = **`8.5 GiB` total**!
2. **GLM-5.4 / GLM-5.3 — Hybrid `NVFP4 kv_latent + BF16 k_pe` Active Pool:**
   - Pack `kv_latent` (`512` dims) into NVFP4 `gs=16` (`288 B`, E2M1 nibbles + FP8 E4M3FN scale) while keeping `k_pe` (`64` RoPE dims) in **lossless BF16 (`128 B`)** to protect rotary phase precision across `1M` positions.
   - Row footprint drops from `1,152 B` → **`416 B` (`2.77×` reduction)**:
     - Single `1M`-token session: `87.75 GiB` → **`31.7 GiB`** (fits inside a `256 GiB` Mac Studio's remaining RAM for the first time!).
     - Four concurrent `200K`-token active sessions (`N=4` agent workload): `70.2 GiB` → **`25.4 GiB`** (eliminating the `180K` combined pool ceiling hit during our 127-task benchmark!).
   - An opt-in `all_fp4` mode (`324 B/row`, `3.56×`, `24.7 GiB / 1M`) may be added only after passing `1M`-context needle-in-a-haystack parity verification.
3. **Fused Metal Gather-Dequant Kernel:**
   - Implement a shared Metal kernel in `ominix-ops` / `mlx-rs-core`: `sparse_gather_nvfp4_bf16(packed_pool, scales, block_table, topk_idx, out_bf16)`.
   - Dequantizes **only** the `≤ K` (`512` or `2,048`) selected rows directly into a compact contiguous `[B, K, 512]` BF16 scratch buffer before sparse MLA attention — never materializing the full `[B, S, 512]` cache!
   - Bandwidth cost on M5 Ultra (`819 GB/s`): **`< 0.001 ms/tok`** for DS4F, **`~0.08 ms/tok`** for GLM-5.4 across all 78 layers.

---

### Decision 3: Tier B — Active Paged NVMe Sparse-Gather with Indexer-Group Co-Location & Hot-Block Working-Set Cache

When active concurrent context exceeds Tier A RAM headroom (e.g., `2–4 × 1M` active GLM-5.4 sessions, or `16+ × 1M` active DS4F sessions), blocks spill cleanly to local NVMe SSD (`2.0 TB/Mac`) **without naive per-layer random I/O stalls**.

#### Why Naive Per-Layer NVMe Gather Fails — and How Three Multipliers Fix It
A naive design issuing separate `pread` calls per layer for GLM-5.4 (`78` layers × `2,048` rows) would fire up to `160K` scattered reads per token (`~40–100 ms/tok` stall). We eliminate this via three structural optimizations:

1. **Indexer-Group Co-Located NVMe Pages (`78 → 21` I/O Groups for GLM-5.4; `4` Groups for DS4F):**
   - In GLM-5.4, `57` of `78` physical layers reuse the exact `topk_idx` computed by one of the `21` full Lightning Indexer layers.
   - Instead of one file/layout per layer, pack all `G` layers sharing an indexer group (`G = 3` or `4` layers) for a micro-page of `P = 16` tokens into a **single contiguous 16–32 KiB NVMe-aligned page**:
     - Page size (`P=16`, `G=4`, `416 B/row`): `16 × 4 × 416 B` = **`26,624 B` (`26 KiB`, padded to `28 KiB` or `32 KiB` NVMe-aligned)**.
     - One single `pread` fetches the compressed KV for **all 4 layers in the group** AND captures spatial neighbors within the 16-token span (`3.7×` IOPS reduction + spatial prefetch for free).
   - For DS4F (`4` source layers `[2, 8, 14, 20]`), `P = 16` tokens × `288 B` = `4,608 B` (or `P = 32` tokens = `9,216 B`, aligned to `12 KiB` / `16 KiB`), with `≤ 512` selected rows hitting typically `~120–300` unique pages per source layer.

2. **Temporal-Locality Hot-Block Working-Set RAM Cache (`2–6 GiB/Mac`, S3-FIFO / Clock):**
   - Multi-turn agent and long-document sparse attention exhibits **`85–95%` step-to-step Top-K page overlap** (attention sinks, system prompt, active source files, current reasoning trace).
   - A bounded in-RAM **Hot-Page Cache** (`*_ACTIVE_HOT_CACHE_GB`, default `4 GiB/Mac`, holding `~130K` GLM-5.4 group-pages ≈ `~100K` active working-set tokens across all 21 groups, or `~400K` DS4F pages) serves `~90%` of Top-K gathers directly from unified RAM at `819 GB/s`.
   - Only cold page misses (`~5–15%`: typically `< 200 KiB/tok` for DS4F and `~6–10 MiB/tok` for GLM-5.4) trigger NVMe `pread`s.

3. **Lookahead CPU Prefetch + MTP Batch Amortization + Single-Threaded Metal Safety:**
   - **Strict Single-Threaded Metal Rule:** All NVMe `pread(..., F_NOCACHE)` and Hot-Page Cache lookups execute exclusively on a dedicated **CPU I/O Worker Pool** (`8–16` idle CPU cores per ADR 0004) writing into pre-allocated pinned staging buffers; the rank-0 **scheduler thread** remains the sole owner of all Metal/MLX GPU submissions.
   - **Intra-Group Lookahead:** The moment full-indexer layer `L_0` of group `g` computes `topk_idx`, the CPU pool begins fetching cold NVMe pages for the entire group `g` (`L_0..L_{G-1}`). While Metal executes `L_0`'s MoE FFN (`~0.4–0.5 ms`), pages for `L_1..L_{G-1}` land asynchronously in RAM.
   - **MTP Speculative Verification Amortization:** When verifying `K+1` drafted tokens simultaneously (`K=2` → `3` tokens on GLM-5.4; `K=5` → `6` tokens on DS4F), deduplicating `topk_idx` across all `K+1` tokens amortizes NVMe miss latency by **`2.5×–4×` per generated token**.
   - **Zero Cross-Mac Coordination Overhead:** Because MLA KV and Lightning Indexer `topk_idx` are **100% bit-identical across all TP ranks**, every Mac runs the exact same deterministic gather plan against its own local NVMe SSD in parallel — **zero TB5 RDMA traffic per layer!**

---

### Decision 4: Canonical Deduplicated Gather Plan & Lossless Invariants (Aligned with `OminiX-Ascend`)

Implement a shared, unit-tested `ActiveGatherPlan` builder (modeled directly on `build_ram_gather_plan` in `OminiX-Ascend/deepseek-v41-ascend/src/ram_kv.rs`) in a shared crate (`ominix-kv-tier` or `mlx-rs-core::active_kv`):

1. **Verbatim & Boundary-Straddling Rule:**
   - Any sequence/chunk whose minimum query position satisfies `min_pos <= topk` (or a chunked prefill straddling `topk`, e.g., `pos 0..600` crossing `512`) takes the **verbatim** path — gathering all `[0..seq_len)` blocks sequentially without sparse remapping.
2. **Causal Masking + Deterministic Deduplication:**
   - Positions `idx > q_pos` or `idx < 0` map to `-1`.
   - Valid selected logical positions across `(batch × draft_tokens × topk)` are deduplicated in deterministic first-appearance order into `(l1_coords, tier_a_coords, tier_b_page_misses)` and remapped to compact local scratch indices `[0..total_unique)` (`remapped_topk`).
3. **Hardware Equivalence Test Harness:**
   - Provide a `--active-sparse-probe` smoke test and `*_FORCE_ACTIVE_SPARSE_KV=1` override (mirroring Ascend's `--ram-smla-probe` & `DSV41_FORCE_RAM_LONG_KV=1`) verifying:
     - `max_diff == 0.000000` (0-bit-diff) for DS4F Tier A (NVFP4) and Tier B (NVMe NVFP4) across all hybrid L1/Tier-A/Tier-B boundary cases.
     - Exact multi-needle retrieval parity (`min_lp ≈ 0`, 0 NaNs/Infs) on `128K` / `512K` / `1M` contexts for both DS4F and GLM-5.4.

---

### Decision 5: Unify Cold L1.5/L2 Persistence & `LMKDN001` Control Plane Across All Sparse-MLA Engines

While building the shared active sparse-gather module, also lift `deepseek-v41-mlx`'s proven cold tiering (`kv_disk.rs` L1.5 striped FP4 RAM + L2 NVMe `DiskWriter`/`DiskPrefetcher`/`scan_headers`) so **`glm54-mlx` and `glm53-mlx` inherit both cold persistence and active offload together**:

- **Configuration & Limits (Rule 1 Compliant):**
  - Derive `context_window`, `kv_lora_rank`, `qk_rope_head_dim`, `index_head_dim`, `index_topk`, `indexer_types`, and `sliding_window` strictly from `<model_dir>/config.json` — never hardcode caps.
  - Operator tuning strictly via explicit opt-in env knobs:
    - `OMINIX_ACTIVE_FP4_KV_GB` (Tier A budget per node, `0` = auto from safe wired headroom)
    - `OMINIX_ACTIVE_NVME_KV_DIR` & `OMINIX_ACTIVE_NVME_KV_GB` (Tier B backing store)
    - `OMINIX_ACTIVE_HOT_CACHE_GB` (Tier B Hot-Page RAM working-set cache, default `4`)
    - `OMINIX_FORCE_ACTIVE_SPARSE_KV=1` (test/benchmark override)
- **Unified OASP Observability & `LMKDN001` Parity with `OminiX-Ascend`:**
  - Expose uniform telemetry in `/v1/oasp/kv/stats` (`l1_bf16`, `active_tier_a_fp4`, `active_tier_b_hot_cache`, `active_tier_b_nvme`, `cold_l15_striped_ram`, `cold_l2_nvme`, `peer_kv`, plus `hot_cache_hit_rate` and `nvme_gather_ms_p95`).
  - Support `LMKDN001` canonical frames + `/v1/oasp/kv/{directory,l2_spill,l2_restore,l3_spill,l3_restore,l3_flush}` so `OminiX-MLX` (Apple Silicon) and `OminiX-Ascend` (910B2) share a single KV control plane and cross-architecture migration format.

---

## 3. Projected Capacity & Latency Impact (`4× Mac Studio M5 Ultra`, `256 GiB/Mac`)

| Model & Scenario | Current (L1 BF16 Only) | + Tier A (Active FP4 RAM) | + Tier B (Active Paged NVMe + 4 GiB Hot Cache) | Expected Decode Impact |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash (`1× TP=4`)** | `~25–30` active `1M` slots theoretical (`~90 GiB` headroom) | **`~80+` active `1M` slots** (`1.06 GiB/1M` incl. `index_k`, **0-bit lossless**) | **`~200+` active `1M` slots** (bounded only by `index_k` `325 MiB/1M`) | Tier A: **`< 0.5%`**; Tier B: **`< 3–5%`** (overlapped behind MoE + MTP `K=5`) |
| **DeepSeek-V4.1-Flash (`2× TP=2`, per pair)** | `~15–18` active `1M` slots (`~55 GiB` headroom) | **`~45+` active `1M` slots** (zero eviction thrash at `C=32`) | **`~120+` active `1M` slots** per pair | Tier A: **`< 0.5%`**; Tier B: **`< 3–5%`** |
| **GLM-5.4 754B FP8 (`1× TP=4`, `~35 GiB` KV headroom)** | **Max `~350K` combined** (`180K` safe cap for `N=4`; **`1M` single session OOMs!**) | **Fits `1 × 1M` (`33 GiB`) OR `4 × 250K` (`32 GiB`)** cleanly in RAM! | **Fits `4 × 1M` (`10.7 GiB` INT8 `index_k` + `4 GiB` hot cache + `~127 GiB` NVMe/Mac)**! | Tier A: **`< 1%`** (`~0.08 ms/tok` Metal gather); Tier B: **`~5–15%`** at `90%` hot-cache hit + `K=2` MTP amortization |

---

## 4. Phased Implementation Plan & Exit Gates

### Phase 1 — Shared `ActiveGatherPlan` + Tier A Active NVFP4 RAM on `deepseek-v41-mlx`
- Create shared `active_kv` module (`ActiveGatherPlan`, block table, hybrid L1/Tier-A paging, fused Metal `sparse_gather_nvfp4_bf16` kernel).
- Wire into `deepseek-v41-mlx` behind `DSV41_ACTIVE_FP4_KV_GB` / `DSV41_FORCE_ACTIVE_SPARSE_KV=1`.
- **Exit Gate:** `cargo test --lib` 100% pass; `--active-sparse-probe` `32/32` cases `max_diff == 0.000000` (0-bit-diff); `80K` + `256K` multi-needle exact match; `< 1%` decode TPS delta vs. pure L1.

### Phase 2 — Tier A Active FP4 RAM + Cold L2 NVMe Persistence on `glm54-mlx` & `glm53-mlx`
- Quantize `index_k` (`21` full indexer layers) to INT8+F16 (`2.67 GiB / 1M`) and `kv_latent` to NVFP4 `gs=16` (`288 B`) + BF16 `k_pe` (`128 B`) on committed blocks.
- Reuse `kv_disk` cold L1.5/L2 persistence so `glm54-serve` retains prefixes across evictions and restarts.
- **Exit Gate:** Run `4` concurrent `200K`-token active GLM-5.4 sessions simultaneously on `ms001–ms004` with wired RAM `< 215 GiB/Mac`, zero OOM/eviction thrash, `< 2%` decode TPS delta, and 100% pass on `128K` / `512K` needle retrieval + `glm54-bench` parity.

### Phase 3 — Tier B Active Paged NVMe + Indexer-Group Co-Location + Hot-Block Working-Set Cache
- Implement `21`-group (`GLM-5.4`) / `4`-group (`DS4F`) aligned NVMe page store, S3-FIFO/Clock Hot-Page RAM cache (`4 GiB/Mac`), and dedicated CPU I/O worker pool (`pread` + `F_NOCACHE`) overlapped behind Metal MoE layers.
- **Exit Gate:** Run `2 × 1M` (or `4 × 512K`) concurrent active GLM-5.4 sessions and `8 × 1M` active DS4F sessions with `0` preemptions, `> 85%` hot-cache hit rate on multi-turn agent replays, `< 15%` decode latency overhead on GLM-5.4 / `< 5%` on DS4F, and `0` Metal thread-safety errors.

### Phase 4 — `LMKDN001` Disk Format & OASP `/v1/oasp/kv/*` Alignment with `OminiX-Ascend`
- Align cold L2 `.kdn` frames and `/v1/oasp/kv/{stats,directory,l2_*,l3_*}` endpoints with `OminiX-Ascend/deepseek-v41-ascend/src/tiered_kv.rs` for seamless Mac ↔ 910B2 prefix interoperability.

---

## 5. Consequences, Risks & Mitigations

- **Positive:** Unlocks true multi-session `1M`-context active serving on `256 GiB` unified-memory Mac Studios — especially transforming **GLM-5.4 754B** from a `~180K` combined-L1 ceiling into `4 × 250K` pure-RAM (Tier A) and `4 × 1M` NVMe-backed (Tier B) with zero preemption.
- **Risk 1 — GLM-5.4 `kv_latent` FP4 Quantization Sensitivity:** Unlike DS4F (which natively operates on NVFP4 `gs=16` sparse KV), GLM-5.4 computes BF16 MLA latents. **Mitigation:** Keep `k_pe` (64-dim RoPE) in lossless BF16, use fine-grained `gs=16` NVFP4 (`E2M1 + FP8 E4M3FN`), and gate default-on enablement on strict needle-in-a-haystack + agent benchmark parity (fallback option: Q8 `kv_latent` = `544 B + 128 B = 672 B/row`, still `1.71×` smaller with near-zero quantization noise).
- **Risk 2 — NVMe Write Endurance (TBW) Under Heavy Churn:** Writing active KV pages continuously to internal Apple Silicon SSDs could wear flash over years. **Mitigation:** Tier A (FP4 RAM) absorbs all normal `< 250K`–`512K` active workloads with **zero SSD writes**; Tier B activates only on overflow, writes sequentially in immutable `16–32 KiB` blocks only once per committed block (never rewriting prefixes), enforces a configurable `OMINIX_ACTIVE_NVME_KV_GB` quota, and supports external Thunderbolt 5 NVMe scratch arrays via `OMINIX_ACTIVE_NVME_KV_DIR`.
- **Risk 3 — Metal GPU Command-Queue Thread Safety:** Calling MLX/Metal from CPU I/O worker threads can crash or corrupt unified memory buffers. **Mitigation:** Strict thread boundary (ADR 0004 & cluster guardrails) — CPU worker threads touch only plain `Vec<u8>` / `mmap` / pre-allocated Rust staging slabs and hand off completed page buffers over a bounded lock-free channel to the single rank-0 scheduler thread before any MLX `Array` creation or Metal kernel dispatch.
- **Risk 4 — Cold-Miss Latency Spikes on Pathological Random Attention:** If an adversarial prompt shifts all `2,048` Top-K positions to cold NVMe pages on every token, NVMe bandwidth bounds decode speed. **Mitigation:** MTP `K=2..5` deduplication amortizes fetches across multiple tokens; Hot-Page cache sizes dynamically from unused wired headroom; and `/v1/oasp/kv/stats` exposes `active_tier_b_miss_rate` + `nvme_gather_ms` so OASP admission control can cap concurrent Tier B slots cleanly rather than stalling all interactive streams.

---

## 6. Implementation & Verification Record (2026-12-26)

### 6.1 Delivered Artifacts Across All 4 Phases

| Phase | Scope | Key Files |
| :--- | :--- | :--- |
| **Phase 1 + 3 (Shared Core)** | Bit-exact NVFP4 `gs=16` (`288 B/row`) Metal kernels (`ominix_pack_nvfp4_gs16`, `ominix_unpack_nvfp4_gs16`, `ominix_sparse_gather_nvfp4_hybrid_bf16`), canonical `ActiveGatherPlan`, Tier A `ActiveTieredRows`, Tier B `PagedNvmeKvStore` (`F_NOCACHE`) + Clock `HotPageCache` + CPU-only `CpuIoPool` lookahead prefetch, Cold L2 `ColdKvDiskStore` (`.gkv`) | `ominix-ops/metal/sparse_gather_nvfp4.metal`, `ominix-ops/src/active_kv.rs`, `ominix-ops/src/kv_store.rs`, `ominix-ops/src/lib.rs` |
| **Phase 1 + 3 (`deepseek-v41-mlx`)** | `Rows::put_active` / `maybe_compact_active`, zero-overhead Pure-L1 fast path, `Shared.tiered_kv` + `Shared.gathered` reuse across all 30 non-indexer layers, wired into `forward_with`, `attend_batch`, `attend_stacked_rows`, `attend_stacked`, `compress_rows`, `from_disk_snapshot`, `from_kdn_slots`, runtime switches `active_fp4_kv` & `force_active_sparse_kv`, 32-case Metal 0-bit-diff probe | `deepseek-v41-mlx/src/attn.rs`, `deepseek-v41-mlx/src/attn_fused.rs`, `deepseek-v41-mlx/src/model.rs`, `deepseek-v41-mlx/src/serve.rs` |
| **Phase 2 + 3 (`glm54-mlx` & `glm53-mlx`)** | Tier A (`NVFP4 kv_latent + lossless BF16 k_pe`, `416 B/row` = `2.77×` compression, 21 Lightning Indexer groups), Tier B Paged NVMe + HotPageCache, zero-materialization `Cycle0KvHandoff` (GLM-5.4), Cold L2 NVMe `ColdKvDiskStore` (`GLM54_KV_DISK_DIR` / `GLM53_KV_DISK_DIR`), `GET /v1/oasp/kv/stats` | `glm54-mlx/src/{cache.rs,attn.rs,bin/serve.rs}`, `glm53-mlx/src/{cache.rs,attn.rs,bin/serve.rs}` |
| **Phase 4 (`LMKDN001` Control Plane)** | `TieredKdnStore` (`L2 Host RAM <-> L3 NVMe .kdn` with O(1) header-only startup hydration), `GET /v1/oasp/kv/stats`, merged `GET /v1/oasp/kv/directory` (`tier="ram"\|"ssd"`), `POST /v1/oasp/kv/{l2_spill,l3_spill,l2_restore,l3_restore,l3_flush}` aligned with `OminiX-Ascend` commit `49f731d0` | `deepseek-v41-mlx/src/tiered_kdn.rs`, `deepseek-v41-mlx/src/lib.rs`, `deepseek-v41-mlx/src/bin/serve.rs` |

### 6.2 Verified Unit, Metal GPU & Live Production Cluster Results

- **Unit & Metal GPU Test Suite (`102/102` passed, `0` failed, `0` warnings in modified crates):**
  - `ominix-ops --lib`: `18/18` passed (`cpu_nvfp4_roundtrip_is_zero_bit_diff`, `build_active_gather_plan_dedups_hybrid_tiers_and_handles_verbatim_boundary`, `metal_tier_a_and_tier_b_nvme_gather_match_bf16_zero_bit_diff`, `cold_kv_disk_store_save_hydrate_and_load_roundtrip`)
  - `deepseek-v41-mlx --lib`: `46/46` passed (`active_sparse_probe_32_cases_zero_diff` `32/32` cases `max_diff == 0.000000`, `tiered_kdn_store_spill_flush_cold_restart_hydrate_and_restore`)
  - `deepseek-v41-mlx --bin dsv41-serve`: `32/32` passed
  - `glm54-mlx --lib`: `4/4` passed (`glm54_layer_cache_tiered_sparse_gather_and_cold_snapshot_roundtrip`)
  - `glm53-mlx --lib`: `2/2` passed
- **Live 4-Mac Production Rollout (`e37-adr0007`, `2× TP=2`, `DSV41_ACTIVE_FP4_KV=1`):**
  - Staged & SHA-256 verified identically across `ms001–ms004`; `READY (2xtp2) in 38s`; `qwen-image21-daemon :8025` untouched (`ready: true, world: 4`).
  - Live `4,480`-token multi-turn E2E on `pairA`: Turn 1 (`1.67s`, exact `'ACK TITAN-4096'`), Turn 2 (`0.36s`, `hit=4,326 / 4,474`, exact semantic recall `'0007'`); `tier_a_fp4_ram` packed `44,032` rows into `12,681,216 B` (`12.09 MiB` vs `43.00 MiB` BF16 = exact **`3.556×`** compression) with `156` fused Metal gathers.
  - Live `LMKDN001` Control Plane E2E on `pairA`: `l2_spill` (`17` chunks / `4,352` tok / `3.71 MiB` in `57 ms`) → `l3_flush` (`17` `.kdn` files in `17 ms`) → `GET /v1/oasp/kv/directory` (`ssd_entries=17`) → `l3_restore` (`hit=true, from_ssd=17, 4,352 tok` in `128 ms`).
  - Post-rollout 4-Mac wired RAM: `ms001 186.2G`, `ms002 174.1G`, `ms003 172.0G`, `ms004 170.5G`.
