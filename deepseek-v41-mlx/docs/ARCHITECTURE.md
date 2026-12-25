# OminiX DS4F Cluster — Architecture & Scaling Guide

> **Language:** **English** | [中文](ARCHITECTURE.zh-CN.md)
> **Related ADRs:** [ADR 0001: Dynamic RDMA Networking](adr/0001-rdma-dynamic-networking.md) | [ADR 0002: Agent–Engine Session & Co-Scheduling Protocol](adr/0002-agent-engine-session-protocol.md) | [ADR 0003: Open Agentic Session Protocol (`OASP/1.0`)](adr/0003-open-agentic-session-protocol.md)

This document records the measured performance bottlenecks, KV cache tiering architecture, cluster topology trade-offs (`1× TP4` vs `2× TP2` vs `4× TP1` vs Pipeline Parallelism), Thunderbolt 5 port allocation, anti-watchdog memory engineering, and multi-model sizing guidance (DeepSeek-V4.1-Flash and GLM-5.3 family) for Apple Silicon Mac Studio clusters.

---

## 1. System Overview & 3-Tier Cluster-Striped KV Cache (`e24` / `e24b`)

### Hardware Baseline
- **Cluster:** 4× Mac Studio M5 Ultra (`256 GB` unified memory, 80 GPU cores, `819 GB/s` memory bandwidth, `2.0 TB` internal NVMe SSD, 6× Thunderbolt 5 `80 Gbps` ports each).
- **Model:** `DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp` — **native official mixed precision** (not a lossy re-quant):
  - `557.2B` routed experts in native `MXFP4` (`275.7 GiB`, 384 experts, `top_k = 6`, 40 layers)
  - `6.0B` attention/shared projections in native `MXFP8` (`5.7 GiB`)
  - `3.5B` norms/embeddings/lm_head in `BF16`/`FP32` (`6.5 GiB`)
  - `14.2B` DSpark 3-stage speculative MTP head (`7.5 GiB`)
  - `196.6B` Engram N-gram tables in native `MXFP8` (`188.8 GiB`, located at Layers `1` and `14`)
  - **Total:** `763.2B` logical parameters (`476.8 GiB` on disk; `288 GiB` trunk+MTP + `188.8 GiB` Engram).

### 3-Tier 4× Cluster-Striped KV Cache Pool (`e24`)
Because DeepSeek-V4.1-Flash's compressed MLA + sparse-pooled KV costs only `~3.4–3.8 KB/token` (`86×` smaller than dense GQA models) and is **100% bit-identical across all TP4 ranks** (verified via SHA-256 across `ms001`–`ms004`), `e24` eliminates 4× duplicate KV storage by striping both parked RAM and persistent NVMe 4-ways over Thunderbolt 5 JACCL `all_gather`:

```
Incoming Prompt (prefix hash = 128-bit SHA-256)
  │
  ├─► L1 Hot GPU/Unified RAM (14M tok/group, 0 ms hit)
  │     └─ on eviction (Op::DemoteRam, 1.3–3.8 ms, frees 75% RAM immediately) ─┐
  ├─► L1.5 4× Cluster-Striped Parked Host RAM (kv_ram_stripe=1) ◄─────────────┘
  │     • 32 GB/Mac -> 128 GB unique cluster RAM (~36M extra tok; ~50M total RAM tok)
  │     • Restore via Op::PromoteRam TB5 JACCL all_gather: 11.7–13.6 ms (15.9–18.2 GB/s), 0 SSD I/O
  │     • Lockstep true-LRU + superseded-ancestor-first eviction (Op::EvictStripedRam)
  │
  └─► L2 4× Cluster-Striped Persistent NVMe SSD (kv_disk_striped=1, v2 .kv format)
        • 512 GB/Mac -> 2.0 TB unique cluster KV (~580–600M tok ≈ ~8,000 × 73K sessions), 4× less SSD wear
        • Parallel 1/4 local NVMe read + single-shot TB5 all_gather (up to 128 MiB/rank ≈ 160K tok):
          16.0–35.3 ms cold F_NOCACHE restore (7.5–13.4 GB/s) — up to 2.2× FASTER than local single-NVMe!
        • Async background prefetch (Op::PrefetchDisk) hides cold reads behind active decode (9.6–21.6 ms)
        • Cluster-synchronized true-LRU + touch-on-hit + superseded-first eviction (Op::EvictDisk, 0 orphans)
```

- **Verified Bit-Exactness:** Both L2 4× striped SSD (`v2 → TB5 all_gather → v1`) and L1.5 4× striped RAM (`DemoteRam → TB5 PromoteRam`) passed **0-bit-error SHA-256 roundtrip verification across `213,591,808` bytes (`1.71 billion bits`)**.

---

## 2. Bottleneck & Choking-Point Investigation (`e23` AgentX 240 s Telemetry)

Full wall-time accounting of the `245 s` official AgentX 16-lane window (`240.31 tok/s`, `3.74` avg concurrency):

| Time Bucket | Wall Time | Share | Measured Breakdown |
|---|---:|---:|---|
| **1. Batched Group Decode (`4.07` avg sess, `10.86/16` rows)** | `174.7 s` | **`71.3%`** | `30.12 ms/round`: verify/issue `25.38 ms` (84%) + draft `2.37 ms` (8%) + sample `1.60 ms` (5%) + commit/emit `0.12 ms` |
| **2. Admissions / Prefill (halts ALL active decoders on TP4)** | `39.64 s` | **`16.2%`** | `20` cold/long admits (`≥4K` tok) = `24.35 s`; `60` warm follow-ups (`<4K` tok) = `15.29 s` |
| **3. Lone 1-Stream Decode (`1,400` steps)** | `27.8 s` | **`11.3%`** | `19.83 ms/step` |
| **4. Idle / Client Wait Gaps** | `~2.9 s` | **`1.2%`** | Client think/tool turnaround |

Inside the `25.38 ms` verify step on `1× TP4`:
1. **Routed MoE FP4 weights (`~13–15 ms`, ~55%):** Already near M5 Ultra's physical DRAM/SLC bandwidth ceiling (`~0.94 TB/s` effective).
2. **80× synchronous JACCL `all_sum` barriers (`~3.5–5.5 ms`, ~15–20%):** `2/layer × 40 layers` GPU→CPU→RDMA→CPU→GPU pipeline splits (2-phase scatter-gather above `32 KiB` per wire on TP4).
3. **Dense projections + sparse attention + shared expert (`~4–5 ms`):** Already heavily NAX-optimized in `e21`–`e23`.
4. **Sequential DSpark draft (`2.37 ms`) + sample (`1.60 ms`):** `3.97 ms/round` (~13.2% of decode round).

### Highest-ROI Optimization Ranking
1. **Data-Parallel `2× TP2` for high concurrency (`≥6` in-flight requests):** Eliminates global prefill stalls, doubles DSpark drafting slots (`6 → 12`), and halves JACCL RDMA overhead → **measured `+16.9%` AgentX `C=32` (`251.8 tok/s`) and `+48.8%` at 12 streams (`416.3 tok/s`)**.
2. **Intra-step software pipelining on `1× TP4`:** Selective 3rd draft to utilize the `5.14` idle verify slots/round (`10.86/16`), overlapping `sample` + binary control framing with GPU commit (`+6%` to `+12%` ceiling without hurting single-user latency).
3. **Batching warm `<4K` admissions (`15.29 s` = `6.2%` of AgentX):** Reduces tail ITL during bursts.
4. **Macro-pipelining (Prefill–Decode Disaggregation on 8+ Macs):** One-sided TB5 `RDMA_READ` KV handoff (ADR Phase 3) instead of layer-wise PP.

---

## 3. Why Layer-Wise Pipeline Parallelism (`PP4` / `PP2×TP2`) Loses Here

Splitting DeepSeek-V4.1-Flash's 40 layers sequentially across 4 Macs (`10` layers/Mac) is strictly inferior to `1× TP4` (low concurrency) and `2× TP2` (high concurrency) for 5 structural reasons:

1. **Cross-layer shared KV breaks clean 4-way cuts:** `kv_source_layer_ids = [2, 8, 14, 20]` — **layers 20–39 (half the model) share Layer 20's sparse KV cache**. Splitting `L20..29` and `L30..39` forces duplicating or shipping Layer 20's entire KV across stages.
2. **Asymmetric Engram placement (`202.8 GB` at Layers `1` & `14` only):** `engram_layer_ids = [1, 14]` (`~101 GB` each) would overload Stage 0 & Stage 1 RAM unless kept 4-way sharded over RDMA anyway.
3. **Severe pipeline bubbles at realistic concurrency:** AgentX `C=16` averages only `3.51` active decode streams (1–3 streams ~45% of the time), leaving **25%–75% of the cluster idle** in PP bubbles (whereas TP4 uses 100% of all 4 Macs even at 1 stream).
4. **Destroys dense-weight and MoE expert batch amortization:** Splitting 4 streams into 4× 1-stream microbatches reads attention/shared/head weights 4× more often and forfeits `26–34%` cross-stream MoE expert deduplication (**+20–25% more DRAM traffic**).
5. **DSpark speculative loop + prefill stalls:** DSpark consumes layers `37–39` on the last stage to propose drafts verified at Layer `0` on the first stage (adding full pipeline round-trip latency), and a single long prefill stalls the entire pipeline behind it.

*Hybrid `PP2 × TP2` cut at Layer 20 avoids the KV split, but Stage 1 still carries both Engram tables (`202.8 GB`), still suffers bubbles at 1–3 streams, and is strictly dominated by Data-Parallel `2× TP2`.*

---

## 4. Parallelism Scaling: `1× TP4` vs `2× TP2` vs `4× TP1`

### Why `2× TP2` Beats `1× TP4` at High Concurrency (`≥6` In-Flight Requests)
1. **2× DSpark drafting & slot capacity:** `12` simultaneously drafted streams (`32` verify rows/step) and `16` slots vs `6` drafted (`16` rows) and `8` slots on `1× TP4`.
2. **Half the RDMA barrier tax:** 1-phase 2-Mac direct TB5 `all_sum` vs 4-Mac 2-phase scatter-gather across 80 barriers/step.
3. **Zero global prefill freezes:** Pair B decodes uninterrupted while Pair A prefills.
4. **Sparse MoE sweet spot:** Splitting 12 streams into `6 + 6` avoids `384`-expert batch saturation (`208 tok/s × 2 = 416.3 tok/s` vs `279.8 tok/s` on `1× TP4`).
5. **2× wider Metal shards per launch:** Higher occupancy across M5 Ultra's 80 GPU cores (`1152` vs `576` MoE width, `32` vs `16` heads, `64K` vs `32K` vocab).

### Concurrency Mapping (In-Flight Requests vs. Real Workloads)
The crossover is determined by **simultaneously in-flight requests**, not idle/logged-in users:

| Real-World Workload | Typical In-Flight Requests | Recommended Config (4× 256 GB Macs) | Recommended Config (4× 512 GB Macs) |
|---|---:|---|---|
| **Solo interactive coding / 1–4 sub-agents** | `1–4` | **`1× TP4`** (`107–185 tok/s` solo, `7.5 s` cold 73K) | **`1× TP4`** (fastest solo & cold TTFT) |
| **AgentX `C=16` (16 coding agent lanes)** | `~3.7` avg | **`1× TP4`** (`240.3 tok/s`, `66.8 tok/s/req`) | **`1× TP4`** or **`2× TP2`** |
| **Heavy multi-subagent coding / 20–40 page PPTX swarm (`10–12` parallel sub-agents) or AgentX `C=32`** | `6–12` | **`2× TP2`** (`251.8` AgentX `C=32`, **`416.3 tok/s`** @ 12s, `11×` lower p90 TTFT) | **`2× TP2`** (balanced) or **`4× TP1`** (max throughput) |
| **16–32+ simultaneous sub-agents / multi-tenant API (60–200 human chat users)** | `12–32+` | **`2× TP2`** (cap orchestrator at `10–12` active) | **`4× TP1`** (**`~550–640 tok/s` est.**, `0` TP RDMA barriers, `24` drafted / `32` total slots; TB5 freed for `~15 ms` one-sided RDMA KV migration & 4× sharded in-RAM Engram!) |

### Recommended `2× TP2` Production Config for Multi-Subagent Swarms (256 GB Macs)
- **Orchestrator concurrency cap:** `10–12` concurrent sub-agents (`5–6` per pair), passing a unique `X-Session-Id` per sub-agent.
- **Engine (`e24b`):** `DSV41_WIRED=fit`, `DSV41_MLX_MEM_LIMIT_GB=205`, `DSV41_MLX_CACHE_LIMIT_GB=8`, `DSV41_CACHE_TOKENS=6500000`, `DSV41_KV_DISK=1`, `DSV41_KV_DISK_STRIPED=1`, `DSV41_KV_RAM_STRIPE=0`, `DSV41_ENGRAM_READER=store:32:8192`.
- **Gateway (`gateway.py`):** `GW_MIRROR=0`, `GW_COST_ROUTING=1`, `GW_SIBLING_PENALTY=3` (measured `51.2% / 48.8%` Pair A/B balance, `95.7%` cache hit).

---

## 5. Multi-Model Sizing Matrix (256 GB vs. 512 GB Mac Studios)

**Rule of thumb:** Choose the **smallest TP degree (`TP1` → `TP2` → `TP4`)** where `resident_weights_per_Mac ≤ 65–70%` of RAM (`≤ 165–175 GiB` on 256 GB; `≤ 340–360 GiB` on 512 GB), then replicate across remaining Macs for high concurrency.

| Model & Precision | Total Weights | 4× 256 GB Macs | 4× 512 GB Macs |
|---|---:|---|---|
| **DeepSeek-V4.1-Flash** (`763B` total, native `oQ4e` MXFP4/MXFP8 + `189 GiB` Engram) | `288 GiB` trunk + `189 GiB` Engram | `1× TP4` (`~122 GiB` w/ full RAM Engram) · **`2× TP2`** (`149 GiB` + SSD Engram LRU) | `1× TP4` · `2× TP2` (w/ full RAM Engram!) · **`4× TP1`** (`288 GiB` + `64 GiB` Engram LRU + `~110 GiB` KV/Mac, **`~550–640 tok/s`**) |
| **GLM-5.3 Flagship** (`744–753B` / `40B` active, `~80` layers, `256` experts Top-8) — **4-bit / MXFP4** | `~390–430 GB` | **`1× TP4` only** (`~105 GB/Mac`; `2× TP2` at `~210 GB/Mac` is too tight for KV/prefill) | **`2× TP2`** (`~205 GB/Mac`, `~260 GB` free!) or **`4× TP1`** (`~400 GB/Mac`, tight KV) |
| **GLM-5.3 Flagship** (`744B`) — **FP8 / 8-bit** | `~780–810 GB` | **`1× TP4` only** (`~200 GB/Mac`, relies on striped L2 SSD KV) | **`1× TP4`** (`~200 GB/Mac`, huge KV RAM) |
| **GLM-5.3-Flash** (`320B` / `18B` active, `288` experts, hybrid sparse-linear) — **FP8** | `~328 GB` | **`2× TP2`** (`~164 GB/Mac`, `~55 GB` KV free, no Engram!) | **`4× TP1`** (`~328 GB/Mac`, `~140 GB` KV free!) or `2× TP2` |
| **GLM-5.3-Flash** (`320B`) — **4-bit / MXFP4** | `~175 GB` | **`2× TP2`** (`~90 GB/Mac`) or **`4× TP1`** (`~175 GB/Mac`, `0` RDMA!) | **`4× TP1`** (`~175 GB/Mac`, `~290 GB` KV free!) |

---

## 6. Thunderbolt 5 6-Port Allocation ("3 + 2 + 1" vs. Dual Full-Mesh)

Each Mac Studio M5 Ultra has **6× TB5 ports** (`80 Gbps` symmetric / `~6–8 GB/s` usable per port):
- **Why Dual Full-Mesh (6 RDMA ports, 0 storage) is rejected for 4 Macs today:**
  - TP4 decode `all_sum` (`8 KB/row`, `~384 KB` at 48 rows → `~40 µs` wire time) is **latency-bound, not bandwidth-bound**; isolated tests showed **0% serving gain** from dual-link JACCL on 64K reads (`7.48 vs 7.45 s`) and decode, and stock JACCL maps 1 RDMA device per peer pair.
- **Recommended "3 + 2 + 1" Hybrid Wiring:**
  - **3 TB5 ports → Single Full-Mesh RDMA:** Already hits `18.2 GB/s` L1.5 RAM and `13.4 GB/s` L2 SSD `all_gather`.
  - **1–2 TB5 ports → External NVMe Storage (up to `64 TB/Mac`):** Turns `e24` 4× striped L2 KV from `2.0 TB` internal (`~600M` tok) into **`256 TB` unique cluster KV (`~75 Billion` tokens / `~1M` × 73K sessions)** while offloading KV write wear from soldered internal Apple NAND onto hot-swappable M.2 SSDs (`~11–12 GB/s` across 2 striped ports).
  - **1–2 TB5 ports → Reserved for Horizontal Expansion:** Bridges a 2nd 4-Mac cluster (8-Mac multi-group fabric) or a dedicated out-of-band KV RDMA plane (ADR Phase 3).

---

## 7. Anti-Watchdog Wired Memory Safety Architecture (`e24b`)

On Apple Silicon unified memory, if unreclaimable Metal wired pages approach 100% of physical RAM (`free = 0`), macOS `watchdogd` cannot check in for 93 s and triggers a hard kernel panic reboot. `e24b` prevents this permanently across three layers:

1. **OS Kernel Guardrails (macOS `sysctl` on all 4 Macs):**
   - Keep `iogpu.disable_wired_collector=0` (never leave disabled when running `>180 GiB` layouts).
   - Cap total GPU wired RAM across all processes: `sudo sysctl iogpu.wired_limit_mb=221184` (`216 GiB` on 256 GB Macs, guaranteeing `≥40 GiB` for macOS + `watchdogd`).
2. **Engine Hard Guards (`e24b`):**
   - **Exclusive non-blocking `flock`** (`/tmp/dsv41-serve.lock`, `src/bin/serve.rs`): Prevents two `dsv41-serve` instances from ever double-loading on the same Mac (`< 1 ms` fail-closed exit).
   - **Per-layer `release_stock_gate_up()` + periodic `mlx_clear_cache()`** (`src/model.rs`): Releases duplicate stock `w1`/`w3` weights layer-by-layer during `load_sharded`, slashing TP2 load peak by **`96.3 GB/Mac`** (`~222 GiB → 148.9 GiB` wired).
   - **Early `mlx_set_memory_limit` (`DSV41_MLX_MEM_LIMIT_GB`) & capped wired ceiling** (`max_rec - 16 GiB` default, `DSV41_WIRED=fit` on tight layouts): Forces a recoverable OOM exception instead of starving macOS.

---

## 8. Validation & Accuracy Parity

### Measured Official-Reference Tensor Precision (`e24b` vs. Reference Golden Fixtures)

| Component Checked | Reference Fixture | Max `|diff|` | Mean `|diff|` | Exactness Result |
|---|---|---:|---:|---|
| **MoE FFN (L6, row-major & expert-major)** | `ffn_l6.safetensors` | **`0.000e0`** | **`0.000e0`** | `0 / 327,680` differ (**100% bit-exact**) |
| **KV Compressor (L2 ratio=2, L20 ratio=1, single & split)** | `compressor_l2/l20.safetensors` | **`0.000e0`** | **`0.000e0`** | `0 / 4,096` & `0 / 8,704` differ (**100% bit-exact**) |
| **Engram Lookup (L1 & L14)** | `engram_l1/l14.safetensors` | **`0.000e0`** | **`0.000e0`** | `144/144` row IDs & `0 / 122,880` stream differ (**100% bit-exact**) |
| **Embedding, First Mix & Final Norm (`ends`)** | `ends.safetensors` | **`0.000e0`** | **`0.000e0`** | `0 / 122,880` embed & `0 / 30,720` norm (**100% bit-exact**) |
| **LM Head Logits (`775,680` values)** | `ends.safetensors` | `2.527e-5` | `—` (`|ref| 2.441`) | **`6 / 6` argmax tokens exact** |
| **Attention (L0) & Stored KV Rows** | `attn_l0.safetensors` | `9.766e-4` (KV: **`0.000e0`**) | `1.195e-8` | `0 / 8,192` KV rows & `3 / 81,920` output differ |
| **Window Block (L0)** | `block_l0.safetensors` | `1.562e-2` | `1.096e-5` | `1.5e-5` relative error (`mix max 3.28e-6`) |
| **Sparse Attention (L2/L3 & L20/L21)** | `sparse_l2/l20_exact.safetensors` | `7.8e-3–1.95e-2` | `1.75e-5–2.05e-4` | **`40/40` queries exact top-K slots (`0/800` & `0/1,600` differ)** |
| **4× Striped L1.5 RAM & L2 SSD KV Roundtrip (`213.6 MB`)** | Live 4-Mac SHA-256 | **`0.000e0`** | **`0.000e0`** | **`0` bit errors out of `1,708,734,464` bits** |
| **Live End-to-End Coding & Math Sanity (`http://127.0.0.1:8000`)** | 6 HumanEval-style + 4 GSM8K/AIME-style | — | — | **Coding `6/6` PASS (`0.31–1.02 s`) · Math `4/4` PASS (`0.72–2.01 s`)** |

### Full Public Benchmark Suites
To compare end-to-end scores against DeepSeek's published leaderboard numbers, run standard open harnesses directly against `/v1/chat/completions`: **HumanEval+**, **AIME**, **GPQA Diamond**, **MMLU-Pro**, **LiveCodeBench**, **SWE-bench Verified / DeepSWE v1.1**, and **Terminal-Bench 2.1**.
