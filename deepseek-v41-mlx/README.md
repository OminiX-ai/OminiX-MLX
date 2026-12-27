# OminiX DS4F Cluster

> **Language:** **English** | [中文](README.zh-CN.md)

DeepSeek V4.1 Flash inference on Apple silicon using the Rust MLX bindings,
Metal kernels and JACCL tensor parallelism. The server exposes
OpenAI-compatible completion endpoints.

- **Runtime build & launch guide:** [deepseek-v41-mlx/README.md](deepseek-v41-mlx/README.md)
- **Architecture & Scaling Guide (`1× TP4` vs `2× TP2` vs `4× TP1`, PP analysis, GLM-5.3 / 512 GB sizing, TB5 port plan, anti-watchdog memory guards):** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ([中文](docs/ARCHITECTURE.zh-CN.md))
- **RDMA Dynamic Networking ADR:** [docs/adr/0001-rdma-dynamic-networking.md](docs/adr/0001-rdma-dynamic-networking.md)
- **Agent–Engine Session & Co-Scheduling Protocol ADR:** [docs/adr/0002-agent-engine-session-protocol.md](docs/adr/0002-agent-engine-session-protocol.md)
- **Open Agentic Session Protocol (`OASP/1.0`) ADR:** [docs/adr/0003-open-agentic-session-protocol.md](docs/adr/0003-open-agentic-session-protocol.md)
- **Heterogeneous CPU Utilization on Unified-Memory Clusters ADR:** [docs/adr/0004-heterogeneous-cpu-utilization-on-unified-memory-clusters.md](docs/adr/0004-heterogeneous-cpu-utilization-on-unified-memory-clusters.md)
- **Dynamic Multi-Model Load Scheduling & Elastic Placement ADR:** [docs/adr/0005-dynamic-multimodel-load-scheduling-and-elastic-placement.md](docs/adr/0005-dynamic-multimodel-load-scheduling-and-elastic-placement.md)
- **Unified Cross-Pair RAM + NVMe KV Cache Pool ADR (`2× TP2` / MLA):** [docs/adr/0006-unified-cross-pair-kv-cache-pool.md](docs/adr/0006-unified-cross-pair-kv-cache-pool.md)
- **Active Sparse-Gather Tiered KV Cache ADR (Compressed RAM + Paged NVMe, 1M-Context MLA):** [docs/adr/0007-active-sparse-gather-kv-cache.md](docs/adr/0007-active-sparse-gather-kv-cache.md)

The workspace includes the MLX C bridge used for named distributed groups and
the Rust bindings from OminiX-MLX. Model weights and compiled MLX artifacts
are separate dependencies. The tested cluster uses four M5 Ultra Mac Studios
(`256 GB` unified memory, 80 GPU cores, `2.0 TB` NVMe SSD, 6× Thunderbolt 5 ports each)
running official native-precision `DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp`
(`MXFP4` experts + `MXFP8` projections/Engram + `BF16`/`FP32` norms/embed/head).

---

## Benchmarks (4× Mac Studio M5 Ultra, Thunderbolt 5 JACCL RDMA)

### 1. OminiX (`dsv41-serve`) vs. `mlx-serve` — Official AgentX Benchmarks (240 s Window, Seed `20261124`)

#### Standard Concurrency: AgentX `C=16` (16 Agent Lanes, `1× TP4`)

| Metric (`C=16`) | `mlx-serve` (`u94_a` / `u94_d29`) | OminiX `e19` | OminiX `e22` (R1 / R2) | **OminiX `e23`/`e24b`** | **OminiX vs. `mlx-serve u94`** |
|---|---:|---:|---:|---:|---:|
| **Output Token Throughput** | `216.6 / 214.4 tok/s` | `207.4 tok/s` | `224.3 / 226.6` | **`240.3 tok/s`** | **`+10.9%` to `+12.1%`** |
| **Interactivity p90 (`*main*`)** | `26.3 / 27.2 tok/s/u` | `32.1 tok/s/u` | `36.4 / 37.3` | **`37.9 tok/s/u`** | **`+39.3%` to `+44.1%`** |
| **Interactivity p75** | `31.0 / 32.6 tok/s/u` | `36.3 tok/s/u` | `44.3 / 44.8` | **`45.8 tok/s/u`** | **`+40.5%` to `+47.7%`** |
| **Per-User Output tok/s (avg / p50 / p10)** | `46.3 / — / —` · `45.3` | `52.3` | `65.3–66.5 / 60.6–61.1 / 38–39` | **`66.8 / 61.8 / 44.5`** | **`+44.3%` to `+47.5%` avg** |
| **Inter-Token Latency (p50 / p90)** | `23.0–23.3 / 33.1–35.3 ms` | `20.4 / 26.8 ms` | `16.4–16.5 / 25.7–26.3 ms` | **`16.20 / 22.46 ms`** | **`-29.5%` p50 / `-32.1%` to `-36.3%` p90** |
| **Time to First Token (p50 / p90)** | `393–437 / 2,441–3,250 ms` | `379 / 1,837 ms` | `277–358 / 1,617–1,697 ms` | **`315 / 1,810 ms`** | **`-19.8%` to `-27.9%` p50 / `-25.8%` to `-44.3%` p90** |
| **Requests Completed / Errors / Cache Hit** | `75` / `0.00%` / `95.7–95.8%` | `74` / `0.00%` / `95.7%` | `80` / `0.00%` / `96.0%` | **`81` / `0.00%` / `95.9%`** | **`+8.0%` reqs**, `0` slow steps |

#### High Concurrency: AgentX `C=32` (32 Agent Lanes, `1× TP4` vs. `2× TP2` vs. `mlx-serve`)

| Metric (`C=32`) | `mlx-serve` (`v5_c32`) | OminiX `e24` `1× TP4` | **OminiX `e24b` `2× TP2`** | **`2× TP2` vs. `1× TP4`** | **`2× TP2` vs. `mlx-serve`** |
|---|---:|---:|---:|---:|---:|
| **Output Token Throughput** | `164.5 tok/s` | `215.4 tok/s` | **`251.8 tok/s`** *(new cluster high!)* | **`+16.9%`** | **`+53.1%`** |
| **Active Decode (avg / p90 / p99)** | `171.8 / 269.1 / 305.4` | `215.6 / 348.6 / 451.3` | **`260.9 / 425.8 / 514.4 tok/s`** | **`+21.0%` avg / `+22.1%` p90** | **`+51.9%` avg** |
| **Per-User Decode (avg / p50 / p90)** | `27.3 / 24.9 / 39.1` | `36.4 / 35.3 / 45.7` | **`48.0 / 46.6 / 67.0 tok/s/u`** | **`+31.9%` avg / `+32.0%` p50** | **`+75.8%` avg** |
| **Interactivity p75 / p90 (`*main*`)** | `17.9` / `14.7` | `27.6` / `21.9` | **`31.2` / `22.5`** | **`+13.3%` p75 / `+3.0%` p90** | **`+74.3%` / `+53.1%`** |
| **Inter-Token Latency (p50 / p90 / p99)** | `40.2 / 55.7 / 70.9 ms` | `28.3 / 36.8 / 127.6 ms` | **`21.5 / 35.5 / 78.9 ms`** | **`-24.2%` p50 / `-38.2%` p99** | **`-46.6%` p50** |
| **Request Latency (avg / p50 / p99)** | `15,009 / 7,918 / 79,036 ms` | `10,885 / 6,295 / 67,259 ms` | **`8,906 / 5,184 / 50,471 ms`** | **`-18.2%` avg / `-25.0%` p99** | **`-40.7%` avg** |
| **TTFT (p50 / p90)** | `593 / 2,574 ms` | **`360`** / `2,324 ms` | `488` / **`1,857 ms`** | `+35.6%` p50 / **`-20.1%` p90** | **`-17.7%` p50 / `-27.9%` p90** |
| **Requests Completed / Errors / Cache** | `136` / `0.00%` / `97.1%` | `168` / `0.00%` / `96.7%` | **`195`** / `0.00%` / `95.7%` | **`+16.1%` reqs** (`51/49` balance) | **`+43.4%` reqs** |

---

### 2. Controlled 73K-Context Scaling: `1× TP4` vs. `2× TP2` (`100%` Cache Hit, `T=1.0`)

| Simultaneous In-Flight 73K Sessions | `e24` `1× TP4` Wall / Per-User | **`e24b` `2× TP2` Wall / Per-User** | **`2× TP2` vs. `1× TP4`** | TTFT p90 (`1× TP4` → `2× TP2`) |
|---:|---:|---:|---:|---|
| **1s (solo)** | **`107.4` / `110.3 tok/s`** | `86.5` / `90.1 tok/s` | `-19.5%` | `61 ms` → `116 ms` |
| **4s** | **`233.5`** / `64.4 tok/s` | `202.8` / **`70.0 tok/s` own** | `-13.1%` wall (`+8.7%` own) | `289 ms` → `1,272 ms` |
| **6s** | `286.1` / `52.6 tok/s` | **`300.4` / `55.1 tok/s`** | **`+5.0%`** | `434 ms` → **`317 ms` (`-27%`)** |
| **8s** | `306.6` / `41.2 tok/s` | **`348.2` / `47.3 tok/s`** | **`+13.6%`** (`+14.8%` per-user) | `605 ms` → **`401 ms` (`-34%`)** |
| **12s** | `279.8` *(8-slot ceiling)* | **`416.3 tok/s`** (`37.9/u`) | **`+48.8%`** | `6,738 ms` → **`612 ms` (`11.0×` faster)** |

**Layout Guidance (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for 256 GB vs. 512 GB & GLM-5.3 sizing):**
- **`1–4` simultaneous in-flight requests** (interactive solo coding, AgentX `C≤16`): **`1× TP4`** gives the fastest single-user decode (`107–185 tok/s`) and cold TTFT (`~7.5 s`).
- **`6–12+` simultaneous in-flight requests** (heavy multi-subagent coding / 20–40 page PPTX swarms, AgentX `C≥32`, `60–120` human chat users): **`2× TP2`** delivers **`+17%` to `+49%`** higher throughput with `16` total slots (`12` DSpark-drafted), isolated prefill pauses, and `0 MB` swap (`e24b` per-layer expert release frees `96.3 GB/Mac` during load).
- **On 4× `512 GB` Mac Studios:** DeepSeek-V4.1-Flash native `oQ4e` (`288 GiB` trunk) fits per Mac, unlocking **`4× TP1`** (`0` TP RDMA barriers, `24` drafted / `32` total slots, est. `~550–640 tok/s` at 16–24 streams) while freeing TB5 RDMA for `~15 ms` cross-node KV migration.

---

### 3. Controlled 73K-Context Decode ABBA (`e23` vs. `e22` / `e21` on `1× TP4`)

| Workload (73K Cached Prefix) | `e21` | `e22` | **`e23`** | `e23` vs. `e22` | Notes |
|---|---:|---:|---:|---:|---|
| **1-stream Decode (`T=0.0`)** | `125.24 / 128.15` (`T=1`) | `127.86 / 132.24` | **`129.82 / 134.15 tok/s`** | **`+1.54%` wall / `+1.45%` own** | 100% SHA-256 bit-exact |
| **5-stream Decode (`T=0.0`)** | `277.80 / 296.83` (`T=1`) | `288.31 / 314.19` | **`294.41 / 322.99 tok/s`** | **`+2.12%` wall / `+2.80%` own** | Peak `299.35 / 325.91`, `p90g -0.95 ms` |
| **6-stream Decode (`T=0.0` / `T=1.0`)** | `291.83 / 313.52` | `299.99 / 329.87` · `293.49 / 316.95` | **`316.76 / 343.21` · `305.05 / 330.81`** | **`+5.59% / +4.05%`** (`T=0`) · **`+3.94% / +4.37%`** (`T=1`) | Peak **`317.62` wall / `346.63` own**, `0` JIT stalls |
| **4-stream 73K Python Edits (`T=0.0`)** | `408.55 / 455.90` | `417.49 / 467.15` | **`442.51 / 491.36`** (peak **`453.11`**) | **`+6.02%` wall / `+5.18%` own** | `ast_ok=4/4`, 100% SHA-256 bit-exact, `-2.0 ms/step` |

---

### 4. Multi-User Long-Lived 3-Tier Cluster-Striped RAM + NVMe KV Cache (`e24`, Cold `F_NOCACHE`)

DeepSeek-V4.1's compressed MLA KV costs only `~3.4–3.8 KB/token` (`86×` smaller than dense GQA models) and is 100% bit-identical across TP ranks. `e24` stripes both parked host RAM (**L1.5**, `kv_ram_stripe=1`) and persistent NVMe (**L2**, `kv_disk_striped=1`) across ranks and reconstructs on hit via single-shot Thunderbolt 5 JACCL `all_gather`:

| Multi-User Scenario | Baseline / Replicated (v1) | **`e24` (4× Cluster-Striped RAM + SSD over TB5 JACCL)** | Gain |
|---|---|---|---|
| **L2 SSD Capacity & Wear (6× 64K–80K sessions)** | `5,694.3 MB` (`1,424.9 MB/Mac`) | **`1,424.9 MB` (`357.5 / 355.8 MB/Mac`)** (`2.0 TB` unique KV = `~580–600M` tok at `512 GB/Mac`) | **`4.00×` unique SSD capacity & `4×` less SSD wear** |
| **L2 Cold `F_NOCACHE` NVMe Restore (64K–80K tok)** | `35.3–51.2 ms` (`4.2–6.1 GB/s`), avg TTFT `345.5 ms` (`code60k` `114.0 ms`) | **`16.0–35.3 ms` (`7.5–13.4 GB/s`)**, avg TTFT **`326.9 ms`** (`code60k` **`85.7 ms`**) | **Up to `2.2×` faster cold restore (`-18.6 ms` avg TTFT)**; 1.71-Gbit SHA-256 exact |
| **L1.5 4× Striped Parked RAM Pool (0 SSD I/O)** | Evicted straight to SSD (`~7,500 ms` cold prefill) | **Demote `1.3–3.8 ms`** (frees 75% RAM); **TB5 Promote `11.7–13.6 ms` (`15.9–18.2 GB/s`)**, avg TTFT **`328.8 ms`** | **`128 GB` unique parked RAM (`~36M` extra tok)**; `~640×` faster than cold prefill; 1.71-Gbit exact |
| **10-User RAM Spill (64K–80K tok/user, ~674K total)** | `7,935.3 ms` avg TTFT (RAM-only) | **`421.4 ms` avg TTFT** (L2 cold NVMe) / **`328.8 ms`** (L1.5 striped RAM) | **`18.8×–24.1×` faster TTFT** |
| **Concurrent 4×73K Decoders + 3 Cold-NVMe Arrivals** | `38–64 ms` sync restore stall | **`9.6–21.6 ms` (`kv_disk_prefetch=1` + 4× striped)** (`10–26 GB/s` effective) | **`2.1×` lower stall** at **1/4th SSD footprint** |
| **Cluster-Synchronized Eviction (`e23b` / `e24`)** | Per-rank FIFO (`256 GB/Mac`) | **`Op::EvictDisk` + `Op::EvictStripedRam` true-LRU + touch-on-hit + superseded-first** | `0` orphaned shards across `ms001`–`ms004` |

---

### Key Optimization Waves (`e20`–`e24b`)
- **`e20`:** Sharded in-RAM Engram (`45.78 GiB/Mac`, `-99%` host wait), sharded group Markov drafting, lossless maximal-coupling ratio verification (`spec_ratio=1`), adaptive single & group copy drafting.
- **`e21`:** Eliminated duplicate `kv16` copy (`no_kv16=1`), single-pass 16-row NAX `wq_b` & `lm_head`, fused single-pass ratio verify kernels, calibrated `copy_v2`, ancestor-first RAM cache pruning (`-17.4 GB/Mac` peak).
- **`e22`:** L2 restart-persistent NVMe KV cache (`kv_disk=1`), Split-K `SK=8` NAX `in_proj`, single-pass NAX `wo_b`, Split-K NAX router gate (`gate_rows=3`), single-launch long-context Top-K (`topk_whole_bpt=8`), and `RM=8|16` bucketed compilation (`0` runtime JIT stalls).
- **`e23` / `e23b`:** Split-K NAX shared expert with fused `shared_swiglu + act_quant` (`shared_nax=5`), Split-K `SK=4` NAX `wq_b` (`wq_b_sk=1`), scoped group/draft `in_proj_nax=3`, NAX `engram.wkv`, 3× `ds.main_proj` loop-hoist fix, zero-stall async NVMe prefetch (`kv_disk_prefetch=1`), save-before-evict (`kv_disk_evict_save=1`), and cluster-synchronized true-LRU `Op::EvictDisk` (`512 GB/Mac` default).
- **`e24` / `e24b`:** 3-tier **4× Cluster-Striped RAM + SSD KV Cache Pool** over TB5 JACCL RDMA (`kv_disk_striped=1`, `kv_ram_stripe=1`, 1.71-Gbit SHA-256 lossless verified); plus `e24b` anti-watchdog guards (`flock` single-instance lock, per-layer stock expert weight release freeing `96.3 GB/Mac` on TP2, early `DSV41_MLX_MEM_LIMIT_GB` & capped wired headroom).

## Documentation
- [Architecture & Scaling Guide (EN)](docs/ARCHITECTURE.md) | [架构与扩展指南 (中文)](docs/ARCHITECTURE.zh-CN.md)
- [ADR 0001: Dynamic RDMA Networking (EN)](docs/adr/0001-rdma-dynamic-networking.md)
- [ADR 0002: Stateful Agent–Engine Session & Co-Scheduling Protocol (EN)](docs/adr/0002-agent-engine-session-protocol.md)
- [ADR 0003: Open Agentic Session Protocol (`OASP/1.0`) (EN)](docs/adr/0003-open-agentic-session-protocol.md)
- [ADR 0004: Heterogeneous CPU Utilization on Unified-Memory Clusters (EN)](docs/adr/0004-heterogeneous-cpu-utilization-on-unified-memory-clusters.md)
- [ADR 0005: Dynamic Multi-Model Load Scheduling & Elastic Placement (EN)](docs/adr/0005-dynamic-multimodel-load-scheduling-and-elastic-placement.md)
- [ADR 0006: Unified Cross-Pair RAM + NVMe KV Cache Pool (EN)](docs/adr/0006-unified-cross-pair-kv-cache-pool.md)
- [ADR 0007: Active Sparse-Gather Tiered KV Cache — Compressed RAM + Paged NVMe (EN)](docs/adr/0007-active-sparse-gather-kv-cache.md)

The source is based on the DeepSeek runtime from OminiX-MLX. See the
[third-party notices](deepseek-v41-mlx/THIRD_PARTY_NOTICES.md) and the
licenses in this repository.
