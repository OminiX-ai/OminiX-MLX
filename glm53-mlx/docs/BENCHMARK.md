# OminiX GLM-5.3 MLX — Live 4-Mac Apple Silicon Benchmark Report

> **Full Official 753B Native FP8 E4M3 (`zai-org/GLM-5.3`) + Layer 78 MTP + Metal 4 NAX Lightning Indexer over 4× Mac Studio M5 Ultra Thunderbolt 5 RDMA**

## 1. Executive Summary

`ominix-glm53-mlx` is a standalone pure-Rust + Metal 4 inference and OpenAI-compatible serving engine (`glm53-serve`) for the **full, unmodified official FP8 checkpoint of `zai-org/GLM-5.3`** (`753B` total / `~40B` active parameters, `78` decoder layers + **Layer 78 Multi-Token Prediction**, `256` routed MoE experts Top-8 + 1 shared expert, `21` full + `57` shared DeepSeek-style Sparse Attention Lightning Indexers, `1,048,576`-token native context window).

Rather than lossy 4-bit requantization that discards Layer 78 MTP to squeeze into a single 512 GB Mac, `ominix-glm53-mlx` executes **lossless native FP8 E4M3 `[128, 128]` block-scaled weights directly in Metal 4 registers** (zero DRAM dequantization) across **4× 256 GB Apple M5 Ultra Macs (`179.10 GiB/Mac` resident)** over Thunderbolt 5 `JACCL` RDMA:

| Metric | Single-Mac MLX SOTA (`mlx-lm` / `PipeNetwork/glm53-mlx` 4-bit) | **`ominix-glm53-mlx` (4× M5 Ultra TP=4, Native FP8)** | Advantage |
| :--- | :--- | :--- | :--- |
| **Weight Precision** | Lossy 4-bit requant (`418.6 GB`, drops FP8/8b/6b/5b) | **Official Native FP8 E4M3 `[128,128]` (`755.6 GB`, zero requant)** | **Full official quality** |
| **Layer 78 MTP** | Dropped / unsupported | **Full native Layer 78 MTP (lossless draft+verify)** | **+1.57×–1.92× lossless TG** |
| **Decode TG (No MTP, `spec_k=0`)** | ~18–26 tok/s (4-bit) | **`35.71 tok/s`** (`28.0 ms/tok`, native FP8) | **1.4×–2.0× faster (no MTP)** |
| **Decode TG (Reasoning / Coding, `spec_k=2`)** | ~18–26 tok/s | **`54.4–56.2 tok/s`** (HTTP `glm53-serve`: **`58.59 tok/s`**) | **2.2×–3.2× faster** |
| **Decode TG (High-acceptance / Structured, `spec_k=2`)** | ~18–26 tok/s | **`62.29 tok/s`** (`mean_accept = 2.86–3.00`) | **2.4×–3.4× faster** |
| **Prefill Throughput (`PP4096` / `PP8192` / `PP16384`)** | ~150–350 tok/s | **`1,181.4` / `1,056.8` / `892.1 tok/s`** | **Metal 4 NAX `BK=64`** |
| **Decode TG @ 16K Context (`> index_topk=2048`)** | Linear KV slowdown | **`29.36 tok/s` (`k=0`) / `46.41 tok/s` (`k=2`)** | **Flat `O(1)` sparse MLA** |
| **Long-Context Needle Retrieval (`8K` & `16K`)** | Unverified past 2048 | **100% PASS (`749281-ORION` exact @ 8,193 & 16,383 tok)** | **Verified NAX DSA Indexer** |
| **GPU Memory per Node** | ~425 GB on 1× 512 GB Mac | **`179.10 GiB/Mac` resident (`182.53 GiB/Mac` @ 16K)** | **~58 GiB headroom/Mac** |

---

## 2. Testbed & Configuration

- **Cluster:** 4× Apple Mac Studio M5 Ultra (`ms001`–`ms004`), `256 GB` unified memory each (`240 GiB` recommended GPU working set, `224 GiB` wired limit), `80-core` Apple GPU (`819 GB/s` theoretical DRAM bandwidth per node, `3.28 TB/s` aggregate).
- **Interconnect:** Thunderbolt 5 RDMA (`MLX JACCL`, `IBV_MODE=single` ring/mesh; `156` `all_sum` collectives per 78-layer step total only **`4.04 ms`** = `25.8 µs/collective`).
- **Checkpoint:** Official `zai-org/GLM-5.3` sharded losslessly across TP=4 (`80` safetensors files per Mac: `global.safetensors` + `layer_00..78.safetensors`, raw `"U8"` E4M3 payloads + exact `F32` `weight_scale_inv`).
- **Context & Output Limits:** Strictly derived at runtime from `config.json` (`context_window = max_model_len = 1,048,576`, zero hardcoded caps).
- **Cold Load Time:** `21.9–22.3 s` for all 79 layers (`179.10 GiB/Mac`), `26.9–29.0 s` end-to-end ready.

---

## 3. Live 4-Mac Full-753B Native FP8 Benchmarks

### 3.1 Speculative Layer 78 MTP Sweep (Rust Lock-Free SPSC Prompt, `max_tokens = 256`)

| `spec_k` | TG (`tok/s`) | `draft` (ms/step) | `verify` (ms/step) | `mean_accept` | `draft_rate` | Peak GPU / Mac |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (No MTP) | **35.71** | — | 28.00 | 1.00 | — | 179.17 GiB |
| `1` | **49.39** | 1.39 | 35.70 | 1.83 | 83.5% | 179.17 GiB |
| **`2` (default)** | **56.17** | **2.66** | **41.37** | **2.48** | **74.6%** | **179.17 GiB** |
| `3` | **55.37** | 3.99 | 46.57 | 2.80 | 60.1% | 179.17 GiB |
| `4` | **51.45** | 5.20 | 54.46 | 3.07 | 52.6% | 179.17 GiB |

### 3.2 Extended 512-Token Rust Coding & Live HTTP API (`glm53-serve :8053`)

| Workload | `spec_k` | Generated Tokens | TG (`tok/s`) | `mean_accept` | Peak GPU / Mac |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Rust SPSC Coding (`glm53-bench`) | `0` | 512 | **35.54** | 1.00 | 179.18 GiB |
| Rust SPSC Coding (`glm53-bench`) | `2` | 512 | **54.37** | 2.42 | 179.18 GiB |
| Rust SPSC Coding (`glm53-bench`) | `3` | 512 | **51.74** | 2.63 | 179.18 GiB |
| `POST /v1/chat/completions` Req 1 (warmup) | `2` | 45 | **55.74** | 2.44 | 179.18 GiB |
| `POST /v1/chat/completions` Req 2 (steady-state) | `2` | 160 | **58.59** | 2.52 | 179.18 GiB |

### 3.3 Context Scaling (`512 → 16,384` Tokens) & Long-Context Needle-in-a-Haystack

All runs past `2,048` tokens actively exercise the **21-full / 57-shared Metal 4 NAX Lightning Indexer** (`dec_idx_score.metal` + `dec_idx_score_shared.metal`) and batched Top-2048 sparse MLA KV gather.

| Prompt Context | Workload | Prefill (`tok/s`) | Prefill Time | Decode `k=0` (`tok/s`) | Decode `k=2` (`tok/s`) | `mean_accept` (`k=2`) | Peak GPU / Mac | Exact Needle (`749281-ORION`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **512 tok** | Continuation (`--ignore-eos`) | **984.3** | 0.520 s | **35.05** | **62.29** | 2.86 | 179.55 GiB | — |
| **4,096 tok** | Continuation (`--ignore-eos`) | **1,181.4** | 3.467 s | **29.69** | **57.21** | 3.00 | 180.38 GiB | — |
| **8,193 tok** (`4× > topk`) | Needle-in-a-Haystack | **1,056.8** | 7.752 s | **29.59** | **43.97** | 2.62 | 180.92 GiB | **PASS** |
| **16,383 tok** (`8× > topk`) | Needle-in-a-Haystack | **892.1** | 18.364 s | **29.36** | **46.41** | 2.45 | 182.53 GiB | **PASS** |

Notice that raw decode speed from **4K → 8K → 16K** stays completely flat (**`29.69 → 29.59 → 29.36 tok/s`**), confirming true `O(1)` sparse Top-2048 attention scaling, while peak GPU memory increases by only **`+3.4 GiB/Mac`** across `16,383` tokens (`~0.21 MiB/token/Mac`).

---

## 4. Deep-Dive Engineering Breakdown & Optimization Progression

### 4.1 Real 78-Layer Cold-DRAM Profile (`179 GiB` Resident, `M=1`)

Measuring all 78 real layers (`GLM53_PROFILE=1`) pinpointed and eliminated a **21.3 ms/token** single-threadgroup serialization bottleneck in the MoE router:

| Phase (All 78 Real Layers, `179 GiB` Cold DRAM) | Before (1-TG Router) | After (128-TG All-80-Core Router) | Speedup |
| :--- | :---: | :---: | :---: |
| `78L MLA-only` (fused `qkv_a`, absorb MLA, RoPE, `o_proj`) | 11.03 ms | **11.07 ms** (`eval=10.22 ms`) | — |
| `78L MLP/MoE-only` (`75L` MoE + `75L` Router + `3L` Dense) | 32.86 ms | **11.40 ms** (`eval=11.02 ms`) | **2.88×** |
| ↳ `75L` MoE Router (`256 × 6144` BF16, `236 MB` cold DRAM) | ~23.1 ms (1 core @ ~10 GB/s) | **0.97 ms** (`128` TGs across 80 cores) | **~23.8×** |
| ↳ `75L` Fused MoE (`gate_up_m1` + `down_combine_m1`, `6.37 GB`) | 8.94 ms | **8.96 ms (`713 GB/s` = 87% peak!)** | Hardware ceiling |
| ↳ `3L` Dense MLP (`layers 0..2`) | 0.48 ms | **0.48 ms** | — |
| **Full 78-Layer GPU Step (`M=1`, incl. `lm_head` + graph)** | **45.29 ms** | **23.99 ms (`graph=1.24 ms`)** | **1.89×** |
| **Live 4-Mac TP=4 `spec_k=0` (+4.0 ms JACCL RDMA)** | **20.38 tok/s** | **35.71 tok/s** | **+75.2%** |
| **Live 4-Mac TP=4 `spec_k=2` (with Layer 78 MTP)** | **36.8 tok/s** | **56.17 tok/s** (`62.29` high-accept) | **+52.6%–69.3%** |

### 4.2 Custom Metal 4 Kernel Architecture

1. **Bit-Exact 2-Instruction E4M3 Unpack (`fp8_common.metal`):** Converts two E4M3 bytes to `float2` in registers without LUTs (`100%` bit-exact vs `mx.from_fp8` across all `254` non-NaN E4M3 encodings, `cos = 1.000000` on NAX GEMM).
2. **`uint4` (16-Byte) Vectorized FP8 QMV (`fp8_qmv.metal`):** Sustains **`726.0 GB/s`** (`88.6%` of M5 Ultra `819 GB/s` DRAM peak) on real `o_proj` (`[6144, 4096]`).
3. **All-80-Core Exact FP32 MoE Router (`moe_route_proj.metal` + `moe_route_topk.metal`):** Dispatches `128` threadgroups (`2` experts/TG) reading `w_bf16` once across `BM=1..8` tokens, followed by a zero-threadgroup-memory pure-register butterfly `simd_shuffle_xor` Top-8 selector.
4. **Zero-Dedup Direct `M=1` & On-GPU Deduplicated `M=2..8` Fused MoE (`fp8_moe_gate_up*_m1.metal`, `fp8_moe_down_combine*.metal`, `moe_dedup.metal`):**
   - `M=1`: 2-launch fused 8-routed + 1-shared expert path sustaining **`713 GB/s`** across all 75 real cold-DRAM layers (`8.96 ms` total).
   - `M=2..8` (MTP verify): 1-TG on-GPU expert deduplicator (`< 2 µs`, zero CPU sync) ensures each shared expert and overlapping routed expert is read from DRAM **once** across the entire verify batch (`631.8 GB/s` cold DRAM at realistic 35% overlap).
5. **Metal 4 NAX `BK=64` FP8 GEMM & Grouped MoE (`fp8_gemm_nax.metal`, `fp8_moe_grouped_nax.metal`):** Delivers `47.5 TF/s` on `o_proj` and `1,601 tok/s` MoE prefill compute, powering **`1,181.4 tok/s`** end-to-end 4-Mac `PP4096` prefill.
6. **Metal 4 NAX Lightning Indexer (`dec_idx_score.metal`, `dec_idx_score_shared.metal`):** Computes exact FP32 `32 × 128` ReLU-weighted indexer scores (`cos = 1.000000, max_abs = 0.00000`), automatically skipping `wq_b` when `S <= 2048` and sharing Top-2048 indices across the 57 shared-indexer layers.
7. **Load-Time MLA Weight Fusion & Pre-Transposition (`attn.rs`):** Fuses `q_a_proj + kv_a_proj_with_mqa (+ wk)` into a single FP8 matvec per layer and pre-transposes `embed_q_t` / `unembed_out_t` once at startup for absorb-mode MLA decode.

---

## 5. Full 3-Stage Coding Agent Benchmark Suite (127 Tasks, Native `OASP/1.0-draft`)

End-to-end agentic evaluation running **`glm53-serve`** over its built-in **Native `OASP/1.0-draft` WebSocket** (`ws://10.145.201.210:8053/v1/oasp/ws`) with **`octos 2.1.0`** + Harbor on `thinker` (`--model oasp/glm-5.3 --effort low`), apples-to-apples against the Dec 13 `hz01` 8× Ascend 910B1 (`glm53-ascend-serve perf K=3`, Native OASP) baseline using the exact same `octos 2.1.0` binary (`sha 13e360429bd3`), prompts, and task sets.

### 5.1 Head-to-Head Summary Across All 3 Stages (`127` Trials)

| Stage / Suite | Tasks (`N`) | 4× M5 Ultra Native FP8 MLX (`ominix-glm53-mlx`) | Dec 13 `hz01` 8× 910B1 (`glm53-ascend-serve`) | Delta (4× M5 Ultra MLX vs. `hz01`) |
| :--- | :---: | :--- | :--- | :--- |
| **Stage 1: Terminal-Bench 2.1** | `87` (`N=4`) | **`48/87` pass (`55.2%`)** · `mean 0.5517` · `17` TO · `93.2%` cache hit | `41/87` pass (`47.1%`) · `mean 0.4713` · `15` TO · `92.7%` cache hit | **`+8.1%` pass (`+7` net: `13` wins / `6` losses)** |
| **Stage 2: AlgoTune `algo20`** | `20` (`N=1`) | **`19/20` pass (`95.0%`)** · **`mean 4.6504×`** · **`gmean(≥1) 1.9473×`** · `98.6%` cache hit | `17/20` pass (`85.0%`) · `mean 2.9127×` · `gmean(≥1) 1.6220×` · `97.0%` cache hit | **`+10.0%` pass · `+59.7%` mean speedup (`+20.1%` gmean)** |
| **Stage 3: Frontier-CS `fcs20`** (`30m`, `NO_WEB=1`) | `20` (`N=2`) | **`mean 0.1460`** · **`14` TO** · **`98.6%` cache hit** · `29,226s` total | `mean 0.1629` · `15` TO · `96.4%` cache hit · `30,192s` total | **`-0.0169` mean · fewer TO (`14` vs `15`) · `+2.2%` cache hit** |
| **Combined 127-Task Sweep** | **`127`** | **`1,617` OASP turns · `1.378M` gen tok · `0` OASP/server errors** | `1,460` LLM calls · `942K` gen tok | **Higher accuracy on TB2.1 & Algo20, zero protocol faults** |

Exported Harbor CSVs included in-repo:
- Stage 1 (TB2.1 87): [glm53-mlx-oasp-tb21-low-20261219-0157.csv](benchmarks/glm53-mlx-oasp-tb21-low-20261219-0157.csv)
- Stage 2 (Algo20 20): [glm53-mlx-oasp-algo20-low-20261219-0157.csv](benchmarks/glm53-mlx-oasp-algo20-low-20261219-0157.csv)
- Stage 3 (FCS20 20): [glm53-mlx-oasp-fcs20-low-20261219-0157.csv](benchmarks/glm53-mlx-oasp-fcs20-low-20261219-0157.csv)

### 5.2 Live Server Telemetry & Mid-Sweep Engineering Fixes

| Server Phase (`4× M5 Ultra TP=4`, `spec_k=2`, `4` Active Slots, `quantum=24`) | OASP Turns | Generated Tokens | Peak Context | Avg Live Decode | Avg MTP Accept | Continuation KV Hit | Root-Turn KV Hit | `INCOMPLETE:max_tokens` | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 (`TB2.1`, pre-upgrade `1dd1cc1`)** | `1,086` | `581,962` | `91,197 tok` | **`49.41 tok/s`** | `2.62` | `95.9%` (`999`) | `24.5%` (`87`) | `0` *(bug fixed below)* | **`0`** |
| **Stages 2–3 (`Algo20 + FCS20`, upgraded `3e8c8f6`)** | `531` | `796,324` | **`120,263 tok`** | **`48.14 tok/s`** | `2.59` | **`98.0%`** (`489`) | **`86.0%`** (`42`) | **`20` clean** | **`0`** |

Engineering fixes identified and landed during live sweep auditing (and upstreamed to `OminiX-ai/oasp-sdk-rs` @ `74d2fb4`):
1. **Preemptive 4-Slot Round-Robin Quantum Scheduler (`serve.rs`, `model.rs`):** Time-slices up to 4 concurrent agent streams across all 4 TP ranks in lockstep (`quantum=24` steps ≈ `1.2s` / `~65` tokens) with real-time `task.cancel` & WS-disconnect abort — completely eliminating `40s` first-token HoL stalls under `N=4`.
2. **Real-Time Incremental `<tool_call>` Streaming (`chat.rs`):** Streams JSON-escaped `tool_call_args` incrementally during huge `write_file` calls (`6K+` tokens) instead of buffering until `</tool_call>` — eliminating `90s` stream-idle timeouts.
3. **Zero-Eviction Shared System-Prompt KV Prefix Cloning (`cache.rs`, `serve.rs`, `3e8c8f6`):** Added `ModelCache::clone_prefix` to materialize an owned copy of any shared prefix (`8,195–8,571` system prompt + tool definitions) from idle or active slots in `~1 ms` vs. `~8.4 s` prefill, lifting root-turn KV cache hit rate **`3.5×` (`24.5% → 86.0%`, `96–99%` on individual roots)** with zero sibling eviction.
4. **Canonical OASP `status: "incomplete"` + Wire Parity (`serve.rs` `3e8c8f6`, `oasp-sdk-rs` `74d2fb4`):** Emits `"status": "incomplete"`, `"incomplete_details": {"reason": "max_output_tokens"}`, and `"output_ctx_id": null` when hitting `max_output_tokens` (verified live on 20 turns across Stage 2–3), alongside `-32022 context_window_exceeded`, `replicas` in `/v1/oasp/state`, and full `oasp-sdk-rs` §13 error codes + `TCP_NODELAY` / active WS `Ping→Pong` / prompt `Close` fixes.

### 5.3 Notable Task-Level Highlights

- **Terminal-Bench 2.1 (`+13` MLX wins vs. `hz01`):** `adaptive-rejection-sampler`, `build-pmars`, `cancel-async-tasks`, `configure-git-webserver`, `fix-ocaml-gc`, `merge-diff-arc-agi-task`, `nginx-request-logging`, `overfull-hbox`, `password-recovery`, `pytorch-model-cli`, `pytorch-model-recovery`, `sam-cell-seg`, `tune-mjcf` (`-6` losses: `code-from-image`, `compile-compcert`, `crack-7z-hash`, `model-extraction-relu-logits`, `vulnerable-secret`, `winning-avg-corewars`).
- **AlgoTune `algo20` Top Speedups (`0` answer-cached cheats):** `count-riemann-zeta-zeros` (**`34.98×`** vs. `0.00×` on `hz01`), `battery-scheduling` (**`20.28×`**), `spectral-clustering` (**`11.23×`**), `graph-isomorphism` (**`8.28×`**), `l0-pruning` (**`2.57×`**), `communicability` (**`2.03×`**), `cumulative-simpson-multid` (**`1.30×`** vs. `1.00×`), `optimal-advertising` (**`1.23×`** vs. `1.04×`), `unit-simplex-projection` (**`1.12×`**), `btsp` (**`1.00×`** vs. timeout on `hz01`).
- **Frontier-CS `fcs20` Scoring Problems:** `prob 175` (**`0.6050`** vs. `0.5646`), `prob 187` (`0.4629` vs. `0.4684`), `prob 5` (**`0.4581`** vs. `0.4545`), `prob 50` (`0.3947` vs. `0.3950`), `prob 158` (**`0.3878`** vs. `0.0000`), `prob 243` (**`0.2882`** vs. `0.0000`), `prob 85` (`0.1802`), `prob 183` (`0.1410`).
- **Pre-Sweep 5-Task Native OASP Smoke Suite (`N=2`):** `5/5` (`100%`, `0` exceptions, `41` calls, `10m 55s` across `break-filter-js-from-html`, `constraints-scheduling`, `custom-memory-heap-crash`, `db-wal-recovery`, `distribution-search`).

---

## 6. Numerical Parity Verification (`glm53-parity`)

Verified against an independent PyTorch/MLX BF16 reference runtime (`scripts/test_parity.py`):
- `fp8_qmv` (`M=1..8`): `cos = 0.999995–0.999997`
- `fp8_gemm_nax` (`M=16, 37, 129`): **`cos = 1.000000, max_abs = 0.00000`**
- Fused MoE Decode (`M=1, 4`) & Grouped NAX (`M=32`): `cos = 0.999996–0.999999`
- Metal 4 NAX Lightning Indexer (`IdxScore`): **`cos = 1.000000, max_abs = 0.00000`**
- Full 6-layer synthetic `GlmMoeDsa` (`L=48 > index_topk=32`, full + shared indexers + Layer MTP): `Prefill cos = 0.999990`, `Decode (8 steps) cos = 0.999852`, **100% token-for-token exact greedy equivalence between `spec_k=0` and `spec_k=3`**.
