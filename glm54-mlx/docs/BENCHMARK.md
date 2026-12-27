# OminiX GLM-5.4 MLX — Live 4-Mac Apple Silicon Benchmark Report

> **Full Official 754B Native FP8 E4M3 (`zai-org/GLM-5.4`) + 2-Cycle Loop Transformer (`78` phys / `106` eff layers) + 24L Native Vision Tower + Layer 78 MTP + Metal 4 NAX Lightning Indexer over 4× Mac Studio M5 Ultra Thunderbolt 5 RDMA**

## 1. Executive Summary

`glm54-mlx` is a standalone pure-Rust + Metal 4 inference and native `OASP/1.0-draft` serving engine (`glm54-serve`) for the **full, unmodified official FP8 checkpoint of `zai-org/GLM-5.4`** (`754B` total parameters, `model_type: "glm_loop"`, `78` physical decoder layers executed as **`106` effective layers** via a 2-cycle middle loop [`26` prelude + `28 × 2` loop + `24` coda] + **Layer 78 Multi-Token Prediction**, `256` routed MoE experts Top-8 + `1` shared expert, `21` full + `57` shared WHT-rotated DeepSeek-style Sparse Attention Lightning Indexers with `index_topk = 2048`, `28` Cycle-1 SWA `window = 128` banks, a **24-layer native Vision Tower** with MRoPE, and a **`1,048,576`-token** native context window derived strictly from `config.json`).

Executed directly in **lossless native FP8 E4M3 `[128, 128]` block-scaled weights in Metal 4 registers** across **4× 256 GB Apple M5 Ultra Mac Studios (`179.10 GiB/Mac` resident)** over Thunderbolt 5 `JACCL` RDMA:

| Metric | **`glm54-mlx` (4× M5 Ultra TP=4, Native FP8, `106` eff layers)** | `glm53-mlx` (4× M5 Ultra TP=4, Native FP8, `78` layers) | Notes |
| :--- | :--- | :--- | :--- |
| **Weight Precision & Footprint** | **Official Native FP8 E4M3 (`179.10 GiB/Mac`, `180 GiB` disk/Mac)** | Official Native FP8 E4M3 (`179.10 GiB/Mac`) | Same physical weight budget, `+35.9%` effective depth via 2-cycle loop |
| **Cold Cluster Load Time** | **`29.0 s`** (`78` phys + MTP + 24L Vision Tower) | `26.9–29.0 s` | Zero runtime JIT stalls |
| **Microbenchmark TG (`spec_k=0`)** | **`25.15 tok/s`** (`39.4 ms/tok`, `106` eff layers) | `35.71 tok/s` (`28.0 ms/tok`, `78` layers) | Scales cleanly with `106/78 = 1.359×` layer ratio |
| **Microbenchmark TG (`spec_k=2` MTP)** | **`38.00 tok/s`** (`mean_accept = 2.31`, **`+51.1%`**) | `56.17 tok/s` (`mean_accept = 2.48`) | Layer 78 lossless speculative draft+verify |
| **Live 25h Agent Decode TG (`spec_k=2`)** | **`33.73 tok/s` weighted avg** (`2.12M` gen tok, `accept = 2.45`) | `48.14–49.41 tok/s` (`1.38M` gen tok) | Flat **`32.5–40.0 tok/s` up to `122K` context** (`O(1)` sparse MLA!) |
| **Live OASP KV Cache Hit Rate** | **`96.61%` overall** (`97.07%` cont / `79.20%` root) | `95.9%–98.0%` cont / `86.0%` root | Preemptive chunked prefill + smart post-image KV reuse |
| **Native Multimodal Vision (24L ViT)** | **Verified (`chess-best-move` + `code-from-image` PASS)** | Text-only (`code-from-image` FAIL) | CPU image decode on WS thread + GPU ViT on scheduler thread |
| **Reliability (25+ Hour Full Sweep)** | **`1,791` completed OASP turns, `0` server/protocol errors** | `1,617` OASP turns, `0` errors | Wired RAM rock-solid at `200–213 GiB/Mac` |

---

## 2. Testbed & Configuration

- **Cluster:** 4× Apple Mac Studio M5 Ultra (`ms001`–`ms004`), `256 GB` unified memory each, `80-core` Apple GPU (`819 GB/s` DRAM bandwidth/node, `3.28 TB/s` aggregate).
- **Interconnect:** Thunderbolt 5 RDMA (`MLX JACCL`, `IBV_MODE=single`).
- **Checkpoint:** Official `zai-org/GLM-5.4` sharded losslessly across TP=4 (`/Users/Shared/models/GLM-5.4-FP8-TP4`, `180 GiB/Mac`).
- **Context & Output Limits:** Strictly derived at runtime from `config.json` (`context_window = max_model_len = 1,048,576`, zero hardcoded caps).
- **Production Serving Settings (`glm54-serve :8054`):**
  - `GLM54_CACHE_LIMIT_GB=4`, `GLM54_CACHE_MAX_TOKENS=180000`, `GLM54_MAX_ACTIVE_SLOTS=4`, `GLM54_CACHE_SLOTS=6`
  - `GLM54_QUANTUM_STEPS=12`, `GLM54_PREFILL_QUANTUM=4096`, `spec_k=2`, `SWA_ROLLBACK_MARGIN=16384`
- **Agent Harness (`thinker`):** Harbor + `octos 2.1.0` (`sha 13e360429bd3`) over **Native `OASP/1.0-draft` WebSocket** (`ws://10.145.201.210:8054/v1/oasp/ws`), `--effort high`.

---

## 3. Live 4-Mac Microbenchmarks & Multimodal Smoke Verification

### 3.1 `glm54-bench` Full-754B Native FP8 Microbenchmark

| Mode | Load Time | Resident RAM / Mac | Decode TG (`tok/s`) | Step Latency | `mean_accept` | MTP Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `spec_k=0` (No MTP) | `29.0 s` | `179.10 GiB` | **`25.15 tok/s`** | `39.4 ms/tok` | `1.00` | baseline |
| `spec_k=2` (Layer 78 MTP) | `29.0 s` | `179.10 GiB` | **`38.00 tok/s`** | `~60.8 ms/step` | `2.31` | **`+51.1%`** |

### 3.2 Pre-Sweep 2-Task `EFFORT=high` Multimodal & Reasoning Smoke Suite

1. **`chess-best-move` (Native Vision Tower + MRoPE):** Accurately read board pieces (`Qe2`, `Kf5`, `Nc3`, pawns) via the 24-layer Vision Tower and output mate-in-1 `e2e4`; post-image Turn 3 achieved **`100%` KV cache hit (`11,214 / 11,231` tokens)** while preserving `rope_delta` and skipping redundant ViT execution.
2. **`break-filter-js-from-html`:** Passed (`1.0`, `7,799` tok Turn 2, `92–100%` OASP KV hit).

---

## 4. Full 3-Stage Coding Agent Benchmark Suite (127 Tasks, `EFFORT=high`, Native `OASP/1.0-draft`)

Run ID: `STAMP=20261225-2300` (`2026-12-25T23:00Z` → `2026-12-27T00:42Z`, `~25.7 h` continuous uptime, `0` server/OASP errors).

> **Important Apples-to-Oranges Effort Caveat:** This GLM-5.4 sweep was explicitly run at **`--effort high`** (which triggers deep `6K–16K+`-token `<think>` chains per turn), whereas the earlier `GLM-5.3` MLX and `hz01` 8× 910B1 baselines were run at **`--effort low`**. Under strict Harbor wall-clock trial caps (`15m` TB2.1 @ `N=4`, `30m` FCS20 @ `N=2`) and `octos`'s default `max_tokens=16384`, `effort=high` dramatically increases `AgentTimeoutError` rate — see Section 4.4 for the exact timeout & `max_tokens` root-cause analysis.

### 4.1 Head-to-Head Summary Across All 3 Stages (`127` Trials)

| Stage / Suite | Tasks (`N`) | **GLM-5.4 FP8 `high` (4× M5 Ultra MLX)** | GLM-5.3 FP8 `low` (4× M5 Ultra MLX) | Dec 13 `hz01` GLM-5.3 `low` (8× 910B1) | Key Takeaway |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Stage 1: Terminal-Bench 2.1** (`15m`/trial) | `87` (`N=4`) | **`34/87` (`39.08%`)** · `47` TO · `0` err · **`26/40` (`65.0%`) non-TO pass** · `94.2%` cache hit | `48/87` (`55.17%`) · `17` TO · `0` err · `46/70` (`65.7%`) non-TO pass · `93.2%` cache hit | `41/87` (`47.13%`) · `15` TO · `92.7%` cache hit | **`+11` brand-new wins over GLM-5.3** (incl. `code-from-image`, `compile-compcert`, `build-pov-ray`); on the `n=37` mutually non-TO subset, **tied 25–25 (`67.6%`)**; `18` of `25` GLM-5.3-only passes were `effort=high` TOs in GLM-5.4 |
| **Stage 2: AlgoTune `algo20`** (`N=1`) | `20` (`N=1`) | **`14/20` (`70.0%`)** · **`mean 4.7280×`** · **`gmean(≥1) 2.5647×`** · `gmean(floor 1) 1.9334×` · **`max 45.18×`** · `98.7%` cache hit · `0` err | `19/20` (`95.0%`) · `mean 4.6504×` · `gmean(≥1) 2.0168×` · `gmean(floor 1) 1.9473×` · `max 34.98×` · `98.6%` cache hit | `17/20` (`85.0%`) · `mean 2.9127×` · `gmean(≥1) 1.6220×` · `97.0%` cache hit | **Beats both GLM-5.3 MLX (`4.65×`) and `hz01` (`2.91×`) on mean speedup (`4.73×`) and nonzero gmean (`2.56×` vs `2.02×`)**, hitting **`45.18×`** on `battery-scheduling` and **`25.39×`** on `matrix-sqrt`! |
| **Stage 3: Frontier-CS `fcs20`** (`30m`, `NO_WEB=1`) | `20` (`N=2`) | **`mean 0.0507`** · `2/20` scored (`187: 0.6001`, `50: 0.4136`) · `20` TO · `0` err · `94.8%` cache hit | `mean 0.1460` · `9/20` scored (`max 0.6050`) · `14` TO · `98.6%` cache hit | `mean 0.1629` · `15` TO · `96.4%` cache hit | **Both scored problems beat GLM-5.3** (`187`: **`0.6001`** vs `0.4629`; `50`: **`0.4136`** vs `0.3947`), but `18/20` hit `effort=high` `16,384` `max_tokens` `<think>` exhaustion retry loops (Section 4.4) |
| **Combined 127-Task Sweep** | **`127`** | **`1,791` OASP turns · `2.124M` gen tok · `122,078` peak ctx · `0` server/OASP errors** | `1,617` turns · `1.378M` gen tok · `120,263` peak ctx · `0` errors | `1,460` calls · `942K` gen tok | **100% infra stability over 25.7h continuous load** |

Exported Harbor CSVs included in-repo:
- Stage 1 (TB2.1 87): [glm54-mlx-oasp-tb21-high-20261225-2300.csv](benchmarks/glm54-mlx-oasp-tb21-high-20261225-2300.csv)
- Stage 2 (Algo20 20): [glm54-mlx-oasp-algo20-high-20261225-2300.csv](benchmarks/glm54-mlx-oasp-algo20-high-20261225-2300.csv)
- Stage 3 (FCS20 20): [glm54-mlx-oasp-fcs20-high-20261225-2300.csv](benchmarks/glm54-mlx-oasp-fcs20-high-20261225-2300.csv)

### 4.2 Stage 2 (`AlgoTune algo20`) Complete Per-Task Comparison

| Task | **GLM-5.4 FP8 `high`** | GLM-5.3 FP8 `low` | Status / Note |
| :--- | :---: | :---: | :--- |
| `battery-scheduling` | **`45.1794×`** *(TO)* | `20.2772×` | **`+2.23×` faster than GLM-5.3!** |
| `matrix-sqrt` | **`25.3916×`** | `1.0000×` | **`+25.4×` breakthrough** |
| `graph-isomorphism` | `6.7403×` *(TO)* | `8.2823×` | Strong speedup |
| `rocket-landing-optimization` | **`2.5535×`** | `1.0000×` | **`+2.55×` over baseline** |
| `l0-pruning` | `2.5078×` | `2.5686×` | Parity |
| `communicability` | **`2.2797×`** | `2.0340×` | Faster than GLM-5.3 |
| `spectral-clustering` | `1.7135×` *(TO)* | `11.2261×` | Reached `121.2K` ctx @ `35.5 tok/s` |
| `cholesky-factorization` | **`1.5555×`** | `1.0040×` | Faster than GLM-5.3 |
| `cumulative-simpson-multid` | **`1.3261×`** | `1.2950×` | Faster than GLM-5.3 |
| `fft-convolution` | **`1.1977×`** | `1.0000×` | Faster than GLM-5.3 |
| `unit-simplex-projection` | `1.1146×` | `1.1180×` | Parity |
| `elementwise-integration` | `1.0000×` *(TO)* | `1.0000×` | Valid baseline |
| `matrix-exponential` | `1.0000×` | `1.0000×` | Valid baseline |
| `ode-nbodyproblem` | **`1.0000×`** | `0.0000×` | Solved where GLM-5.3 failed |
| `affine-transform-2d` | `0.0000×` | `1.0000×` | Non-TO fail |
| `btsp` | `0.0000×` *(TO)* | `1.0000×` | Timeout |
| `count-riemann-zeta-zeros` | `0.0000×` *(TO)* | `34.9758×` | Timeout |
| `optimal-advertising` | `0.0000×` *(TO)* | `1.2272×` | Timeout |
| `polynomial-real` | `0.0000×` | `1.0000×` | Non-TO fail |
| `sparse-eigenvectors-complex` | `0.0000×` | `1.0000×` | Non-TO fail |
| **Aggregate (`20` tasks)** | **`14/20` (`70%`) · `mean 4.7280×` · `gmean(≥1) 2.5647×`** | `19/20` (`95%`) · `mean 4.6504×` · `gmean(≥1) 2.0168×` | **Higher mean & nonzero gmean** |

### 4.3 Stage 1 (`TB2.1`) & Stage 3 (`FCS20`) Task Highlights

- **11 Brand-New `TB2.1` Wins by GLM-5.4 (where GLM-5.3 failed):**
  `build-cython-ext`, `build-pov-ray`, `code-from-image` *(native 24L Vision Tower!)*, `compile-compcert`, `count-dataset-tokens`, `dna-insert`, `mailman`, `mteb-leaderboard`, `torch-tensor-parallelism`, `vulnerable-secret`, `winning-avg-corewars`.
- **`TB2.1` Non-Timeout Equivalence:** Of the `25` tasks passed by GLM-5.3 `low` that GLM-5.4 `high` missed, **`18` (`72%`) were `AgentTimeoutError`**, leaving only `7` non-timeout misses (`caffe-cifar-10`, `configure-git-webserver`, `custom-memory-heap-crash`, `fix-git`, `fix-ocaml-gc`, `openssl-selfsigned-cert`, `reshard-c4-data`). On the `37` tasks where neither model timed out, both achieved exactly **`25/37` (`67.6%`)**.
- **`FCS20` Scored Tasks:** On both problems where GLM-5.4 emitted code before timeout, it beat GLM-5.3:
  - `frontier-cs-187`: **`0.6001`** vs. GLM-5.3 `0.4629` (`+0.1372`)
  - `frontier-cs-50`: **`0.4136`** vs. GLM-5.3 `0.3947` (`+0.0189`)

### 4.4 Root-Cause Analysis of `EFFORT=high` Timeouts (`TB2.1` & `FCS20`)

Audit of `octos.stderr.log` and `serve0.log` confirmed **zero server bugs** and identified the exact harness/reasoning-budget interaction:
1. **`TB2.1` (`N=4`, `15m`/trial):** Under `N=4`, per-slot effective decode rate is `~8.4 tok/s` (`33.7 / 4`), while `effort=high` generates `6K–30K` `<think>` tokens across multi-turn debugging, pushing `47/87` trials past the `900s` Harbor timeout (vs. `17/87` for GLM-5.3 at `effort=low`).
2. **`FCS20` (`N=2`, `30m`/trial, `46` `[INCOMPLETE:max_tokens]` turns overall):** On hard Olympiad/systems problems, GLM-5.4 `effort=high` frequently spent all **`16,384`** tokens (`octos`'s default `max_tokens`) purely inside `<think>...</think>` (`~16.8 min` per slot at `N=2`). Because visible `content` and `tool_calls` were empty at truncation, `octos` logged `WARN turn: abnormal LLM response, retrying attempt=1 max=3 ... stop_reason=MaxTokens reason="empty response (no content/tool_calls)"` and retried the exact same prompt — consuming another `~16.8 min` until the `1800s` timeout killed the trial.
3. **Operational Recommendation:** For timed agent benchmarks (`15m–30m`), run GLM-5.4 with either **`--effort low` / `--effort medium`** (for apples-to-apples comparison and low timeout rate) or **`--effort high` with `max_tokens >= 32768`** and a `>= 45m` trial timeout.

---

## 5. Live 25.7-Hour Server Telemetry & Engineering Upgrades Landed

### 5.1 Full-Sweep `glm54-serve` Telemetry (`serve0.log`)

| Metric | Measured Value (`STAMP=20261225-2300`) |
| :--- | :--- |
| **Completed OASP Turns** | **`1,791`** (`142` root + `1,649` continuation) |
| **Clean Cancellations / Retry Auto-Supersedes** | `139` cancelled (Harbor timeout cleanups) · `69` duplicate-retry auto-supersedes |
| **Clean `INCOMPLETE:max_tokens` Turns** | `46` (`status: "incomplete"`, `output_ctx_id: null`) |
| **Total Prompt Tokens / KV Cache Hits** | `48,211,493` prompt · **`46,577,883` cached (`96.61%` overall \| `97.07%` cont \| `79.20%` root)** |
| **Total Generated Tokens** | **`2,124,381`** |
| **Weighted Average Decode TG (`spec_k=2`)** | **`33.73 tok/s`** (`mean_accept = 2.449`) |
| **Peak Single-Session Context Observed** | **`122,078` tokens** (`32.5–40.0 tok/s` & `99–100%` KV hit at `115K–121K`!) |
| **4-Mac Steady-State Wired RAM** | `ms001 202–213 GiB` / `ms002–ms004 199–211 GiB` (`0` panics, `0` leaks) |
| **Server / Protocol / MLX Errors** | **`0`** |

### 5.2 Production Fixes Shipped in `glm54-mlx`

1. **Chunked Preemptive Prefill + Streaming Layer 78 MTP (`src/model.rs`, `src/bin/serve.rs`):** Breaks long prefills into `4,096`-token (`~6s`) quantums interleaved with active decode quantums (`12` steps), feeding Layer 78 MTP incrementally per chunk (eliminating cross-chunk hidden-state RAM retention and `40s` TTFT starvation retry avalanches).
2. **Cycle-1 SWA Prefix-Reuse Guard (`src/cache.rs`, `src/bin/serve.rs`):** Added `SwaLayerCache::can_reuse_prefix` & `ModelCache::can_reuse_prefix` with `SWA_ROLLBACK_MARGIN = 16,384` so shared-prefix clones never silently zero Cycle-1 SWA Bank B.
3. **Native OASP Multimodal Vision & Smart Post-Image KV Reuse (`src/chat.rs`, `src/bin/serve.rs`):** Added `input_image` handling with CPU decode/resize on WS threads and 24-layer ViT dispatch strictly on the single-threaded rank-0 scheduler thread; post-image continuation turns preserve `cache.rope_delta` and skip ViT when no new image tokens appear in the suffix.
4. **OASP `-32010` Replay `reasoning` Merging + Duplicate-Retry Auto-Supersede (`src/bin/serve.rs`):** Properly merges `{"type": "reasoning"}` + `{"type": "message", "role": "assistant"}` into a single assistant turn during full-history replay, and auto-cancels stale duplicate `(parent_ctx_id, prompt_hash)` retries per WebSocket connection (`waiting_count` stayed `0` across the entire 25.7h run).
