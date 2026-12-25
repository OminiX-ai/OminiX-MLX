# Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`) — 4× Mac Studio M5 Ultra Benchmark Report

**Date:** December 19–20, 2026
**Cluster:** 4× Mac Studio M5 Ultra (`ms001`–`ms004`, 256 GB Unified Memory / Mac, `819 GB/s` spec / `~760 GB/s` sustained DRAM BW per Mac = `3.28 TB/s` cluster aggregate, dual-port Thunderbolt 5 JACCL RDMA `IBV_MODE=double`)
**Weights:** 100% official unmodified `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`240.57 GiB` total → `65.87 GiB/Mac` TP=4; OCP `MXFP4` routed experts + `BF16` dense/GDP/DSA/shared/vision/`lm_head`/MTP)
**Engine:** `ominix-mistral5-mlx` (Rust + Metal 4 MLX 0.32.5, native `OASP/1.0-draft` + OpenAI HTTP/WS)

---

## 1. Hardware Roofline & Active Weight Breakdown

Unlike models that quantize attention/dense projections to 8-bit or 4-bit (e.g., native DeepSeek-V4.1-Flash MXFP8 dense + MXFP4 experts), Mistral 5 Flash ships **only** its 512 routed MoE experts in `MXFP4` and keeps all dense MLPs, GDP/DSA projections, shared experts, `lm_head` (`vocab = 262,144`), and MTP in uncompressed `BF16`:

| Weight Component (per Mac, TP=4 `rank0`) | Precision | Active Bytes / Step (`T=1`) | Share of DRAM Traffic |
|---|---|---:|---:|
| Dense MLP + GDP/DSA projections + shared experts (52 blocks / 92 sub-layers) | **BF16** | **7.96 GB** | **81.6%** |
| Active routed MoE experts (`10 / 512` × 36 MoE layers) | **MXFP4** | **1.05 GB** | **10.8%** |
| `lm_head` (`65,536 × 5,632` shard per rank) | **BF16** | **0.74 GB** | **7.6%** |
| **Total active DRAM streamed per Mac (`T=1`)** | | **9.76 GB / Mac** (`39.02 GB` cluster) | **100%** |
| Built-in MTP drafter (`mtp.safetensors`, 1 layer) | **BF16** | `1.77 GB / Mac` (draft steps only) | — |

- **Zero-RDMA DRAM roofline (`T=1`):** `9.76 GB / 760 GB/s = 12.84 ms/tok` (**`77.9 tok/s`**, or `84.0 tok/s` at theoretical `819 GB/s`).
- **Measured `T=1` (`spec_k=0`):** **`60.44 tok/s`** (`16.54 ms/tok` = `77.6%` of zero-RDMA DRAM roofline; `12.8 ms` DRAM + `~2.4 ms` across `91` TB5 RDMA `all_sum` barriers + `~1.3 ms` KV/GDP state & Metal dispatch).
- **Measured `spec_k=3` (`T=4` verify + 3 sequential MTP drafts):** `~26 ms/step` → theoretical `accept=4.00` ceiling is **`153.8 tok/s`**; our live coding-agent peak hit **`153.3 tok/s`** (`accept=3.98`).

---

## 2. Optimization Progression & Single-Stream Benchmarks

All optimizations below are **100% mathematically lossless** (exact target verification on unmodified official BF16+MXFP4 weights, verified `max_abs = 0.000000` on `10/10` Metal 4 kernel parity tests and `351/351` Tekken v15 tokenizer parity tests).

### Key Lossless Optimizations Implemented
1. **Fused MoE Routed + Shared Single TP `all_sum`:** Cuts TB5 JACCL RDMA barriers from `128 → 91` per forward pass (`-37` cross-Mac barriers/step).
2. **Super-Fused Zero-Copy GDP Pipeline:** Fused `wqkv_gate_db` (`[7720, 5632]`) + strided `causal_conv1d_silu.metal` + `gdp_step_packed.metal` + `gated_rms_norm.metal (GATE_PACKED)` — eliminates 40 GEMMs + 280 copy kernels/step.
3. **Fused DSA `qkv_idx_proj` + Native FlashAttention `fast_sdpa`:** Uses `mlx_fast_sdpa` for sparse MQA (`K=2048`) when `p0 >= 2048`.
4. **Single-Pass Multi-T `bf16_lm_head_fp32.metal` (`T=1..6` unrolled):** Saturates **`815 GB/s` (T=1)** and **`777 GB/s` (T=4)** (`2.90×` faster at `T=4`), also reused for exact FP32 MoE router logits from BF16 weights (`-50%` router BW).
5. **Fused `moe_router_topk.metal` (`E=512, K=10`):** Replaces 10 MLX ops × 36 MoE layers (`-324` Metal kernel dispatches/step).
6. **Register-Cached Single-Pass `wide_residual.metal`:** `-50%` 3-stream DRAM reads across 92 calls/step.
7. **Zero-Recompute MTP Pos-0 + Pipelined MTP Sync + Lossless Draft-Only Q4 `lm_head` (`MISTRAL5_DRAFT_Q4_HEAD=1`):** `196 MB/Mac` draft shadow cuts draft projection latency 4× while target verify always runs exact `BF16 -> FP32` (`+15.8%` end-to-end MTP speedup, zero output change).

### Controlled 4-Mac TP=4 `mistral5-bench` Results (`IBV_MODE=double`, `MISTRAL5_PREFILL_CHUNK=1024`)

| Configuration | Prompt Tokens | Prefill (`tok/s`) | Decode (`tok/s`) | Mean Accept (`tok/step`) | Notes |
|---|---:|---:|---:|---:|---|
| Initial engine (`spec_k=0`) | 40 | — | `48.08` | 1.00 | Before Metal 4 + RDMA fusion |
| Initial engine (`spec_k=3`, 256 tok) | 40 | — | `87.97` | — | Before Metal 4 + RDMA fusion |
| **Optimized (`spec_k=0`, `T=1`)** | 40 | — | **`60.44`** | 1.00 | **+25.7%** vs initial |
| **Optimized (`spec_k=3`, BF16 draft head)** | 40 | — | `107.27` | 2.97 | A/B baseline without Q4 draft head |
| **Optimized (`spec_k=3`, Q4 draft head, 256 tok)** | 40 | — | **`124.27`** | 2.97 | **+41.3%** vs initial (`66.0%` draft hit) |
| **Optimized (`spec_k=3`, Q4 draft head, 512 tok)** | 40 | — | **`116.22`** | 2.81 | Full code generation |
| Optimized (`spec_k=4`, 256 tok) | 40 | — | `114.99` | 3.04 | Extra draft step offsets higher accept |
| Optimized (`spec_k=5`, 256 tok) | 40 | — | `113.98` | 3.27 | Optimal default is `spec_k=3` |
| **Long Context `10K` (`spec_k=3`)** | `10,041` | **`1,445.2`** | **`96.99`** | — | Hybrid GDP + DSA (`K=2048`) |
| **Long Context `32K` (`spec_k=3`)** | `32,041` | **`1,363.6`** | **`84.68`** | — | Hybrid GDP + DSA (`K=2048`) |

### Controlled 4-Mac TP=4 Continuous Batching & Selective Quantization Matrix (`IBV_MODE=double`, 256 gen tok, `temp=0.0`)

Beyond single-stream BF16 optimization, we implemented and verified five additional acceleration tiers:
1. **Lossless Q4 MTP + Prompt N-gram (`MISTRAL5_DRAFT_Q4_MTP=1`, `MISTRAL5_NGRAM_K=6`, default ON):** Quantizes the 8 non-router BF16 projections in `mtp.safetensors` (`272.6 MB → ~72 MB`) to Q4 affine and pairs MTP with a 0 ms prompt+history N-gram suffix drafter (`min_match=4` when overriding MTP) while keeping target verification 100% exact.
2. **True Continuous Batching (`forward_hidden_batch` + `CtrlMsg::StepBatch`, default `MISTRAL5_MAX_ACTIVE_SLOTS=8`):** Streams all dense/GDP/DSA/shared/`lm_head` weights ONCE and runs the 91 TB5 RDMA barriers ONCE across `B` concurrent slots, with empirical batch-adaptive `spec_k` (`B=1 → k=3`, `B=2..4 → k=2`, `B=5..8 → k=1`, `B>=9 → k=0`) + unified single-`lm_head` stochastic sampling for `temp > 0`.
3. **Zero-Sync GPU-Resident MTP Drafting + `TT`-Specialized `bf16_lm_head_fp32`/`bf16_lm_head_argmax` + Sorted-Expert MoE (`MISTRAL5_MOE_SORT_MIN_T=8`):**
   - Chains all Depth-3 MTP draft steps + verify window packing + 52-block verify into ONE pipelined Metal graph with a single `.eval()` at the end (eliminating 3× CPU-GPU pipeline flushes/step, `-1.2 ms/step` at `B=1`).
   - Compile-time template int `TT` in `bf16_lm_head_fp32.metal` & `bf16_lm_head_argmax.metal` eliminates dynamic `acc[16]` register spill (`T=16`: `5.78 → 2.43 ms`, `2.38×` faster, accelerating BOTH `lm_head` AND all 36 MoE routers!).
   - Lowering `gather_qmm_mxfp4` expert sorting from `t >= 32` → `t >= 8` coalesces duplicate expert reads across concurrent slots (`+5%` extra across `B=4..16`, combined **`+19–23%`** on `B=4..16` with 0 quality loss!).
4. **Opt-in Selective 8-bit / 4-bit Dense Quantization (`MISTRAL5_DENSE_QUANT`, default `off`):** Supports `q8-mlp`/`q8-all` (Apple Silicon `affine` 8-bit `group=64`, `rel_rmse = 0.0047`), `q4-hybrid` (`Q4` MLPs/shared/latent + `Q8` GDP/DSA), `q4-all` (`Q4` dense/GDP/DSA/shared), and `mxfp8-mlp`/`mxfp8-all` (OCP `mxfp8` `group=32`), automatically zero-padding unaligned `N=7720`/`2696` to multiples of 64 (`3×–5×` faster Steel QMM at `T >= 8`), while keeping `gdp.wo` (`7.2 MB/layer`), GDP conv/decay/SSM states, DSA norms, routers, norms, embeddings, and target `lm_head` exact BF16/FP32.

| Mode (`MISTRAL5_DENSE_QUANT`) | `B=1` (`spec_k=3`, code) | `B=1` (`spec_k=3`, AIME math) | `B=4` (`spec_k=2`) | `B=8` (`spec_k=1`) | `B=16` (`spec_k=0`) | Speedup vs Old `110.3 tok/s` |
|---|---:|---:|---:|---:|---:|---:|
| Old baseline (`BF16 MTP`, `ngram=0`, `off`) | `110.34` (`23.8 ms/step`) | — | — | — | — | `1.00×` |
| **`off`** (100% official unmodified BF16+MXFP4) | **`117.21`** (`23.2 ms/step`) | **`126.42`** (`accept=2.94`) | **`228.03`** (`57.0/slot`) | **`322.69`** (`40.3/slot`) | **`381.93`** (`23.9/slot`) | **`3.46×`** (100% lossless) |
| **`q8-all`** (`AffineQ8 g64`, recommended!) | **`129.45–134.90`** (`20.5 ms/step`) | **`142.70`** (`accept=2.94`) | **`264.70`** (`66.2/slot`) | **`352.31`** (`44.0/slot`) | **`423.41`** (`26.5/slot`) | **`3.84×`** |
| **`q4-hybrid`** (`Q4` MLP/shared + `Q8` GDP/DSA) | `121.63` (`20.4 ms/step`) | `135.92` (`accept=2.78`) | **`265.98`** (`66.5/slot`) | **`358.63`** (`44.8/slot`) | **`427.71`** (`26.7/slot`) | **`3.88×`** |
| **`q4-all`** (`Q4` dense/GDP/DSA/shared) | **`136.27`** (`19.7 ms/step`) | **`143.07`** (`accept=2.82`) | **`264.93`** (`66.2/slot`) | **`364.62`** (`45.6/slot`) | **`439.36`** (`27.5/slot`) | **`3.98×`** |

#### Head-to-Head Quality Sanity Check (`off` vs `q8-all` vs `q4-hybrid` vs `q4-all`, `temp=0.0`)
- **Rust Dijkstra (`256 tok`):** `q8-all` produced **100% character-for-character identical** output to exact BF16 (`off`); `q4-hybrid` and `q4-all` produced clean, compiling Rust implementations with `BinaryHeap<Reverse<...>>`.
- **AIME-style Number Theory (`lcm(a,b) = 2^3 * 3^2 * 5^4, 10 | gcd(a,b)` → exact answer `175`):** All four modes (`off`, `q8-all`, `q4-hybrid`, `q4-all`) derived the exact answer **`175`** cleanly; `q8-all` preserved identical MTP draft agreement to BF16 (`60.3%` vs `60.0%`, `accept = 2.94` vs `2.94`), whereas `q4-all` showed a modest `-2–6%` drop in MTP draft hit rate (`56.3%` vs `64.3%` at `B=4`). **Recommendation:** use `off` for strict unmodified weights, **`q8-all`** for near-lossless production serving, and **`q4-all`** for peak `B=1`/`B=16` throughput.

#### End-to-End Live HTTP SSE Streaming (`mistral5-serve`, `q8-all`, `active_slots=8`, `quantum=4`, `sort_min=8`)
Measured over real concurrent HTTP `/v1/chat/completions` (`stream=true`, `max_tokens=256`, distinct coding prompts per client, including prefill + JSON/SSE serialization):
- **`B=1` (`temp=0.0`):** `avg_ttft = 0.16s`, **`126.0 tok/s`** end-to-end HTTP wall
- **`B=4` (`temp=0.0`):** `avg_ttft = 0.46s`, **`252.5 tok/s`** aggregate (**`63.1 tok/s/req`**)
- **`B=8` (`temp=0.0`):** `avg_ttft = 0.80s`, **`320.9 tok/s`** aggregate (**`40.1 tok/s/req`**)
- **`B=8` (`temp=0.2`):** `avg_ttft = 0.54s`, **`307.4 tok/s`** aggregate (**`38.4 tok/s/req`**)

### 12-Hour Live Production Soak Telemetry (`2,871` OASP Coding-Agent Turns)
- **Uptime & Stability:** `11h 58m` continuous load across 127 agent trials (`TB 2.1` + `Algo20` + `FCS20`), **0 crashes**, **0 OOMs**, steady **`64.7 GiB` RSS** (zero memory leak).
- **Live Throughput (`2,818` completed turns):** **`116.5 tok/s` average decode**, **`153.3 tok/s` peak decode**, **`3.14 / 4.00` average MTP accept**, **`82.0%` average KV prefix cache hit rate**.
- **Longest Live Context Served:** **`171,420` prompt tokens** cleanly served without OOM; `133.4 tok/s` sustained decode at `76.2K` context (`99–100%` KV hit).

---

## 3. Full 3-Stage Coding Agent Benchmark Sweep (`thinker`, Harbor + `octos 2.1.0`)

Evaluated end-to-end using `octos 2.1.0` over native `OASP/1.0-draft` (`--effort low`, `NO_WEB=1` on Frontier-CS), compared directly against previous `thinker` Harbor runs on the identical harness and task subsets.

### Headline Cross-Model Comparison (`--effort low`)

| Benchmark | **Mistral 5 Flash (`mistral5-mlx-oasp`, 4× M5 Ultra MXFP4)** | DeepSeek-V4.1 (`tp4-chat`, 4× M5 Ultra `oQ4e`) | DeepSeek-V4.1 (`hz01-oasp`, `hz01` 80K ctx) | GLM-5.3 FP8 (`glm53-mlx-oasp`, 4× M5 Ultra) |
|---|---:|---:|---:|---:|
| **Terminal-Bench 2.1** (`87` non-qemu tasks, `N=4`) | `51.72%` (`45/87`, `28` exc) | `59.77%` (`52/87`, `20` exc) | `57.47%` (`50/87`, `15` exc) | `55.17%` (`48/87`, `17` exc) |
| ↳ *TB 2.1 Non-Timeout Pass Rate* | **`71.19%`** (`42/59`) | `73.13%` (`49/67`) | `69.44%` (`50/72`) | `65.71%` (`46/70`) |
| **AlgoTune `algo20`** (`20` tasks, `N=1`) | **`5.844×`** (`0` exc) **#1** | `5.328×` (`0` exc) | `2.658×` (`1` exc) | `4.650×` (`2` exc) |
| **Frontier-CS `fcs20`** (`20` tasks, `N=2`, 30m/trial) | **`34.29%`** scored / **`32.58%`** all-20 (`7` TO, `1` VTO) **#1** | `10.63%` (`9` exc) | `23.33%` (`10` exc) | `14.60%` (`14` exc) |
| **Total Sweep Runtime** | `11h 45m` (`5h50m` + `2h37m` + `3h18m`) | — | — | — |

Raw exported Harbor CSVs:
- [docs/benchmarks/mistral5-mlx-oasp-tb21-low-20261219-1437.csv](benchmarks/mistral5-mlx-oasp-tb21-low-20261219-1437.csv)
- [docs/benchmarks/mistral5-mlx-oasp-algo20-low-20261219-1437.csv](benchmarks/mistral5-mlx-oasp-algo20-low-20261219-1437.csv)
- [docs/benchmarks/mistral5-mlx-oasp-fcs20-low-20261219-1437.csv](benchmarks/mistral5-mlx-oasp-fcs20-low-20261219-1437.csv)

### Stage 1 Analysis — Terminal-Bench 2.1 (`51.72%` headline, `71.19%` non-timeout)
- On completed (non-timed-out) tasks, Mistral 5 Flash scored **`71.19%` (`42/59`)**, beating GLM-5.3 FP8 (`65.71%`, `46/70`) by **`+5.48 pts`** and tracking DeepSeek-V4.1-Flash (`69.4%–73.1%`), aligning closely with published Terminal-Bench 4.1 ordering (DeepSeek V4.1 ~57% > Mistral 5 Flash 44.4%–47.0% > GLM-5.3 ~41.8%).
- **Why TB 2.1 had 28 `AgentTimeoutError`s (vs 17 on GLM-5.3) — Root Cause Diagnosed & Fixed Post-Sweep:**
  1. During the sweep, `CtrlMsg::Start` prefilled entire prompts before returning to the decode round-robin loop, and `PrefixCachePool` skipped multimodal turns. On `financial-document-processor`, a `38,424`-token multimodal prompt took **`42.4s`** (`906 tok/s`) — `0.4s` past `octos`'s `42s` first-token idle timeout — freezing all 4 concurrent slots and triggering a 4× retry storm that simultaneously timed out 3 neighboring trials (`feal-linear-cryptanalysis`, `filter-js-from-html`, `fix-code-vulnerability`).
  2. `octos 2.1.0`'s `ContextManager` rewrites non-`call_`/`fc_` tool-call IDs (`Ol27h2Zu1 → call_Ol27h2Zu1`) while `OaspProvider`'s prefix digest hashed the raw ID, causing `ctx_id: null` full-history fallbacks on 100% of Mistral's 9-char IDs.
- **Post-sweep fixes implemented & verified live on 4× M5 Ultra (`serve.rs` + `model.rs`):**
  1. **Interleaved chunked prefill (`1024`-token chunks)** interleaved with decode quantums + OASP `task.prefilling` progress events (`[(1024, 3079), (2048, 3079), (3070, 3079)]` verified live) and `<1s` mid-prefill cancellation.
  2. **Multimodal text-prefix caching** up to the first `[IMG]` token (`3,070 / 3,091 = 99.3%` cache hit verified live on a PNG vision request).
  3. **OASP `call_`-prefixed wire tool-call IDs** (`call_ndTsyDMLF`, lossless since Tekken v15 does not tokenize `call_id`) + `ctx.create` alias.

### Stage 2 Breakdown — AlgoTune `algo20` (`5.844×`, `0` exceptions — #1)
Standout speedups (with `0` exceptions across all 20 tasks in `2h 37m 29s` at `N=1`, `95–100%` KV cache hits, `130–148 tok/s` decode):
- `battery-scheduling`: **`50.09×`** (vs DSv41 `47.48×`, GLM-5.3 `20.28×`)
- `graph-isomorphism`: **`47.18×`** (vs DSv41 `22.61×`, GLM-5.3 `8.28×`)
- `count-riemann-zeta-zeros`: **`7.31×`** (vs DSv41 `0.00×`, GLM-5.3 `34.98×`)
- `optimal-advertising`: **`5.03×`** (vs DSv41 `0.00×`/`2.22×`, GLM-5.3 `1.23×`)
- `communicability`: **`2.40×`** (vs DSv41 `0.00×`, GLM-5.3 `2.03×`)
- `affine-transform-2d`: **`1.86×`** (vs DSv41 `1.00×`, GLM-5.3 `1.00×`)
- `polynomial-real`: `1.01×`, `cumulative-simpson-multid`: `1.00×`, `rocket-landing-optimization`: `1.00×` (`11` tasks scored `0.00×` due to aggressive optimization verification failures).

### Stage 3 Breakdown — Frontier-CS `fcs20` (`34.29%` scored / `32.58%` all-20 — #1)
Completed 20 research/algorithmic problems in `3h 17m 36s` (`N=2`, 30m/trial, `NO_WEB=1`), shattering all prior baselines (`23.33%` DSv41 `hz01-oasp`, `16.29%` GLM-5.3 `perf-oasp`, `14.60%` GLM-5.3 FP8, `10.63%` DSv41 `tp4-chat`):
- `frontier-cs-175`: **`60.50%`**, `frontier-cs-27`: **`57.35%`**, `frontier-cs-85`: **`56.21%`**, `frontier-cs-6`: **`53.33%`**, `frontier-cs-249`: **`52.47%`**, `frontier-cs-243`: **`51.71%`**, `frontier-cs-25`: **`49.51%`**, `frontier-cs-68`: **`47.69%`**, `frontier-cs-187`: **`46.34%`**, `frontier-cs-50`: **`41.94%`**, `frontier-cs-14`: **`37.99%`**, `frontier-cs-5`: **`37.46%`**, `frontier-cs-183`: **`31.65%`**, `frontier-cs-11`: **`20.00%`**, `frontier-cs-54`: `7.42%` (`4` zeros + `1` `VerifierTimeoutError` on `fcs-158`).

---

## 4. Verification Summary

- **Rust Unit + Tokenizer Parity Tests:** `6/6` passed (`cargo test --offline -p mistral5-mlx --lib`), including `351/351` strings + `4/4` multi-turn chats exact parity vs `mistral_common 1.13.1` + `test_ngram_draft_most_recent_and_fallback`.
- **Metal 4 Kernel & Continuous Batching Parity (`mistral5-parity`):** `14/14` passed (`max_abs = 0.000000` on all custom kernels, `bf16_lm_head_fp32` at `T=16`/`T=20`, and `GdpAttention::forward_batch` + `DsaAttention::forward_batch` `B=3` `[4, 1, 3]` + `ssm_state` vs independent single-slot calls; `LinearWeight` `mxfp8` `rel_rmse = 0.0235`, `affine_q8` `rel_rmse = 0.0047` including `N=2696 → 2752` auto-padding).
- **Live 4-Mac OASP/1.0-draft + OpenAI + Vision + Continuous Batching Conformance:** Passed (`oasp/hello`, `ctx.create`/`ctx.fork`, `ctx.hint`, `task.prefilling`, `call_`-prefixed tool call IDs, `92.1%` continuation cache hit, `99.3%` multimodal PNG text-prefix cache hit, `max_output_tokens → incomplete`, `/v1/chat/completions`, `/v1/models`, and 8-concurrent-client HTTP streaming at `temp=0.0` and `temp=0.2`).

---

## 5. Dual-Model Co-Hosting (TP=2 Pair B) & Cross-Model OASP MathArena Evaluation

Using `scripts/merge_tp4_to_tp2.py` (bit-exact TP=4 → TP=2 merger handling sub-tensor interleaving for fused `dsa.qkv_proj`, `gdp.wqkv_gate`, `gdp.w_decay_beta`, `gdp.conv1d`, and 3D MXFP4 routed experts) and `scripts/serve2_pairB.sh`, we co-hosted **Mistral 5 Flash TP=2 (`q8-all`) on `ms003+ms004` (`rdma_en3`, `:8055`)** simultaneously alongside **`DeepSeek-V4.1-Flash` TP=2 (`oQ4e`) on `ms001+ms002` (`rdma_en2`, `:8013` via `ominix-api` `:8000`)**.

### TP=2 Pair B (`ms003+ms004`) Live Telemetry
- **Footprint & Load:** `~115 GiB/Mac` (out of `256 GiB/Mac`, leaving `~130 GiB/Mac` free for KV/workspace), cold model load **`0.67s`**.
- **Decode & OASP KV Reuse (`q8-all`):** **`91.5–119.0 tok/s` (`B=1`)**, `55–98 tok/s/slot` under live 2-slot multi-turn TIR (`92.1%–99.3%` intra-model OASP KV cache hit across `run_python` turns), 100% OASP/1.0-draft conformance passed (`17*23=391`, tool calls, continuation cache hit).
- **Cancel-Safe OASP KV Preservation (`serve.rs`):** During long-horizon multi-round debate runs, we identified that `CtrlMsg::Cancel` discarded the checked-out `parent_ctx_id` KV+GDP state (dropping subsequent continuations from `99%` → `1%` hit); fixed in `serve.rs` by saving a checkpoint at `keep` and restoring `parent_ctx_id` back into `PrefixCachePool` on cancellation.

### MathArena Olympiad (`apex_2025`) & PhD Research Math (`arxivmath-1026`, `phd12`) Results

| Benchmark & Setup | Score | Passed Indices | Key Observations |
|---|---:|---|---|
| **`apex_2025` — Solo `DS4F` raw** | `8/12` (`66.7%`) | `0, 2, 3, 4, 5, 6, 7, 8` | Missed `1, 9, 10, 11` |
| **`apex_2025` — Solo `DS4F` mathloop** | `9/12` (`75.0%`) | `2, 3, 4, 5, 6, 7, 8, 9, 10` | Prior local peak; missed `0, 1, 11` |
| **`apex_2025` — OASP Dual-Model Council `v2`** | `7/12` (`58.3%`) | `0, 5, 6, 7, 8, 9, 10` | Bidirectional Stage-2 rescue on `idx=0` (M5 → DS4F: `4049`) & `idx=8` (DS4F → M5: `8π/3+2√3`); dropped `2, 3, 4` to pure-branch `tools` leak |
| **`apex_2025` — OASP Council `v3` rerun on `2, 3, 4`** | `2/3` (`66.7%`) → **`9/12` combined** (`75.0%`) | Rescued `2, 3` (`0, 2, 3, 5, 6, 7, 8, 9, 10`) | Fixed pure-branch `tools` leak + sibling-aware Stage-2 critic: on `idx=3`, `ds_deep` + Stage-2 critics rescued `ds_tir` (`200` → `6266942768`, `17/17` Python, `195.9K` cached KV tok in `142.8s`); `idx=2` resolved `1980/169` (`87.9%` KV hit) |
| **`apex_2025` — OASP Prover–Disprover Debate (`1, 11`)** | `0/2` (`idx=1, 11` misses) | — | `Mistral 5` Disprover refuted `DS4F`'s `4/3` → `3/4` in `37.5s` (`96.1%` KV hit) on `idx=1`; on `idx=11`, both critics caught and refuted every fake lower-bound proof of `3037` (finding explicit counterexample `(0,2,1,5,4,3)` in `22.6s`, `96.9%` KV hit) |
| **`arxivmath-1026` (`phd12`) — Solo `DS4F` raw** | `0/12` (`0.0%`) | — | Avg `66,009` tok/problem |
| **`arxivmath-1026` (`phd12`) — Solo `Mistral 5` TP=4 `q8-all`** | `0/12` (`0.0%`) | — | `11/12` hit `1800s` cap inside `[THINK]`; `idx=21` finished (`43,997` tok, `pred=4` vs `5`); 0 crashes over 60m at `B=6` |
| **`arxivmath-1026` (`phd12`) — Solo `DS4F` mathloop / RLVR** | `1/12` (`8.3%`) | `24` | Best prior local score |
| **`arxivmath-1026` (`phd12`) — OASP Prover–Disprover Debate `v4`** | `0/12` (`0.0%`) | — | Full `2h 33m` soak (`0` crashes / `0` OOMs, **`84.8%`** avg intra-model OASP KV hit, up to `97.4%` on `Mistral 5` / `94.4%` on `DS4F`); confirms debate multiplies verification within model capability (Olympiad math) but cannot synthesize missing graduate research theorems (cloud `gemini-4-neon-xhigh`: `4/12`, `gpt-6.2-astra`: `11/12`) |
