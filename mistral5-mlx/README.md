# ominix-mistral5-mlx

High-performance, 100% lossless Rust + Metal 4 MLX inference engine and native **OASP/1.0-draft** + OpenAI HTTP/WebSocket server for **Mistral 5 Flash** (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, 422.1B total / 24.1B active, native `MXFP4` + `BF16`, 1M native context, 30-layer Pixtral ViT, built-in Depth-3 MTP) running TP=4 over Thunderbolt 5 JACCL RDMA across **4× Mac Studio M5 Ultra (256 GB/Mac)**.

## Highlights

- **100% Official Lossless Weights (`240.57 GiB` total = `65.9 GiB/Mac` TP=4):** Preserves official OCP `MXFP4` (E2M1 + UE8M0) across all 512 routed experts × 36 MoE layers and exact `BF16` across all dense/GDP/DSA/shared-expert/vision/`lm_head`/MTP tensors.
- **Full Mistral 5 Hybrid Architecture:**
  - **52 blocks / 92 sub-layers:** 40 Gated DeltaNet (`GDP`) linear-attention layers + 12 DeepSeek Sparse Attention (`DSA`, `K=2048` top-k indexer + native FlashAttention `fast_sdpa`) layers with Wide Residual streams (`wide_residual.metal`).
  - **512-expert MoE (`top_k=10`) + 1 shared expert** with latent projections (`1536 -> 7168`) and `NORMALIZED_SIGMOID` routing (`moe_router_topk.metal`).
  - **Native 30-layer Pixtral ViT** (`vision.rs`): `14×14` patches, 2D RoPE (`cat([freqs_h, freqs_w])`), channel-major `2×2` `PatchMerger`, exact `erf` GELU adapter.
  - **Native Integrated Depth-3 MTP + Prompt N-gram Speculative Decoding:** O(1) GDP state snapshotting & rollback across all 40 recurrent/conv layers + 12 DSA KV caches + 100% lossless draft-only Q4 `lm_head` (`MISTRAL5_DRAFT_Q4_HEAD=1`) + Q4 MTP projections (`MISTRAL5_DRAFT_Q4_MTP=1`, cuts `mtp.safetensors` BF16 `272.6 → 72 MB`) + 0 ms prompt/history N-gram suffix drafter (`MISTRAL5_NGRAM_K=6`). Target verification always uses exact `BF16 -> FP32`.
  - **True Continuous Batching (`B = 1..16`):** Packs concurrent decoding slots through ONE shared 52-block forward pass (`forward_hidden_batch`), ONE `TT`-specialized `lm_head` pass (fused `bf16_lm_head_argmax` for greedy, single pass for `temp > 0`), zero-sync GPU-resident batched Q4 MTP drafting (eliminating 3× CPU-GPU flushes/step), sorted-expert `gather_qmm_mxfp4` (`MISTRAL5_MOE_SORT_MIN_T=8`), and ONE set of 91 TB5 RDMA barriers, with empirical batch-adaptive `spec_k` (`B=1 → k=3`, `B=2..4 → k=2`, `B=5..8 → k=1`, `B>=9 → k=0`) scaling from **`143 tok/s` (`B=1`)** to **`439.4 tok/s` (`B=16`)** aggregate!
  - **Opt-In Selective 8-bit / 4-bit Dense Quantization (`MISTRAL5_DENSE_QUANT`, default `off`):** Supports `off` (100% official unmodified BF16), `q8-mlp` / `q8-all` (Apple Silicon `affine` 8-bit `group=64`, `rel_rmse = 0.0047`, 100% identical greedy Dijkstra output & identical `2.94` MTP accept to BF16), `q4-hybrid` (`Q4` MLPs/shared/latent + `Q8` GDP/DSA), `q4-all` (`Q4` dense/GDP/DSA/shared), and `mxfp8-mlp` / `mxfp8-all` (OCP `mxfp8` `group=32`). Auto-pads unaligned `N=7720`/`2696` to multiples of 64 for 3–5× faster Steel QMM, and keeps `gdp.wo`, GDP conv/decay/SSM state, DSA norms, MoE routers, norms, embeddings, and target `lm_head` exact BF16/FP32.
  - **Exact `InstructTokenizerV15` (Tekken):** `351/351` strings + `4/4` multi-turn tool/thinking chats exact token-for-token parity against `mistral_common 1.13.1`.
- **10 Custom Metal 4 Kernels (`14/14` Parity Checks Passed, `max_abs = 0.000000`):**
  - `bf16_lm_head_fp32.metal` & `bf16_lm_head_argmax.metal` — compile-time `TT`-specialized (`T=1..16` register-resident, zero stack spill, + chunked `T <= 32`) BF16→FP32 GEMV (`820 GB/s` T=4, `2.38×` faster at `T=16`) + fused block-16 local argmax
  - `gdp_step.metal` & `gdp_step_packed.metal` — zero-copy strided Gated DeltaNet recurrence + O(1) MTP rollback snapshots
  - `causal_conv1d_silu.metal` — strided causal depthwise Conv1D + SiLU directly on fused `wqkv_gate_db` output
  - `gated_rms_norm.metal` — normal + `GATE_PACKED` fused gated RMSNorm
  - `wide_residual.metal` — register-cached single-pass 3-stream wide residual merge/write
  - `moe_router_topk.metal` — fused `E=512, K=10` normalized-sigmoid top-k MoE router (eliminates 324 Metal dispatches/step)
  - `dsa_indexer.metal` — fused causal sparse attention indexer
  - `clamped_relu2.metal` — fused clamped squared-ReLU activation
- **Native OASP/1.0-draft + OpenAI Server (`mistral5-serve`):**
  - Full WebSocket JSON-RPC 2.0 (`oasp/hello`, `engine/state.get`, `ctx.create`/`ctx.fork`, `ctx.inspect`, `ctx.pin`, `ctx.unpin`, `ctx.hint`, `ctx.drop`, `task.submit`, `task.cancel`, `task.prefilling`, `task.delta`, `task.completed`) + OpenAI `/v1/chat/completions` & `/v1/models` (100% derived `context_window = 1,048,576` from `params.json`).
  - **Interleaved Chunked Prefill (`MISTRAL5_PREFILL_CHUNK=1024`):** round-robins 1 prefill chunk (~0.9s) with active decode quantums (~0.2s), emits OASP `task.prefilling` progress heartbeats, and supports `<1s` mid-prefill cancellation.
  - **Hybrid GDP + DSA Prefix Cache Pool:** exact `parent_ctx_id` continuation + zero-eviction shared checkpoint cloning (`[/MODEL_SETTINGS]`), cancel-safe `parent_ctx_id` KV+GDP restoration on `task.cancel`, and multimodal text-prefix caching strictly before the first `[IMG]` token (`99.3%` hit verified live).
- **2×2 Dual-Model Co-Hosting (TP=2 on `ms003+ms004`):** Bit-exact TP=4 → TP=2 shard merger (`scripts/merge_tp4_to_tp2.py`) + Pair B launcher (`scripts/serve2_pairB.sh`) runs Mistral 5 Flash (`q8-all`, `~115 GiB/Mac`, `0.67s` load, **`91.5–119.0 tok/s`** `B=1`) simultaneously on `ms003+ms004` alongside `DeepSeek-V4.1-Flash` TP=2 on `ms001+ms002` for cross-model OASP multi-agent reasoning.

## Measured 4× Mac Studio M5 Ultra Performance

### Single-Stream & Continuous Batching Throughput (`IBV_MODE=double`, 4× Mac Studio M5 Ultra)

| Mode (`MISTRAL5_DENSE_QUANT`) | `B=1` (`spec_k=3`, code / math) | `B=4` (`spec_k=2`) | `B=8` (`spec_k=1`) | `B=16` (`spec_k=0`) | Speedup vs Old `110.3 tok/s` |
|---|---:|---:|---:|---:|---:|
| **`off`** (100% official unmodified BF16+MXFP4) | `117.2` / `126.4 tok/s` | **`228.0 tok/s`** (`57.0/slot`) | **`322.7 tok/s`** (`40.3/slot`) | **`381.9 tok/s`** (`23.9/slot`) | **`3.46×`** (100% lossless) |
| **`q8-all`** (`AffineQ8 g64`, recommended!) | **`134.9` / `142.7 tok/s`** | **`264.7 tok/s`** (`66.2/slot`) | **`352.3 tok/s`** (`44.0/slot`) | **`423.4 tok/s`** (`26.5/slot`) | **`3.84×`** |
| **`q4-hybrid`** (`Q4` MLP/shared + `Q8` GDP/DSA) | `121.6` / `135.9 tok/s` | **`266.0 tok/s`** (`66.5/slot`) | **`358.6 tok/s`** (`44.8/slot`) | **`427.7 tok/s`** (`26.7/slot`) | **`3.88×`** |
| **`q4-all`** (`Q4` dense/GDP/DSA/shared, BF16 `gdp.wo`/`lm_head`) | **`136.3` / `143.1 tok/s`** | **`264.9 tok/s`** (`66.2/slot`) | **`364.6 tok/s`** (`45.6/slot`) | **`439.4 tok/s`** (`27.5/slot`) | **`3.98×`** |

- **Long Context (`off`, `B=1`, `spec_k=3`):** `10K` prompt prefill **`1,445 tok/s`** / decode **`97.0 tok/s`**; `32K` prompt prefill **`1,364 tok/s`** / decode **`84.7 tok/s`**.
- **12-Hour Live Agent Soak (`2,871` OASP turns, `off`):** **`116.5 tok/s` avg / `153.3 tok/s` peak** (`3.14 / 4.00` accept), `82.0%` avg KV hit, up to **`171,420`-tok** context, 0 crashes / flat `64.7 GiB` RSS.

### Full 3-Stage Coding Agent Suite (`octos 2.1.0`, Native OASP, `--effort low`)

| Benchmark Suite | **Mistral 5 Flash (4× M5 Ultra MXFP4)** | DeepSeek-V4.1 (`tp4-chat`) | DeepSeek-V4.1 (`hz01-oasp`) | GLM-5.3 FP8 (4× M5 Ultra) |
|---|---:|---:|---:|---:|
| **Terminal-Bench 2.1** (`87` tasks, `N=4`) | `51.72%` (`45/87`) · **`71.19%` non-timeout** | `59.77%` (`73.13%` non-timeout) | `57.47%` (`69.44%` non-timeout) | `55.17%` (`65.71%` non-timeout) |
| **AlgoTune `algo20`** (`20` tasks, `N=1`) | **`5.844×`** (`0` exc) **#1** | `5.328×` (`0` exc) | `2.658×` (`1` exc) | `4.650×` (`2` exc) |
| **Frontier-CS `fcs20`** (`20` tasks, `N=2`) | **`34.29%`** (`32.58%` all-20) **#1** | `10.63%` | `23.33%` | `14.60%` |

See [docs/BENCHMARK.md](docs/BENCHMARK.md) for the complete roofline analysis, optimization progression, per-task breakdowns, and raw Harbor CSVs in [docs/benchmarks/](docs/benchmarks/).

## Quick Start

### 1. Shard Official Weights to TP=4 (`ms001`–`ms004`)
```bash
python3 scripts/shard_mistral5_tp4.py \
  --src /path/to/NemoChonk-Flash-422B-A24B-Preview \
  --dst /Users/Shared/models/NemoChonk-Flash-422B-MXFP4-TP4
```

### 2. Build, Verify & Deploy
```bash
cargo build --release
cargo test -p mistral5-mlx --lib
bash scripts/deploy_bins.sh
DYLD_LIBRARY_PATH=/Users/Shared/mistral5-bin /Users/Shared/mistral5-bin/mistral5-parity
```

### 3. Launch 4-Mac TP=4 Server (`:8055`)
```bash
# Default: 100% official unmodified BF16+MXFP4 weights + lossless Q4 MTP + N-gram + 8-slot continuous batching
IBV_MODE=double MISTRAL5_MAX_ACTIVE_SLOTS=8 bash scripts/serve4.sh

# Fastest near-lossless mode (+13-22% single-stream, up to 352 tok/s @ B=8 / 423 tok/s @ B=16): AffineQ8 (group=64)
IBV_MODE=double MISTRAL5_DENSE_QUANT=q8-all MISTRAL5_MAX_ACTIVE_SLOTS=8 bash scripts/serve4.sh

# Maximum-speed 4-bit dense tier (up to 143 tok/s @ B=1, 365 tok/s @ B=8, 439 tok/s @ B=16):
IBV_MODE=double MISTRAL5_DENSE_QUANT=q4-all MISTRAL5_MAX_ACTIVE_SLOTS=8 bash scripts/serve4.sh

# Benchmark continuous batching directly (B=1, 4, 8, 16)
EXTRA="MISTRAL5_DENSE_QUANT=q8-all" bash scripts/bench4.sh --batch 8 --spec-k 1 --max-tokens 256

# Verify OASP/1.0-draft + OpenAI conformance
python3 scripts/test_oasp_conformance.py

# Stop cleanly across all 4 nodes
bash scripts/stop4.sh
```

## Repository Layout

- `mistral5-mlx/src/` — Core Rust MLX model (`model.rs`, `gdp.rs`, `dsa.rs`, `moe.rs`, `mxfp4.rs`, `wide_res.rs`, `cache.rs`, `vision.rs`, `tekken.rs`, `weights.rs`, `dist.rs`, `oasp_ws.rs`, `fastk.rs`)
- `mistral5-mlx/src/kernels/` — 9 custom Metal 4 shaders
- `mistral5-mlx/src/bin/` — `mistral5-serve`, `mistral5-bench`, `mistral5-parity`, `mistral5-kbench`
- `scripts/` — `shard_mistral5_tp4.py`, `merge_tp4_to_tp2.py`, `deploy_bins.sh`, `serve4.sh`, `serve2_pairB.sh`, `stop4.sh`, `bench4.sh`, `test_oasp_conformance.py`
- `docs/` — `BENCHMARK.md` + exported Harbor CSVs (`docs/benchmarks/`)
