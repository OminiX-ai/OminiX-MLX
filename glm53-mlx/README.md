# `ominix-glm53-mlx`

**Standalone Pure-Rust + Metal 4 Inference & Serving Engine for Full 753B Native FP8 `zai-org/GLM-5.3` over 4-Mac Apple Silicon Thunderbolt 5 RDMA**

`ominix-glm53-mlx` runs the **unmodified official native FP8 E4M3 `[128, 128]` checkpoint of `zai-org/GLM-5.3`** (`753B` total / `~40B` active parameters, `78` layers + **Layer 78 Multi-Token Prediction**, `256` MoE experts Top-8 + 1 shared expert, `21` full + `57` shared Lightning Indexers, `1M` native context window) across **4× 256 GB Apple M5 Ultra Macs (`179.10 GiB/Mac` resident)** with zero Python in the runtime path and zero lossy 4-bit requantization.

---

## Headline Live 4-Mac Results (`zai-org/GLM-5.3`, Native FP8 E4M3)

| Benchmark (4× M5 Ultra TP=4, `IBV_MODE=single`) | Result | Notes |
| :--- | :--- | :--- |
| **Decode TG — Reasoning / Coding (`spec_k=2`)** | **`56.17 tok/s`** | `mean_accept=2.48`, `draft=2.66 ms`, `verify=41.37 ms` |
| **Decode TG — OpenAI HTTP API (`glm53-serve :8053`)** | **`58.59 tok/s`** | Steady-state `POST /v1/chat/completions`, `mean_accept=2.52` |
| **Decode TG — High-Acceptance Continuation (`spec_k=2`)** | **`62.29 tok/s`** | `PP512` (`mean_accept=2.86`, `draft_rate=95.5%`) |
| **Decode TG — Raw No-MTP Baseline (`spec_k=0`)** | **`35.71 tok/s`** | `28.0 ms/tok` (`713 GB/s` sustained MoE DRAM!) |
| **Prefill Throughput (`PP4096` / `PP8192` / `PP16384`)** | **`1,181.4` / `1,056.8` / `892.1 tok/s`** | Custom Metal 4 NAX `BK=64` FP8 GEMM & Grouped MoE |
| **Long-Context Needle-in-a-Haystack (`8K` & `16K`)** | **100% PASS** (`749281-ORION`) | Verified `4×` & `8×` past `index_topk=2048`; **`46.41 tok/s`** TG @ 16K (`42–53 tok/s` up to `91K` live) |
| **Resident / Peak GPU RAM per Mac** | **`179.10` / `182.53 GiB`** (@ 16K) | Fits 755.6 GB FP8 model across 4× 256 GB Macs with ~58 GiB headroom (tested live to `120K` context) |
| **vs. Single-Mac 4-bit MLX SOTA (`18–26 tok/s`)** | **`2.2×–3.4×` faster** | At **official native FP8** (not lossy 4-bit) with full Layer 78 MTP |
| **Full 127-Task Native OASP Coding Agent Sweep (`octos 2.1.0`)** | **TB2.1 `48/87` (`55.2%`) · Algo20 `19/20` (`4.65×`) · FCS20 `0.1460`** | Beats Dec 13 `hz01` 8× 910B1 on TB2.1 (`+8.1%`) & Algo20 (`+59.7%` mean speedup); `0` OASP errors across `1,617` turns / `1.38M` tok |

See [docs/BENCHMARK.md](docs/BENCHMARK.md) for the full 3-stage agent benchmark report (with exported Harbor CSVs in `docs/benchmarks/`), kernel breakdown, profiling tables, and numerical parity validation.

---

## Key Features

- **Zero-Dequant Native FP8 E4M3 `[128, 128]` Kernels (`glm53-mlx/src/kernels/`):**
  - 2-instruction bit-exact register E4M3 unpack (`fp8_common.metal`).
  - `uint4` vectorized decode QMV (`fp8_qmv.metal`, up to `726 GB/s` = `88.6%` of M5 Ultra peak).
  - All-80-core 2-stage exact FP32 `noaux_tc` MoE router (`moe_route_proj.metal` + pure-register `moe_route_topk.metal`).
  - Direct 2-launch `M=1` fused 8-routed + 1-shared MoE (`713 GB/s` across 75 cold-DRAM layers) and on-GPU deduplicated `M=2..8` verify MoE (`moe_dedup.metal`, reads shared & overlapping experts once per verify batch).
  - Metal 4 NAX `BK=64` FP8 GEMM & Expert-Grouped MoE prefill kernels (`fp8_gemm_nax.metal`, `fp8_moe_grouped_nax.metal`).
- **Full `GlmMoeDsaForCausalLM` Sparse Architecture:**
  - Load-time fused `qkv_a_proj`, pre-transposed absorb-mode MLA (`L <= 16`) & expanded FlashAttention-256 prefill (`L > 16`).
  - Metal 4 NAX Lightning Indexer (`dec_idx_score.metal`, `dec_idx_score_shared.metal`) supporting GLM-5.3's 21 full + 57 shared indexer layers (`index_topk = 2048`) with short-context `wq_b` skip.
- **Native Layer 78 Multi-Token Prediction (MTP):**
  - Full Layer 78 MTP (`enorm`, `hnorm`, `eh_proj`, full Layer 78 MLA/Indexer/MoE, `shared_head.norm`) with O(1) KV-cache rollback (`cache.rs`) and lossless draft+verify (`spec_k = 0..4`).
- **Native `OASP/1.0-draft` WebSocket & OpenAI-Compatible Server (`glm53-serve`):**
  - Exposes Native OASP WebSocket (`GET /v1/oasp/ws`, `/oasp/ws`, `GET /v1/oasp/state`) alongside OpenAI HTTP (`GET /health`, `GET /models`, `GET /v1/models`, `POST /chat/completions`, `POST /v1/chat/completions`).
  - Preemptive 4-slot round-robin quantum scheduler (`GLM53_MAX_ACTIVE_SLOTS=4`, `GLM53_QUANTUM_STEPS=24`) strictly single-threaded on the Metal GPU thread with TCP lockstep worker orchestration (`GLM53_CTL`) over TB5 `JACCL` RDMA and live `task.cancel` / disconnect cancellation.
  - Zero-eviction shared prefix KV cloning (`ModelCache::clone_prefix`, `98%` continuation / `86%` root KV cache hit rates), incremental JSON-escaped `<tool_call>` streaming, and canonical OASP `status: "incomplete"` + `incomplete_details` on `max_output_tokens`.
  - All model limits (`context_window = 1048576`, `max_model_len`, `max_output_tokens`) derived strictly from `config.json` / `generation_config.json`.

---

## Repository Layout

```text
ominix-glm53-mlx/
├── Cargo.toml                  # Rust workspace (glm53-mlx + vendored mlx-rs)
├── glm53-mlx/
│   ├── src/
│   │   ├── config.rs           # Strict config.json / generation_config.json loader
│   │   ├── fp8.rs              # Native FP8 Metal 4 kernel dispatch (QMV, NAX, MoE, Router)
│   │   ├── idx_score.rs        # Metal 4 NAX Lightning Indexer dispatch
│   │   ├── attn.rs             # MLA + 21-full / 57-shared DSA Indexer
│   │   ├── moe.rs              # Dense MLP (0..2) + MoE (3..78)
│   │   ├── cache.rs            # Pre-allocated buffer-donating MLA + Indexer KV cache
│   │   ├── model.rs            # Glm53Model + Layer 78 MTP speculative loop
│   │   ├── weights.rs          # Eager layer-by-layer TP=4 safetensors loader
│   │   ├── dist.rs             # MLX JACCL TB5 RDMA collectives
│   │   ├── chat.rs             # Official tokenizer.json + chat_template.jinja
│   │   ├── kernels/            # 13 custom Metal 4 (.metal) kernels
│   │   └── bin/
│   │       ├── bench.rs        # 4-Mac TP=4 benchmark & needle-in-a-haystack runner (glm53-bench)
│   │       ├── serve.rs        # OpenAI-compatible 4-Mac HTTP server (glm53-serve)
│   │       ├── kbench.rs       # Single-layer cold-DRAM kernel microbench (glm53-kbench)
│   │       └── parity.rs       # Numerical & greedy MTP equivalence suite (glm53-parity)
├── scripts/
│   ├── shard_glm53_tp4.py      # Lossless streaming TP=4 sharder for zai-org/GLM-5.3
│   ├── deploy_bins.sh          # Release build & rsync deploy across ms001-ms004
│   ├── bench4.sh               # 4-Mac JACCL benchmark launcher
│   ├── serve4.sh               # 4-Mac JACCL glm53-serve launcher
│   └── test_parity.py          # Synthetic GlmMoeDsa reference fixture generator
└── docs/
    └── BENCHMARK.md            # Full live 4-Mac benchmark & profiling report
```

---

## Quick Start

### 1. Build
```bash
export MLX_PREBUILT_PATH=/Users/Shared/src/mlx-prebuilt-0.32.5
export DYLD_LIBRARY_PATH=$MLX_PREBUILT_PATH
cargo build --release --bins
```

### 2. Losslessly Shard Official `zai-org/GLM-5.3` Across TP=4
```bash
python3 scripts/shard_glm53_tp4.py \
  --repo zai-org/GLM-5.3 \
  --out-dir /Users/Shared/models/GLM-5.3-FP8-TP4 \
  --hosts ms001,ms002,ms003,ms004
```

### 3. Deploy & Benchmark on 4× Mac Studio M5 Ultra
```bash
./scripts/deploy_bins.sh

# Reasoning / Coding MTP sweep (spec_k = 0..3)
./scripts/bench4.sh --spec-k 0,1,2,3 --max-tokens 256

# 16K Long-Context Needle-in-a-Haystack (> index_topk=2048)
./scripts/bench4.sh --needle-ctx 16384 --spec-k 0,2 --max-tokens 192
```

### 4. Serve OpenAI-Compatible HTTP API (`:8053`)
```bash
./scripts/serve4.sh

curl -s http://127.0.0.1:8053/v1/models | python3 -m json.tool
curl -s http://127.0.0.1:8053/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"GLM-5.3-FP8","max_tokens":256,"messages":[{"role":"user","content":"Write a lock-free SPSC ring buffer in Rust."}]}'
```
