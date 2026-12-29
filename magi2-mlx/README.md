# `magi2-mlx` — 4-Mac Apple Silicon Engine for Sand.ai MAGI-2 (482B NVFP4)

Native Rust / Metal 4 NAX OminiX-MLX engine for **Sand.ai MAGI-2** (482B total / ~27B active Multi-Head MoE unified video + 44.1 kHz stereo audio diffusion transformer), executing **`DAGroup-PKU/RBA-MAGI-2-NVFP4`** across 4× Mac Studio M5 Ultra (`4 × 256 GiB`) with T2V, I2V (`--image`), R2V (`--ref-groups`), Metal 4 NAX INT8 GQA SageAttention-2, 4-Mac synchronized TeaCache, and a persistent HTTP resident daemon (`magi2-daemon` on `:8026`).

## Verified End-to-End Benchmarks (4× Apple M5 Ultra, `540p 16:9` `896×512`, `12.5 fps`, 16 steps)

| Mode / Stage | Details | Measured Latency |
|---|---|---|
| **T2V 5.0s Baseline (Exact 16-step BF16 SDPA)** | `30,732` tokens, 40L resident, `ms001–004` under external renderer load | DiT `595.89s` (`~37.2s/step`) |
| **T2V 5.0s Accelerated (NAX Sage2 + TeaCache `0.15`)** | 4-Mac synced TeaCache skips `8/16` middle steps (`0.68s/skipped step`, visually indistinguishable) | **DiT `291.71s` (2.04× faster!)**, Total **`305.54s`** (`0s` reload via daemon) |
| **I2V 2.0s (`image_path` via `magi2-daemon :8026`)** | `Wan22VaeEncoder` (`0.46s`) + 16-step DiT (`9/16` skipped) + decode + mux | **Total `112.58s`** (`40.57 dB` Frame-0 lock!) |
| **1. Text Encoder** | Local MLX `Qwen3.5-27B-8bit` (Layer 61 / `hidden_states[-3]`, T2V & R2V `--ref-groups`) | `3.08s` load + `1.22s` encode |
| **2. 482B NVFP4 DiT Boot (Once in `magi2-daemon`)** | 40 layers (`35 GiB` BF16 + `61 GiB` EP=4 NVFP4/Mac) + Rank-0 resident VAEs | `14.16s` across 4 Macs (`0s` per request!) |
| **3. NAX INT8 GQA SageAttention-2 (`16Q/2KV + Sinks`)** | Smooth-K sink compensation + post-loop FP32 sink gate (`cos=0.999574`) | **1.24× faster** than MLX BF16 SDPA at `S=30,731` |
| **4. Video Encode (`Wan22VaeEncoder`)** | Pure Rust MLX 3D causal encoder (`5×256×256` → `TurboVAED` roundtrip `41.47 dB`) | `0.46s` (`896×512` first frame) |
| **5. Video Decode (`TurboVAED`)** | Pure Rust MLX 3D Conv (`[48, 17, 32, 56]` → `65×512×896`) | `6.93s` idle (`12.98s` shared) |
| **6. Audio Encode / Decode (`EAR_VAE` 44.1 kHz)** | Pure Rust MLX + fused Metal `SnakeBeta` (`OobleckEncoder` + `ContinuousTransformer` + `OobleckDecoder`) | `0.29s` enc / `0.20s` dec |
| **7. VideoToolbox H.264 + AAC Mux** | Single-pass NEON + VideoToolbox (`mux_mp4_44k`) | `0.45s` |

## Architecture & Exact Parity

1. **40-Layer 482B NVFP4 DiT (`src/dit.rs`, `src/nvfp4.rs`, `src/kernels.rs`, `ominix-ops/src/nax_sage.rs`)**:
   - **Native Metal 4 NAX `nvfp4_qmm_t_nax`** (`mode="nvfp4"`, `group_size=16`, `bits=4`): RBA CuTe `32×4×4` scales are pre-unswizzled offline into linear `float8_e4m3fn` and nibbles packed into `uint32`; RBA's exact power-of-two `1/1024 = 2^-10` scale factor is absorbed into BF16 activations with **0-bit mantissa loss** (`cosine = 0.99999864`).
   - **Metal 4 NAX INT8 GQA SageAttention-2 with Exact Attention Sinks** (`ominix_ops::nax_sage::sage2_attention_gqa_sinks`, enabled by default, toggle via `--sage-attn 1|0` / `MAGI2_SAGE_ATTN=0`): zero-copy GQA KV head indexing (`16Q/2KV`), Smooth-K sink shift compensation fused into Q quantization, and exact post-loop FP32 sink gate preserving full 7-bit INT8 softmax range (`cos = 0.999574`).
   - **4-Mac Synchronized Adaptive TeaCache (`TeaCacheState`)**: computes exact PreAdapter + Layer 0 every Euler step, reduces exact global `||h1(t) - h1(t-1)||_1 / ||h1(t-1)||_1` across all 4 Macs (`Dist::all_sum_f32`), broadcasts the authoritative Rank-0 skip decision (zero cross-rank drift), and reuses `prev_residual = h40 - h1` when below `--teacache <thresh>` (recommended `0.15` → **2.04× speedup**, `0.68s/skipped step`).
   - **Ulysses CP + EP=4 Multi-Head MoE (`src/dist.rs`)**: packed single-shot `[Q|K|V]` JACCL dual-wire TB5 RDMA (`jaccl_a2a`, `87.1 GB/s`) or full-mesh TCP (`--tcp`) + fused single-launch 4-head NVFP4 MoE (`1024` local experts/Mac).
   - **Zero-Spike Memory Controls (`src/safetensors_io.rs`)**: POSIX `pread` loader, `MAGI2_DENSE_BITS=16|8`, `MAGI2_STREAM_MOE=0|1`, `MAGI2_MLX_CACHE_LIMIT_GB=32`.

2. **Pure Rust MLX Encoders & Decoders (`src/wan_vae_enc.rs`, `src/turbo_vaed.rs`, `src/ear_vae.rs`, `src/sequence.rs`, `src/pipeline.rs`)**:
   - **`Wan22VaeEncoder`**: pure Rust 4-frame causal `Wan2.2_VAE` encoder (`scripts/convert_wan22_vae_enc.py` converts `Wan2.2_VAE.pth` → `wan22_vae_enc.safetensors` with zero PyTorch) supporting I2V (`--image`, center-crop + Lanczos3, `40.57 dB` Frame-0 lock) and R2V (`--ref-groups`, 13 `IMAGE_BUCKETS` + 16px-cell padding & 12.5 fps ref video).
   - **`TurboVAED`**: 80-tensor 3D Conv video decoder with sliding-window temporal overlap and `_turbo_unpatchify`.
   - **`EarVaeEncoder` + `EarVaeDecoder`**: full 44.1 kHz stereo `εar-VAE` encoder + decoder with fused Metal `SnakeBeta`.
   - **Full 4-Axis R2V Sequence Builder (`Magi2Sequence::build_with_refs`)**: `[video] [audio] [text] [ref_audios] [ref_images] [ref_videos] [pad]` with paired video/audio slots (`audio_parents`).

3. **Persistent 4-Mac Resident HTTP Daemon (`src/bin/daemon.rs`, `scripts/launch4_magi2_daemon.sh`)**:
   - Keeps the 40-layer 482B NVFP4 DiT hot across `ms001–ms004` + `TurboVAED` / `EAR_VAE` / `Wan22VaeEncoder` resident on Rank 0 (`0s` model reload per request).
   - Exposes `GET /health`, `POST /generate` (T2V, I2V, R2V), and `POST /shutdown` on `:8026`.

## Quick Start

```bash
# 1. Prepare EP=4 NVFP4 shards + convert Wan2.2 VAE encoder weights (zero PyTorch)
python -u magi2-mlx/scripts/prepare_rba_magi2_ep4.py
python -u magi2-mlx/scripts/convert_wan22_vae_enc.py

# 2. Build Rust binaries + VideoToolbox 44.1 kHz MP4 muxer
cargo build --release --offline -p magi2-mlx --bins -j 8
swiftc -O magi2-mlx/scripts/mux_mp4_44k.swift -o /Users/Shared/models/MAGI-2-NVFP4/bin/mux_mp4_44k

# 3. Launch persistent 4-Mac resident HTTP daemon on :8026
magi2-mlx/scripts/launch4_magi2_daemon.sh --sync --jaccl --http-port 8026 --sage-attn 1

# 4. Generate T2V / I2V / R2V via HTTP (0s model reload)
curl -sS http://127.0.0.1:8026/health
curl -sS -X POST http://127.0.0.1:8026/generate -H 'Content-Type: application/json' -d '{
  "prompt": "A golden retriever puppy running along an ocean beach at sunset...",
  "image_path": "/Users/Shared/models/MAGI-2-NVFP4/test_i2v_frame0.png",
  "seconds": 5.0, "resolution": "540p", "aspect_ratio": "16:9", "fps": 12.5,
  "steps": 16, "seed": 42, "teacache": 0.15, "sage_attn": true,
  "out_mp4": "/Users/Shared/models/MAGI-2-NVFP4/out.mp4"
}'

# 5. Clean shutdown across all 4 Macs
curl -sS -X POST http://127.0.0.1:8026/shutdown
```
