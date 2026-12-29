# `magi2-mlx` — 4-Mac Apple Silicon Engine for Sand.ai MAGI-2 (482B NVFP4)

Native Rust / Metal 4 NAX OminiX-MLX engine for **Sand.ai MAGI-2** (482B total / ~27B active Multi-Head MoE unified video + 44.1 kHz stereo audio diffusion transformer), executing **`DAGroup-PKU/RBA-MAGI-2-NVFP4`** across 4× Mac Studio M5 Ultra (`4 × 256 GiB`) with T2V, I2V (`--image`), R2V (`--ref-groups`), **Sol-Sage2 GQA+Sinks** block-sparse NAX attention, **fused NVFP4 MoE**, **4-Mac synchronized TeaCache**, **Dual-ANE `SPAN-2x` super-resolution + hardware `VTFrameProcessor` optical-flow 2× frame interpolation**, and a persistent HTTP resident daemon (`magi2-daemon` on `:8026`).

## Verified End-to-End Benchmarks (4× Apple M5 Ultra, 16 steps, 44.1 kHz Stereo Audio)

| Mode / Stage | Details | Shared-GPU Measured (4 Macs @ 100% external `nano_sim`) | Idle 4× M5 Ultra Est. |
|---|---|---:|---:|
| **540p 5.2s Baseline (Exact 16-step BF16 SDPA)** | `30,732` tokens, 40L resident, `12.5 fps` | DiT `595.89s` (`~37.2s/step`) | ~180s |
| **540p 5.2s Dense NAX-Sage2 + TeaCache `0.15`** | Skips `8/16` middle steps (`cos=0.999574`) | DiT `291.71s` (**2.04×**), Total `305.54s` | ~90s |
| **1024p (`1792×1024`) @ `25fps` Fast Path** | `540p@12.5fps` + **Sol-Sage2 `0.20` + Fused MoE + TeaCache `0.15`** + **Dual-ANE `SPAN-2x` + `VTFrameProcessor` 2×** (`0.96s`, `134.8 out-fps`, 0% GPU!) | **DiT `236.76s` (2.52×)**, Total **`251.61s`** | **~70s** |
| **True Native 720p (`1280×720`) 5.2s @ `25fps`** | Native `720p@12.5fps` (`61,468` tok) + **Sol-Sage2 `0.15` + Fused MoE + TeaCache `0.15`** + **`VTFrameProcessor` 2×** (`56–59s/step`, `0.95s/skip`) | **DiT `497.64s`**, Total **`531.12s`** | **~2.3 min** (vs 10–12m dense 25fps!) |
| **I2V 2.0s (`image_path` via `magi2-daemon :8026`)** | `Wan22VaeEncoder` (`0.46s`) + 16-step DiT (`9/16` skipped) + decode + mux | **Total `112.58s`** (`40.57 dB` Frame-0 lock!) | ~35s |
| **Single-Op Sol-Sage2 GQA+Sinks vs Dense NAX-Sage2** | `S=30,732 (keep=0.20)`: `171.6 → 51.3ms` (**3.35×**); `S=61,468 (0.15)`: `676.4 → 155.3ms` (**4.36×**); `S=115,468 (0.15)`: `2692 → 605.7ms` (**4.44×**) | `cos_all=0.999893`, `cos_suffix=0.999974` | ~5.5× vs MLX BF16 SDPA |
| **Boot / Reload (`magi2-daemon :8026`)** | 40L 482B NVFP4 DiT across 4 Macs + Rank-0 resident VAEs | `14.16s` once (**`0s` per request!**) | `14s` once |

## Architecture & Exact Parity

1. **40-Layer 482B NVFP4 DiT (`src/dit.rs`, `src/nvfp4.rs`, `src/kernels.rs`, `ominix-ops/src/nax_sage.rs`)**:
   - **Native Metal 4 NAX `nvfp4_qmm_t_nax`** (`mode="nvfp4"`, `group_size=16`, `bits=4`): RBA CuTe `32×4×4` scales are pre-unswizzled offline into linear `float8_e4m3fn` and nibbles packed into `uint32`; RBA's exact power-of-two `1/1024 = 2^-10` scale factor is absorbed into BF16 activations with **0-bit mantissa loss** (`cosine = 0.99999864`).
   - **Unified Direct Block-Sparse `Sol-Sage2 GQA+Sinks`** (`ominix_ops::nax_sage::sol_sage2_attention_gqa_sinks`, `--sol-keep auto|0|0.15|0.20`):
     - Zero-copy `16Q/2KV` GQA indexing, fused Smooth-K sink shift compensation, exact post-loop FP32 sink gate, and O(1) 2048-block threadgroup bitmask (supports up to 262K tokens).
     - Keeps **ALL suffix (audio, text, R2V ref) queries & keys 100% exact**, pins the **entire self-frame** (eliminating any intra-frame tearing) + temporal neighbor stripes, and runs Step 0 dense for clean global structure formation from pure noise (`cos_all = 0.999893`, `cos_suffix = 0.999974`).
   - **Fused NVFP4 Multi-Head MoE (`src/kernels.rs`, `src/dit.rs`)**:
     - `fused_moe_gather_scale`: vectorized `bfloat4` gather + `RBA_NVFP4_INV_GAIN` scale producing contiguous `x_in` so MLX hits its **12.3× faster** `lhs_indices=None` NAX `gather_qmm` path.
     - `fused_swiglu7_scaled`: register-fused clamped QuickGELU SwiGLU (`+1`) × `1/1024` eliminating a full `[flat_n, 2048]` BF16 read+write pass.
     - `invert_perm_u32` + `fused_moe_combine_t`: O(N) Metal permutation invert + vectorized `bfloat4` gather-weighted-sum-transpose replacing the 2nd `argsort(&order)` and 4 intermediate memory passes (**bit-exact `cos = 1.00000000, max_err = 0.000000`**).
   - **4-Mac Synchronized Adaptive TeaCache (`TeaCacheState`)**: exact global L1 reduction across 4 Macs (`Dist::all_sum_f32`) with authoritative Rank-0 skip broadcast (`--teacache 0.15` → skips `8/16` middle steps at `0.5s–0.95s` each).
   - **Ulysses CP + EP=4 (`src/dist.rs`)**: packed single-shot `[Q|K|V]` JACCL dual-wire TB5 RDMA (`jaccl_a2a`, `87.1 GB/s`) or full-mesh TCP (`--tcp`).

2. **Pure Rust MLX Encoders, Decoders & Dual-ANE Post-Processing (`src/wan_vae_enc.rs`, `src/turbo_vaed.rs`, `src/ear_vae.rs`, `src/sequence.rs`, `src/pipeline.rs`, `scripts/ane_sr_mux_44k.swift`)**:
   - **`Wan22VaeEncoder`**: pure Rust 4-frame causal `Wan2.2_VAE` encoder (`scripts/convert_wan22_vae_enc.py` zero-PyTorch converter; roundtrip `41.47 dB PSNR`, I2V Frame-0 lock `40.57 dB PSNR`).
   - **`TurboVAED`** + **`EarVaeEncoder`/`EarVaeDecoder`**: full 3D video decoder + 44.1 kHz stereo audio encoder/decoder with fused Metal `SnakeBeta`.
   - **Full 4-Axis R2V Sequence Builder (`Magi2Sequence::build_with_refs`)**: `[video] [audio] [text] [ref_audios] [ref_images] [ref_videos] [pad]` with paired video/audio slots (`audio_parents`).
   - **`ane_sr_mux_44k`**: Dual-ANE (`H11ANE` + `H11ANE1`, 0% GPU) CoreML `SPAN-2x` 2× neural super-resolution (`896×512 → 1792×1024`) + Apple Silicon hardware optical-flow 2× frame-rate conversion (`VTFrameProcessor` / `VTFrameRateConversionConfiguration`, `12.5 → 25.0fps`, **`134.8 out-fps`**) + single-pass VideoToolbox H.264 + 44.1 kHz stereo AAC mux.

3. **Persistent 4-Mac Resident HTTP Daemon (`src/bin/daemon.rs`, `scripts/launch4_magi2_daemon.sh`)**:
   - Exposes `GET /health`, `POST /generate` (T2V, I2V, R2V, `sol_keep`, `teacache`, `upscale_ane`, `interp_fps`, `out_width`, `out_height`), and `POST /shutdown` on `:8026`.

## Quick Start

```bash
# 1. Build Rust binaries + VideoToolbox & Dual-ANE hardware muxers
cargo build --release --offline -p magi2-mlx --bins -j 8
swiftc -O magi2-mlx/scripts/mux_mp4_44k.swift -o /Users/Shared/models/MAGI-2-NVFP4/bin/mux_mp4_44k
swiftc -O magi2-mlx/scripts/ane_sr_mux_44k.swift -o /Users/Shared/models/MAGI-2-NVFP4/bin/ane_sr_mux_44k

# 2. Launch persistent 4-Mac resident HTTP daemon on :8026
magi2-mlx/scripts/launch4_magi2_daemon.sh --sync --jaccl --http-port 8026 --sage-attn 1 --sol-keep auto

# 3a. Fast 1024p @ 25fps (540p@12.5fps + Sol-Sage2 + TeaCache + Dual-ANE SPAN-2x + Optical-Flow 2x)
curl -sS -X POST http://127.0.0.1:8026/generate -H 'Content-Type: application/json' -d '{
  "prompt": "A golden retriever puppy running along an ocean beach at sunset...",
  "seconds": 5.0, "resolution": "540p", "aspect_ratio": "16:9", "fps": 12.5,
  "steps": 16, "seed": 42, "teacache": 0.15, "sol_keep": "0.20",
  "upscale_ane": true, "interp_fps": 2,
  "out_mp4": "/Users/Shared/models/MAGI-2-NVFP4/out_1024p_25fps.mp4"
}'

# 3b. True Native 720p (1280x720) @ 25fps (native 720p@12.5fps + Sol-Sage2 0.15 + Optical-Flow 2x)
curl -sS -X POST http://127.0.0.1:8026/generate -H 'Content-Type: application/json' -d '{
  "prompt": "A golden retriever puppy running along an ocean beach at sunset...",
  "seconds": 5.0, "resolution": "720p", "aspect_ratio": "16:9", "fps": 12.5,
  "steps": 16, "seed": 42, "teacache": 0.15, "sol_keep": "0.15", "interp_fps": 2,
  "out_mp4": "/Users/Shared/models/MAGI-2-NVFP4/out_native_720p_25fps.mp4"
}'

# 4. Clean shutdown across all 4 Macs
curl -sS -X POST http://127.0.0.1:8026/shutdown
```
