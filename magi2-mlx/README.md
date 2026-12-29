# `magi2-mlx` — 4-Mac Apple Silicon Engine for Sand.ai MAGI-2 (482B NVFP4)

Native Rust / Metal 4 NAX OminiX-MLX engine for **Sand.ai MAGI-2** (482B total / ~27B active Multi-Head MoE unified video + 44.1 kHz stereo audio diffusion transformer), executing **`DAGroup-PKU/RBA-MAGI-2-NVFP4`** across 4× Mac Studio M5 Ultra (`4 × 256 GiB`).

## Verified End-to-End Benchmarks (4× Apple M5 Ultra, `540p 16:9` `896×512`, `5.0s @ 12.5fps`, `30,732` tokens, 16 steps)

| Stage | Details | Measured Latency |
|---|---|---|
| **1. Text Encoder** | Local MLX `Qwen3.5-27B-8bit` (Layer 61 / `hidden_states[-3]`) | `3.08s` load + `1.22s` encode |
| **2. 482B NVFP4 DiT Load** | 40 layers (`35 GiB` BF16 + `61 GiB` EP=4 NVFP4/Mac) | `13.03s` across 4 Macs |
| **3. Per-Layer Compute (idle M5 Ultra)** | SDPA `101ms` + 4-head fused NVFP4 MoE `127ms` (microbench `27.3ms`) + QKV/Proj `37ms` + dual-wire RDMA `jaccl_a2a` `2.3ms` (`87.1 GB/s`) | `~265 ms/layer` (`~11–13s/step` unloaded; `~36.5s/step` with `ms002–004` at 100% external renderer load) |
| **4. Video Decode (`TurboVAED`)** | Pure Rust MLX 3D Conv (`[48, 17, 32, 56]` → `65×512×896`) | `6.93s` |
| **5. Audio Decode (`EAR_VAE`)** | Pure Rust MLX + fused Metal `SnakeBeta` (`[224, 64]` → `5.20s` 44.1 kHz stereo) | `0.20s` |
| **6. VideoToolbox H.264 + AAC Mux** | Single-pass NEON + VideoToolbox (`mux_mp4_44k`) | `0.54s` |
| **Memory Footprint (Resident BF16 + NVFP4)** | `~96 GiB/Mac` weights + `~32 GiB` MLX buffer cache (`~135 GiB` wired on `ms001`, `~117 GiB` headroom) | Verified 0 compressor pressure |

## Architecture & Exact Parity

1. **40-Layer 482B NVFP4 DiT (`src/dit.rs`, `src/nvfp4.rs`, `src/kernels.rs`)**:
   - **Native Metal 4 NAX `nvfp4_qmm_t_nax`** (`mode="nvfp4"`, `group_size=16`, `bits=4`): RBA CuTe `32×4×4` scales are pre-unswizzled offline into linear `float8_e4m3fn` and nibbles packed into `uint32`; RBA's exact power-of-two `1/1024 = 2^-10` scale factor is absorbed into BF16 activations with **0-bit mantissa loss** (`cosine = 0.99999864` verified against CPU reference on real Layer 2 weights).
   - **Ulysses Context Parallelism + EP=4 Multi-Head MoE (`src/dist.rs`)**:
     - Attention: 64Q / 8KV GQA (`16Q / 2KV` per Mac) with 96-dim partial 4-axis `FourierRope`, attention sinks (`mlx_fast_scaled_dot_product_attention`), and sigmoid output gating.
     - MoE (layers `2..37`, 36 layers): 16 MoE heads × 256 experts (`4 heads × 256 = 1024` local NVFP4 experts per Mac, top-2 routed) executed via sorted segmented `nvfp4_gather_qmm`.
     - Dual transport: **JACCL dual-wire Thunderbolt 5 RDMA** (`jaccl_a2a`) when dedicated RDMA QPs are available, plus full-mesh **TCP (`--tcp`)** fallback when co-hosting alongside 3+ live RDMA daemons.
   - **Fused Metal Kernels (`src/kernels.rs`)**:
     - `fused_swiglu7`: clamped QuickGELU-gated SwiGLU (`+1`) in FP32
     - `fused_mhc_sinkhorn_4x4`, `fused_mhc_pre_mix`, `fused_mhc_post_spread`: 4-stream Manifold Hyper-Connection (20-iter Sinkhorn-Knopp in 16 thread registers)
     - `fused_magi2_partial_rope`: 96-dim partial RoPE (`0-bit-diff` parity)
     - `fused_snake_beta_f32`: fused `EAR_VAE` `SnakeBeta` activation
   - **Zero-Spike Memory Controls (`src/safetensors_io.rs`)**:
     - POSIX `pread` per-tensor safetensors loader prevents `34.81 GiB` load spikes on `model-00001`.
     - `MAGI2_DENSE_BITS=16|8`: exact BF16 (`34.8 GiB`) or on-the-fly MLX affine Q8 (`~17.9 GiB`).
     - `MAGI2_STREAM_MOE=0|1`: resident all 36 EP4 layers (`+60.75 GiB/Mac`) or stream 1 layer at a time (`+1.69 GiB/Mac`) to safely co-host alongside live `dsv41-serve` / `h3-daemon` / `qwen-image21-daemon`.

2. **Pure Rust MLX Decoders (`src/turbo_vaed.rs`, `src/ear_vae.rs`, `src/bin/decode.rs`)**:
   - **`TurboVAED`**: 80-tensor 3D Conv video decoder with sliding-window temporal overlap (`first_chunk_size=7, step_size=7`), `ReLU` on upsampled resnets / `SiLU` elsewhere, `WanResample` (`upsample3d` + `upsample2d`), and exact `_turbo_unpatchify`.
   - **`EAR_VAE`**: 386-tensor 44.1 kHz stereo audio decoder (2-layer rotary `ContinuousTransformer` + weight-norm folded `OobleckDecoder` 1024× upsampling + fused Metal `SnakeBeta`).
   - **VideoToolbox Hardware Muxer (`scripts/mux_mp4_44k.swift`)**: single-pass NEON RGB→BGRA + H.264 + 44.1 kHz stereo AAC `.mp4` (fractional FPS `12.5` / `25.0`).

3. **Prompt Encoder (`scripts/encode_qwen35_prompt.py`)**:
   - Local MLX `Qwen3.5-27B-8bit` using `mlx_vlm` `capture_layer_ids=[61]` (`hidden_states[-3]` of the 64 decoder layers before final norm), matching `SandAI-org/MAGI-2`'s exact Chinese `RULES` prompt template and `User Prompt:\n` BPE token split.

## Quick Start

```bash
# 1. Prepare EP=4 pre-unswizzled NVFP4 shards across ms001..ms004 (streaming, low disk)
python -u magi2-mlx/scripts/prepare_rba_magi2_ep4.py

# 2. Build Rust binaries + VideoToolbox 44.1kHz MP4 muxer
cargo build --release --offline -p magi2-mlx --bins -j 8
swiftc -O magi2-mlx/scripts/mux_mp4_44k.swift -o /Users/Shared/models/MAGI-2-NVFP4/bin/mux_mp4_44k

# 3. Run end-to-end 4-Mac generation (prompt -> 4-Mac DiT -> TurboVAED + EAR_VAE -> MP4)
magi2-mlx/scripts/run_magi2_e2e.sh \
  --sync --tcp --dense-bits 8 --stream-moe 1 \
  --prompt "A golden retriever puppy running along an ocean beach at sunset..." \
  --seconds 5.0 --resolution 540p --fps 12.5 --steps 16 \
  --out /Users/Shared/models/MAGI-2-NVFP4/out_beach.mp4
```
