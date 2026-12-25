# OminiX-H3-MLX

**Native Rust / Metal 4 NAX / Thunderbolt 5 RDMA Dual-Track Real-Time Video + Audio Generation on Apple Silicon Clusters**

Built for a **4× Apple M5 Ultra** cluster (64-core Metal 4 / NAX GPU, 256 GB Unified RAM per node = `1 TB` total, full-mesh dual-wire Thunderbolt 5 RDMA via `MLX JACCL`), orchestrated live by **`DeepSeek-V4.1-Flash`**.

---

## Headline Verified Benchmarks (4× Apple M5 Ultra)

### Track 1 — Cinema Real-Time (`h3-daemon`, MiniMax-H3 33B Joint Video + 32 kHz Stereo Audio)
- **Round 6 (100% Zero-Quality-Loss Systems Overhaul — Algebraic `pi-H3` Folding + Dual-Half Inter-Block Pipelined `SpTpPipe v2` + SP+TP Packed-INT8 `SolH3DWDHead` + Fused 2-Pass `V`-Colmax `Sol-Sage2`):**
  - **`3.40 s` (`36.50 fps`, `1.52×` real-time, `82.0×` faster than `278.93 s` MLX SOTA)** at **`1536×896` HD** + native 32 kHz stereo audio (`3.79 s` total incl. synchronous `0.29 s` VideoToolbox H.264+AAC MP4!)
  - **`4.42–4.45 s` (`27.89–28.03 fps`, `1.17×` real-time · `4.87–4.93 s` incl. MP4!)** at **`1792×1024` (1080p HD)** + 32 kHz stereo audio (`sol=0.15/0.10`), and **`5.53 s` (`22.40 fps`, `5.99 s` incl. MP4)** for **100% Dense NAX SageAttention-2** `1792×1024` 1080p HD!
  - **`9.77–9.81 s` (`12.64–12.70 fps`, `28.5×` vs. MLX SOTA · `10.13 s` incl. `0.28 s` MP4!)** at **native `1344×768`** `Sol-Sage2` (`sol=0.15/0.10`) — **broke the 10-second barrier at native `1344×768`**, shrinking the 1× NVIDIA B200 (`3.81 s`) gap to **`2.56×` on `5.8×` less raw silicon (`2.26×` higher compute efficiency/TFLOP!)** (`10.23 s` @ `sol=0.20/0.15`; **`17.28 s`** GPU / `17.67 s` incl. MP4 for **100% Dense NAX SageAttention-2** native `1344×768`)
  - **3-Clip Continuous Dual-ANE `SPAN-2x` Neural-SR Streams (`15.50 s` / 372f + all 3 H.264/AAC MP4s via `sr_mode: "ane"` + `mux_async: true`):**
    - **`1536×896` Dual-ANE Neural-SR Stream:** **`12.67 s` wall-clock (`29.36 fps`, `1.22×` RT end-to-end incl. Neural SR + MP4!)** (`3.50–3.65 s`/clip GPU)
    - **`1792×1024` 1080p Dual-ANE Neural-SR Stream:** **`4.58–4.75 s`/clip GPU (`26.1–27.1 fps`, `1.10×` RT steady)** (`16.25 s` 3-clip wall incl. final ANE drain)
  - **`--ulysses` W8A8 NAX Ulysses SP=4 (`Ulysses-W8A8`):** Also included as an optional mode (`10.93 s` @ `1344×768`, `4.66 s` @ `1792×1024`, `3.69 s` @ `1536×896`) with fused INT8 All-to-All; empirically `SpTpPipe` wins by `+4.4%`–`+11%` speed and `4×` lower DiT RAM (`~5.5 GB` vs `~19.3 GB`/Mac) on JACCL TB5 RDMA because JACCL's native C++ `all_gather`/`sum_scatter` drive all 3 dual-wire TB5 links concurrently.

### Heterogeneous Dual-ANE Neural 2× Super-Resolution (`ane_sr_mux` + `sr_mode: "ane"`)
- Exploits Apple M5 Ultra's **2× unbonded 16-core `h17` Apple Neural Engines (`H11ANE` + `H11ANE1`)** via CoreML `MLComputeUnits.cpuAndNeuralEngine` + zero-copy IOSurface `outputBackings` straight into VideoToolbox H.264/AAC.
- **In-Process Dual-ANE Die Striping Discovery:** macOS `aned` pins identical `.mlmodelc` URLs to one ANE die (`44.2 fps`). Materializing lightweight (`856 KB`) per-worker sibling `.mlmodelc` URLs unlocks **exact `1.95–2.01×` Dual-ANE scaling** inside a single zero-copy Swift process:
  - **`768×448 → 1536×896` (`SPAN-2x` Neural SR + H.264/AAC, 124f):** **`1.44 s` (`86.4 fps`, `3.60×` RT)** (`1.60 s` incl. `36 ms` load)
  - **`896×512 → 1792×1024` 1080p HD (`SPAN-2x` Neural SR + H.264/AAC, 124f):** **`1.78 s` (`69.6 fps`, `2.90×` RT)** (`1.99–2.05 s` incl. load)
- **Visual Quality:** **`2.31–2.38×` higher high-frequency Laplacian sharpness** than Metal Lanczos+CAS (`17.30 → 41.18` @ 1080p) — crisp brushed copper, brass micro-texture, and espresso crema bubbles with preserved cinematic bokeh and zero ringing!

### Track 2 — Interactive Causal AR Streaming (`longlive-daemon`, LongLive-1.3B Causal Wan2.1)
- **Round 5 Sink-Primed 4-Stage Ring Pipeline + Zero-Requantize `SplitKV` + Fused-Bias NAX + Inter-Block Fusion + INT8 Ring RDMA (`--mode pp --nax-group 0`):**
  - **`832×480 → 1664×960` (`9f KV` `Sol40` / `Sol50` SplitKV):** **`34.38 fps` steady (peak `34.78 fps`!)** / **`33.02 fps` (`peak 33.64 fps`)** — **`+66%` > 1× H100 BF16, `+38.6%` > 1× H100 FP8 (`24.8 fps`), and within ~14% (`1.16×`) of 1× NVIDIA B200 (`~40 fps`) on `5.8×` less silicon!!**
  - **`832×480 → 1664×960` (100% Exact Dense `SplitKV`):** **`30.99 fps` steady (peak `31.49 fps`, `9f KV`)** / **`27.19 fps` steady (`12f KV`; `30.26 fps` with `Sol50`)**
  - **`640×384 → 1280×768` (100% Exact Dense):** **`56.72 fps` steady** (peak **`57.45 fps`**, `9f KV`)
  - **`512×288 → 1024×576` (100% Exact Dense):** **`91.28 fps` steady** (peak **`92.11 fps`** — **broke 90 fps, `3.80×` RT!**)
- **Fully-Fused Exact-Causal Sequence Parallel (`--mode sp --nax-group 0`, INT8 KV RDMA, zero-lag `bdry_diff=5.45`):**
  - **`18.40 fps`** (`648 ms` TTFF) @ `1664×960` · **`28.12 fps`** (`522 ms` TTFF) @ `1280×768` · **`41.93 fps`** (`392 ms` TTFF) @ `1024×576`

### Closed-Loop Studio Director (`h3_director.py` — DeepSeek-V4.1-Flash + H3 Early-Step Tournament + Vision Critic)
- **Pillar 1 (Physics Director):** Compiles a 1-line idea into an official 3-field H3 script + machine-checkable physics/anatomy rubric (`6.14 s`)
- **Pillar 2A (`K=4` 1-Step `x0_hat` Previews at `896×512`):** **`2.45–2.80 s`/seed (`10.18 s` total for all 4 seeds)** via `h3-daemon` `preview_only: true` + `TinyVAE` while caching each seed's post-Step-0 Euler state across all 4 Macs
- **Pillar 2B (Batched Vision Tournament):** `DeepSeek-V4.1-Flash` Vision ranks all 4 candidate 2×2 strips pairwise (`27.65 s`) and selects the winning trajectory
- **Pillar 2C (Zero-Waste Step-0 Resumed 1080p HD Render):** Winning seed resumes directly at Step 1 (`resumed_step0=True`), finishing full **`1792×1024` 1080p HD + 32 kHz stereo MP4 in `3.99 s` wall-clock (`3.09 s` GPU = `40.07 fps`, `1.67×` RT!!)**
- **Pillar 3 (Closed-Loop Vision + Audio/ASR Critic):** Audits 8-frame storyboard + 2×2 high-res center crops + 32 kHz stereo RMS/peak (plus optional `qwen3-asr` WER) → **`8.80 / 10` (`passed=True`)**, with automatic *PhyT2V* prompt rewrite & retry on defects

### Cross-Hardware Summary (Identical Native Working Resolution)

| Workload | **4× Apple M5 Ultra (OminiX-H3-MLX)** | **1× NVIDIA H100 80GB** | **1× NVIDIA B200** | **1× RTX 5090/4090** |
| :--- | :---: | :---: | :---: | :---: |
| Peak Compute (8-bit / BF16) | `776 TOP/s` INT8 · `406 TF/s` BF16 | `1,979 TF/s` FP8 · `989 TF/s` BF16 | `4,500 TF/s` FP8 | `419–838 TF/s` FP8 |
| Memory Capacity | **`1,024 GB` Unified RAM** | `80 GB` HBM3 | `192 GB` HBM3e | `24–32 GB` GDDR |
| Track 1: `pi-H3` 2-Step (`1344×768` native, 5 s) | **`9.77 s`** (`12.70 fps` `Sol-Sage2`) · **`17.28 s`** (100% Dense NAX Sage2) | `~6.2 s` *(FP8 + FA3)* | `3.81 s` *(FP8)* | `25–32 s` |
| Track 1: `pi-H3` 2-Step (`1792×1024` 1080p / `1536×896` HD, 5 s) | **`4.42 s` (`28.0 fps`)** / **`3.40 s` (`36.5 fps`)** | — | — | — |
| Track 2: `LongLive-1.3B` (`832×480` native) | **`34.38 fps`** (`9f Sol40`) · **`31.25 fps`** (`9f` Dense) · **`30.33 fps`** (`12f Sol50`) | `20.7 fps` (BF16) · `24.8 fps` (FP8) | `~40+ fps` | — |
| Coexistence (`DeepSeek-V4.1-Flash` + `H3` + `LongLive`) | **All 3 live simultaneously (>65% RAM free)** | Impossible on 1× 80 GB | Multi-GPU needed | Impossible |

---

## Visual Verification Gallery

| Track 1 Round 3 (`31.1 fps` 896p / `23.7 fps` 1080p) | Track 2 `PP=4` `832×480` (`26.7 fps` > H100 FP8) |
| :---: | :---: |
| ![Track 1 Round 3](docs/images/track1_round3_comparison.jpg) | ![Track 2 PP4 832](docs/images/track2_pp4_832_26fps_h100_beat.jpg) |

| Track 2 `PP=4` `640×384` (`53.7 fps`) | Track 2 3-Beat Live KV-Recache (`DeepSeek-V4.1-Flash`) |
| :---: | :---: |
| ![Track 2 PP4 640](docs/images/track2_pp4_640_54fps.jpg) | ![Track 2 Live KV-Recache](docs/images/track2_3beat_kv_recache.jpg) |

| Round 4 Track 1 NAX Sage2 (`6.3s` Dense 1080p / `18.9s` Dense 768p) | Round 4 Track 2 `PP=4` + NAX Sage2 (`29.75 fps` > H100 FP8 by +20%) |
| :---: | :---: |
| ![Round 4 Track 1 Sage2](docs/images/r4_track1_sage2_comparison.jpg) | ![Round 4 Track 2 Sage2](docs/images/r4_track2_pp4_832_sage2.jpg) |

| DeepSeek-V4.1-Flash `K=4` 1-Step `x0_hat` Tournament (`10.18 s`) | Winning 1080p HD (`resumed_step0=True`, `3.99 s` incl. MP4, `8.80/10`) |
| :---: | :---: |
| ![Studio K=4 Tournament](docs/images/studio_director_k4_tournament.jpg) | ![Studio 1080p Winner](docs/images/studio_director_1080p_winner.jpg) |

| Dual-ANE CoreML `SPAN-2x` (`69.6–86.4 fps`, `0%` GPU SR) vs. Metal Lanczos+CAS (Live 4-Mac 1080p Seed `701`, 1:1 Hero Crops) |
| :---: |
| ![Dual-ANE SPAN-2x vs Metal Lanczos+CAS](docs/images/r4_ane_span_vs_lanczos.jpg) |

| Round 5 Track 1 Direct `Sol-Sage2` (`3.60s` 896p / `10.98s` Native 768p) | Round 5 Track 2 `SplitKV` (`34.38 fps` `Sol40` / `30.99 fps` Dense) |
| :---: | :---: |
| ![Round 5 Track 1 Sol-Sage2](docs/images/r5_track1_sol_sage2.jpg) | ![Round 5 Track 2 SplitKV](docs/images/r5_track2_splitkv_b200.jpg) |

| Round 6 Track 1 Zero-Quality-Loss Overhaul (`3.40s` 896p / `4.42s` 1080p / **`9.77s` Sub-10s Native `1344×768`**) |
| :---: |
| ![Round 6 Track 1 Sub-10s Native 768p](docs/images/r6_track1_sub10s_b200.jpg) |

---

## Repository Structure

```text
ominix-h3-mlx/
├── Cargo.toml                         # Standalone Rust workspace
├── minimax-h3-mlx/
│   └── src/
│       ├── dit.rs                     # 50-block MiniMax-H3 DiT (SpTp, SpTpPipe, Ulysses, W8A8 NAX)
│       ├── sol_attn.rs                # Training-free Temporal-Anchored Sol-Attn (Frame-0 + 17f seam bridge + centroid residual)
│       ├── nax_sage.rs                # 4-SG Metal 4 NAX INT8 SageAttention-2 (131.7 TF/s kernel / 123.2 TF/s E2E, +48-52% vs MLX SDPA)
│       ├── pi_h3.rs                   # pi-H3 2-step adapter + rank-8 pruned AdaLN + batched W8A8 DWD-Sol8L head
│       ├── nax_w8a8.rs                # Metal 4 NAX 64x128 sg=4 W8A8 (194.1 TOP/s) & BF16 (101.6 TF/s) GEMMs
│       ├── audio_vae.rs               # BigVGAN 32 kHz stereo AudioVAE (BF16 convs + FP32 SnakeBeta)
│       ├── tiny_vae.rs                # Distributed 22 MB TAEH3 decoder
│       ├── upscaler.rs                # Single-pass Metal Lanczos-3 + anti-ringing + CAS 2x SR (<60 ms/124f)
│       ├── longlive.rs                # CausalWan13B (SP=4 INT8 KV) + CausalWan13BPP (Sink-Primed 4-stage ring PP=4)
│       ├── umt5.rs                    # Fast valid-token umT5-XXL encoder (~100 ms/prompt)
│       ├── taew2_1.rs                 # Streaming causal TAEW21 decoder (22 MB)
│       ├── dist.rs                    # Dual-wire Thunderbolt 5 RDMA collectives over MLX JACCL
│       └── bin/
│           ├── daemon.rs              # h3-daemon (:8021) — Track 1 resident 4-Mac server
│           ├── longlive_daemon.rs     # longlive-daemon (:8022) — Track 2 resident 4-Mac server (--mode pp|sp)
│           ├── generate.rs            # CLI generator for Track 1
│           ├── bench_dit.rs           # DiT microbenchmark & W8A8 parity verifier
│           └── bench_vae.rs           # Video/Audio VAE microbenchmark
├── mlx-rs/                            # Patched Rust MLX bindings (Metal 4 + JACCL RDMA)
├── scripts/
│   ├── launch4.sh                     # 4-Mac JACCL TB5 RDMA sync & launcher
│   ├── start_dual_realtime.sh         # Boot Track 1 + Track 2 + DeepSeek router simultaneously
│   ├── h3_director.py                 # DeepSeek-V4.1-Flash Closed-Loop Studio Director (K=4 tournament + Vision/ASR critic + PhyT2V retry)
│   ├── realtime_router.py             # Unified DeepSeek-V4.1-Flash dual-track HTTP router (:8020, /generate & /director)
│   ├── mux_mp4.swift                  # Single-pass NEON + VideoToolbox H.264 + AAC muxer (~0.28s)
│   ├── ane_sr_mux.swift               # Zero-copy Dual-ANE CoreML SPAN-2x Neural SR + VideoToolbox H.264/AAC (69.6-86.4 fps, 0% GPU)
│   └── convert_sr_coreml.py           # Zero-PyTorch safetensors -> CoreML ANE-native SPAN/Compact converter (exact Conv3XC fold + CRD->DCR)
├── prompts/                           # Official 3-field MiniMax-H3 cinema prompts
└── docs/
    ├── BENCHMARK.md                   # Complete Round 1–3 benchmarks, GPU saturation & architectural discussions
    └── DEEPSEEK_V41_H3_ARCHITECTURE.md # DeepSeek-V4.1-Flash + H3/LongLive studio architecture
```

---

## Quick Start

### 1. Build (macOS Apple Silicon + Prebuilt MLX 0.32.5)

```bash
export MLX_PREBUILT_PATH=/Users/Shared/src/mlx-prebuilt-0.32.5
export DYLD_LIBRARY_PATH=$MLX_PREBUILT_PATH
cargo build --release -p minimax-h3-mlx --bins
swiftc -O scripts/mux_mp4.swift -o /Users/Shared/h3-agy/bin/mux_mp4
swiftc -O scripts/ane_sr_mux.swift -o /Users/Shared/h3-agy/bin/ane_sr_mux
```

### 2. Launch Both 4-Mac Real-Time Engines + Unified DeepSeek-V4.1-Flash Router

```bash
./scripts/start_dual_realtime.sh
```

- **Track 1 (`cinema_realtime` → `:8021`):** `POST http://127.0.0.1:8020/v1/video/generate`
- **Closed-Loop Studio Director (`studio_director` → `:8013` + `:8021`):**
  ```bash
  python scripts/h3_director.py --prompt "Your cinematic shot idea" --tier hd_1080p --tournament 4
  ```
  (or `POST http://127.0.0.1:8020/v1/video/director`)
- **Track 2 (`interactive_live` → `:8022`):** supports `--mode pp` (max FPS, beats H100 FP8) or `--mode sp` (lowest TTFF, exact zero-lag causality)

See [`docs/BENCHMARK.md`](docs/BENCHMARK.md) for the complete benchmark tables, hardware comparison, GPU saturation analysis, Causal AR & Multi-Chunk Pipelining design discussions, and reproduction commands.

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
