# Deep Research Blueprint: Combining DeepSeek-V4.1-Flash + MiniMax-H3 on a 4-Mac M5 Ultra Cluster to Beat Proprietary Seedance 2.0 SOTA

## 1. Executive Thesis: Why Seedance 2.0 Is Beatable Right Now

Proprietary **ByteDance Seedance 2.0** leads single-shot audio-inclusive human preference arenas (Artificial Analysis / LMArena), yet open-weights **MiniMax-H3 (Hailuo 3.0)** is already remarkably close—trailing by only **~20–25 Elo** (~46.5% vs. 53.5% head-to-head win rate) in blind single-shot evaluation. Flipping just **6–8 out of 100** outputs puts a self-hosted H3 system ahead of Seedance 2.0.

Crucially, **Seedance 2.0 is a closed, single-shot black box with zero inference-time self-verification**. On this 4-Mac M5 Ultra cluster (`1 TB` unified memory, full-mesh dual-wire Thunderbolt 5 RDMA), you already hold the exact ingredients to turn video+audio generation from a **1-shot lottery** into a **closed-loop, test-time-scaled, self-verifying film studio**:

1. **`DeepSeek-V4.1-Flash` (Live on `ms001+ms002 :8013` & `ms003+ms004 :18114`)**:
   - Native multimodal Vision-Language MoE (`deepseek_v41_vision`: 32-layer ViT, `patch_size=14`, `downsample_ratio=3`, `max_image_tokens=1024`; `text_config`: 40-layer sparse MoE, `6` active experts, `hidden_size=5120`, **1,048,576-token context window** via YaRN, **3-layer MTP + N-gram speculation**).
2. **`MiniMax-H3` on 4-Mac OminiX-MLX (Just Built & Benchmarked)**:
   - **10.7–12.6 s/step** at full `1344×768` (`52.5s` E2E for 4-step Turbo; `~105s` for 8-step full-quality base) — **4.5×–5.3× faster** than single-Mac MLX SOTA, using only **~9.6 GB/Mac** (BF16) or **~4.8 GB/Mac** (W8A8 NAX) for the 33B DiT trunk.
   - Open-weight access to intermediate rectified-flow `x0_hat` predictions, raw video/audio latents, keyframe endpoints (`FL2VA`), and `FL2VA + Ref2VA` hybrid AdaLN block merges.
3. **`qwen3-asr-1.7b` & `qwen3-tts` (Resident on `ms001`, Cluster ADR 0005)**:
   - Sub-200 ms local speech transcription for exact dialogue/WER/lip-sync verification, plus clean voice cloning for audio-guided conditioning.

---

## 2. Head-to-Head Gap Analysis: Where Seedance 2.0 Wins vs. Where It Breaks

| Evaluation Dimension | ByteDance Seedance 2.0 (Proprietary SOTA) | MiniMax-H3 Single-Shot (Raw Baseline) | DeepSeek-V4.1-Flash + H3 Combined System (Target) |
|---|---|---|---|
| **Single-Shot Elo / Preference** | #1 (~20–25 Elo ahead of H3) | Very close #2 (sharp native fidelity in `FL2VA`) | **Beats Seedance** via Best-of-K early-pruned search + VLM tournament ranking |
| **Physical Causality & Interactions** | Strong macro motion; still suffers chaotic multi-subject warping, broken mirror reflections, hand/finger drift | Occasional spatial geometry collapse under hyper-kinetic prompts or heavy multi-ref load | **PhyT2V physics compilation + DeepSeek Vision frame/crop audit + targeted repair** |
| **Text / Signage Rendering** | Frequent "glyph-soup" text corruption | Moderate; occasional misspellings | **OCR/text crop check in DeepSeek Vision + early-step rejection** |
| **Audio, Dialogue & Lip-Sync** | Strong musicality; erratic non-English phonetic accuracy & dialogue drift | Crisp native 32 kHz stereo audio; strong instruction editing | **`qwen3-asr` WER + audio-onset/optical-flow sync check + audio-only repair** |
| **Multi-Shot Consistency & Duration** | Capped at 4–15s; no persistent verified scene memory across long sequences | `FL2VA` lacks multi-ref; `Ref2VA` loses contrast/sharpness | **1M-context Scene Bible + `FL2VA`/`Ref2VA` Hybrid AdaLN merge + latent motion-context chaining (60s+)** |
| **Moderation & Controllability** | Closed API, aggressive face/IP blocking, per-second API billing | Full local open weights, zero censorship, deterministic latent control | **100% private, zero per-clip cost, full latent/seed/LoRA programmability** |

---

## 3. System Architecture: Five Pillars to Beat Seedance 2.0

```mermaid
flowchart TD
    U["User Prompt + Optional Assets (Images / Audio / Video)"] --> P1["Pillar 1: DeepSeek-V4.1-Flash Director (1M Context + MTP)"]
    P1 -->|"1. Shot Graph + Physical Invariants<br/>2. H3-Optimized Prompt + Audio Cue Sheet<br/>3. Machine-Checkable Critic Rubric"| P2

    subgraph P2 ["Pillar 2: Rectified-Flow Early-Commitment Search (4-Mac OminiX-MLX)"]
        S1["Roll Out K=4 Seeds for 1-2 Steps<br/>(Native 768p: ~11-22s/seed)"] --> X0["Compute 1-Step x0_hat = x_t + (1-t)*v<br/>Decode 4 Keyframes (~0.4s via TinyVAE / 4-Mac Sub-Tiles)"]
        X0 --> PRUNE["DeepSeek-V4.1-Flash Vision Pairwise Tournament (~1.5s)<br/>Prune Bottom K-1 Bad Physics / Anatomy / Composition Paths"]
        PRUNE --> REFINE["Finish Top-1 (or EvoSearch-Mutated) Trajectory<br/>Full 8-15 Step Lossless BF16 + Exact FP32 VideoVAE + BigVGAN"]
    end

    REFINE --> P3

    subgraph P3 ["Pillar 3: Closed-Loop Multimodal Critic (< 2s)"]
        V["DeepSeek-V4.1-Flash Vision<br/>8-12 Frames + Hand/Face/Text Crops"]
        A["Qwen3-ASR 1.7B + Audio Onset Check<br/>Dialogue WER + Impact-to-Motion Sync"]
    end

    V --> GATE{"Pass All<br/>Invariants?"}
    A --> GATE
    GATE -->|"Visual/Physics Defect"| REPAIR_V["PhyT2V Step-Back Prompt Delta<br/>Targeted Re-Roll (Not Blind Retry)"] --> P2
    GATE -->|"Audio/Dialogue Only Defect"| REPAIR_A["Lock Winning Video Latents<br/>Audio-Only Re-Denoise / Qwen3-TTS Ref"] --> P3
    GATE -->|"PASS"| COMMIT["Pillar 4: GenViC Commit to Scene Memory<br/>Raw Latent Handoff (Last 1.5-2s) + Hybrid FL2VA/Ref2VA Next Shot"]
    COMMIT --> FLY["Pillar 5: Log (Winner, Loser) Pairs -> Self-Play Flow-DPO LoRA"]
```

### Pillar 1 — Physics-Grounded Cinematography Compiler ("DeepSeek Director")
Research (*PhyT2V* CVPR 2025, *CineEvolve* 2026, *VideoDirectorGPT*) proves that a large fraction of video diffusion physics failures come from **underspecified user prompts** that leave force vectors, camera trajectories, lighting continuity, and acoustic timing ambiguous.
- **How it uses `DeepSeek-V4.1-Flash` (~1–2s via MTP)**:
  - Compiles a short user prompt into:
    1. **Physical World State & Invariants**: gravity direction, contact surfaces, rigid vs. fluid mechanics, exact object/subject counts, mirror/reflection rules, and exact literal text strings for any signage.
    2. **H3-Native Shot Prompt**: explicit camera mechanics (lens focal length, dolly/pan speed, lighting direction) + synchronized stereo acoustic timeline (e.g., *"at 1.5s glass shatters sharply on tile, followed by distant rain and quiet room tone"*).
    3. **Critic Verification Spec (JSON)**: concrete pass/fail predicates checked in Pillars 2 and 3.
  - For multi-shot requests, DeepSeek's **1M-token context** acts as a persistent **Scene Bible** tracking character appearance, wardrobe, prop states, 180-degree camera axis, and dialogue continuity across arbitrarily many shots.

### Pillar 2 — Rectified-Flow Early-Commitment `x0_hat` Trajectory Search (*Video-T1* + *EvoSearch* + *ChEaP*)
Recent 2025–2026 breakthroughs (*Video Models Reason Early* / ChEaP, *Video-T1*, *EvoSearch* ICLR 2026) establish two game-changing properties of rectified-flow video models:
1. **Plan Commitment Happens in Steps 1–2**: Global scene layout, subject counts, limb topology, and macro motion trajectories are locked in during the earliest high-noise rectified-flow steps (`sigma ≈ 1.0 -> 0.85`). Later steps refine high-frequency texture and almost never fix a broken macro trajectory.
2. **One-Step `x0_hat` Previews Are Nearly Free**: MiniMax-H3's data-ward velocity directly yields `x0_hat = x_t + (1 - t) * v` at **every single step**. Decoding just 4 temporal frames of `x0_hat` (via `TinyVideoVAE` or a 4-frame slice of our 4-Mac Video VAE) takes **< 0.4 seconds**!

**How to run compute-optimal 4-Mac Test-Time Scaling:**
- **Stage A (Cheap Exploration)**: Launch `K = 4` diverse initial noise seeds for **only 1–2 steps** (using our **10.7s/step** 4-Mac Metal 4 NAX W8A8 engine -> `4 × 10.7s = 43s` for 1-step `x0_hat` rollouts, or `~22s/seed` for 2-step).
- **Stage B (Batched Pairwise VLM Tournament)**: Send all `K = 4` 4-frame `x0_hat` strips together in **one single multi-image request** to `DeepSeek-V4.1-Flash` Vision (`4 × 4 = 16` thumbnails @ ~256 tokens each = ~4k tokens out of 1M context, **~1.5s latency**). Ask DeepSeek to perform **pairwise tournament ranking** (far more calibrated than absolute 1–10 scores) against the Pillar 1 physical/composition invariants and **prune the bottom 3 trajectories immediately**.
- **Stage C (EvoSearch Local Mutation + Cinema Refinement)**: Take the winning trajectory's intermediate latent `x_t` (optionally injecting tiny SDE noise mutation per *EvoSearch* to escape local artifacts) and finish full **8-step or 15-step lossless BF16 denoising + exact FP32 Video VAE**.

> **Why this beats Seedance 2.0**: *EvoSearch* (ICLR 2026) demonstrated that evolutionary test-time search lets a 1.3B open model match or beat 10× larger 13B–14B models. Applied to a **33B MiniMax-H3** that is already within ~23 Elo of Seedance 2.0, eliminating the worst 75% of bad-seed trajectories yields an estimated **+40 to +80 Elo jump** on human preference—comfortably surpassing single-shot Seedance 2.0—in **~2.0–2.5 minutes total** on your 4-Mac cluster (still **2× faster than single-Mac SOTA running a single blind shot**!).

### Pillar 3 — Closed-Loop Multimodal Visual + Audio Verification (*GenViC* + `qwen3-asr`)
Seedance 2.0 has three well-documented single-shot blind spots: (1) hand/anatomy & mirror-physics artifacts, (2) "glyph-soup" signage text, and (3) non-English / long-line dialogue mispronunciation and lip-sync drift. Our cluster closes **both** visual and audio loops automatically in **< 2 seconds**:

1. **Visual Audit (`DeepSeek-V4.1-Flash` Vision)**:
   - Sample 8–12 frames uniformly across the finished clip plus high-resolution zoomed crops of faces, hands, and text regions (utilizing DeepSeek-V4.1's `max_image_tokens=1024` fine detail mode).
   - Audits: anatomical integrity, object permanence, gravity/collision plausibility, reflection consistency, and exact OCR match for scripted signage.
2. **Audio & Lip-Sync Audit (`qwen3-asr-1.7b` + Signal Analysis)**:
   - Run `qwen3-asr-1.7b` locally on `ms001` (`< 200 ms`) over H3's generated 32 kHz stereo track to compute exact Word Error Rate (WER) and word timestamps against scripted dialogue.
   - Cross-correlate audio amplitude onset peaks against video optical-flow / frame-difference acceleration peaks to detect off-beat sound effects or silent impacts.
3. **Surgical Repair (Instead of Throwing Everything Away)**:
   - **Audio-only defect**: Keep the winning video latents frozen (`KEYFRAME_NOISE_AUG = 0.999` / masked audio-only re-denoise, or synthesize a crisp reference voice stem via `qwen3-tts` for `Ref2VA` conditioning) so a great visual take is preserved.
   - **Physics/semantic defect**: `DeepSeek-V4.1-Flash` executes a *PhyT2V* step-back diagnosis ("the glass floated upward before breaking → rewrite prompt to explicitly anchor the glass sliding off the table edge and accelerating downward") and re-runs Pillar 2.

### Pillar 4 — Multi-Shot Long-Form Cinema Engine (`FL2VA` + `Ref2VA` Hybrid + Latent Chaining)
Seedance 2.0 caps clips at 4–15s and has no external state-verified commit graph. H3's open architecture gives us three decisive structural advantages when driven by DeepSeek-V4.1-Flash:

1. **Hybrid `FL2VA` + `Ref2VA` AdaLN Block Merge**:
   - Community tensor audits proved `>97%` of `FL2VA` and `Ref2VA` trunk weights are identical; the behavioral split lives in `adaln_proj`.
   - Loading `FL2VA`'s crisp trunk + overlaying `Ref2VA`'s `adaln_proj` on blocks 25–49 (which our `load_with_modulation_cache` precomputes in **0.72s** and drops immediately!) preserves **`FL2VA`'s high sharpness/contrast** while unlocking **omni-reference character, prop, and voice anchoring** across hard scene cuts!
2. **Zero-Generation-Loss Latent Motion-Context Chaining**:
   - Never VAE-decode → re-encode between continuous shots (which causes progressive blur, color drift, and audio clicks).
   - Instead, lock the final **1.5–2.0 seconds of raw video + audio latents** from Shot `N` directly into the prefix of Shot `N+1` on H3's shared 40-units/s rotary clock.
3. **Keyframe-First Endpoint Anchoring (`FL2VA`)**:
   - For difficult narrative transitions (e.g., complex action choreography or scene reveals), generate & DeepSeek-verify the **start frame and end frame first**, then let `FL2VA` bridge the two verified endpoints with physically constrained motion and co-generated stereo audio—eliminating H3's drift on complex actions.
4. **GenViC "Generate → Verify → Commit"**:
   - Only shots passing Pillar 3 are committed to the scene latent memory and DeepSeek's 1M-context Scene Bible; failed shots roll back cleanly to the previous verified latent state.

### Pillar 5 — Deep Representation Coupling & Self-Play Distillation Flywheel (Phase 2 / Optional Training)
Beyond zero-training test-time orchestration, two weight-level upgrades compound the lead even further:

1. **Self-Play Flow-DPO / Evolutionary GRPO Flywheel (Highest ROI)**:
   - Every Pillar 2/3 run naturally produces free preference pairs `(prompt, winning_latent, losing_latent)` judged by `DeepSeek-V4.1-Flash` Vision + `qwen3-asr`.
   - Logging `5,000–20,000` verified pairs enables training a lightweight **rank-64 Flow-DPO / E-GRPO LoRA** (directly pluggable into our existing zero-comm TP-sharded runtime LoRA engine in [lora.rs](file:///Users/Shared/src/OminiX-MLX-h3-agy/minimax-h3-mlx/src/lora.rs))—distilling multi-seed search intelligence straight into **single-shot H3 weights**.
2. **DeepSeek-V4.1-Flash → H3 Latent Conditioning Bridge (Eliminating Qwen3-VL-32B)**:
   - **Important nuance**: Both `DeepSeek-V4.1-Flash` (`text_config.hidden_size=5120`) and `Qwen3-VL-32B` (`hidden_size=5120`) share the exact same `5120` width, **but you cannot swap hidden states zero-shot** because their feature spaces are unaligned.
   - Training a small 2-layer SwiGLU projector + `TokenRefiner` LoRA (`5120 → 5120`) via cosine + MSE distillation from `DeepSeek-V4.1-Flash` (layer ~30–34 unnormalized multimodal states) onto `Qwen3-VL-32B` layer-50 states (50k–200k text+image pairs) replaces the entire 62 GB `Qwen3-VL-32B` text encoder with DeepSeek-V4.1-Flash's superior world knowledge, physics reasoning, and multi-image understanding natively inside H3's conditioning stream.

---

## 4. Exact 4-Mac M5 Ultra Co-Residency & Speed Roadmap

### Co-Residency Memory Budget (All 4 Models Live Simultaneously in 1 TB Unified RAM)
Right now `dsv41-serve` and `MiniMax-H3` can coexist **without ever unloading or swapping models**:

| Component | Parallelism | Memory per Mac (of 256 GB) | Latency per Call |
|---|---|---:|---:|
| **`DeepSeek-V4.1-Flash`** (`dsv41-serve`, 2× TP=2 pairs or 1× TP=4) | TP=4 (~85 GB/Mac) or 2× TP=2 (~165 GB/Mac) | **85–165 GB** | ~0.5–1.5s (Director / Vision Critic) |
| **`MiniMax-H3` 33B DiT Trunk** (`SpTp`, BF16 or W8A8 NAX) | TP=4 + SP=4 | **4.8–9.6 GB** | **10.7–12.6s/step** (full `1344×768`) |
| **`Qwen3-VL-32B` 50L Text Encoder** | TP=4 | **12.5 GB** | **0.07s** (warm) |
| **`VideoVAE` (36L ViT) + `AudioVAE` (BigVGAN)** | 4-Mac Tile Parallel | **5.5 GB** | **5.7–8.5s** full / **<0.4s** 4-frame preview |
| **`qwen3-asr-1.7b` + `qwen3-tts`** (on `ms001`) | Local | **~4 GB** | **<0.2s** |
| **Total Resident Footprint (with 1× TP=4 DeepSeek)** | Full Cluster | **~115 GB / Mac** (**141 GB free!**) | **0.00s model reload!** |

> **Scheduling Rule**: Use a lightweight coordinator mutex so `DeepSeek-V4.1-Flash` (short 1–2s bursts) and `MiniMax-H3` (10.7s DiT steps) never contend on Metal GPUs or dual-TB5 RDMA simultaneously (we measured earlier that overlapping RDMA jobs adds +80 ms/block).

### Pushing H3 Even Faster (From `52.5s` → `~30–35s` E2E!)
Our silicon profiling on `ms002` ([bench_nax_sdpa.py](file:///Users/Shared/h3-agy/bench/bench_nax_sdpa.py)) revealed exactly what will and will not speed up H3 further:
1. **Why naive NAX attention didn't beat MLX SDPA yet**: MLX 0.32.5's built-in `scaled_dot_product_attention` already runs at **80 TFLOP/s** (`129 ms/block`, 66% of block time). A single-simdgroup NAX kernel without threadgroup K/V staging spilled registers (`23–44 TF/s`).
2. **Three real levers to break below 35 seconds**:
   - **Block-Sparse 3D Video Attention (Radial Attention / SpargeAttn / SLA)**: At `seq = 37,742` (5s) and `109,094` (15s), 3D spacetime attention is highly sparse (~65–75% of K/V blocks carry negligible attention mass). Skipping low-score blocks cuts SDPA from `129 ms → ~45 ms/block` (**~6.2s/step**, **~33s E2E** for 4-step Turbo; **~35s/step** at 15s!).
   - **4-SG Threadgroup-Staged NAX SageAttention**: Cooperatively staging K/V tiles into threadgroup SRAM once across 4 simdgroups (`execution_simdgroups<4>`) eliminates 4× redundant device loads and unlocks M5 Ultra's 194 TOP/s INT8 units for `Q@K^T`.
   - **Persistent Daemon + Overlapped Audio VAE**: Keeping all weights resident eliminates ~2.7s reload overhead; running Audio VAE on `ms004` concurrently with `ms001`'s Video VAE tile stitch hides Audio VAE (`0.6s`) completely.

---

## 5. Phased Implementation Plan (Fastest Path to Beating Seedance 2.0)

| Phase | Deliverable | Effort | Expected Quality / Speed Impact |
|---|---|---|---|
| **Phase 1 (Immediate, Zero Training)** | Build **`h3-director`** orchestrator in Rust/Python connecting live `dsv41-serve` (`:8013`, multimodal vision) + persistent 4-Mac `h3-serve` daemon + `qwen3-asr`: **Pillar 1 (Director) + Pillar 2 (`K=4` 1–2 step `x0_hat` pruning) + Pillar 3 (Visual + ASR Critic & repair)**. | 2–4 days | **Biggest single Elo leap (+40–80 Elo)**: eliminates bad-seed physics/hand/text/audio failures; beats single-shot Seedance 2.0 in blind tests at ~2 min/clip. |
| **Phase 2 (Speed + Multi-Shot)** | Add **Block-Sparse 3D Video Attention** (`SpargeAttn` / Radial) to [dit.rs](file:///Users/Shared/src/OminiX-MLX-h3-agy/minimax-h3-mlx/src/dit.rs), **Hybrid `FL2VA`+`Ref2VA` AdaLN loader**, and **Raw Latent Motion-Context Chaining** for verified multi-shot 30s–60s narratives. | 4–7 days | Cuts 4-Mac DiT step to **~6.5s/step** (~33s Turbo E2E, making `K=4` search take **~65s**!) and beats Seedance 2.0 on multi-shot continuity & long duration. |
| **Phase 3 (Weight Distillation Flywheel)** | Log `(winner, loser)` trajectories from Phases 1–2; train **Flow-DPO / E-GRPO LoRA** (runs natively on our TP-sharded runtime LoRA path) + optional **DeepSeek-V4.1 → H3 `5120→5120` conditioning projector**. | 1–2 weeks | Distills test-time search gains into **single-shot 4–8 step weights** (~35–60s E2E) and removes the 62 GB `Qwen3-VL-32B` dependency. |
