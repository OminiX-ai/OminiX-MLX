# qwen3-asr-mlx

Qwen3-ASR speech recognition on Apple Silicon, written in Rust with [MLX](https://github.com/ml-explore/mlx).

Supports all Qwen3-ASR model sizes (0.6B, 1.7B) with 8-bit quantization. Architecture is fully config-driven — the same binary runs any variant.

## Features

- **30+ languages** — Chinese, English, Japanese, Korean, French, German, Spanish, and 23 more
- **30x–50x realtime** on Apple Silicon (M-series) with 8-bit quantized models
- **Long-form audio** — automatic 30-second chunking for files of any length
- **Context biasing** — pass names and domain terms (`--keywords`, `--context`) to steer spellings; see §4 below
- **Config-driven** — one crate supports 0.6B and 1.7B; dimensions parsed from `config.json`
- **Tokenizer auto-build** — generates `tokenizer.json` from `vocab.json` + `merges.txt` if missing
- **Zero Python** — pure Rust, no Python runtime needed

## Quick Start

### 1. Download a model

```bash
# 1.7B 8-bit (recommended, 2.46 GB)
huggingface-cli download mlx-community/Qwen3-ASR-1.7B-8bit \
    --local-dir ~/.OminiX/models/qwen3-asr-1.7b

# 0.6B 8-bit (faster download, 1.01 GB)
huggingface-cli download mlx-community/Qwen3-ASR-0.6B-8bit \
    --local-dir ~/.OminiX/models/qwen3-asr-0.6b
```

### 2. Transcribe

```bash
# Using default model (1.7B)
cargo run --release --example transcribe -- audio.wav

# Using 0.6B model
cargo run --release --example transcribe -- ~/.OminiX/models/qwen3-asr-0.6b audio.wav

# English
cargo run --release --example transcribe -- audio.wav --language English

# Non-WAV formats (requires ffmpeg)
cargo run --release --example transcribe -- meeting.m4a
```

### 3. As a library

```rust
use qwen3_asr_mlx::{Qwen3ASR, default_model_path};

let mut model = Qwen3ASR::load(default_model_path())?;

// Simple
let text = model.transcribe("audio.wav")?;

// With language
let text = model.transcribe_with_language("audio.wav", "English")?;

// From raw samples (16kHz mono f32)
let text = model.transcribe_samples(&samples, "Chinese")?;
```

### 4. Context biasing (keywords)

Qwen3-ASR accepts a context string in the chat template's system turn — names, product names and
domain terms you expect in the audio — and steers recognition towards those spellings (the same
mechanism as `context=` in the official `qwen-asr` toolkit). This fixes the model's most common
class of error on technical speech: homophones of domain terms (机械**币**→机械**臂**, 巨深→具身, 仓结→仓颉).

```bash
# a few terms for this recording
cargo run --release --example transcribe -- talk.wav --keywords 具身智能,仓颉,vLLM,机械臂

# a term list file (one per line; '#' comments and a trailing tab-separated count are ignored)
cargo run --release --example transcribe -- talk.wav --keywords-file finetune/gosim_terms.txt --max-keywords 40

# free-form context, e.g. the talk title
cargo run --release --example transcribe -- talk.wav --context "GOSIM 2025 杭州：Zenoh 与 ROS 2 机器人通信"
```

```rust
let ctx = Qwen3ASR::keywords_prompt(&["具身智能".into(), "仓颉".into(), "vLLM".into()], "Chinese");
let text = model.transcribe_with_context("talk.wav", "Chinese", Some(&ctx))?;
// or: transcribe_samples_with_context(&samples, "Chinese", Some(&ctx))
```

Keep lists short and relevant (≤ ~15-40 terms that belong to *this* recording: title, abstract,
speaker and product names). Measured on 2,935 held-out GOSIM clips (`finetune/RESULTS.md`): with
per-talk lists built from each talk's title and description, recall of the listed terms goes from
86% to 96% (LLaMA Factory 50→100%, Dora 60→96%, MemOS 75→99%), terms *not* in the list lose about
3 points, and whole-transcript CER rises slightly (1.74% → 1.96%: the model alters some fillers and
occasionally drops an English sentence). A generic list that is not tied to the recording pays that
cost for no gain and pulls the model towards listed words that were not spoken, so prompt only when
you have real terms. `finetune/gosim_terms.txt` holds the 150 terms the base model most often
mis-transcribes in GOSIM talks, as a source to pick from, not as a list to pass whole.

The GOSIM numbers in `finetune/RESULTS.md` were measured with the list passed as a bare comma-separated
context (`--context "OpenHarmony, ArkWeb, OpenSeek"`). `--keywords` wraps the same list in a Chinese
sentence, which measured slightly worse (pooled CER 2.10% vs 1.96%, similar recall).

On near-silent audio the model can print the keyword list back instead of transcribing. The
`*_with_context` methods detect this (`is_context_echo`) and re-transcribe that clip without context.

### 5. Decoding guards (on by default)

An ASR decoder has nothing to anchor on when the audio holds no speech (silence, music, a caption
card), and then it either loops on a phrase or "transcribes" a plausible sentence out of nothing.
`SamplingConfig` therefore carries two guards, both measured on the Wenzhou dialect model
(`finetune/RESULTS.md`, 300 test clips, 8-bit export):

| guard | default | what it does |
|---|---|---|
| `repetition_penalty` / `repetition_context_size` | 1.05 / 100 | mlx-lm's CTRL-style penalty on the tokens of the last 100 generated: removes the degenerate loops (牙疼，牙疼，牙疼…) that hit ~1% of clips on the quantized dialect model, CER 56% → 37%; costs 0.08 pt on the base model (GOSIM 2.81 → 2.89) |
| `max_tokens_per_second` / `max_tokens_slack` | 6.0 / 12 | stops generation after `6 × seconds + 12` tokens: subtitle-rate Mandarin is ~3 tokens/s (p99.9 7.6), so this only cuts text invented on non-speech audio (a 1.6 s caption card no longer yields a 24-character COVID bulletin) |

```bash
cargo run --release --example transcribe -- clip.wav --unguarded              # both off (pre-guard behaviour)
cargo run --release --example transcribe -- clip.wav --rep-penalty 1.0        # penalty off
cargo run --release --example transcribe -- clip.wav --max-tokens-per-sec 0   # length guard off
```

In code: `SamplingConfig::default()` has both on, `SamplingConfig::unguarded()` has both off, and
`transcribe_samples_with_context_and_config` takes the config (with 30 s chunking). A triggered
length guard logs `length guard: stopped at N tokens` on stderr. The 10-identical-tokens stop and
the context-echo re-transcription stay as before.

### 6. Many clips in one run

`batch_transcribe` loads the model once and transcribes a JSONL manifest (one
`{"audio": "clip.wav", "context": "optional keywords"}` per line) into JSONL (`audio`, `hyp`, `secs`,
`elapsed`). A re-run skips clips already in the output, so an interrupted run resumes. Decoding and guards
are the same as `transcribe`; MLX's buffer cache is capped (`--cache-limit-gb`, default 4), because with
clips of varying length it otherwise grows by gigabytes per clip.

```bash
cargo run --release --example batch_transcribe -- ~/.OminiX/models/qwen3-asr-1.7b manifest.jsonl hyps.jsonl
```

## Supported Models

| Model | HuggingFace Repo | Size | Speed |
|-------|-----------------|------|-------|
| **Qwen3-ASR-1.7B-8bit** | `mlx-community/Qwen3-ASR-1.7B-8bit` | 2.46 GB | ~30x RT |
| Qwen3-ASR-0.6B-8bit | `mlx-community/Qwen3-ASR-0.6B-8bit` | 1.01 GB | ~22x RT |
| Qwen3-ASR-1.7B-TermFT-8bit (Chinese tech talks) | [`MoYoYoTech/Qwen3-ASR-1.7B-TermFT-MLX-8bit`](https://huggingface.co/MoYoYoTech/Qwen3-ASR-1.7B-TermFT-MLX-8bit) | 2.46 GB | as 1.7B |

Speed measured on Apple M4 Max with 37-minute Chinese business meeting audio.

Qwen3-ASR-1.7B-TermFT is Qwen3-ASR-1.7B fine-tuned for Chinese technical talks that mix in English
product names and terms (`finetune/`). On 16 held-out GOSIM talks, scored against the organisers'
subtitles with this crate (8-bit, per-talk keywords), it lowers English WER from 55.0% to 46.6% and raises
term recall from 82.6% to 93.8%. The model card has the full table and an `eval/` folder for re-running
the evaluation.

## Architecture

```
Audio (16kHz) → 128-mel Spectrogram → Conv2d×3 (8× downsample)
             → Transformer Encoder → Linear Projector → Qwen3 Decoder → Text
```

| Component | 0.6B | 1.7B |
|-----------|------|------|
| Encoder layers | 18 | 24 |
| Encoder d_model | 896 | 1024 |
| Encoder heads | 14 | 16 |
| Encoder FFN dim | 3584 | 4096 |
| Decoder layers | 28 | 28 |
| Decoder hidden | 1024 | 2048 |
| Decoder heads (Q/KV) | 16/8 | 16/8 |

- **Audio Frontend**: WhisperFeatureExtractor compatible (128 mels, n_fft=400, hop=160)
- **Audio Encoder**: 3× Conv2d (stride 2, GELU) + sinusoidal position embeddings + Transformer with windowed block attention
- **Projector**: Linear(d_model → d_model, GELU) + Linear(d_model → decoder_hidden)
- **Text Decoder**: Qwen3 with GQA, Q/K RMSNorm, SwiGLU MLP, RoPE (theta=1M), tied embeddings

## Benchmarks vs Whisper-large-v3

Qwen3-ASR-1.7B outperforms Whisper-large-v3 on nearly every benchmark:

### Chinese Mandarin (CER ↓)

| Dataset | Whisper-large-v3 | Qwen3-ASR-0.6B | **Qwen3-ASR-1.7B** |
|---------|-----------------|----------------|---------------------|
| WenetSpeech (meeting) | 19.11 | 6.88 | **5.88** |
| AISHELL-2 | 5.06 | 3.15 | **2.71** |
| SpeechIO | 7.56 | 3.44 | **2.88** |

### English (WER ↓)

| Dataset | Whisper-large-v3 | Qwen3-ASR-0.6B | **Qwen3-ASR-1.7B** |
|---------|-----------------|----------------|---------------------|
| LibriSpeech (other) | 3.97 | 4.55 | **3.38** |
| GigaSpeech | 9.76 | 8.88 | **8.45** |
| CommonVoice-en | 9.90 | 9.92 | **7.39** |

### Multilingual (WER ↓, averaged)

| Dataset | Whisper-large-v3 | Qwen3-ASR-0.6B | **Qwen3-ASR-1.7B** |
|---------|-----------------|----------------|---------------------|
| MLS | 8.62 | 13.19 | **8.55** |
| CommonVoice | 10.77 | 12.75 | **9.18** |
| Fleurs | 5.27 | 7.57 | **4.90** |

## Supported Languages

Chinese, English, Cantonese, Arabic, German, French, Spanish, Portuguese, Indonesian, Italian, Korean, Russian, Thai, Vietnamese, Japanese, Turkish, Hindi, Malay, Dutch, Swedish, Danish, Finnish, Polish, Czech, Filipino, Persian, Greek, Romanian, Hungarian, Macedonian

Plus 22 Chinese dialects (Sichuan, Cantonese, Wu, Minnan, etc.)

## Project Structure

```
qwen3-asr-mlx/
├── Cargo.toml
├── src/
│   ├── lib.rs         # Public API, model path resolution
│   ├── error.rs       # Error types
│   ├── audio.rs       # Mel spectrogram (128 mels, Slaney scale, Whisper normalization)
│   ├── encoder.rs     # Audio encoder (Conv2d + Transformer + windowed attention)
│   ├── qwen.rs        # Qwen3 text decoder (GQA, Q/K RMSNorm, SwiGLU, RoPE)
│   └── model.rs       # Combined model, prompt building, generation, weight loading
└── examples/
    └── transcribe.rs  # CLI transcription example
```

## API Reference

### `Qwen3ASR`

```rust
// Load model from directory
let mut model = Qwen3ASR::load("~/.OminiX/models/qwen3-asr-1.7b")?;

// Transcribe WAV file (default: Chinese)
let text = model.transcribe("audio.wav")?;

// Transcribe with language
let text = model.transcribe_with_language("audio.wav", "English")?;

// Transcribe raw 16kHz f32 samples
let text = model.transcribe_samples(&samples, "Japanese")?;

// Full control: custom sampling config + chunked processing
let config = SamplingConfig { repetition_penalty: 1.1, max_tokens_per_second: 8.0, ..SamplingConfig::default() };
let text = model.transcribe_samples_with_config(&samples, "Chinese", &config)?;
let text = model.transcribe_samples_chunked(&samples, "Chinese", &config, 30.0)?;
let text = model.transcribe_samples_with_context_and_config(&samples, "Chinese", Some("keywords…"), &config)?;
let text = model.transcribe_samples_with_config(&samples, "Chinese", &SamplingConfig::unguarded())?; // no guards
```

### Model Path Resolution

1. Explicit path passed to `Qwen3ASR::load()`
2. `QWEN3_ASR_MODEL_PATH` environment variable
3. `~/.OminiX/models/qwen3-asr-1.7b` (default)

### Audio Input

- **WAV**: Native support (any sample rate, mono/stereo, 16/24/32-bit int or float)
- **M4A/MP3/FLAC/OGG/AAC**: Automatic conversion via ffmpeg (example only)
- **Raw samples**: `transcribe_samples()` accepts `&[f32]` at 16kHz mono

## API Server

Qwen3-ASR is available via the unified OminiX-API server:

```bash
# Start API server
cargo run --release -p ominix-api -- \
    --asr-model ~/.OminiX/models/qwen3-asr-1.7b --port 8080

# Transcribe (OpenAI Whisper-compatible multipart)
curl http://localhost:8080/v1/audio/transcriptions \
    -F file=@audio.wav -F language=Chinese

# Transcribe (JSON)
curl http://localhost:8080/v1/audio/transcriptions \
    -H "Content-Type: application/json" \
    -d '{"file_path": "audio.wav", "language": "English", "response_format": "verbose_json"}'
```

The same API server also supports TTS, LLM, and OCR endpoints. See the [OminiX-API README](../ominix-api/README.md) for full documentation.

## Building

Requires macOS with Apple Silicon (M1/M2/M3/M4).

```bash
# Build library
cargo build --release

# Build and run example
cargo build --release --example transcribe
```

### Dependencies

| Crate | Purpose |
|-------|---------|
| `mlx-rs` | MLX framework bindings (Metal + Accelerate) |
| `mlx-rs-core` | Shared LLM infrastructure (KV cache, RoPE, sampling) |
| `tokenizers` | HuggingFace tokenizer (BPE) |
| `rustfft` | FFT for mel spectrogram computation |
| `hound` | WAV file reading |
| `rubato` | High-quality audio resampling |

## Weight Format

Models use safetensors format with keys:
- `audio_tower.*` — Audio encoder (full precision)
- `model.*` — Text decoder (8-bit affine quantized, group_size=64)

The audio encoder is **not** quantized — only the text decoder uses 8-bit quantization. This preserves audio feature quality while reducing memory for the larger LLM component.

## License

Apache-2.0 (same as Qwen3-ASR models)

## Credits

- [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) by the Qwen team at Alibaba Cloud
- [mlx-community](https://huggingface.co/mlx-community) for quantized MLX model conversions
- [mlx-rs](https://github.com/oxideai/mlx-rs) for Rust MLX bindings
