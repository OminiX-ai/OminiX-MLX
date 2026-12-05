# Qwen4-35B-A3B OminiX-API Integration & Wiring Spec

Exact integration blueprint for wiring `Qwen4-35B-A3B-oQ4e-mtp` (`qwen4-vision` + `qwen4-mlx` text/PLE/MTP) into `/Users/Shared/src/OminiX-API`, audited directly against the current `OminiX-API` codebase.

---

## 1. Key Architectural Decisions & Gaps Found in `OminiX-API`

Auditing `OminiX-API` reveals **four structural gaps** that must be addressed cleanly to serve Qwen4-35B-A3B without duplicating 32.8 GiB of weights or breaking protocol compatibility:

1. **Unified Multimodal Slot (Do NOT Load Twice in `LlmEngine` + `VlmEngine`)**:
   - Today `src/inference/thread.rs` holds separate `llm_engine: Option<LlmEngine>` and `vlm_engine: Option<VlmEngine>` slots, and `src/handlers/chat.rs:133-193` intercepts any request with an `image_url` and downgrades it to a single-image, stateless `InferenceRequest::VlmCompletion` (dropping system prompts, multi-turn history, tool schemas, and multiple images).
   - `Qwen4-35B-A3B` is a **single unified multimodal model** (`model_type: "qwen4_moe"`, 32.8 GiB). It MUST load once inside `LlmEngine` (`ModelBackend::Qwen4`) with `LlmEngine::supports_vision() == true`.
   - `POST /v1/chat/completions` and `POST /v1/responses` should dispatch multimodal messages directly to `InferenceRequest::Chat` when `llm_engine` supports vision, only falling back to legacy `VlmCompletion` when a dedicated VLM (`Moxin` / `Qwen3-VL`) is loaded alongside a text-only LLM.
   - `POST /v1/vlm/completions` should fall back to `llm_engine` when `vlm_engine` is `None` and `llm_engine.supports_vision()` is `true`.

2. **No `tokenizer.json` — Native Tiktoken BPE + Segment Renderer Required**:
   - `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` ships `tiktoken.model` + `tokenizer_config.json` + `encoding_qwen4.py` + `tokenization_qwen4.py` and **does not ship `tokenizer.json`**.
   - Currently `src/engines/llm.rs:86`, `src/engines/vlm.rs:54`, and `src/model_config.rs:775` all require `tokenizer.json` and fail or skip the model without it.
   - We must introduce a `TokenizerBackend` enum (`Hf(tokenizers::Tokenizer)` | `Qwen4(Qwen4Tokenizer)`) that reads `tiktoken.model` (248,044 base64 rank rows + 276 reserved/special slots starting at ID `248044`, regex from `tokenizer_config.json["pretokenize_regex"]`, total `vocab_size = 248320`).
   - Chat formatting MUST implement Qwen4's **segment-based anti-injection encoder** (from `encoding_qwen4.py`): protocol delimiters tokenize with `allow_special = true`, while user/tool/assistant text segments tokenize with `allow_special = false` so literal `<|im_end|>` or `<|image_pad|>` strings inside user data cannot inject control tokens.

3. **Qwen4 XML Tool-Call Format & Thinking Controls**:
   - Qwen4 does **not** use Qwen3's JSON-inside-`<tool_call>` format. Per `encoding_qwen4.py` and `qwen4_detector.py`, Qwen4 emits:
     ```xml
     <tool_call>
     <function=tool_name>
     <parameter=arg_key>
     arg_value
     </parameter>
     </function>
     </tool_call>
     ```
   - `src/engines/llm.rs:412-584` (`parse_tool_calls`) only parses JSON or Python `fn(k=v)` syntax; it must add a Qwen4 XML parser branch (schema-typed parameter decoding matching `qwen4_detector.py:_decode_value`).
   - Qwen4 pre-fills `<think>` (or `<think></think>` when `reasoning_effort == "off"`) at the end of the generation prompt and injects `"Reasoning effort is set to {xhigh|high|low|off}."` in the leading system turn. `reasoning_content` must be extracted cleanly between `<think>` (`248068`) and `</think>` (`248069`).

4. **PLE N-Gram SSD Offload & Memory Budgeting**:
   - All-in-RAM weights: **32.80 GiB** (`19.57` LM + `11.92` PLE shards + `0.83` vision + `0.48` MTP).
   - With SSD PLE N-gram offload (mmap row reads against shards 1–3): **20.88 GiB** resident weights.
   - `OminiX-API` should expose `QWEN4_PLE_OFFLOAD` (`auto|on|off`) and `QWEN4_MTP_ENABLED` (`true|false`, default `true`, up to 3 speculative draft tokens).

---

## 2. Exact File-by-File Wiring Plan in `OminiX-API`

### 2.1 `Cargo.toml`
Add workspace-sibling path dependencies alongside `qwen3-vl-mlx` and `minicpm-sala-mlx`:
```toml
qwen4-vision = { path = "../OminiX-MLX/qwen4-vision" }
qwen4-mlx = { path = "../OminiX-MLX/qwen4-mlx" } # ms002 text backbone + ms003 PLE/MTP + Qwen4Tokenizer
```
*(Note: `image = "0.25"` and `base64 = "0.22"` are already present in `OminiX-API/Cargo.toml`.)*

### 2.2 `src/config.rs`
Add Qwen4 runtime knobs to `Config` (env + CLI):
- `qwen4_ple_offload: PleOffloadMode` (`Auto` | `On` | `Off`, env `QWEN4_PLE_OFFLOAD`, CLI `--ple-offload`) — `Auto` enables SSD offload when total system RAM `< 64 GiB` or when co-hosted with other models.
- `qwen4_mtp_enabled: bool` (default `true`, env `QWEN4_MTP_ENABLED`, CLI `--no-mtp`).
- `qwen4_max_draft_tokens: usize` (default `3`, env `QWEN4_MTP_DRAFT_TOKENS`).

### 2.3 `src/model_config.rs` (`detect_model_category`, lines 714–789)
Update category detection before the `tokenizer.json` check:
```rust
if model_type == "qwen4_moe" || model_type == "qwen4_moe_text" {
    let has_tok = model_dir.join("tiktoken.model").exists()
        || model_dir.join("tokenizer.json").exists();
    if has_tok && has_safetensors_in(model_dir) {
        return Some(ModelCategory::Llm);
    }
}
```
This prevents `scan_hub_caches()` / `scan_local_models()` from ignoring `Qwen4-35B-A3B-oQ4e-mtp` due to the absence of `tokenizer.json`.

### 2.4 `src/model_registry.rs` (`get_default_models`)
Register a catalog entry for `qwen4-35b-a3b-oq4e-mtp`:
- `id`: `"qwen4-35b-a3b-oq4e-mtp"`
- `category`: `ModelCategory::Llm`
- `tags`: `["llm", "vlm", "vision", "moe", "qwen4", "mtp", "oq4e", "mlx"]`
- `repo_id`: `Some("mlx-community/Qwen4-35B-A3B-oQ4e-mtp")`
- `total_size_bytes`: `35_221_034_290` (`"~32.8 GiB"`)
- `memory_required_mb`: `24576` (with PLE offload) / `36864` (resident)
- `quantization`: `Some("oQ4e")`

### 2.5 `src/types/chat.rs`
Extend `MessageContent`, `ChatMessage`, and `ChatCompletionRequest` while remaining 100% backward-compatible with OpenAI JSON:
- `MessageContent`:
  - Add `pub fn has_images(&self) -> bool`.
  - Add `pub fn extract_image_urls(&self) -> Vec<String>` (returns **all** `image_url` entries in reading order, stripping `data:image/...;base64,` when present, instead of only the first).
  - Add `pub fn parts_ordered(&self) -> Vec<OrderedPart>` preserving interleaved text and image slots for exact `<|vision_start|><|image_pad|><|vision_end|>` placement.
- `ChatMessage`:
  - Add `#[serde(default, skip_serializing_if = "Option::is_none")] pub reasoning_content: Option<String>`.
- `ChatCompletionRequest`:
  - Add `#[serde(default)] pub reasoning_effort: Option<String>` (`"off" | "low" | "high" | "xhigh"`).
  - Add `#[serde(default)] pub enable_thinking: Option<bool>`.

### 2.6 `src/engines/llm.rs` — `ModelBackend::Qwen4` & Multimodal Pipeline

#### Backend Enum & Tokenizer Abstraction
```rust
enum TokenizerBackend {
    Hf(tokenizers::Tokenizer),
    Qwen4(qwen4_mlx::Qwen4Tokenizer),
}

enum ModelBackend {
    Qwen3 { model: qwen3_mlx::Model, eos_tokens: Vec<u32> },
    Glm4Flash { model: glm47_flash_mlx::Model, eos_tokens: Vec<u32> },
    MiniCpmSala { model: minicpm_sala_mlx::Model, eos_tokens: Vec<u32> },
    Qwen4 {
        model: qwen4_mlx::Qwen4Model,          // language_model + PLE + optional MTP
        vision: qwen4_vision::Qwen4VisionTower, // loaded from shards 3 & 4
        preprocessor: qwen4_vision::PreprocessorConfig,
        mrope: qwen4_vision::MropeConfig,
        eos_tokens: Vec<u32>,                   // [248046, 248044]
        mtp_enabled: bool,
    },
}
```

#### Loading Path (`LlmEngine::new`)
1. Detect `model_type == "qwen4_moe"` from `config.json`.
2. Load `Qwen4Tokenizer` from `tiktoken.model` + `tokenizer_config.json` (do NOT fail on missing `tokenizer.json`).
3. Parse `eos_tokens` from top-level `config.json["eos_token_id"]` (`[248046, 248044]`; note `text_config.eos_token_id` is `248044` for PLE segment resets while generation stops on either `248046` `<|im_end|>` or `248044` `<|endoftext|>`!).
4. Load `vision = qwen4_vision::Qwen4VisionTower::load_from_dir(&model_dir)?` (opens only shards 3 & 4; or share the loaded shard map with `qwen4_mlx::load_model` during single-pass startup so shards 3 & 4 are read from disk only once!).
5. Load `preprocessor = qwen4_vision::PreprocessorConfig::from_model_dir(&model_dir)?` and `mrope = qwen4_vision::MropeConfig::from_model_config_json(&config_content)?`.
6. Load `qwen4_mlx::Qwen4Model` with `ple_offload` and `mtp_enabled` options.
7. Expose `pub fn supports_vision(&self) -> bool { matches!(self.backend, ModelBackend::Qwen4 { .. }) }`.

#### End-to-End Prefill & Decode Wiring (Exact Dataflow)

```text
OpenAI ChatCompletionRequest (messages with interleaved text + image_url parts, tools, reasoning_effort)
  │
  ├─► 1. Decode & preprocess every image in reading order:
  │      qwen4_vision::preprocess_image_bytes(img_bytes, &preprocessor)
  │      -> vec of PreprocessedVision { pixel_values [N_i, 1536], grid_thw [1, h_i, w_i], num_vision_tokens }
  │
  ├─► 2. Render Qwen4 chat segments (anti-injection, matching encoding_qwen4.py):
  │      - Insert system reasoning-effort prompt ("Reasoning effort is set to {effort}.")
  │      - Render XML tools block if tools present
  │      - Emit single <|vision_start|><|image_pad|><|vision_end|> placeholder per image_url
  │      - Tokenize each segment with allow_special={true|false} -> unexpanded token_ids
  │      - Append <|im_start|>assistant\n<think> (plus </think> if effort == "off")
  │
  ├─► 3. Expand each single <|image_pad|> (248056) in token space:
  │      Replace i-th 248056 with `num_vision_tokens[i]` copies of 248056
  │      -> expanded_ids: Vec<i32>  (also build mm_token_type_ids: 0=text, 1=image, 2=video)
  │
  ├─► 4. Run Vision Tower (only if images present):
  │      pixel_values = concat(all_pixel_values, axis=0)
  │      grid_thw     = vec of [1, h_i, w_i]
  │      visual_embeds = vision.forward(&pixel_values, &grid_thw)?  // [sum(num_vision_tokens), 2048] BF16
  │
  ├─► 5. Compute 3D Interleaved M-RoPE positions & deltas:
  │      let rope_out = qwen4_vision::get_rope_index(
  │          &[expanded_ids.clone()], None, &grid_thw, &[], None, &mrope
  │      )?;
  │      // rope_out.position_ids: [3, 1, L], rope_out.mrope_position_deltas: [1, 1]
  │
  ├─► 6. Language Model Prefill (qwen4-mlx):
  │      - inputs_embeds = embed_tokens(expanded_ids)             // [1, L, 2048]
  │      - Scatter visual_embeds into inputs_embeds where expanded_ids == 248056
  │      - Keep original `ple_input_ids = expanded_ids` (for layer 1 PLE n-gram hashing!)
  │      - Tile inputs_embeds x4 -> [1, L, 8192] hyper-connection stream
  │      - Compute (cos, sin) = qwen4_vision::compute_mrope_cos_sin(&rope_out.position_ids, &mrope)
  │      - Run 40 hybrid layers (30 DeltaNet + 10 QSA + layer 1 PLE)
  │      - Capture pre-mixer `h_hc_last [1, 1, 8192]` for MTP + mix via `hyper_connection_mixer` -> `lm_head`
  │
  └─► 7. Autoregressive Decode (Standard or MTP Speculative):
         - For step at `cache_offset`:
           pos_ids = qwen4_vision::decode_step_position_ids(cache_offset, n_step, &rope_out.mrope_position_deltas)?
           (cos, sin) = qwen4_vision::compute_mrope_cos_sin(&pos_ids, &mrope)?
         - If `mtp_enabled`: draft up to 3 tokens via `mtp` using `h_hc_last [1, 1, 8192]`,
           verify `K+1` tokens in one target forward with transactional DeltaNet/PLE/QSA cache rollback!
         - Stop on token in `[248046, 248044]` or `max_tokens`.
         - Parse `<think>...</think>` -> `reasoning_content`, XML `<tool_call>` -> `tool_calls`
           (matching `encoding_qwen4.py:parse_assistant_response_ids` / `qwen4_detector.py`).
```

### 2.7 `src/handlers/chat.rs` & `src/inference/thread.rs`
- **Remove premature VLM hijack when LLM is natively multimodal**:
  In `src/handlers/chat.rs:133-193`, instead of unconditionally routing `image_url` messages to `InferenceRequest::VlmCompletion`, send the full `ChatCompletionRequest` via `InferenceRequest::Chat` and handle routing inside `src/inference/thread.rs`:
  ```rust
  InferenceRequest::Chat { request, response_tx } => {
      let has_images = request.messages.iter().any(|m| {
          m.content.as_ref().is_some_and(|c| c.has_images())
      });
      let result = if has_images && !llm_engine.as_ref().is_some_and(|e| e.supports_vision()) {
          // Legacy path: downgrade to dedicated VlmEngine (Moxin / Qwen3-VL)
          route_chat_images_to_vlm(&mut vlm_engine, &request)
      } else if let Some(ref mut engine) = llm_engine {
          engine.generate(&request)
      } else {
          Err(eyre::eyre!("LLM model not loaded"))
      };
      let _ = response_tx.send(result);
  }
  ```
- **`InferenceRequest::VlmCompletion` fallback** (`src/inference/thread.rs:349-356`):
  If `vlm_engine` is `None` and `llm_engine.as_ref().is_some_and(|e| e.supports_vision())`, synthesize a 1-turn `ChatCompletionRequest` with `[ContentPart(image_url), ContentPart(text)]`, run `llm_engine.generate(...)`, and map back to `VlmCompletionResponse`.
- **True Token-Level SSE Streaming** (recommended follow-up in `src/inference/request.rs` + `src/handlers/chat.rs`):
  Add `InferenceRequest::ChatStream { request, chunk_tx: mpsc::Sender<ChatStreamEvent> }` so Qwen4 streams `<think>` (`delta.reasoning_content`), content (`delta.content`), and XML tool calls incrementally instead of buffering the entire completion before emitting two SSE chunks.

### 2.8 `src/handlers/responses.rs` & `src/types/responses.rs`
- `extract_message_content` (`src/types/responses.rs:104-154`) **already** converts OpenAI Responses `input_image` and `image_url` parts into `MessageContent::Parts`.
- Once `InferenceRequest::Chat` routes multimodal requests to `ModelBackend::Qwen4`, `POST /v1/responses`, `GET /v1/responses` (WS), and `GET /v1/ominix/ws` gain full Qwen4 vision + multi-turn + tool-call support automatically!
- Update `chat_response_to_responses_output` in `src/types/responses.rs` to emit a `"type": "reasoning"` output item when `choice.message.reasoning_content` is `Some(...)`.

### 2.9 `src/handlers/health.rs` (`list_models`)
When `status.llm` is a vision-capable model (e.g., Qwen4):
```json
{
  "id": "qwen4-35b-a3b-oq4e-mtp",
  "object": "model",
  "owned_by": "local",
  "type": "llm",
  "capabilities": ["text", "vision", "tools", "thinking", "mtp"],
  "max_model_len": 262144,
  "endpoints": ["/v1/chat/completions", "/v1/responses", "/v1/vlm/completions"]
}
```

### 2.10 Coexistence with `dsv41-serve` Upstream Routing
`OminiX-API` already supports selective model routing via `OMINIX_RESPONSES_UPSTREAM_URL` + `OMINIX_RESPONSES_UPSTREAM_MODELS` (`src/handlers/responses.rs:58-112` and `src/handlers/chat.rs:37-95`).
To co-host Qwen4 locally alongside an upstream `dsv41-serve` instance:
- Set `OMINIX_RESPONSES_UPSTREAM_MODELS="deepseek-v4.1-flash"` (exact allowlist, not empty).
- Start `ominix-api --llm-model /Users/Shared/models/Qwen4-35B-A3B-oQ4e-mtp` (only on a host with spare unified memory — **never** contend on GPU with a live production `dsv41-serve`!).
- Requests with `"model": "deepseek-v4.1-flash"` proxy losslessly to `dsv41-serve`; requests with `"model": "qwen4-35b-a3b-oq4e-mtp"` execute locally on `ModelBackend::Qwen4`.

---

## 3. Memory & Concurrency Guardrails

| Mode | Resident Weights | Runtime KV + DeltaNet + Vision Scratch | Min Recommended Unified Memory |
|---|---:|---:|---:|
| **All-in-RAM** (`QWEN4_PLE_OFFLOAD=off`) | 32.80 GiB | ~3–6 GiB (context-dependent) | 48–64 GiB+ |
| **SSD PLE Offload** (`QWEN4_PLE_OFFLOAD=on`) | 20.88 GiB (+ 11.92 GiB SSD mmap) | ~3–6 GiB | 32–36 GiB |
| **Text-Only Load** (skip `vision_tower.*`) | 31.97 GiB (or 20.05 GiB w/ offload) | ~2–5 GiB | 32 GiB |

- **GPU Serialization**: All Qwen4 vision + language + MTP work runs strictly on the single `inference_thread` in `src/inference/thread.rs` (preventing Metal command buffer races).
- **Vision Buffer Lifetime**: Free intermediate ViT activations immediately after scattering `visual_embeds` into `inputs_embeds` and call `eval` before starting the 40-layer prefill, keeping peak memory bounded even on high-resolution images (up to `16,777,216` px).
- **Wired Memory Limit**: Keep `set_wired_limit_max()` in `src/engines/llm.rs:26-38`; do not exceed `max_recommended_working_set_size`.

---

## 4. Integration & Parity Verification Checklist

1. **Crate-level tests (no GPU stress)**:
   - `cargo test -p qwen4-vision` (CPU-pinned synthetic ViT + M-RoPE + `smart_resize` + sharded loader tests).
   - `cargo test -p qwen4-mlx` (ms002 text/HC/DeltaNet/QSA + ms003 PLE/MTP unit tests).
2. **Numerical parity check (dedicated idle test host)**:
   - Compare `qwen4_vision::Qwen4VisionTower` output on a 256×256 test image against Python `transformers` / `mlx-vlm` (`max_abs_diff < 1e-2` in BF16).
   - Compare `qwen4-mlx` greedy 32-token output (with and without MTP) against `mlx-vlm` on both text-only and multimodal prompts (exact token ID match).
3. **OminiX-API end-to-end smoke checks**:
   - `GET /v1/models` lists `qwen4-35b-a3b-oq4e-mtp` with vision + chat + responses endpoints.
   - `POST /v1/chat/completions` text-only (thinking on & `reasoning_effort: "off"`).
   - `POST /v1/chat/completions` multimodal (multi-image + multi-turn + XML tool call).
   - `POST /v1/responses` with `input_image` + `previous_response_id` continuation.
   - `POST /v1/vlm/completions` backward-compatible single-image endpoint routed through `LlmEngine`.
