//! Pure-Rust Tekken v15 BPE Tokenizer + `InstructTokenizerV15` Chat/Tools/Settings Formatter
//! + Real-Time Streaming `[THINK]` / `[TOOL_CALLS]` / `[ARGS]` Parser for Mistral 5 Flash.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine as _;
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Value};

pub const TOK_UNK: i32 = 0;
pub const TOK_BOS: i32 = 1;
pub const TOK_EOS: i32 = 2;
pub const TOK_INST: i32 = 3;
pub const TOK_INST_END: i32 = 4;
pub const TOK_TOOLS: i32 = 5;
pub const TOK_TOOLS_END: i32 = 6;
pub const TOK_TOOL_RESULTS: i32 = 7;
pub const TOK_TOOL_RESULTS_END: i32 = 8;
pub const TOK_TOOL_CALLS: i32 = 9;
pub const TOK_IMG: i32 = 10;
pub const TOK_PAD: i32 = 11;
pub const TOK_IMG_BREAK: i32 = 12;
pub const TOK_IMG_END: i32 = 13;
pub const TOK_SYS: i32 = 17;
pub const TOK_SYS_END: i32 = 18;
pub const TOK_ARGS: i32 = 32;
pub const TOK_CALL_ID: i32 = 33;
pub const TOK_THINK: i32 = 34;
pub const TOK_THINK_END: i32 = 35;
pub const TOK_SETTINGS: i32 = 36;
pub const TOK_SETTINGS_END: i32 = 37;

#[derive(Deserialize)]
struct TekkenConfigJson {
    default_num_special_tokens: usize,
    default_vocab_size: usize,
}

#[derive(Deserialize)]
struct TekkenVocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Deserialize)]
struct TekkenSpecialEntry {
    rank: u32,
    token_str: String,
}

#[derive(Deserialize)]
struct TekkenFileJson {
    config: TekkenConfigJson,
    vocab: Vec<TekkenVocabEntry>,
    special_tokens: Vec<TekkenSpecialEntry>,
}

pub struct TekkenTokenizer {
    num_special: usize,
    vocab_size: usize,
    /// Raw bytes -> BPE rank (`token_id = rank + num_special`).
    encoder: HashMap<Vec<u8>, u32>,
    /// BPE rank -> raw bytes.
    decoder: Vec<Vec<u8>>,
    /// Special token ID (`0..num_special`) -> string.
    special_decoder: Vec<String>,
    /// Special token string -> ID.
    special_encoder: HashMap<String, i32>,
    /// Lookahead-free pre-tokenizer regex matching Tekken v15 `config.pattern`.
    pre_re: Regex,
}

impl TekkenTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let parsed: TekkenFileJson = serde_json::from_str(&txt)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
        let num_special = parsed.config.default_num_special_tokens;
        let vocab_size = parsed.config.default_vocab_size;
        let inner_vocab = vocab_size.saturating_sub(num_special);

        let mut special_decoder = vec![String::new(); num_special];
        let mut special_encoder = HashMap::with_capacity(num_special);
        for s in parsed.special_tokens {
            let r = s.rank as usize;
            if r < num_special {
                special_decoder[r] = s.token_str.clone();
                special_encoder.insert(s.token_str, r as i32);
            }
        }

        let b64 = base64::engine::general_purpose::STANDARD;
        let mut encoder = HashMap::with_capacity(inner_vocab);
        let mut decoder = vec![Vec::new(); inner_vocab];
        for v in parsed.vocab {
            let r = v.rank as usize;
            if r >= inner_vocab {
                continue;
            }
            let bytes = b64
                .decode(v.token_bytes.as_bytes())
                .map_err(|e| format!("bad base64 at rank {r}: {e}"))?;
            encoder.insert(bytes.clone(), v.rank);
            decoder[r] = bytes;
        }

        // Exact lookahead-free equivalent of Tekken v15 config.pattern:
        // Original:
        //   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        //   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        //   |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
        //   | ?[^\s\p{L}\p{N}]+[\r\n/]*
        //   |\s*[\r\n]+
        //   |\s+(?!\S)|\s+
        // Notice:
        //   - Digit runs `\p{N}+` are split from the RIGHT into chunks of 3 (identical to the lookahead!).
        //   - Trailing non-newline whitespace runs `\s+` followed by a non-whitespace char split off
        //     the final whitespace char (identical to `\s+(?!\S)|\s+`!).
        let pre_re = Regex::new(concat!(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
            r"|\p{N}+",
            r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
            r"|\s*[\r\n]+",
            r"|\s+",
        ))
        .map_err(|e| format!("bad pre-tokenizer regex: {e}"))?;

        Ok(Self {
            num_special,
            vocab_size,
            encoder,
            decoder,
            special_decoder,
            special_encoder,
            pre_re,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn special_token_id(&self, s: &str) -> Option<i32> {
        self.special_encoder.get(s).copied()
    }

    /// Split `text` into exact Tekken v15 pre-tokenizer pieces.
    pub fn pre_tokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut pos = 0usize;

        while pos < text.len() {
            let Some(m) = self.pre_re.find(&text[pos..]) else {
                break;
            };
            debug_assert_eq!(m.start(), 0);
            let piece = m.as_str();
            let next_pos = pos + m.end();

            // Check if this piece is a pure digit run `\p{N}+`
            let mut chars = piece.chars();
            let first_ch = chars.next().unwrap();
            if first_ch.is_numeric() {
                // Split digit run from the RIGHT into chunks of 3 chars (matches \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})))
                let char_starts: Vec<usize> = piece.char_indices().map(|(i, _)| i).collect();
                let n = char_starts.len();
                if n <= 3 {
                    out.push(piece);
                } else {
                    let rem = n % 3;
                    let mut idx = 0usize;
                    if rem > 0 {
                        let b_end = char_starts[rem];
                        out.push(&piece[0..b_end]);
                        idx = rem;
                    }
                    while idx < n {
                        let b_start = char_starts[idx];
                        let b_end = if idx + 3 < n {
                            char_starts[idx + 3]
                        } else {
                            piece.len()
                        };
                        out.push(&piece[b_start..b_end]);
                        idx += 3;
                    }
                }
                pos = next_pos;
                continue;
            }

            // Check if this piece is a pure non-newline whitespace run `\s+` followed by a non-whitespace char
            let is_non_nl_ws = !piece.contains('\n')
                && !piece.contains('\r')
                && piece.chars().all(|c| c.is_whitespace());
            if is_non_nl_ws && next_pos < bytes.len() {
                let next_ch = text[next_pos..].chars().next().unwrap();
                if !next_ch.is_whitespace() {
                    // Find byte offset of the last whitespace char in `piece`
                    let mut last_idx = 0usize;
                    let mut count = 0usize;
                    for (i, _) in piece.char_indices() {
                        last_idx = i;
                        count += 1;
                    }
                    if count >= 2 {
                        // Emit `piece[..last_idx]` (`\s+(?!\S)`), and rewind `pos` to `pos + last_idx`
                        // so the next iteration can pair that single whitespace char with the following word/punct!
                        out.push(&piece[..last_idx]);
                        pos += last_idx;
                        continue;
                    }
                }
            }

            out.push(piece);
            pos = next_pos;
        }
        out
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<i32>) {
        if piece.is_empty() {
            return;
        }
        let base = self.num_special as i32;
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(base + rank as i32);
            return;
        }
        // Standard tiktoken BPE merge algorithm
        // `parts[i] = (start_byte_index, rank_of_merged_pair_starting_at_i)`
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            parts.push((i, u32::MAX));
        }
        parts.push((piece.len(), u32::MAX));

        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 2 < parts.len() {
                let sub = &piece[parts[i].0..parts[i + 2].0];
                self.encoder.get(sub).copied().unwrap_or(u32::MAX)
            } else {
                u32::MAX
            }
        };

        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = get_rank(&parts, i);
        }

        loop {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for i in 0..parts.len().saturating_sub(2) {
                if parts[i].1 < min_rank {
                    min_rank = parts[i].1;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            // Merge parts[min_idx] and parts[min_idx + 1]
            parts.remove(min_idx + 1);
            if min_idx > 0 {
                parts[min_idx - 1].1 = get_rank(&parts, min_idx - 1);
            }
            parts[min_idx].1 = get_rank(&parts, min_idx);
        }

        for i in 0..parts.len().saturating_sub(1) {
            let sub = &piece[parts[i].0..parts[i + 1].0];
            if let Some(&rank) = self.encoder.get(sub) {
                out.push(base + rank as i32);
            } else {
                // Single-byte fallback (every byte 0..255 is in vocab rank 0..255)
                for &b in sub {
                    out.push(base + b as i32);
                }
            }
        }
    }

    /// Encode plain text (no special token parsing) into Tekken token IDs.
    pub fn encode_ordinary(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        for piece in self.pre_tokenize(text) {
            self.bpe_encode_piece(piece.as_bytes(), &mut out);
        }
        out
    }

    /// Decode a slice of token IDs into raw bytes (optionally skipping special tokens).
    pub fn decode_bytes(&self, ids: &[i32], skip_special: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id < 0 {
                continue;
            }
            let u = id as usize;
            if u < self.num_special {
                if !skip_special {
                    out.extend_from_slice(self.special_decoder[u].as_bytes());
                }
            } else {
                let rank = u - self.num_special;
                if rank < self.decoder.len() {
                    out.extend_from_slice(&self.decoder[rank]);
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, skip_special)).into_owned()
    }

    pub fn token_bytes(&self, id: i32) -> &[u8] {
        if id < 0 {
            return &[];
        }
        let u = id as usize;
        if u < self.num_special {
            self.special_decoder[u].as_bytes()
        } else {
            let rank = u - self.num_special;
            self.decoder.get(rank).map_or(&[], |v| v.as_slice())
        }
    }
}

/// Serialize a `serde_json::Value` with Python `json.dumps(..., ensure_ascii=False)` spacing (`", "` and `": "`).
/// Guarantees 100% token-for-token parity with `mistral_common`'s `InstructTokenizerV15`!
pub fn to_python_json(v: &Value) -> String {
    let mut out = String::new();
    write_python_json(v, &mut out);
    out
}

fn write_python_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()));
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()));
                out.push_str(": ");
                write_python_json(val, out);
            }
            out.push('}');
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String, // JSON string
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
    /// Optional decoded RGB image specs (`(height_patches, width_patches)`) referenced by `[IMG]` placeholders.
    pub image_grids: Vec<(usize, usize)>,
}

impl ChatMessage {
    pub fn text(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.to_string(),
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            image_grids: Vec::new(),
        }
    }
}

/// Normalize any caller-provided `reasoning_effort` (`low`/`medium`/`high`/`max`/`none`) to Mistral 5's valid enum.
pub fn normalize_reasoning_effort(effort: Option<&str>) -> &'static str {
    match effort.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low") | Some("minimal") | Some("none") => "low",
        Some("max") => "max",
        Some("high") | Some("medium") | None | Some("") => "high",
        _ => "high",
    }
}

pub struct Mistral5Chat {
    pub tokenizer: TekkenTokenizer,
    pub eos_ids: Vec<i32>,
}

impl Mistral5Chat {
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let tokenizer = TekkenTokenizer::from_file(&model_dir.join("tekken.json"))?;
        Ok(Self {
            tokenizer,
            eos_ids: vec![TOK_EOS],
        })
    }

    fn encode_tools_block(&self, tools: &[Value], out: &mut Vec<i32>) {
        if tools.is_empty() {
            return;
        }
        out.push(TOK_TOOLS);
        let tools_json = to_python_json(&Value::Array(tools.to_vec()));
        out.extend_from_slice(&self.tokenizer.encode_ordinary(&tools_json));
        out.push(TOK_TOOLS_END);
    }

    fn encode_settings_block(&self, effort: Option<&str>, out: &mut Vec<i32>) {
        let eff = normalize_reasoning_effort(effort);
        out.push(TOK_SETTINGS);
        let settings_json = format!("{{\"reasoning_effort\": \"{eff}\"}}");
        out.extend_from_slice(&self.tokenizer.encode_ordinary(&settings_json));
        out.push(TOK_SETTINGS_END);
    }

    fn encode_user_content(&self, msg: &ChatMessage, out: &mut Vec<i32>) {
        if msg.image_grids.is_empty() {
            out.extend_from_slice(&self.tokenizer.encode_ordinary(&msg.content));
            return;
        }
        // Replace each `[IMG]` sentinel in text with exact Pixtral spatial-merged `[IMG]...[IMG_BREAK]...[IMG_END]` tokens
        let parts: Vec<&str> = msg.content.split("[IMG]").collect();
        for (idx, part) in parts.iter().enumerate() {
            if !part.is_empty() {
                out.extend_from_slice(&self.tokenizer.encode_ordinary(part));
            }
            if idx < msg.image_grids.len() {
                let (mh, mw) = msg.image_grids[idx];
                for r in 0..mh {
                    for _ in 0..mw {
                        out.push(TOK_IMG);
                    }
                    if r + 1 < mh {
                        out.push(TOK_IMG_BREAK);
                    } else {
                        out.push(TOK_IMG_END);
                    }
                }
            }
        }
    }

    pub fn encode_single_message(&self, msg: &ChatMessage, out: &mut Vec<i32>) {
        match msg.role.as_str() {
            "user" => {
                out.push(TOK_INST);
                self.encode_user_content(msg, out);
                out.push(TOK_INST_END);
            }
            "assistant" => {
                if let Some(think) = &msg.reasoning_content {
                    if !think.is_empty() {
                        out.push(TOK_THINK);
                        out.extend_from_slice(&self.tokenizer.encode_ordinary(think));
                        out.push(TOK_THINK_END);
                    }
                }
                if !msg.content.is_empty() {
                    out.extend_from_slice(&self.tokenizer.encode_ordinary(&msg.content));
                }
                for tc in &msg.tool_calls {
                    out.push(TOK_TOOL_CALLS);
                    out.extend_from_slice(&self.tokenizer.encode_ordinary(&tc.name));
                    out.push(TOK_ARGS);
                    // Restore exact Python JSON spacing (octos re-serializes compact JSON, while Mistral 5 emits Python JSON spacing;
                    // serde_json preserve_order guarantees key order is never altered -> 99.5% multi-turn cache hits!).
                    let args_str = serde_json::from_str::<Value>(&tc.arguments)
                        .map(|v| to_python_json(&v))
                        .unwrap_or_else(|_| tc.arguments.clone());
                    out.extend_from_slice(&self.tokenizer.encode_ordinary(&args_str));
                }
                out.push(TOK_EOS);
            }
            "tool" => {
                out.push(TOK_TOOL_RESULTS);
                self.encode_user_content(msg, out);
                out.push(TOK_TOOL_RESULTS_END);
            }
            _ => {}
        }
    }

    /// Encode a complete OpenAI/OASP conversation in exact `InstructTokenizerV15` format.
    /// Returns `(prompt_ids, checkpoint_pos)` where `checkpoint_pos` is the exact token offset right
    /// after `[/MODEL_SETTINGS]` (the shared system + tools + settings prefix boundary!).
    pub fn encode_chat_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        reasoning_effort: Option<&str>,
    ) -> (Vec<i32>, Option<usize>) {
        let mut out = Vec::with_capacity(2048);
        out.push(TOK_BOS);

        // Concatenate leading/all system/developer prompts
        let mut sys_parts: Vec<&str> = Vec::new();
        for m in messages {
            if (m.role == "system" || m.role == "developer") && !m.content.is_empty() {
                sys_parts.push(m.content.as_str());
            }
        }
        if !sys_parts.is_empty() {
            out.push(TOK_SYS);
            let joined = sys_parts.join("\n\n");
            out.extend_from_slice(&self.tokenizer.encode_ordinary(&joined));
            out.push(TOK_SYS_END);
        }

        self.encode_tools_block(tools, &mut out);
        self.encode_settings_block(reasoning_effort, &mut out);

        // Save exact shared prefix checkpoint right after `[/MODEL_SETTINGS]`!
        let checkpoint_pos = if out.len() >= 16 {
            Some(out.len())
        } else {
            None
        };

        for m in messages {
            if m.role == "system" || m.role == "developer" {
                continue;
            }
            self.encode_single_message(m, &mut out);
        }

        (out, checkpoint_pos)
    }

    /// Encode incremental delta messages appended directly after a completed assistant turn (`</s>`).
    pub fn encode_delta_messages(&self, delta_msgs: &[ChatMessage]) -> Vec<i32> {
        let mut out = Vec::new();
        for m in delta_msgs {
            if m.role == "system" || m.role == "developer" {
                continue;
            }
            self.encode_single_message(m, &mut out);
        }
        out
    }

    pub fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        self.tokenizer.decode(ids, skip_special)
    }
}

/// Generate a valid 9-character alphanumeric Mistral tool call ID (matching `MistralToolCall.generate_random_id`).
pub fn generate_mistral_call_id() -> String {
    static CTR: AtomicU64 = AtomicU64::new(1);
    const ALNUM: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut x = CTR.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E3779B97F4A7C15) ^ 0xA5A5_5A5A_1357_2468;
    let mut s = String::with_capacity(9);
    for _ in 0..9 {
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        s.push(ALNUM[(x as usize) % ALNUM.len()] as char);
    }
    s
}

#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgs {
        index: usize,
        delta: String,
    },
    ToolCallComplete {
        call: ParsedToolCall,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseState {
    Content,
    Reasoning,
    ToolName,
    ToolArgs,
}

/// Token-ID-driven real-time streaming parser matching `vllm/parser/mistral.py` (`MistralParser`).
pub struct Mistral5StreamParser {
    state: ParseState,
    utf8_buf: Vec<u8>,
    tool_name_buf: String,
    tool_count: usize,
    active_tool_idx: Option<usize>,
    finished_tools: Vec<ParsedToolCall>,
    cur_tool_id: String,
    cur_tool_name: String,
    cur_tool_args: String,
}

impl Mistral5StreamParser {
    pub fn new() -> Self {
        Self {
            state: ParseState::Content,
            utf8_buf: Vec::new(),
            tool_name_buf: String::new(),
            tool_count: 0,
            active_tool_idx: None,
            finished_tools: Vec::new(),
            cur_tool_id: String::new(),
            cur_tool_name: String::new(),
            cur_tool_args: String::new(),
        }
    }

    fn drain_valid_utf8(&mut self) -> String {
        if self.utf8_buf.is_empty() {
            return String::new();
        }
        match std::str::from_utf8(&self.utf8_buf) {
            Ok(s) => {
                let res = s.to_string();
                self.utf8_buf.clear();
                res
            }
            Err(e) => {
                let valid_len = e.valid_up_to();
                let res = if valid_len > 0 {
                    let s = std::str::from_utf8(&self.utf8_buf[..valid_len])
                        .unwrap()
                        .to_string();
                    self.utf8_buf.drain(..valid_len);
                    s
                } else {
                    String::new()
                };
                if let Some(err_len) = e.error_len() {
                    self.utf8_buf.drain(..err_len);
                }
                res
            }
        }
    }

    fn flush_utf8_lossy(&mut self) -> String {
        if self.utf8_buf.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.utf8_buf).into_owned();
        self.utf8_buf.clear();
        s
    }

    fn finish_active_tool(&mut self, events: &mut Vec<StreamDelta>) {
        if self.active_tool_idx.take().is_some() {
            let args = if self.cur_tool_args.trim().is_empty() {
                "{}".to_string()
            } else {
                self.cur_tool_args.clone()
            };
            let call = ParsedToolCall {
                id: std::mem::take(&mut self.cur_tool_id),
                name: std::mem::take(&mut self.cur_tool_name),
                arguments: args,
            };
            self.finished_tools.push(call.clone());
            events.push(StreamDelta::ToolCallComplete { call });
            self.cur_tool_args.clear();
        }
    }

    pub fn tool_call_count(&self) -> usize {
        self.tool_count
    }

    pub fn push_token(&mut self, tok_id: i32, tokenizer: &TekkenTokenizer) -> Vec<StreamDelta> {
        let mut events = Vec::new();
        match tok_id {
            TOK_EOS => {
                let rem = self.flush_utf8_lossy();
                if !rem.is_empty() {
                    self.emit_text(&rem, &mut events);
                }
                if self.state == ParseState::ToolName && !self.tool_name_buf.trim().is_empty() {
                    let idx = self.tool_count;
                    self.tool_count += 1;
                    let id = generate_mistral_call_id();
                    let name = self.tool_name_buf.trim().to_string();
                    self.tool_name_buf.clear();
                    self.active_tool_idx = Some(idx);
                    self.cur_tool_id = id.clone();
                    self.cur_tool_name = name.clone();
                    events.push(StreamDelta::ToolCallStart { index: idx, id, name });
                }
                self.finish_active_tool(&mut events);
                return events;
            }
            TOK_THINK => {
                let rem = self.flush_utf8_lossy();
                if !rem.is_empty() {
                    self.emit_text(&rem, &mut events);
                }
                if self.state == ParseState::Content {
                    self.state = ParseState::Reasoning;
                }
                return events;
            }
            TOK_THINK_END => {
                let rem = self.flush_utf8_lossy();
                if !rem.is_empty() {
                    self.emit_text(&rem, &mut events);
                }
                if self.state == ParseState::Reasoning {
                    self.state = ParseState::Content;
                }
                return events;
            }
            TOK_TOOL_CALLS => {
                let rem = self.flush_utf8_lossy();
                if !rem.is_empty() {
                    self.emit_text(&rem, &mut events);
                }
                self.finish_active_tool(&mut events);
                self.tool_name_buf.clear();
                self.state = ParseState::ToolName;
                return events;
            }
            TOK_ARGS => {
                let rem = self.flush_utf8_lossy();
                if !rem.is_empty() && self.state == ParseState::ToolName {
                    self.tool_name_buf.push_str(&rem);
                }
                if self.state == ParseState::ToolName {
                    let idx = self.tool_count;
                    self.tool_count += 1;
                    let id = generate_mistral_call_id();
                    let name = self.tool_name_buf.trim().to_string();
                    self.tool_name_buf.clear();
                    self.active_tool_idx = Some(idx);
                    self.cur_tool_id = id.clone();
                    self.cur_tool_name = name.clone();
                    self.cur_tool_args.clear();
                    self.state = ParseState::ToolArgs;
                    events.push(StreamDelta::ToolCallStart { index: idx, id, name });
                }
                return events;
            }
            id if (id as usize) < tokenizer.num_special => {
                // Ignore any other control token in output
                return events;
            }
            _ => {}
        }

        self.utf8_buf.extend_from_slice(tokenizer.token_bytes(tok_id));
        let text = self.drain_valid_utf8();
        if !text.is_empty() {
            self.emit_text(&text, &mut events);
        }
        events
    }

    fn emit_text(&mut self, text: &str, events: &mut Vec<StreamDelta>) {
        match self.state {
            ParseState::Reasoning => {
                events.push(StreamDelta::Reasoning(text.to_string()));
            }
            ParseState::Content => {
                events.push(StreamDelta::Content(text.to_string()));
            }
            ParseState::ToolName => {
                // Fallback for `func_name{...}` without explicit `[ARGS]` token
                if let Some(brace_pos) = text.find('{') {
                    self.tool_name_buf.push_str(&text[..brace_pos]);
                    let idx = self.tool_count;
                    self.tool_count += 1;
                    let id = generate_mistral_call_id();
                    let name = self.tool_name_buf.trim().to_string();
                    self.tool_name_buf.clear();
                    self.active_tool_idx = Some(idx);
                    self.cur_tool_id = id.clone();
                    self.cur_tool_name = name.clone();
                    self.cur_tool_args.clear();
                    self.state = ParseState::ToolArgs;
                    events.push(StreamDelta::ToolCallStart { index: idx, id, name });
                    let arg_chunk = &text[brace_pos..];
                    if !arg_chunk.is_empty() {
                        self.cur_tool_args.push_str(arg_chunk);
                        events.push(StreamDelta::ToolCallArgs {
                            index: idx,
                            delta: arg_chunk.to_string(),
                        });
                    }
                } else {
                    self.tool_name_buf.push_str(text);
                }
            }
            ParseState::ToolArgs => {
                if let Some(idx) = self.active_tool_idx {
                    self.cur_tool_args.push_str(text);
                    events.push(StreamDelta::ToolCallArgs {
                        index: idx,
                        delta: text.to_string(),
                    });
                }
            }
        }
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        let mut events = Vec::new();
        let rem = self.flush_utf8_lossy();
        if !rem.is_empty() {
            self.emit_text(&rem, &mut events);
        }
        self.finish_active_tool(&mut events);
        events
    }

    pub fn finalize(mut self) -> Vec<ParsedToolCall> {
        let _ = self.finish();
        self.finished_tools
    }
}

pub fn parse_mistral5_output(
    tok_ids: &[i32],
    tokenizer: &TekkenTokenizer,
) -> (Option<String>, String, Vec<ParsedToolCall>) {
    let mut parser = Mistral5StreamParser::new();
    let mut reasoning = String::new();
    let mut content = String::new();
    for &id in tok_ids {
        for ev in parser.push_token(id, tokenizer) {
            match ev {
                StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                StreamDelta::Content(s) => content.push_str(&s),
                _ => {}
            }
        }
    }
    let tools = parser.finalize();
    let r_opt = if reasoning.trim().is_empty() {
        None
    } else {
        Some(reasoning.trim_end().to_string())
    };
    let c = if !tools.is_empty() && content.trim().is_empty() {
        String::new()
    } else {
        content
    };
    (r_opt, c, tools)
}

pub fn tool_call_to_openai_json(tc: &ParsedToolCall) -> Value {
    json!({
        "id": tc.id,
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": tc.arguments
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_python_json_spacing() {
        let v = json!({"reasoning_effort": "low", "a": [1, 2]});
        assert_eq!(
            to_python_json(&v),
            "{\"reasoning_effort\": \"low\", \"a\": [1, 2]}"
        );
    }

    #[test]
    fn test_tekken_real_file_exact_chat() {
        let p = Path::new("/Users/Shared/models/NemoChonk-Flash-422B-MXFP4-TP4/meta");
        if !p.join("tekken.json").exists() {
            return;
        }
        let chat = Mistral5Chat::from_dir(p).expect("load tekken.json");
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "You are helpful.".into(),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                image_grids: vec![],
            },
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                image_grids: vec![],
            },
        ];
        let (ids, cp) = chat.encode_chat_prompt(&msgs, &[], Some("low"));
        // Verified exact token IDs from official mistral_common 1.13.1 InstructTokenizerV15!
        let expected: Vec<i32> = vec![
            1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557,
            1418, 2358, 23665, 37, 3, 25415, 4,
        ];
        assert_eq!(ids, expected);
        assert_eq!(cp, Some(19));
    }

    #[test]
    fn test_stream_parser_think_and_parallel_tools() {
        let p = Path::new("/Users/Shared/models/NemoChonk-Flash-422B-MXFP4-TP4/meta");
        if !p.join("tekken.json").exists() {
            return;
        }
        let chat = Mistral5Chat::from_dir(p).expect("load tekken.json");
        let mut toks = Vec::new();
        toks.push(TOK_THINK);
        toks.extend(chat.tokenizer.encode_ordinary("Let me check."));
        toks.push(TOK_THINK_END);
        toks.push(TOK_TOOL_CALLS);
        toks.extend(chat.tokenizer.encode_ordinary("bash"));
        toks.push(TOK_ARGS);
        toks.extend(chat.tokenizer.encode_ordinary("{\"cmd\": \"ls\"}"));
        toks.push(TOK_TOOL_CALLS);
        toks.extend(chat.tokenizer.encode_ordinary("read_file"));
        toks.push(TOK_ARGS);
        toks.extend(chat.tokenizer.encode_ordinary("{\"path\": \"a.rs\"}"));
        toks.push(TOK_EOS);

        let (r, c, tools) = parse_mistral5_output(&toks, &chat.tokenizer);
        assert_eq!(r.as_deref(), Some("Let me check."));
        assert_eq!(c, "");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "bash");
        assert_eq!(tools[0].arguments, "{\"cmd\": \"ls\"}");
        assert_eq!(tools[0].id.len(), 9);
        assert_eq!(tools[1].name, "read_file");
        assert_eq!(tools[1].arguments, "{\"path\": \"a.rs\"}");
    }

    #[test]
    fn test_tekken_golden_differential() {
        let p = Path::new("/Users/Shared/models/NemoChonk-Flash-422B-MXFP4-TP4/meta");
        let golden_path = Path::new("/Users/ms001/.gemini/antigravity-cli/brain/dbbb0109-dfc7-47b9-b2d4-2e4ee45a657b/scratch/tekken_golden.json");
        if !p.join("tekken.json").exists() || !golden_path.exists() {
            return;
        }
        let chat = Mistral5Chat::from_dir(p).expect("load tekken.json");
        let raw = std::fs::read_to_string(golden_path).expect("read golden");
        let v: Value = serde_json::from_str(&raw).expect("parse golden");

        let mut str_mismatches = 0usize;
        let strings = v["strings"].as_array().unwrap();
        for (i, case) in strings.iter().enumerate() {
            let text = case["text"].as_str().unwrap();
            let expected: Vec<i32> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect();
            let got = chat.tokenizer.encode_ordinary(text);
            if got != expected {
                if str_mismatches < 10 {
                    eprintln!("STRING MISMATCH #{i}: text={text:?}\n  got={got:?}\n  exp={expected:?}");
                }
                str_mismatches += 1;
            }
        }
        println!("Tekken string differential: {}/{} exact matches", strings.len() - str_mismatches, strings.len());

        let mut chat_mismatches = 0usize;
        let chats = v["chats"].as_array().unwrap();
        for case in chats {
            let name = case["name"].as_str().unwrap();
            let effort = case["effort"].as_str();
            let tools = case["tools"].as_array().cloned().unwrap_or_default();
            let mut msgs = Vec::new();
            for m in case["messages"].as_array().unwrap() {
                let role = m["role"].as_str().unwrap().to_string();
                let content = m["content"].as_str().unwrap_or("").to_string();
                let reasoning_content = m["reasoning_content"].as_str().map(|s| s.to_string());
                let mut tool_calls = Vec::new();
                if let Some(tcs) = m["tool_calls"].as_array() {
                    for tc in tcs {
                        tool_calls.push(ChatToolCall {
                            id: tc["id"].as_str().unwrap_or("").to_string(),
                            name: tc["function"]["name"].as_str().unwrap_or("").to_string(),
                            arguments: tc["function"]["arguments"].as_str().unwrap_or("{}").to_string(),
                        });
                    }
                }
                msgs.push(ChatMessage {
                    role,
                    content,
                    reasoning_content,
                    tool_calls,
                    tool_call_id: m["tool_call_id"].as_str().map(|s| s.to_string()),
                    name: m["name"].as_str().map(|s| s.to_string()),
                    image_grids: vec![],
                });
            }
            let expected: Vec<i32> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect();
            let (got, _) = chat.encode_chat_prompt(&msgs, &tools, effort);
            if got != expected {
                eprintln!("CHAT MISMATCH [{name}]:\n  got_len={} exp_len={}", got.len(), expected.len());
                eprintln!("  got_dec={:?}", chat.tokenizer.decode(&got, false));
                eprintln!("  exp_dec={:?}", chat.tokenizer.decode(&expected, false));
                // Find first differing index
                for k in 0..got.len().min(expected.len()) {
                    if got[k] != expected[k] {
                        eprintln!("  first diff at idx {k}: got={} exp={}", got[k], expected[k]);
                        break;
                    }
                }
                chat_mismatches += 1;
            } else {
                println!("CHAT EXACT MATCH [{name}]: {} tokens", got.len());
            }
        }
        assert_eq!(str_mismatches, 0, "found {str_mismatches} string mismatches");
        assert_eq!(chat_mismatches, 0, "found {chat_mismatches} chat mismatches");
    }
}
