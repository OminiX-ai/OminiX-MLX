//! The serving side's chat handling: mlx-serve's DeepSeek V4.1 chat template (its transcription of the release's
//! encoder, `assets/dsv41_chat_template.jinja`, MIT) rendered with minijinja, the request fields that turn thinking on
//! or off, and the tokenizer.
//!
//! The template was written for jinja.cpp, which drops the newline right after a block tag: minijinja's
//! `trim_blocks` does the same. `tests/fixtures/dsv41_template_cases.json` (mlx-serve's cases, pinned byte-exact
//! against the release's encoder) checks the rendering.

use serde_json::Value;

use crate::vision::IMAGE_TOKEN_STR;

/// The template, with mlx-serve's attribution line first.
pub const TEMPLATE: &str = include_str!("../assets/dsv41_chat_template.jinja");

/// The chat template, ready to render.
pub struct Template {
    env: minijinja::Environment<'static>,
}

/// What a request asks of the template.
#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub messages: Value,
    pub tools: Option<Value>,
    pub thinking: bool,
    /// `reasoning_effort` as the client sent it (low | high | max, or a number); the template's default is high.
    pub effort: Option<Value>,
}

/// A rendered prompt: the whole text, and the part before the assistant's opening (`stable`): what the next request
/// of the same conversation starts with (the next prompt renders this turn's answer after it), where a prefix cache
/// keeps the session.
#[derive(Clone, Debug)]
pub struct Rendered {
    pub text: String,
    pub stable: String,
}

impl Template {
    pub fn new() -> Result<Self, String> {
        let mut env = minijinja::Environment::new();
        env.set_trim_blocks(true);
        // the release's encoder writes JSON as Python's `json.dumps` does (", " and ": ", keys in their order,
        // non-ASCII kept)
        env.add_filter("tojson", |v: minijinja::Value| -> Result<String, minijinja::Error> {
            let j = serde_json::to_value(&v).map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))?;
            let mut out = String::new();
            py_json(&j, &mut out);
            Ok(out)
        });
        env.add_template("chat", TEMPLATE).map_err(|e| format!("the chat template: {e}"))?;
        Ok(Self { env })
    }

    /// The prompt for `messages` (and `tools`); with `add_generation_prompt`, the assistant's opening after it.
    pub fn render_with(&self, messages: &Value, tools: Option<&Value>, thinking: bool, effort: Option<&Value>, add_generation_prompt: bool) -> Result<String, String> {
        let t = self.env.get_template("chat").map_err(|e| e.to_string())?;
        let none = minijinja::Value::from(());
        let ctx = minijinja::context! {
            messages => minijinja::Value::from_serialize(messages),
            tools => tools.filter(|t| !t.is_null()).map(minijinja::Value::from_serialize).unwrap_or_else(|| none.clone()),
            thinking_mode => if thinking { "thinking" } else { "chat" },
            reasoning_effort => effort.filter(|e| !e.is_null()).map(minijinja::Value::from_serialize).unwrap_or(none),
            add_generation_prompt => add_generation_prompt,
        };
        t.render(ctx).map_err(|e| format!("rendering the chat: {e}"))
    }

    /// The whole prompt and its stable part (`Rendered`).
    pub fn render(&self, req: &ChatRequest) -> Result<Rendered, String> {
        let text = self.render_with(&req.messages, req.tools.as_ref(), req.thinking, req.effort.as_ref(), true)?;
        let bare = self.render_with(&req.messages, req.tools.as_ref(), req.thinking, req.effort.as_ref(), false)?;
        // the stable part is the render without the generation prompt when that is a prefix of the whole
        let stable = if text.starts_with(&bare) { bare } else { String::new() };
        Ok(Rendered { text, stable })
    }
}

/// JSON as Python's `json.dumps(v, ensure_ascii=False)` writes it.
pub fn py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push_str(": ");
                py_json(x, out);
            }
            out.push('}');
        }
    }
}

/// A field at the request's top level, else inside vLLM's `chat_template_kwargs` (mlx-serve's `requestField`).
fn field<'a>(root: &'a Value, name: &str) -> Option<&'a Value> {
    root.get(name).or_else(|| root.get("chat_template_kwargs").and_then(|k| k.get(name)))
}

/// Whether a request thinks, and its effort. An explicit signal wins: `thinking_mode` ("thinking" | "chat"),
/// `enable_thinking` or `thinking` (a bool, or Anthropic's `{ "type": "enabled" | "disabled" }`), or
/// `reasoning_effort` ("none" is off, any other word or a number on). With none of them, DeepSeek V4.1 thinks (the
/// endpoint's default: every logged request ran with thinking on).
pub fn thinking_of(root: &Value) -> (bool, Option<Value>) {
    let effort = field(root, "reasoning_effort")
        .or_else(|| root.get("reasoning").and_then(|r| r.get("effort")))
        .filter(|e| !e.is_null())
        .cloned();
    let explicit = if let Some(m) = field(root, "thinking_mode").and_then(|v| v.as_str()) {
        Some(m == "thinking")
    } else if let Some(b) = field(root, "enable_thinking").and_then(|v| v.as_bool()) {
        Some(b)
    } else if let Some(t) = field(root, "thinking") {
        match t {
            Value::Bool(b) => Some(*b),
            Value::Object(o) => o.get("type").and_then(|v| v.as_str()).map(|v| v != "disabled"),
            _ => None,
        }
    } else {
        None
    };
    let from_effort = effort.as_ref().map(|e| e.as_str() != Some("none"));
    let on = match (explicit, from_effort) {
        (Some(a), Some(b)) => a || b,
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => true,
    };
    // "none" reaches no template (thinking is off then); a word the template does not know keeps its default
    let effort = effort.filter(|e| match e.as_str() {
        Some(w) => matches!(w, "low" | "medium" | "high" | "max"),
        None => e.is_number(),
    });
    (on, if on { effort } else { None })
}

/// The tokenizer of the model directory and the token ids the serving loop watches for.
pub struct Tokens {
    pub tok: tokenizers::Tokenizer,
    /// `<｜end▁of▁sentence｜>`: the end of an answer.
    pub eos: i32,
    /// `</think>`: the end of the reasoning (None if the vocabulary has no such token).
    pub think_end: Option<i32>,
    /// The added tokens (longest first) when every one matches as written, else empty (no segment cache): the
    /// tokenizer splits a text at its added tokens before anything else, so the pieces between them encode on their
    /// own exactly as inside the whole text.
    added: Vec<(String, i32)>,
    /// The bytes an added token starts with (a UTF-8 lead byte or ASCII: always a char boundary).
    first: [bool; 256],
    /// `added`'s indices by their first two bytes (one-byte tokens under [b, 0]), longest first: a '<' in code text
    /// then checks only the tokens that could start there.
    by2: std::collections::HashMap<[u8; 2], Vec<usize>>,
    /// The ids of pieces between added tokens, by their text (mlx-serve's SEGMENT_CACHE): a conversation re-sent each
    /// turn re-encodes only its new messages (a 57K-token prompt took two whole encodes a request). Cleared past
    /// `SEGMENT_CACHE_TOKENS`.
    segments: std::sync::Mutex<(std::collections::HashMap<String, std::sync::Arc<Vec<i32>>>, usize)>,
}

/// The most tokens the segment cache holds before it starts again.
const SEGMENT_CACHE_TOKENS: usize = 16_000_000;

impl Tokens {
    pub fn load(model_dir: &str) -> Result<Self, String> {
        let tok = tokenizers::Tokenizer::from_file(format!("{model_dir}/tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
        let eos = tok.token_to_id("<｜end▁of▁sentence｜>").ok_or("no end-of-sentence token")? as i32;
        let think_end = tok.token_to_id("</think>").map(|v| v as i32);
        let mut added: Vec<(String, i32)> = tok.get_added_tokens_decoder().iter().map(|(id, t)| (t.content.clone(), *id as i32)).collect();
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        // the cache only where every added token starts with '<' (an ASCII byte: always a char boundary) and matches
        // as written (no normalisation, not single-word), as DeepSeek's do; `DSV41_TOKCACHE=0` turns it off
        // (a "normalized" added token is matched in the normalized text: the same text where the normalizer does nothing,
        // as DeepSeek's empty sequence)
        let identity = std::fs::read_to_string(format!("{model_dir}/tokenizer.json"))
            .ok()
            .and_then(|j| serde_json::from_str::<Value>(&j).ok())
            .map(|j| match &j["normalizer"] {
                Value::Null => true,
                n => n["type"] == "Sequence" && n["normalizers"].as_array().is_some_and(|a| a.is_empty()),
            })
            .unwrap_or(false);
        let exact = tok.get_added_tokens_decoder().values().all(|t| !t.content.is_empty() && (identity || !t.normalized) && !t.single_word && !t.lstrip && !t.rstrip);
        if !exact || std::env::var("DSV41_TOKCACHE").map(|v| v == "0").unwrap_or(false) {
            added.clear();
        }
        let mut first = [false; 256];
        let mut by2: std::collections::HashMap<[u8; 2], Vec<usize>> = std::collections::HashMap::new();
        for (k, (s, _)) in added.iter().enumerate() {
            let b = s.as_bytes();
            first[b[0] as usize] = true;
            by2.entry([b[0], if b.len() > 1 { b[1] } else { 0 }]).or_default().push(k);
        }
        Ok(Self { tok, eos, think_end, added, first, by2, segments: std::sync::Mutex::new((std::collections::HashMap::new(), 0)) })
    }

    /// `encode`'s ids through the segment cache: added tokens matched where they stand (longest first), the pieces
    /// between them encoded once and kept. `DSV41_TOKCACHE_CHECK=1`: every call compared with the whole encode.
    fn encode_segments(&self, text: &str) -> Result<Vec<i32>, String> {
        let (b, mut out, mut last, mut i) = (text.as_bytes(), Vec::new(), 0usize, 0usize);
        while i < b.len() {
            if self.first[b[i] as usize] {
                // the longest added token that starts here: two-byte candidates, then one-byte ones (both longest first)
                let two = if i + 1 < b.len() { self.by2.get(&[b[i], b[i + 1]]) } else { None };
                let one = self.by2.get(&[b[i], 0]);
                let hit = two.into_iter().chain(one).flat_map(|v| v.iter()).map(|&k| &self.added[k]).find(|(s, _)| b[i..].starts_with(s.as_bytes()));
                if let Some((s, id)) = hit {
                    if i > last {
                        out.extend_from_slice(&self.segment(&text[last..i])?);
                    }
                    out.push(*id);
                    i += s.len();
                    last = i;
                    continue;
                }
            }
            i += 1;
        }
        if last < text.len() {
            out.extend_from_slice(&self.segment(&text[last..])?);
        }
        Ok(out)
    }

    fn segment(&self, piece: &str) -> Result<std::sync::Arc<Vec<i32>>, String> {
        if let Some(v) = self.segments.lock().map_err(|_| "the segment cache")?.0.get(piece).cloned() {
            return Ok(v);
        }
        let e = self.tok.encode(piece, false).map_err(|e| e.to_string())?;
        let v = std::sync::Arc::new(e.get_ids().iter().map(|&v| v as i32).collect::<Vec<i32>>());
        let mut g = self.segments.lock().map_err(|_| "the segment cache")?;
        if g.1 + v.len() > SEGMENT_CACHE_TOKENS {
            g.0.clear();
            g.1 = 0;
        }
        g.1 += v.len();
        g.0.insert(piece.to_string(), v.clone());
        Ok(v)
    }

    /// The ids of `text` (special tokens in the text are matched; nothing is added around it).
    pub fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
        if !self.added.is_empty() {
            let ids = self.encode_segments(text)?;
            static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *CHECK.get_or_init(|| std::env::var("DSV41_TOKCACHE_CHECK").is_ok()) {
                let e = self.tok.encode(text, false).map_err(|e| e.to_string())?;
                let whole: Vec<i32> = e.get_ids().iter().map(|&v| v as i32).collect();
                if whole != ids {
                    return Err(format!("the segment cache's ids differ from the whole encode ({} vs {} tokens)", ids.len(), whole.len()));
                }
            }
            return Ok(ids);
        }
        let e = self.tok.encode(text, false).map_err(|e| e.to_string())?;
        Ok(e.get_ids().iter().map(|&v| v as i32).collect())
    }

    /// The text of `ids` (special tokens dropped, as a client sees them).
    pub fn decode(&self, ids: &[i32]) -> String {
        let v: Vec<u32> = ids.iter().map(|&v| v as u32).collect();
        self.tok.decode(&v, true).unwrap_or_default()
    }
}

/// Text that streams out as tokens arrive: the decoded text of all tokens so far, handed out in the parts not yet
/// handed out, holding back a tail that ends in an unfinished UTF-8 sequence (decoded as U+FFFD) until it completes.
#[derive(Default)]
pub struct Detok {
    ids: Vec<i32>,
    /// Where the decode window starts: the tokens handed out last, kept as context for the boundary.
    prefix: usize,
    /// The tokens before this were handed out.
    read: usize,
}

impl Detok {
    /// The text `id` adds, decoding a window of recent tokens (vLLM's incremental detokenization): the window's text
    /// before `id` against the window with it. It decoded every generated token again for each new one before
    /// (2026-11-29): an answer of n tokens cost O(n^2), and handing out a step's tokens grew to 1.5 ms by the end of
    /// an AgentX run while the GPU waited.
    pub fn push(&mut self, tokens: &Tokens, id: i32) -> String {
        self.ids.push(id);
        let before = tokens.decode(&self.ids[self.prefix..self.read]);
        let now = tokens.decode(&self.ids[self.prefix..]);
        if now.ends_with('\u{FFFD}') || now.len() <= before.len() || !now.is_char_boundary(before.len()) || !now.starts_with(before.as_str()) {
            // a character still incomplete, or a decode that rewrote the window's earlier text: wait for more tokens
            return String::new();
        }
        let out = now[before.len()..].to_string();
        self.prefix = self.read;
        self.read = self.ids.len();
        out
    }

    pub fn ids(&self) -> &[i32] {
        &self.ids
    }
}

/// The split of a thinking answer into its reasoning and its content: everything before `</think>` is reasoning
/// (the prompt already opened `<think>`), everything after is content. Streams by parts.
#[derive(Default)]
pub struct ThinkSplit {
    in_content: bool,
    held: String,
}

pub const THINK_END: &str = "</think>";

impl ThinkSplit {
    pub fn new(thinking: bool) -> Self {
        Self { in_content: !thinking, held: String::new() }
    }

    /// (reasoning, content) parts of `piece`; a possible `</think>` cut across pieces is held back.
    pub fn push(&mut self, piece: &str) -> (String, String) {
        if self.in_content {
            return (String::new(), piece.to_string());
        }
        self.held.push_str(piece);
        if let Some(at) = self.held.find(THINK_END) {
            let reasoning = self.held[..at].to_string();
            let content = self.held[at + THINK_END.len()..].trim_start_matches('\n').to_string();
            self.held.clear();
            self.in_content = true;
            return (reasoning, content);
        }
        // hand out all but a tail that could start `</think>`
        let mut keep = 0;
        for k in (1..THINK_END.len()).rev() {
            if self.held.len() >= k && self.held.is_char_boundary(self.held.len() - k) && THINK_END.starts_with(&self.held[self.held.len() - k..]) {
                keep = k;
                break;
            }
        }
        let cut = self.held.len() - keep;
        let out = self.held[..cut].to_string();
        self.held = self.held[cut..].to_string();
        (out, String::new())
    }

    /// Whether the reasoning has ended (or there was none).
    pub fn in_content(&self) -> bool {
        self.in_content
    }

    /// What is held at the end of the answer.
    pub fn finish(&mut self) -> (String, String) {
        let rest = std::mem::take(&mut self.held);
        if self.in_content {
            (String::new(), rest)
        } else {
            (rest, String::new())
        }
    }
}

/// Extracts an image URL / data URI string from a multipart content item (`image_url`, `input_image`, `image`).
fn extract_image_url(part: &Value) -> Option<String> {
    let ty = part.get("type").and_then(Value::as_str).unwrap_or("");
    if !matches!(ty, "image_url" | "input_image" | "image") {
        return None;
    }
    if let Some(iu) = part.get("image_url") {
        if let Some(s) = iu.as_str() {
            return Some(s.to_string());
        }
        if let Some(s) = iu.get("url").and_then(Value::as_str) {
            return Some(s.to_string());
        }
    }
    if let Some(s) = part.get("url").and_then(Value::as_str) {
        return Some(s.to_string());
    }
    if let Some(s) = part.get("image").and_then(Value::as_str) {
        return Some(s.to_string());
    }
    None
}

/// Extract plain text from a Responses/Chat message `content` field (string or array of content parts),
/// optionally collecting any `image_url` / `input_image` parts and inserting a single `<｜deepseek_image｜>`
/// placeholder token at each image's exact position.
fn extract_content_parts(v: Option<&Value>, mut images: Option<&mut Vec<String>>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(url) = extract_image_url(p) {
                    if let Some(imgs) = images.as_deref_mut() {
                        imgs.push(url);
                        out.push_str(IMAGE_TOKEN_STR);
                    }
                    continue;
                }
                if let Some(t) = p.get("text").and_then(Value::as_str).or_else(|| p.as_str()) {
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

/// Extract plain text from a Responses/Chat message `content` field (string or array of content parts).
fn extract_content_text(v: Option<&Value>) -> String {
    extract_content_parts(v, None)
}

/// Normalize OpenAI Chat Completions `messages` for `dsv41_chat_template.jinja`, preserving multipart
/// `image_url` / `input_image` parts as ordered `(normalized_messages, image_urls)` with one
/// `<｜deepseek_image｜>` placeholder inserted where each image appeared.
pub fn normalize_chat_messages_multimodal(messages: &Value) -> (Value, Vec<String>) {
    let Some(arr) = messages.as_array() else {
        return (messages.clone(), Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    let mut images = Vec::new();
    for item in arr {
        let Some(obj) = item.as_object() else {
            out.push(item.clone());
            continue;
        };
        let mut msg = obj.clone();
        if msg.get("role").and_then(Value::as_str) == Some("developer") {
            msg.insert("role".into(), Value::String("system".into()));
        }
        if let Some(content) = msg.get("content") {
            if content.is_array() || content.is_null() {
                let text = extract_content_parts(Some(content), Some(&mut images));
                msg.insert("content".into(), Value::String(text));
            }
        }
        if let Some(tcs) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for tc in tcs.iter_mut() {
                if let Some(func) = tc.get_mut("function").and_then(Value::as_object_mut) {
                    if let Some(Value::String(s)) = func.get("arguments") {
                        let parsed = serde_json::from_str::<Value>(s)
                            .ok()
                            .filter(Value::is_object)
                            .unwrap_or_else(|| serde_json::json!({}));
                        func.insert("arguments".into(), parsed);
                    }
                }
            }
        }
        out.push(Value::Object(msg));
    }
    (Value::Array(out), images)
}

/// Normalize OpenAI Chat Completions `messages` for `dsv41_chat_template.jinja`:
/// flattens array `content` parts to text, maps `developer` -> `system`, parses JSON-string
/// `tool_calls[*].function.arguments` into JSON objects (required by `| items` in the template),
/// and preserves `reasoning_content` verbatim for DeepSeek interleaved thinking across tool turns.
pub fn normalize_chat_messages(messages: &Value) -> Value {
    let Some(arr) = messages.as_array() else {
        return messages.clone();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            out.push(item.clone());
            continue;
        };
        let mut msg = obj.clone();
        if msg.get("role").and_then(Value::as_str) == Some("developer") {
            msg.insert("role".into(), Value::String("system".into()));
        }
        if let Some(content) = msg.get("content") {
            if content.is_array() || content.is_null() {
                msg.insert("content".into(), Value::String(extract_content_text(Some(content))));
            }
        }
        if let Some(tcs) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for tc in tcs.iter_mut() {
                if let Some(func) = tc.get_mut("function").and_then(Value::as_object_mut) {
                    if let Some(Value::String(s)) = func.get("arguments") {
                        let parsed = serde_json::from_str::<Value>(s)
                            .ok()
                            .filter(Value::is_object)
                            .unwrap_or_else(|| serde_json::json!({}));
                        func.insert("arguments".into(), parsed);
                    }
                }
            }
        }
        out.push(Value::Object(msg));
    }
    Value::Array(out)
}

/// Normalize OpenAI Responses API `input` (string or typed items array) + optional `instructions`
/// into `(messages, image_urls)` for `dsv41_chat_template.jinja`, preserving `input_image` / `image_url`
/// items (both inside multipart message `content` arrays, top-level items, and multimodal `function_call_output`).
pub fn responses_input_to_messages_multimodal(
    input: Option<&Value>,
    instructions: Option<&str>,
) -> Result<(Vec<Value>, Vec<String>), String> {
    let mut out: Vec<Value> = Vec::new();
    let mut images: Vec<String> = Vec::new();
    let mut pending_reasoning: Option<String> = None;

    if let Some(inst) = instructions.filter(|s| !s.is_empty()) {
        out.push(serde_json::json!({"role": "system", "content": inst}));
    }

    let Some(input) = input else {
        return Ok((out, images));
    };

    match input {
        Value::String(s) => {
            out.push(serde_json::json!({"role": "user", "content": s}));
        }
        Value::Array(items) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push(serde_json::json!({"role": "user", "content": s}));
                    continue;
                }
                let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
                match item_type {
                    "input_image" | "image_url" | "image" => {
                        let url = extract_image_url(item)
                            .ok_or_else(|| format!("Responses image item missing image_url: {item}"))?;
                        images.push(url);
                        out.push(serde_json::json!({"role": "user", "content": IMAGE_TOKEN_STR}));
                    }
                    "function_call" => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("call_0");
                        let name = item.get("name").and_then(Value::as_str).unwrap_or("");
                        let args_val = match item.get("arguments") {
                            Some(Value::String(s)) => {
                                serde_json::from_str::<Value>(s).unwrap_or_else(|_| serde_json::json!({}))
                            }
                            Some(Value::Object(m)) => Value::Object(m.clone()),
                            _ => serde_json::json!({}),
                        };
                        let tc = serde_json::json!({
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": args_val,
                            }
                        });
                        let attach_to_last = out
                            .last()
                            .and_then(|m| m.get("role"))
                            .and_then(Value::as_str)
                            == Some("assistant");
                        if attach_to_last {
                            let last = out.last_mut().unwrap();
                            if !last.get("tool_calls").is_some_and(Value::is_array) {
                                last["tool_calls"] = serde_json::json!([]);
                            }
                            last["tool_calls"].as_array_mut().unwrap().push(tc);
                            if let Some(r) = pending_reasoning.take() {
                                if !last.get("reasoning_content").is_some_and(Value::is_string) {
                                    last["reasoning_content"] = Value::String(r);
                                }
                            }
                        } else {
                            let mut msg = serde_json::json!({
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [tc],
                            });
                            if let Some(r) = pending_reasoning.take() {
                                msg["reasoning_content"] = Value::String(r);
                            }
                            out.push(msg);
                        }
                    }
                    "function_call_output" => {
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .unwrap_or("call_0");
                        let content = match item.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(arr @ Value::Array(_)) => extract_content_parts(Some(arr), Some(&mut images)),
                            Some(other) => other.to_string(),
                            None => String::new(),
                        };
                        out.push(serde_json::json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": content,
                        }));
                    }
                    "reasoning" => {
                        let text = extract_content_text(
                            item.get("content").or_else(|| item.get("summary")),
                        );
                        if !text.is_empty() {
                            pending_reasoning = Some(text);
                        }
                    }
                    _ => {
                        let raw_role = item
                            .get("role")
                            .and_then(Value::as_str)
                            .ok_or_else(|| format!("Responses input item missing role/type: {item}"))?;
                        let role = if raw_role == "developer" { "system" } else { raw_role };
                        let content = extract_content_parts(item.get("content"), Some(&mut images));
                        let mut msg = serde_json::json!({"role": role, "content": content});
                        if role == "assistant" {
                            if let Some(r) = item
                                .get("reasoning_content")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                                .or_else(|| pending_reasoning.take())
                            {
                                msg["reasoning_content"] = Value::String(r);
                            }
                            if let Some(tcs) = item.get("tool_calls") {
                                msg["tool_calls"] = tcs.clone();
                            }
                        }
                        if role == "tool" {
                            if let Some(cid) = item.get("tool_call_id").and_then(Value::as_str) {
                                msg["tool_call_id"] = Value::String(cid.to_string());
                            }
                        }
                        out.push(msg);
                    }
                }
            }
        }
        _ => return Err("input must be a string or an array of items".into()),
    }

    Ok((out, images))
}

/// Normalize OpenAI Responses API `input` (string or typed items array) + optional `instructions`
/// into the `messages` array consumed by `dsv41_chat_template.jinja`.
pub fn responses_input_to_messages(
    input: Option<&Value>,
    instructions: Option<&str>,
) -> Result<Vec<Value>, String> {
    Ok(responses_input_to_messages_multimodal(input, instructions)?.0)
}

/// Expands each single `image_token_id` placeholder (`129264`) in `ids` to its exact `counts[k]`
/// grid of `image_token_id` tokens, returning `(expanded_ids, spans)` where `spans[k] = (start_idx, counts[k])`.
///
/// When `counts` is empty, returns `(ids.to_vec(), Vec::new())` unchanged.
pub fn expand_image_tokens(
    ids: &[i32],
    counts: &[usize],
    image_token_id: i32,
) -> Result<(Vec<i32>, Vec<(usize, usize)>), String> {
    if counts.is_empty() {
        return Ok((ids.to_vec(), Vec::new()));
    }
    let extra: usize = counts.iter().map(|&c| c.saturating_sub(1)).sum();
    let mut out = Vec::with_capacity(ids.len() + extra);
    let mut spans = Vec::with_capacity(counts.len());
    let mut img_idx = 0usize;
    for &id in ids {
        if id == image_token_id {
            let Some(&n) = counts.get(img_idx) else {
                return Err(format!(
                    "prompt contains more image placeholders than provided images ({})",
                    counts.len()
                ));
            };
            let start = out.len();
            out.extend(std::iter::repeat(image_token_id).take(n));
            spans.push((start, n));
            img_idx += 1;
        } else {
            out.push(id);
        }
    }
    if img_idx != counts.len() {
        return Err(format!(
            "prompt had {img_idx} image placeholder(s), expected {}",
            counts.len()
        ));
    }
    Ok((out, spans))
}

/// A parsed DeepSeek V4.1 DSML tool invocation emitted in assistant output.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Value,
}

/// Incremental DSML tool-call splitter for streaming completions.
///
/// Buffers only potential `<｜DSML｜calls>` / `</｜DSML｜calls>` tag prefixes and trailing
/// whitespace so DSML markup and pre-tag spacing never leak into SSE content deltas, while
/// returning the exact same clean text and parsed tool calls as [`parse_dsml_tool_calls`].
#[derive(Default)]
pub struct DsmlStream {
    text: String,
    committed: usize,
    tag: String,
    trim_end: bool,
    block: Option<String>,
    calls: Vec<ParsedToolCall>,
}

impl DsmlStream {
    /// Feed the next decoded text delta and return the newly committed non-DSML slice
    /// safe to stream immediately to the client.
    pub fn push(&mut self, piece: &str) -> &str {
        let start = self.committed;
        for part in piece.split_inclusive(['<', '>']) {
            if let Some(before) = part.strip_suffix('<') {
                if !self.tag.is_empty() {
                    self.resolve_tag();
                }
                self.literal(before);
                self.tag.push('<');
            } else if self.tag.is_empty() {
                self.literal(part);
            } else {
                self.tag.push_str(part);
                let marker = if self.block.is_some() { "</｜DSML｜" } else { "<｜DSML｜" };
                // Don't wait for '>' on ordinary prose such as "x < y".
                if !(marker.starts_with(&self.tag) || self.tag.starts_with(marker)) || part.ends_with('>') {
                    self.resolve_tag();
                }
            }
        }
        &self.text[start..self.committed]
    }

    /// Finalize the stream at EOS, returning `(unemitted_tail, full_clean_text, parsed_tool_calls)`.
    pub fn finish(mut self) -> (String, String, Vec<ParsedToolCall>) {
        let start = self.committed;
        self.resolve_tag();
        if let Some(block) = self.block {
            parse_dsml_invokes(&block, &mut self.calls);
        }
        if self.trim_end {
            self.text.truncate(self.committed);
        }
        let tail = self.text[start..].to_string();
        (tail, self.text, self.calls)
    }

    fn resolve_tag(&mut self) {
        let mut tag = std::mem::take(&mut self.tag);
        if let Some(block) = &self.block {
            if find_dsml_close_tag(&tag, "calls").is_some() {
                parse_dsml_invokes(block, &mut self.calls);
                self.block = None;
            } else {
                self.literal(&tag);
            }
        } else if find_dsml_tag(&tag, "calls").is_some() {
            self.block = Some(String::new());
            self.trim_end = true;
            if self.committed == 0 {
                self.text.clear();
            }
        } else {
            self.literal(&tag);
        }
        tag.clear();
        self.tag = tag;
    }

    fn literal(&mut self, s: &str) {
        if let Some(block) = &mut self.block {
            block.push_str(s);
            return;
        }
        let s = if self.trim_end && self.committed == 0 {
            s.trim_start()
        } else {
            s
        };
        let trimmed_len = s.trim_end().len();
        if trimmed_len > 0 {
            self.committed = self.text.len() + trimmed_len;
        }
        self.text.push_str(s);
    }
}

/// Extract `<｜DSML｜calls>...</｜DSML｜calls>` blocks from model output, returning
/// `(remaining_text, parsed_tool_calls)`. Tolerates optional space after `｜DSML｜`.
pub fn parse_dsml_tool_calls(content: &str) -> (String, Vec<ParsedToolCall>) {
    let mut stream = DsmlStream::default();
    stream.push(content);
    let (_, text, calls) = stream.finish();
    (text, calls)
}

fn find_dsml_tag(s: &str, name: &str) -> Option<(usize, usize)> {
    let mut off = 0;
    while let Some(idx) = s[off..].find("<｜DSML｜") {
        let start = off + idx;
        let after = &s[start + "<｜DSML｜".len()..];
        let trimmed = after.trim_start_matches(' ');
        if let Some(after_name) = trimmed.strip_prefix(name) {
            if after_name.starts_with('>') || after_name.starts_with(' ') {
                if let Some(gt) = after_name.find('>') {
                    let end = s.len() - after_name.len() + gt + 1;
                    return Some((start, end));
                }
            }
        }
        off = start + "<｜DSML｜".len();
    }
    None
}

fn find_dsml_close_tag(s: &str, name: &str) -> Option<(usize, usize)> {
    let mut off = 0;
    while let Some(idx) = s[off..].find("</｜DSML｜") {
        let start = off + idx;
        let after = &s[start + "</｜DSML｜".len()..];
        let trimmed = after.trim_start_matches(' ');
        if let Some(after_name) = trimmed.strip_prefix(name) {
            if let Some(gt) = after_name.find('>') {
                let end = s.len() - after_name.len() + gt + 1;
                return Some((start, end));
            }
        }
        off = start + "</｜DSML｜".len();
    }
    None
}

fn extract_attr<'a>(tag: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("{key}=\"");
    let pos = tag.find(&pat)? + pat.len();
    let end = tag[pos..].find('"')? + pos;
    Some(&tag[pos..end])
}

fn parse_dsml_invokes(block: &str, out: &mut Vec<ParsedToolCall>) {
    let mut rest = block;
    while let Some((open_s, open_e)) = find_dsml_tag(rest, "invoke") {
        let tag = &rest[open_s..open_e];
        let name = extract_attr(tag, "name").unwrap_or("").to_string();
        let body_start = &rest[open_e..];
        let (body, next_rest) = match find_dsml_close_tag(body_start, "invoke") {
            Some((cs, ce)) => (&body_start[..cs], &body_start[ce..]),
            None => (body_start, ""),
        };
        let mut args = serde_json::Map::new();
        let mut p_rest = body;
        while let Some((ps, pe)) = find_dsml_tag(p_rest, "parameter") {
            let ptag = &p_rest[ps..pe];
            let pname = extract_attr(ptag, "name").unwrap_or("").to_string();
            let is_str = extract_attr(ptag, "string") == Some("true");
            let pbody_start = &p_rest[pe..];
            let (pval_raw, p_next) = match find_dsml_close_tag(pbody_start, "parameter") {
                Some((cs, ce)) => (&pbody_start[..cs], &pbody_start[ce..]),
                None => (pbody_start, ""),
            };
            if !pname.is_empty() {
                let val = if is_str {
                    Value::String(pval_raw.to_string())
                } else {
                    serde_json::from_str::<Value>(pval_raw.trim())
                        .unwrap_or_else(|_| Value::String(pval_raw.to_string()))
                };
                args.insert(pname, val);
            }
            p_rest = p_next;
        }
        if !name.is_empty() {
            out.push(ParsedToolCall {
                name,
                arguments: Value::Object(args),
            });
        }
        rest = next_rest;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The segment cache against the whole encode on the model's own tokenizer (skipped where the model directory is
    /// absent): a long multi-turn conversation in the server's template, encoded cold and warm, and its stable part.
    /// The windowed `Detok` against the whole decode, token by token over a long varied text (code, CJK, emoji, an
    /// added token), and its cost staying flat.
    #[test]
    fn detok_equals_whole_decode() {
        let Ok(dir) = std::env::var("DSV41_TEST_MODEL_DIR") else {
            return;
        };
        let tokens = Tokens::load(&dir).unwrap();
        let words = ["def", "return", "数据", "émoji 🙂", "\n", "{", "}", "  x<y", "</think>", "Ünïcödé", "→", "<｜end▁of▁sentence｜>", "a\tb"];
        let mut text = String::new();
        for i in 0..3000 {
            text.push_str(words[(i * 7) % words.len()]);
            text.push(if i % 5 == 0 { '\n' } else { ' ' });
        }
        let ids = tokens.encode(&text).unwrap();
        let mut d = Detok::default();
        let t0 = std::time::Instant::now();
        let streamed: String = ids.iter().map(|&id| d.push(&tokens, id)).collect();
        let took = t0.elapsed();
        assert_eq!(streamed, tokens.decode(&ids), "the streamed text differs from the whole decode");
        eprintln!("detok: {} tokens streamed in {:.1} ms", ids.len(), took.as_secs_f64() * 1e3);
    }

    #[test]
    fn segment_cache_equals_whole_encode() {
        let Ok(dir) = std::env::var("DSV41_TEST_MODEL_DIR") else {
            return;
        };
        let tokens = Tokens::load(&dir).unwrap();
        assert!(!tokens.added.is_empty(), "the segment cache is off for this tokenizer");
        let words = ["def", "return", "import", "class", "self", "value", "the", "of", "<", ">", "</", "<|", "x<y", "数据", "émoji 🙂", "\n", "{", "}"];
        let mut code = String::new();
        for i in 0..6000 {
            code.push_str(&format!("    {} {} {} # {}\n", words[i % words.len()], words[(i * 7) % words.len()], words[(i * 13) % words.len()], i * 31 % 99991));
        }
        let t = Template::new().unwrap();
        let msgs = serde_json::json!([
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": format!("Keep this code in mind.\n{code}")},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "Now explain the <tag> and </tag> markers, and <｜not a token｜> text."}
        ]);
        for thinking in [false, true] {
            let r = t.render(&ChatRequest { messages: msgs.clone(), tools: None, thinking, effort: None }).unwrap();
            for text in [&r.text, &r.stable] {
                let whole: Vec<i32> = tokens.tok.encode(text.as_str(), false).unwrap().get_ids().iter().map(|&v| v as i32).collect();
                let t0 = std::time::Instant::now();
                let cold = tokens.encode_segments(text).unwrap();
                let t1 = t0.elapsed();
                let t2 = std::time::Instant::now();
                let warm = tokens.encode_segments(text).unwrap();
                let t3 = t2.elapsed();
                assert_eq!(cold, whole, "segment ids differ from the whole encode (thinking {thinking})");
                assert_eq!(warm, whole);
                eprintln!("segment cache: {} tokens, cold {:.1} ms, warm {:.2} ms", whole.len(), t1.as_secs_f64() * 1e3, t3.as_secs_f64() * 1e3);
            }
        }
    }

    #[test]
    fn renders_mlx_serve_cases_byte_exact() {
        let cases: Vec<Value> = serde_json::from_str(include_str!("../tests/fixtures/dsv41_template_cases.json")).unwrap();
        let t = Template::new().unwrap();
        let mut bad = Vec::new();
        for c in &cases {
            let thinking = c["thinking_mode"].as_str() == Some("thinking");
            let got = t.render_with(&c["messages"], c.get("tools"), thinking, c.get("reasoning_effort"), true).unwrap();
            let want = c["expected"].as_str().unwrap();
            if got != want {
                let at = got.char_indices().zip(want.char_indices()).find(|((_, a), (_, b))| a != b).map(|((i, _), _)| i).unwrap_or(got.len().min(want.len()));
                let lo = got[..at].char_indices().rev().nth(60).map(|(i, _)| i).unwrap_or(0);
                let end = |s: &str| s[at..].char_indices().nth(80).map(|(i, _)| at + i).unwrap_or(s.len());
                bad.push(format!("{} (at byte {at}, lengths {} vs {}):\n got {:?}\nwant {:?}", c["label"], got.len(), want.len(), &got[lo..end(&got)], &want[lo..end(want)]));
            }
        }
        assert!(bad.is_empty(), "{} of {} cases differ:\n{}", bad.len(), cases.len(), bad.join("\n"));
    }

    #[test]
    fn thinking_fields() {
        let j = |s: &str| serde_json::from_str::<Value>(s).unwrap();
        assert!(thinking_of(&j(r#"{}"#)).0);
        assert!(!thinking_of(&j(r#"{"chat_template_kwargs": {"thinking_mode": "chat"}}"#)).0);
        assert!(!thinking_of(&j(r#"{"enable_thinking": false}"#)).0);
        assert!(!thinking_of(&j(r#"{"thinking": {"type": "disabled"}}"#)).0);
        assert!(!thinking_of(&j(r#"{"reasoning_effort": "none"}"#)).0);
        assert_eq!(thinking_of(&j(r#"{"reasoning_effort": "max"}"#)).1, Some(j(r#""max""#)));
        assert!(!thinking_of(&j(r#"{"reasoning": {"effort": "none"}}"#)).0);
        assert_eq!(thinking_of(&j(r#"{"reasoning": {"effort": "max"}}"#)).1, Some(j(r#""max""#)));
    }

    #[test]
    fn responses_input_and_dsml_tool_calls_round_trip() {
        let input = serde_json::json!([
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": [{"type": "input_text", "text": "Read Cargo.toml"}]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file", "arguments": "{\"path\":\"Cargo.toml\",\"limit\":20}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "[package]\nname = \"demo\""}
        ]);
        let msgs = responses_input_to_messages(Some(&input), None).unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["content"], "Read Cargo.toml");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["tool_calls"][0]["function"]["name"], "read_file");
        assert_eq!(msgs[2]["tool_calls"][0]["function"]["arguments"]["limit"], 20);
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "call_1");

        // Ensure converted messages render cleanly through dsv41_chat_template.jinja
        let t = Template::new().unwrap();
        let rendered = t.render(&ChatRequest {
            messages: Value::Array(msgs),
            tools: Some(serde_json::json!([{"type": "function", "name": "read_file", "description": "Read a file", "parameters": {"type": "object"}}])),
            thinking: true,
            effort: Some(serde_json::json!("high")),
        }).unwrap();
        assert!(rendered.text.contains("<｜DSML｜ invoke name=\"read_file\">"));
        assert!(rendered.text.contains("<tool_result>[package]\nname = \"demo\"</tool_result>"));

        let model_out = "Checking file.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">src/main.rs</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"limit\" string=\"false\">42</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (text, calls) = parse_dsml_tool_calls(model_out);
        assert_eq!(text, "Checking file.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "src/main.rs");
        assert_eq!(calls[0].arguments["limit"], 42);
    }

    #[test]
    fn chat_messages_normalize_string_tool_args_and_preserve_reasoning() {
        let raw = serde_json::json!([
            {"role": "developer", "content": [{"type": "text", "text": "You are a coder."}]},
            {"role": "user", "content": [{"type": "text", "text": "List /app"}]},
            {
                "role": "assistant",
                "content": null,
                "reasoning_content": "Let me inspect /app first.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "exec_command", "arguments": "{\"cmd\":\"ls -la /app\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "main.py"}
        ]);
        let norm = normalize_chat_messages(&raw);
        let t = Template::new().unwrap();
        let rendered = t.render(&ChatRequest {
            messages: norm,
            tools: Some(serde_json::json!([{"type": "function", "function": {"name": "exec_command", "description": "Run cmd", "parameters": {"type": "object"}}}])),
            thinking: true,
            effort: Some(serde_json::json!("low")),
        }).unwrap();
        assert!(rendered.text.contains("Let me inspect /app first.</think>"));
        assert!(rendered.text.contains("<｜DSML｜ invoke name=\"exec_command\">"));
        assert!(rendered.text.contains("ls -la /app"));
        assert!(rendered.text.contains("<tool_result>main.py</tool_result>"));
    }

    #[test]
    fn think_split_across_pieces() {
        let mut s = ThinkSplit::new(true);
        let mut r = String::new();
        let mut c = String::new();
        for p in ["We need", " to think.</th", "ink>\n\nThe answer", " is 4."] {
            let (a, b) = s.push(p);
            r += &a;
            c += &b;
        }
        let (a, b) = s.finish();
        r += &a;
        c += &b;
        assert_eq!(r, "We need to think.");
        assert_eq!(c, "The answer is 4.");
    }

    #[test]
    fn dsml_stream_commits_prose_without_exposing_a_split_tag() {
        let mut s = DsmlStream::default();
        for (delta, visible) in [
            ("开头 🐳 \n", "开头 🐳"),
            ("<", ""),
            ("｜DS", ""),
            ("ML｜ calls>\n<｜DSML｜ invoke name=\"read\">", ""),
            ("</｜DSML｜ invoke>\n</", ""),
            ("｜DSML｜ calls>继续\t", " \n继续"),
            ("x <", "\tx"),
            (" y  ", " < y"),
        ] {
            assert_eq!(s.push(delta), visible, "delta {delta:?}");
        }
        let (tail, text, calls) = s.finish();
        assert!(tail.is_empty());
        assert_eq!(text, "开头 🐳 \n继续\tx < y");
        assert_eq!(calls, [ParsedToolCall { name: "read".into(), arguments: serde_json::json!({}) }]);
    }

    #[test]
    fn dsml_stream_flushes_only_the_pending_literal_tail() {
        for (prefix, pending) in [
            ("", ""), ("", " \t\n"), ("  原文🙂", "\n  "), ("a", " <"), ("x", "<｜DSML｜ cal"),
        ] {
            let mut s = DsmlStream::default();
            assert_eq!(s.push(&format!("{prefix}{pending}")), prefix);
            assert_eq!(s.push(""), "");
            let (tail, text, calls) = s.finish();
            assert_eq!(tail, pending);
            assert_eq!(text, format!("{prefix}{pending}"));
            assert!(calls.is_empty());
        }
    }

    // Every pair of character boundaries, including empty chunks, plus one character
    // per delta. Compare each emitted prefix and the final result to a fixed oracle.
    fn check_dsml_splits(raw: &str, expected: &str, calls: &[ParsedToolCall]) {
        assert_eq!(parse_dsml_tool_calls(raw), (expected.to_string(), calls.to_vec()));
        let check = |chunks: &[&str]| {
            let mut s = DsmlStream::default();
            let mut sent = String::new();
            for chunk in chunks {
                sent.push_str(s.push(chunk));
                assert!(expected.starts_with(&sent), "premature delta {sent:?} for {chunks:?}");
            }
            let (tail, text, parsed) = s.finish();
            sent.push_str(&tail);
            assert_eq!(sent, expected, "chunks {chunks:?}");
            assert_eq!(text, expected, "chunks {chunks:?}");
            assert_eq!(parsed, calls, "chunks {chunks:?}");
        };
        let cuts: Vec<_> = raw.char_indices().map(|(i, _)| i).chain([raw.len()]).collect();
        check(&cuts.windows(2).map(|w| &raw[w[0]..w[1]]).collect::<Vec<_>>());
        for (i, &a) in cuts.iter().enumerate() {
            for &b in &cuts[i..] {
                check(&[&raw[..a], &raw[a..b], &raw[b..]]);
            }
        }
    }

    #[test]
    fn dsml_stream_preserves_non_calls_at_every_split() {
        for raw in ["", " \t", "  x < y && y > 0\n", "🙂<<｜DSML｜ calls_extra>  ", "<｜DSML｜ cal", "<p>世界</p>"] {
            check_dsml_splits(raw, raw, &[]);
        }
        check_dsml_splits("\u{3000}<｜DSML｜calls></｜DSML｜calls>\n 正文 \t", "正文", &[]);
    }

    #[test]
    fn dsml_stream_handles_multiple_blocks_and_typed_arguments_at_every_split() {
        let raw = concat!(
            "前<｜DSML｜calls><｜DSML｜invoke name=\"a\">",
            "<｜DSML｜parameter name=\"s\" string=\"true\">007 < 中</｜DSML｜parameter>",
            "</｜DSML｜invoke></｜DSML｜calls>中",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"b\">",
            "<｜DSML｜ parameter name=\"v\">[1,true]</｜DSML｜ parameter>",
            "</｜DSML｜ invoke></｜DSML｜ calls>后 \n"
        );
        let calls = [
            ParsedToolCall { name: "a".into(), arguments: serde_json::json!({"s": "007 < 中"}) },
            ParsedToolCall { name: "b".into(), arguments: serde_json::json!({"v": [1, true]}) },
        ];
        check_dsml_splits(raw, "前中后", &calls);
    }

    #[test]
    fn dsml_stream_parses_an_unclosed_block_once_at_eof() {
        let raw = " \n<｜DSML｜ calls><｜DSML｜ invoke name=\"a\"></｜DSML｜ invoke><｜DSML｜invoke name=\"b\">";
        let calls = [
            ParsedToolCall { name: "a".into(), arguments: serde_json::json!({}) },
            ParsedToolCall { name: "b".into(), arguments: serde_json::json!({}) },
        ];
        check_dsml_splits(raw, "", &calls);
    }

    #[test]
    fn dsml_stream_matches_whole_parse_across_arbitrary_token_splits() {
        let cases = [
            // 1. Text + whitespace + spaced DSML calls
            (
                "Checking file.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">src/main.rs</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"limit\" string=\"false\">42</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                "Checking file.",
                1usize,
            ),
            // 2. Leading whitespace + tool call only (no visible text)
            (
                "\n\n  <｜DSML｜calls><｜DSML｜invoke name=\"ls\"><｜DSML｜parameter name=\"dir\" string=\"true\">.</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜calls>\n",
                "",
                1usize,
            ),
            // 3. False-alarm angle brackets + double `<` before real DSML block
            (
                "if a < b && c > d and <<｜DSML｜calls><｜DSML｜invoke name=\"ping\"></｜DSML｜invoke></｜DSML｜calls>",
                "if a < b && c > d and <",
                1usize,
            ),
            // 4. Unclosed DSML calls block at EOS
            (
                "Working...\n<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"x\" string=\"false\">true</｜DSML｜ parameter></｜DSML｜ invoke>",
                "Working...",
                1usize,
            ),
            // 5. Plain text with `<` and trailing spaces (no DSML -> untouched)
            (
                "  value < 10 and <｜not_dsml｜> ok  ",
                "  value < 10 and <｜not_dsml｜> ok  ",
                0usize,
            ),
            // 6. Incomplete tag prefix at EOS flushed cleanly as literal
            (
                "prefix <｜DS",
                "prefix <｜DS",
                0usize,
            ),
            // 7. Tool call followed by trailing text after close tag
            (
                "\n<｜DSML｜calls><｜DSML｜invoke name=\"f\"></｜DSML｜invoke></｜DSML｜calls>\n\nAfter.",
                "After.",
                1usize,
            ),
        ];

        for (input, want_text, want_calls) in cases {
            let (whole_text, whole_calls) = parse_dsml_tool_calls(input);
            assert_eq!(whole_text, want_text, "whole parse mismatch on {input:?}");
            assert_eq!(whole_calls.len(), want_calls);

            // Stream 1 char at a time AND 3 chars at a time to stress every UTF-8 / tag boundary.
            for step in [1usize, 3, 7] {
                let chars: Vec<char> = input.chars().collect();
                let mut stream = DsmlStream::default();
                let mut emitted = String::new();
                for chunk in chars.chunks(step) {
                    let s: String = chunk.iter().collect();
                    let delta = stream.push(&s);
                    assert!(
                        !delta.contains("｜DSML｜"),
                        "DSML leaked into SSE delta {delta:?} (step={step}, input={input:?})"
                    );
                    emitted.push_str(delta);
                }
                let (tail, full, calls) = stream.finish();
                emitted.push_str(&tail);
                assert_eq!(emitted, want_text, "streamed text mismatch (step={step}) on {input:?}");
                assert_eq!(full, whole_text, "full text mismatch (step={step}) on {input:?}");
                assert_eq!(calls, whole_calls, "calls mismatch (step={step}) on {input:?}");
            }
        }
    }

    #[test]
    fn multimodal_chat_and_responses_parsing_and_token_expansion() {
        use crate::vision::{IMAGE_TOKEN_ID, IMAGE_TOKEN_STR};

        // 1. OpenAI /v1/chat/completions multipart content with image_url object, bare string, and text
        let chat_msgs = serde_json::json!([
            {"role": "developer", "content": "Be exact."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare "},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"}},
                    {"type": "text", "text": " with "},
                    {"type": "input_image", "image_url": "data:image/jpeg;base64,BBBB"}
                ]
            }
        ]);
        let (norm, urls) = normalize_chat_messages_multimodal(&chat_msgs);
        assert_eq!(urls, vec!["data:image/png;base64,AAAA", "data:image/jpeg;base64,BBBB"]);
        assert_eq!(norm[0]["role"], "system");
        assert_eq!(
            norm[1]["content"].as_str().unwrap(),
            format!("Compare {IMAGE_TOKEN_STR} with {IMAGE_TOKEN_STR}")
        );

        // Template rendering preserves both placeholders inside stable prefix
        let tpl = Template::new().unwrap();
        let rendered = tpl
            .render(&ChatRequest { messages: norm, tools: None, thinking: true, effort: None })
            .unwrap();
        assert_eq!(rendered.text.matches(IMAGE_TOKEN_STR).count(), 2);
        assert_eq!(rendered.stable.matches(IMAGE_TOKEN_STR).count(), 2);

        // 2. OpenAI /v1/responses multipart input_text + input_image + top-level input_image + multimodal tool output
        let resp_input = serde_json::json!([
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Look at this screen:"},
                    {"type": "input_image", "image_url": "data:image/png;base64,CCCC"}
                ]
            },
            {"type": "input_image", "image_url": {"url": "data:image/png;base64,DDDD"}},
            {
                "type": "function_call_output",
                "call_id": "call_shot",
                "output": [
                    {"type": "input_text", "text": "Screenshot captured: "},
                    {"type": "input_image", "image_url": "data:image/png;base64,EEEE"}
                ]
            }
        ]);
        let (resp_msgs, resp_urls) = responses_input_to_messages_multimodal(Some(&resp_input), Some("Vision agent.")).unwrap();
        assert_eq!(resp_urls, vec![
            "data:image/png;base64,CCCC",
            "data:image/png;base64,DDDD",
            "data:image/png;base64,EEEE",
        ]);
        assert_eq!(resp_msgs.len(), 4); // system + user + user + tool
        assert_eq!(resp_msgs[1]["content"], format!("Look at this screen:{IMAGE_TOKEN_STR}"));
        assert_eq!(resp_msgs[2]["content"], IMAGE_TOKEN_STR);
        assert_eq!(resp_msgs[3]["role"], "tool");
        assert_eq!(resp_msgs[3]["content"], format!("Screenshot captured: {IMAGE_TOKEN_STR}"));

        // 3. Token expansion expands each single IMAGE_TOKEN_ID placeholder to its exact grid size
        let raw_ids = vec![10, 20, IMAGE_TOKEN_ID, 30, IMAGE_TOKEN_ID, 40];
        let (expanded, spans) = expand_image_tokens(&raw_ids, &[184, 96], IMAGE_TOKEN_ID).unwrap();
        assert_eq!(expanded.len(), 4 + 184 + 96);
        assert_eq!(spans, vec![(2, 184), (187, 96)]);
        assert_eq!(&expanded[0..2], &[10, 20]);
        assert!(expanded[2..186].iter().all(|&id| id == IMAGE_TOKEN_ID));
        assert_eq!(expanded[186], 30);
        assert!(expanded[187..283].iter().all(|&id| id == IMAGE_TOKEN_ID));
        assert_eq!(expanded[283], 40);

        // Mismatched placeholder count fails cleanly
        assert!(expand_image_tokens(&raw_ids, &[184], IMAGE_TOKEN_ID).is_err());
        assert!(expand_image_tokens(&raw_ids, &[184, 96, 10], IMAGE_TOKEN_ID).is_err());

        // Real tokenizer check when model directory is accessible
        let model_dir = std::env::var("DSV41_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "/Users/Shared/models/DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp".to_string());
        if std::path::Path::new(&model_dir).join("tokenizer.json").exists() {
            let tok = Tokens::load(&model_dir).unwrap();
            let enc_ids = tok.encode(&rendered.text).unwrap();
            assert_eq!(
                enc_ids.iter().filter(|&&id| id == IMAGE_TOKEN_ID).count(),
                2,
                "tokenizer must map <｜deepseek_image｜> to IMAGE_TOKEN_ID=129264"
            );
        }
    }
}
