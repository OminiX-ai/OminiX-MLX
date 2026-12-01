//! The serving side's chat handling: mlx-serve's DeepSeek V4.1 chat template (its transcription of the release's
//! encoder, `assets/dsv41_chat_template.jinja`, MIT) rendered with minijinja, the request fields that turn thinking on
//! or off, and the tokenizer.
//!
//! The template was written for jinja.cpp, which drops the newline right after a block tag: minijinja's
//! `trim_blocks` does the same. `tests/fixtures/dsv41_template_cases.json` (mlx-serve's cases, pinned byte-exact
//! against the release's encoder) checks the rendering.

use serde_json::Value;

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
    let effort = field(root, "reasoning_effort").filter(|e| !e.is_null()).cloned();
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
}
