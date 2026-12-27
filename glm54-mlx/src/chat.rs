//! Official GLM-5.4 tokenizer (`tokenizer.json`), exact pure-Rust `chat_template.jinja` renderer
//! (tools, `reasoning_effort`, `<think>`, `<tool_call>`, `<|observation|>`, native multimodal
//! `<|begin_of_image|><|image|><|end_of_image|>`), and batch/streaming parser.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokenizers::Tokenizer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(Value::String(content.into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    /// Compact JSON object string for OpenAI `function.arguments`.
    pub arguments: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParsedAssistantOutput {
    pub reasoning_content: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Extract visible text from string, OpenAI content-part array, or null (matching `chat_template.jinja`).
pub fn visible_text(content: Option<&Value>) -> String {
    let Some(v) = content else {
        return String::new();
    };
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                match item {
                    Value::String(s) => out.push_str(s),
                    Value::Object(map) => {
                        let ty = map.get("type").and_then(|x| x.as_str()).unwrap_or("");
                        if matches!(ty, "text" | "input_text" | "output_text") {
                            if let Some(t) = map.get("text").and_then(|x| x.as_str()) {
                                out.push_str(t);
                            }
                        } else if matches!(ty, "image" | "image_url" | "input_image") {
                            out.push_str("<|begin_of_image|><|image|><|end_of_image|>");
                        } else if matches!(ty, "video" | "video_url") {
                            out.push_str("<|begin_of_video|><|video|><|end_of_video|>");
                        } else if matches!(ty, "audio" | "audio_url" | "input_audio") {
                            out.push_str("<|begin_of_audio|><|audio|><|end_of_audio|>");
                        }
                    }
                    _ => {}
                }
            }
            out
        }
        other => other.to_string(),
    }
}

/// Format a tool definition matching `chat_template.jinja`'s `tool_to_json(tool)` macro
/// (strips `defer_loading` and `strict`, preserves insertion order with `": "` and `", "`).
fn tool_to_json(raw_tool: &Value) -> String {
    let tool = raw_tool.get("function").unwrap_or(raw_tool);
    let Some(obj) = tool.as_object() else {
        return serde_json::to_string(tool).unwrap_or_default();
    };
    let mut parts = Vec::new();
    for (k, v) in obj {
        if k == "defer_loading" || k == "strict" {
            continue;
        }
        let key_json = serde_json::to_string(k).unwrap_or_default();
        let val_json = serde_json::to_string(v).unwrap_or_default();
        parts.push(format!("{key_json}: {val_json}"));
    }
    format!("{{{}}}", parts.join(", "))
}

fn id_of_value(obj: &Value) -> String {
    obj.get("tool_call_id")
        .and_then(|v| v.as_str())
        .or_else(|| obj.get("id").and_then(|v| v.as_str()))
        .unwrap_or("")
        .to_string()
}

fn id_of_msg(m: &ChatMessage) -> String {
    m.tool_call_id.clone().unwrap_or_default()
}

/// Pure-Rust implementation of official `zai-org/GLM-5.3` `chat_template.jinja`.
pub fn render_glm54_prompt(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    reasoning_effort: Option<&str>,
    clear_thinking: bool,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::with_capacity(4096);
    out.push_str("[gMASK]<sop>");

    let effort_norm = reasoning_effort.map(|s| s.to_ascii_lowercase());
    let disable_thinking = matches!(effort_norm.as_deref(), Some("none") | Some("off"));
    let eff_label = match effort_norm.as_deref() {
        Some("low") => "Low",
        Some("medium") | Some("high") => "High",
        Some("none") | Some("off") => "Low",
        _ => "Max",
    };
    out.push_str("<|system|>Reasoning Effort: ");
    out.push_str(eff_label);

    if let Some(tool_list) = tools {
        if !tool_list.is_empty() {
            out.push_str(
                "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            );
            for raw_t in tool_list {
                let inner = raw_t.get("function").unwrap_or(raw_t);
                let deferred = inner
                    .get("defer_loading")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if !deferred {
                    out.push_str(&tool_to_json(raw_t));
                    out.push('\n');
                }
            }
            out.push_str(
                "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>",
            );
        }
    }

    let last_user_index: isize = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == "user")
        .map(|(i, _)| i as isize)
        .last()
        .unwrap_or(-1);

    let mut i = 0usize;
    while i < messages.len() {
        let m = &messages[i];
        match m.role.as_str() {
            "system" | "developer" => {
                out.push_str("<|system|>");
                out.push_str(&visible_text(m.content.as_ref()));
                i += 1;
            }
            "user" => {
                out.push_str("<|user|>");
                out.push_str(&visible_text(m.content.as_ref()));
                i += 1;
            }
            "assistant" => {
                out.push_str("<|assistant|>");
                let mut content = visible_text(m.content.as_ref());
                let reasoning: Option<String> = if let Some(ref r) = m.reasoning_content {
                    Some(r.clone())
                } else if let Some(end_idx) = content.find("</think>") {
                    let before = &content[..end_idx];
                    let r = before
                        .rsplit_once("<think>")
                        .map(|(_, tail)| tail)
                        .unwrap_or(before)
                        .to_string();
                    content = content[end_idx + "</think>".len()..].to_string();
                    Some(r)
                } else {
                    None
                };

                if (!clear_thinking || (i as isize) > last_user_index) && reasoning.is_some() {
                    out.push_str("<think>");
                    out.push_str(reasoning.as_deref().unwrap_or(""));
                    out.push_str("</think>");
                } else {
                    out.push_str("<think></think>");
                }

                let trimmed = content.trim();
                if !trimmed.is_empty() {
                    out.push_str(trimmed);
                }

                if let Some(ref tcs) = m.tool_calls {
                    for tc_raw in tcs {
                        let tc = tc_raw.get("function").unwrap_or(tc_raw);
                        let name = tc.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        out.push_str("<tool_call>");
                        out.push_str(name);
                        if let Some(args_val) = tc.get("arguments") {
                            let parsed_obj: Option<serde_json::Map<String, Value>> = match args_val
                            {
                                Value::Object(map) => Some(map.clone()),
                                Value::String(s) => serde_json::from_str::<Value>(s)
                                    .ok()
                                    .and_then(|v| v.as_object().cloned()),
                                _ => None,
                            };
                            if let Some(map) = parsed_obj {
                                for (k, v) in map {
                                    out.push_str("<arg_key>");
                                    out.push_str(&k);
                                    out.push_str("</arg_key><arg_value>");
                                    match v {
                                        Value::String(s) => out.push_str(&s),
                                        other => out.push_str(
                                            &serde_json::to_string(&other).unwrap_or_default(),
                                        ),
                                    }
                                    out.push_str("</arg_value>");
                                }
                            }
                        }
                        out.push_str("</tool_call>");
                    }
                }
                i += 1;
            }
            "tool" => {
                // Group consecutive tool messages into one <|observation|> block,
                // reordering to match preceding assistant.tool_calls IDs when unique & matching.
                let block_start = i;
                while i < messages.len() && messages[i].role == "tool" {
                    i += 1;
                }
                let block_end = i; // exclusive
                out.push_str("<|observation|>");

                let prev_tcs: Option<&Vec<Value>> = if block_start > 0
                    && messages[block_start - 1].role == "assistant"
                {
                    messages[block_start - 1].tool_calls.as_ref()
                } else {
                    None
                };

                let mut order: Vec<usize> = (block_start..block_end).collect();
                if let Some(tcs) = prev_tcs {
                    let tc_ids: Vec<String> = tcs.iter().map(id_of_value).collect();
                    let res_ids: Vec<String> =
                        (block_start..block_end).map(|k| id_of_msg(&messages[k])).collect();
                    let tc_set: HashSet<&str> = tc_ids.iter().map(|s| s.as_str()).collect();
                    let res_set: HashSet<&str> = res_ids.iter().map(|s| s.as_str()).collect();
                    let can_sort = !tc_ids.iter().any(|s| s.is_empty())
                        && !res_ids.iter().any(|s| s.is_empty())
                        && tc_set.len() == tc_ids.len()
                        && res_set.len() == res_ids.len()
                        && res_ids.iter().all(|id| tc_set.contains(id.as_str()));
                    if can_sort {
                        let tc_pos: HashMap<&str, usize> = tc_ids
                            .iter()
                            .enumerate()
                            .map(|(idx, s)| (s.as_str(), idx))
                            .collect();
                        order.sort_by_key(|&k| tc_pos[id_of_msg(&messages[k]).as_str()]);
                    }
                }

                for k in order {
                    out.push_str("<tool_response>");
                    out.push_str(&visible_text(messages[k].content.as_ref()));
                    out.push_str("</tool_response>");
                }
            }
            _ => {
                i += 1;
            }
        }
    }

    if add_generation_prompt {
        out.push_str("<|assistant|><think>");
        if disable_thinking {
            out.push_str("</think>");
        }
    }
    out
}

/// Build a lookup `tool_name -> (arg_name -> json_schema_type)` from OpenAI `tools`.
pub type ToolArgTypes = HashMap<String, HashMap<String, String>>;

pub fn extract_tool_arg_types(tools: Option<&[Value]>) -> ToolArgTypes {
    let mut map: ToolArgTypes = HashMap::new();
    let Some(list) = tools else {
        return map;
    };
    for raw in list {
        let f = raw.get("function").unwrap_or(raw);
        let Some(name) = f.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let mut props_map = HashMap::new();
        if let Some(props) = f
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (k, v) in props {
                if let Some(ty) = v.get("type").and_then(|t| t.as_str()) {
                    props_map.insert(k.clone(), ty.to_string());
                }
            }
        }
        map.insert(name.to_string(), props_map);
    }
    map
}

fn coerce_arg_value(val: &str, expected_type: Option<&str>) -> Value {
    if expected_type == Some("string") {
        return Value::String(val.to_string());
    }
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Value::String(val.to_string());
    }
    if expected_type.is_some()
        || trimmed == "true"
        || trimmed == "false"
        || trimmed == "null"
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || trimmed.parse::<i64>().is_ok()
        || trimmed.parse::<f64>().is_ok()
    {
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            // Respect numeric/bool/object/array schema types; avoid double-unquoting raw strings
            if !matches!(parsed, Value::String(_)) {
                return parsed;
            }
        }
    }
    Value::String(val.to_string())
}

/// Parse a single `<tool_call>...</tool_call>` inner body into `(name, arguments_json_string)`.
pub fn parse_single_tool_call(
    inner: &str,
    arg_types: &ToolArgTypes,
    call_id: String,
) -> Option<ParsedToolCall> {
    let body = inner.trim();
    if body.is_empty() {
        return None;
    }

    // Fallback: JSON payload inside <tool_call>{"name": ..., "arguments": ...}</tool_call>
    if body.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<Value>(body) {
            if let Some(name) = v.get("name").and_then(|x| x.as_str()) {
                let args = match v.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
                    None => "{}".to_string(),
                };
                return Some(ParsedToolCall {
                    id: call_id,
                    name: name.to_string(),
                    arguments: args,
                });
            }
        }
    }

    // Official GLM-5.3 XML format:
    //   {func_name}<arg_key>k1</arg_key><arg_value>v1</arg_value>...
    let (raw_name, mut rest) = match body.find("<arg_key>") {
        Some(pos) => (&body[..pos], &body[pos..]),
        None => (body, ""),
    };
    let name = raw_name.trim().to_string();
    if name.is_empty() {
        return None;
    }

    let tool_schema = arg_types.get(&name);
    let mut args_map: BTreeMap<String, Value> = BTreeMap::new();
    while let Some(k_start) = rest.find("<arg_key>") {
        let after_k_open = &rest[k_start + "<arg_key>".len()..];
        let Some(k_end) = after_k_open.find("</arg_key>") else {
            break;
        };
        let key = after_k_open[..k_end].trim().to_string();
        let after_k_close = &after_k_open[k_end + "</arg_key>".len()..];
        let Some(v_start) = after_k_close.find("<arg_value>") else {
            break;
        };
        let after_v_open = &after_k_close[v_start + "<arg_value>".len()..];
        let (val_str, next_rest) = match after_v_open.find("</arg_value>") {
            Some(v_end) => (
                &after_v_open[..v_end],
                &after_v_open[v_end + "</arg_value>".len()..],
            ),
            None => (after_v_open, ""),
        };
        let expected_ty = tool_schema.and_then(|m| m.get(&key)).map(|s| s.as_str());
        args_map.insert(key, coerce_arg_value(val_str, expected_ty));
        rest = next_rest;
    }

    let arguments = serde_json::to_string(&args_map).unwrap_or_else(|_| "{}".to_string());
    Some(ParsedToolCall {
        id: call_id,
        name,
        arguments,
    })
}

/// Parse complete raw assistant generation (prompt ended with `<|assistant|><think>` unless `starts_in_think == false`).
pub fn parse_glm54_output(
    raw: &str,
    starts_in_think: bool,
    arg_types: &ToolArgTypes,
    req_tag: &str,
) -> ParsedAssistantOutput {
    let (reasoning_opt, post_think) = if starts_in_think {
        if let Some(idx) = raw.find("</think>") {
            let r = raw[..idx].trim_start_matches("<think>").to_string();
            (Some(r), &raw[idx + "</think>".len()..])
        } else if let Some(tc_idx) = raw.find("<tool_call>") {
            let r = raw[..tc_idx].trim_start_matches("<think>").to_string();
            (Some(r), &raw[tc_idx..])
        } else {
            // Model hit max_tokens inside <think>
            (
                Some(raw.trim_start_matches("<think>").to_string()),
                "",
            )
        }
    } else if let Some(idx) = raw.find("</think>") {
        let r = raw[..idx]
            .rsplit_once("<think>")
            .map(|(_, t)| t)
            .unwrap_or(&raw[..idx])
            .to_string();
        (Some(r), &raw[idx + "</think>".len()..])
    } else {
        (None, raw)
    };

    let mut content_buf = String::new();
    let mut tool_calls = Vec::new();
    let mut rest = post_think;
    let mut call_idx = 0usize;

    while let Some(tc_start) = rest.find("<tool_call>") {
        content_buf.push_str(&rest[..tc_start]);
        let after_open = &rest[tc_start + "<tool_call>".len()..];
        let (inner, after_close) = match after_open.find("</tool_call>") {
            Some(tc_end) => (
                &after_open[..tc_end],
                &after_open[tc_end + "</tool_call>".len()..],
            ),
            None => (after_open, ""),
        };
        let call_id = format!("call_{req_tag}_{call_idx}");
        if let Some(tc) = parse_single_tool_call(inner, arg_types, call_id) {
            tool_calls.push(tc);
            call_idx += 1;
        }
        rest = after_close;
    }
    content_buf.push_str(rest);

    let content = content_buf.trim().to_string();
    let reasoning_content = reasoning_opt.filter(|r| !r.is_empty());

    ParsedAssistantOutput {
        reasoning_content,
        content,
        tool_calls,
    }
}

/// Incremental SSE / OASP delta emitter for GLM-5.3 (`<think>...</think>` + real-time `<tool_call>` streaming).
#[derive(Debug, Clone, PartialEq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    /// Emitted immediately as soon as `<tool_call>{name}` is parsed (before arguments finish).
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    /// Incremental RFC 8259 JSON argument fragment streamed live during long tool calls.
    ToolCallArgs {
        index: usize,
        id: String,
        delta: String,
    },
    /// Emitted on `</tool_call>` with the complete parsed `ParsedToolCall` for history / output.
    ToolCallComplete {
        index: usize,
        call: ParsedToolCall,
    },
}

#[derive(Debug, Clone)]
struct ActiveToolStream {
    index: usize,
    id: String,
    name: String,
    args_json: String,
    first_arg: bool,
    cur_key: String,
}

enum StreamState {
    InThink,
    InContent,
    ToolName,
    ToolJsonFallback,
    ToolArgKey,
    ToolWaitArgVal,
    ToolArgValStreamString,
    ToolArgValBuffer,
    ToolBetweenArgs,
}

/// Escape `s` as the interior of a JSON string (strips outer `"` quotes from `serde_json::to_string`).
fn json_escape_inner(s: &str) -> String {
    let quoted = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    if quoted.len() >= 2 {
        quoted[1..quoted.len() - 1].to_string()
    } else {
        String::new()
    }
}

pub struct Glm54StreamParser {
    state: StreamState,
    buf: String,
    arg_types: ToolArgTypes,
    req_tag: String,
    tool_idx: usize,
    emitted_any_content: bool,
    cur_tool: Option<ActiveToolStream>,
}

impl Glm54StreamParser {
    pub fn new(starts_in_think: bool, arg_types: ToolArgTypes, req_tag: String) -> Self {
        Self {
            state: if starts_in_think {
                StreamState::InThink
            } else {
                StreamState::InContent
            },
            buf: String::new(),
            arg_types,
            req_tag,
            tool_idx: 0,
            emitted_any_content: false,
            cur_tool: None,
        }
    }

    /// Largest suffix length of `s` that could be a prefix of `tag`.
    fn pending_tag_suffix(s: &str, tag: &str) -> usize {
        let max_len = s.len().min(tag.len().saturating_sub(1));
        for n in (1..=max_len).rev() {
            if s.is_char_boundary(s.len() - n) && tag.starts_with(&s[s.len() - n..]) {
                return n;
            }
        }
        0
    }

    fn emit_args(&mut self, out: &mut Vec<StreamDelta>, fragment: String) {
        if fragment.is_empty() {
            return;
        }
        if let Some(ref mut t) = self.cur_tool {
            t.args_json.push_str(&fragment);
            out.push(StreamDelta::ToolCallArgs {
                index: t.index,
                id: t.id.clone(),
                delta: fragment,
            });
        }
    }

    fn finish_active_tool(&mut self, out: &mut Vec<StreamDelta>) {
        if let Some(mut t) = self.cur_tool.take() {
            t.args_json.push('}');
            out.push(StreamDelta::ToolCallArgs {
                index: t.index,
                id: t.id.clone(),
                delta: "}".to_string(),
            });
            out.push(StreamDelta::ToolCallComplete {
                index: t.index,
                call: ParsedToolCall {
                    id: t.id,
                    name: t.name,
                    arguments: t.args_json,
                },
            });
            self.tool_idx += 1;
        }
        self.state = StreamState::InContent;
    }

    pub fn push(&mut self, piece: &str) -> Vec<StreamDelta> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        loop {
            match self.state {
                StreamState::InThink => {
                    if let Some(pos) = self.buf.find("</think>") {
                        let r = self.buf[..pos].to_string();
                        if !r.is_empty() {
                            out.push(StreamDelta::Reasoning(r));
                        }
                        self.buf = self.buf[pos + "</think>".len()..].to_string();
                        self.state = StreamState::InContent;
                        continue;
                    }
                    if let Some(pos) = self.buf.find("<tool_call>") {
                        let r = self.buf[..pos].to_string();
                        if !r.is_empty() {
                            out.push(StreamDelta::Reasoning(r));
                        }
                        self.buf = self.buf[pos + "<tool_call>".len()..].to_string();
                        self.state = StreamState::ToolName;
                        continue;
                    }
                    let hold = Self::pending_tag_suffix(&self.buf, "</think>")
                        .max(Self::pending_tag_suffix(&self.buf, "<tool_call>"));
                    let safe = self.buf.len() - hold;
                    if safe > 0 {
                        let emit = self.buf[..safe].to_string();
                        self.buf = self.buf[safe..].to_string();
                        out.push(StreamDelta::Reasoning(emit));
                    }
                    break;
                }
                StreamState::InContent => {
                    if let Some(pos) = self.buf.find("<tool_call>") {
                        let c = self.buf[..pos].to_string();
                        let to_emit = if !self.emitted_any_content {
                            c.trim_start().to_string()
                        } else {
                            c
                        };
                        if !to_emit.is_empty() {
                            self.emitted_any_content = true;
                            out.push(StreamDelta::Content(to_emit));
                        }
                        self.buf = self.buf[pos + "<tool_call>".len()..].to_string();
                        self.state = StreamState::ToolName;
                        continue;
                    }
                    let hold = Self::pending_tag_suffix(&self.buf, "<tool_call>");
                    let safe = self.buf.len() - hold;
                    if safe > 0 {
                        let emit = if !self.emitted_any_content {
                            let s = self.buf[..safe].trim_start().to_string();
                            if s.is_empty() {
                                self.buf = self.buf[safe..].to_string();
                                break;
                            }
                            s
                        } else {
                            self.buf[..safe].to_string()
                        };
                        self.buf = self.buf[safe..].to_string();
                        if !emit.is_empty() {
                            self.emitted_any_content = true;
                            out.push(StreamDelta::Content(emit));
                        }
                    }
                    break;
                }
                StreamState::ToolName => {
                    let trimmed = self.buf.trim_start();
                    if trimmed.starts_with('{') {
                        self.state = StreamState::ToolJsonFallback;
                        continue;
                    }
                    let k_pos = self.buf.find("<arg_key>");
                    let end_pos = self.buf.find("</tool_call>");
                    match (k_pos, end_pos) {
                        (Some(kp), Some(ep)) if ep < kp => {
                            let name = self.buf[..ep].trim().to_string();
                            self.buf = self.buf[ep + "</tool_call>".len()..].to_string();
                            if !name.is_empty() {
                                let id = format!("call_{}_{}", self.req_tag, self.tool_idx);
                                let idx = self.tool_idx;
                                out.push(StreamDelta::ToolCallStart {
                                    index: idx,
                                    id: id.clone(),
                                    name: name.clone(),
                                });
                                out.push(StreamDelta::ToolCallArgs {
                                    index: idx,
                                    id: id.clone(),
                                    delta: "{}".to_string(),
                                });
                                out.push(StreamDelta::ToolCallComplete {
                                    index: idx,
                                    call: ParsedToolCall {
                                        id,
                                        name,
                                        arguments: "{}".to_string(),
                                    },
                                });
                                self.tool_idx += 1;
                            }
                            self.state = StreamState::InContent;
                            continue;
                        }
                        (Some(kp), _) => {
                            let name = self.buf[..kp].trim().to_string();
                            self.buf = self.buf[kp + "<arg_key>".len()..].to_string();
                            let id = format!("call_{}_{}", self.req_tag, self.tool_idx);
                            let idx = self.tool_idx;
                            out.push(StreamDelta::ToolCallStart {
                                index: idx,
                                id: id.clone(),
                                name: name.clone(),
                            });
                            self.cur_tool = Some(ActiveToolStream {
                                index: idx,
                                id,
                                name,
                                args_json: String::new(),
                                first_arg: true,
                                cur_key: String::new(),
                            });
                            self.emit_args(&mut out, "{".to_string());
                            self.state = StreamState::ToolArgKey;
                            continue;
                        }
                        (None, Some(ep)) => {
                            let name = self.buf[..ep].trim().to_string();
                            self.buf = self.buf[ep + "</tool_call>".len()..].to_string();
                            if !name.is_empty() {
                                let id = format!("call_{}_{}", self.req_tag, self.tool_idx);
                                let idx = self.tool_idx;
                                out.push(StreamDelta::ToolCallStart {
                                    index: idx,
                                    id: id.clone(),
                                    name: name.clone(),
                                });
                                out.push(StreamDelta::ToolCallArgs {
                                    index: idx,
                                    id: id.clone(),
                                    delta: "{}".to_string(),
                                });
                                out.push(StreamDelta::ToolCallComplete {
                                    index: idx,
                                    call: ParsedToolCall {
                                        id,
                                        name,
                                        arguments: "{}".to_string(),
                                    },
                                });
                                self.tool_idx += 1;
                            }
                            self.state = StreamState::InContent;
                            continue;
                        }
                        (None, None) => break,
                    }
                }
                StreamState::ToolJsonFallback => {
                    if let Some(pos) = self.buf.find("</tool_call>") {
                        let inner = self.buf[..pos].to_string();
                        self.buf = self.buf[pos + "</tool_call>".len()..].to_string();
                        let call_id = format!("call_{}_{}", self.req_tag, self.tool_idx);
                        if let Some(tc) = parse_single_tool_call(&inner, &self.arg_types, call_id) {
                            let idx = self.tool_idx;
                            out.push(StreamDelta::ToolCallStart {
                                index: idx,
                                id: tc.id.clone(),
                                name: tc.name.clone(),
                            });
                            out.push(StreamDelta::ToolCallArgs {
                                index: idx,
                                id: tc.id.clone(),
                                delta: tc.arguments.clone(),
                            });
                            out.push(StreamDelta::ToolCallComplete {
                                index: idx,
                                call: tc,
                            });
                            self.tool_idx += 1;
                        }
                        self.state = StreamState::InContent;
                        continue;
                    }
                    break;
                }
                StreamState::ToolArgKey => {
                    if let Some(pos) = self.buf.find("</arg_key>") {
                        let key = self.buf[..pos].trim().to_string();
                        self.buf = self.buf[pos + "</arg_key>".len()..].to_string();
                        if let Some(ref mut t) = self.cur_tool {
                            t.cur_key = key;
                        }
                        self.state = StreamState::ToolWaitArgVal;
                        continue;
                    }
                    break;
                }
                StreamState::ToolWaitArgVal => {
                    if let Some(pos) = self.buf.find("<arg_value>") {
                        self.buf = self.buf[pos + "<arg_value>".len()..].to_string();
                        let (is_string, key, first) = if let Some(ref t) = self.cur_tool {
                            let ty = self
                                .arg_types
                                .get(&t.name)
                                .and_then(|m| m.get(&t.cur_key))
                                .map(|s| s.as_str());
                            (ty == Some("string"), t.cur_key.clone(), t.first_arg)
                        } else {
                            (false, String::new(), true)
                        };
                        if is_string {
                            let comma = if first { "" } else { "," };
                            let key_json =
                                serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".to_string());
                            if let Some(ref mut t) = self.cur_tool {
                                t.first_arg = false;
                            }
                            self.emit_args(&mut out, format!("{comma}{key_json}:\""));
                            self.state = StreamState::ToolArgValStreamString;
                        } else {
                            self.state = StreamState::ToolArgValBuffer;
                        }
                        continue;
                    }
                    if let Some(pos) = self.buf.find("</tool_call>") {
                        self.buf = self.buf[pos + "</tool_call>".len()..].to_string();
                        self.finish_active_tool(&mut out);
                        continue;
                    }
                    break;
                }
                StreamState::ToolArgValStreamString => {
                    if let Some(pos) = self.buf.find("</arg_value>") {
                        let raw_val = self.buf[..pos].to_string();
                        self.buf = self.buf[pos + "</arg_value>".len()..].to_string();
                        let mut frag = json_escape_inner(&raw_val);
                        frag.push('"');
                        self.emit_args(&mut out, frag);
                        self.state = StreamState::ToolBetweenArgs;
                        continue;
                    }
                    let hold = Self::pending_tag_suffix(&self.buf, "</arg_value>");
                    let mut safe = self.buf.len() - hold;
                    while safe > 0 && !self.buf.is_char_boundary(safe) {
                        safe -= 1;
                    }
                    if safe > 0 {
                        let slice = self.buf[..safe].to_string();
                        self.buf = self.buf[safe..].to_string();
                        let frag = json_escape_inner(&slice);
                        self.emit_args(&mut out, frag);
                    }
                    break;
                }
                StreamState::ToolArgValBuffer => {
                    if let Some(pos) = self.buf.find("</arg_value>") {
                        let raw_val = self.buf[..pos].to_string();
                        self.buf = self.buf[pos + "</arg_value>".len()..].to_string();
                        let (expected_ty, key, first) = if let Some(ref t) = self.cur_tool {
                            let ty = self
                                .arg_types
                                .get(&t.name)
                                .and_then(|m| m.get(&t.cur_key))
                                .cloned();
                            (ty, t.cur_key.clone(), t.first_arg)
                        } else {
                            (None, String::new(), true)
                        };
                        let coerced = coerce_arg_value(&raw_val, expected_ty.as_deref());
                        let comma = if first { "" } else { "," };
                        let key_json =
                            serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".to_string());
                        let val_json =
                            serde_json::to_string(&coerced).unwrap_or_else(|_| "null".to_string());
                        if let Some(ref mut t) = self.cur_tool {
                            t.first_arg = false;
                        }
                        self.emit_args(&mut out, format!("{comma}{key_json}:{val_json}"));
                        self.state = StreamState::ToolBetweenArgs;
                        continue;
                    }
                    // Safety net: promote unknown-schema huge text values (>256B, non-JSON) to live string streaming!
                    let trimmed = self.buf.trim_start();
                    if self.buf.len() > 256
                        && !trimmed.starts_with('{')
                        && !trimmed.starts_with('[')
                    {
                        let (key, first) = if let Some(ref t) = self.cur_tool {
                            (t.cur_key.clone(), t.first_arg)
                        } else {
                            (String::new(), true)
                        };
                        let comma = if first { "" } else { "," };
                        let key_json =
                            serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".to_string());
                        if let Some(ref mut t) = self.cur_tool {
                            t.first_arg = false;
                        }
                        self.emit_args(&mut out, format!("{comma}{key_json}:\""));
                        self.state = StreamState::ToolArgValStreamString;
                        continue;
                    }
                    break;
                }
                StreamState::ToolBetweenArgs => {
                    let k_pos = self.buf.find("<arg_key>");
                    let end_pos = self.buf.find("</tool_call>");
                    match (k_pos, end_pos) {
                        (Some(kp), Some(ep)) if ep < kp => {
                            self.buf = self.buf[ep + "</tool_call>".len()..].to_string();
                            self.finish_active_tool(&mut out);
                            continue;
                        }
                        (Some(kp), _) => {
                            self.buf = self.buf[kp + "<arg_key>".len()..].to_string();
                            self.state = StreamState::ToolArgKey;
                            continue;
                        }
                        (None, Some(ep)) => {
                            self.buf = self.buf[ep + "</tool_call>".len()..].to_string();
                            self.finish_active_tool(&mut out);
                            continue;
                        }
                        (None, None) => break,
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        let tail = std::mem::take(&mut self.buf);
        match self.state {
            StreamState::InThink => {
                if !tail.is_empty() {
                    out.push(StreamDelta::Reasoning(tail));
                }
            }
            StreamState::InContent => {
                if !tail.is_empty() {
                    let c = if !self.emitted_any_content {
                        tail.trim().to_string()
                    } else {
                        tail.trim_end().to_string()
                    };
                    if !c.is_empty() {
                        out.push(StreamDelta::Content(c));
                    }
                }
            }
            StreamState::ToolName | StreamState::ToolJsonFallback => {
                if !tail.is_empty() {
                    let call_id = format!("call_{}_{}", self.req_tag, self.tool_idx);
                    if let Some(tc) = parse_single_tool_call(&tail, &self.arg_types, call_id) {
                        let idx = self.tool_idx;
                        out.push(StreamDelta::ToolCallStart {
                            index: idx,
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                        });
                        out.push(StreamDelta::ToolCallArgs {
                            index: idx,
                            id: tc.id.clone(),
                            delta: tc.arguments.clone(),
                        });
                        out.push(StreamDelta::ToolCallComplete {
                            index: idx,
                            call: tc,
                        });
                        self.tool_idx += 1;
                    }
                }
            }
            StreamState::ToolArgValStreamString => {
                let mut frag = json_escape_inner(&tail);
                frag.push('"');
                self.emit_args(&mut out, frag);
                self.finish_active_tool(&mut out);
            }
            StreamState::ToolArgValBuffer => {
                if !tail.is_empty() {
                    let (expected_ty, key, first) = if let Some(ref t) = self.cur_tool {
                        let ty = self
                            .arg_types
                            .get(&t.name)
                            .and_then(|m| m.get(&t.cur_key))
                            .cloned();
                        (ty, t.cur_key.clone(), t.first_arg)
                    } else {
                        (None, String::new(), true)
                    };
                    let coerced = coerce_arg_value(&tail, expected_ty.as_deref());
                    let comma = if first { "" } else { "," };
                    let key_json =
                        serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".to_string());
                    let val_json =
                        serde_json::to_string(&coerced).unwrap_or_else(|_| "null".to_string());
                    self.emit_args(&mut out, format!("{comma}{key_json}:{val_json}"));
                }
                self.finish_active_tool(&mut out);
            }
            StreamState::ToolArgKey | StreamState::ToolWaitArgVal | StreamState::ToolBetweenArgs => {
                self.finish_active_tool(&mut out);
            }
        }
        out
    }

    pub fn tool_call_count(&self) -> usize {
        self.tool_idx
    }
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

pub struct Glm54Chat {
    pub tokenizer: Tokenizer,
}

impl Glm54Chat {
    pub fn load_from_dir(model_dir: &Path) -> Result<Self, String> {
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("failed to load {}: {e}", tok_path.display()))?;
        Ok(Self { tokenizer })
    }

    pub fn render_prompt(
        &self,
        messages: &[ChatMessage],
        enable_thinking: bool,
    ) -> Result<String, String> {
        let effort = if enable_thinking { None } else { Some("low") };
        Ok(render_glm54_prompt(messages, None, effort, false, true))
    }

    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Value]>,
        reasoning_effort: Option<&str>,
        clear_thinking: bool,
    ) -> String {
        render_glm54_prompt(messages, tools, reasoning_effort, clear_thinking, true)
    }

    /// Replace each single `image_token_id` occurrence in `ids` with `token_counts[i]` copies
    /// so token positions match the exact merged vision patch count `grid_h/2 * grid_w/2`.
    pub fn expand_image_tokens(
        &self,
        ids: &[i32],
        image_token_id: i32,
        token_counts: &[usize],
    ) -> Vec<i32> {
        if token_counts.is_empty() {
            return ids.to_vec();
        }
        let extra: usize = token_counts.iter().sum();
        let mut out = Vec::with_capacity(ids.len() + extra);
        let mut img_i = 0usize;
        for &tok in ids {
            if tok == image_token_id {
                let n = token_counts.get(img_i).copied().unwrap_or(1);
                img_i += 1;
                for _ in 0..n {
                    out.push(image_token_id);
                }
            } else {
                out.push(tok);
            }
        }
        out
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<i32>, String> {
        let enc = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|e| format!("tokenize failed: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> Result<String, String> {
        let u32_ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        self.tokenizer
            .decode(&u32_ids, skip_special_tokens)
            .map_err(|e| format!("detokenize failed: {e}"))
    }
}

/// Extract raw image bytes (base64 data URIs or local file paths) from OpenAI chat messages in order.
pub fn extract_image_bytes(messages: &[ChatMessage]) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::new();
    for m in messages {
        let Some(Value::Array(parts)) = &m.content else {
            continue;
        };
        for item in parts {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let ty = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if !matches!(ty, "image" | "image_url" | "input_image") {
                continue;
            }
            let url = obj
                .get("image_url")
                .and_then(|v| v.get("url").or(Some(v)))
                .or_else(|| obj.get("url"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| "image content part missing image_url.url".to_string())?;
            if let Some(rest) = url.strip_prefix("data:") {
                let b64 = rest
                    .split_once(";base64,")
                    .map(|(_, b)| b)
                    .ok_or_else(|| "data URI image must be base64 encoded".to_string())?;
                let bytes = base64::decode(b64.trim())
                    .map_err(|e| format!("invalid base64 image: {e}"))?;
                out.push(bytes);
            } else if let Some(path) = url.strip_prefix("file://") {
                let bytes = std::fs::read(path)
                    .map_err(|e| format!("failed to read file://{path}: {e}"))?;
                out.push(bytes);
            } else if Path::new(url).exists() {
                let bytes =
                    std::fs::read(url).map_err(|e| format!("failed to read {url}: {e}"))?;
                out.push(bytes);
            } else {
                return Err(format!(
                    "unsupported image_url scheme (use data:image/...;base64,... or local file://): {}",
                    &url[..url.len().min(48)]
                ));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_prompt_and_reorder() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run shell command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"}
                    }
                }
            }
        })];
        let msgs = vec![
            ChatMessage::text("system", "You are a coding agent."),
            ChatMessage::text("user", "Check files"),
            ChatMessage {
                role: "assistant".into(),
                content: Some(Value::String("".into())),
                reasoning_content: Some("Let me list files.".into()),
                tool_calls: Some(vec![
                    json!({"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}),
                    json!({"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"pwd\"}"}}),
                ]),
                tool_call_id: None,
                name: None,
            },
            // Intentionally reversed tool response order (c2 then c1) to test reordering
            ChatMessage {
                role: "tool".into(),
                content: Some(Value::String("/workspace".into())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("c2".into()),
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(Value::String("README.md".into())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("c1".into()),
                name: None,
            },
        ];
        let rendered = render_glm54_prompt(&msgs, Some(&tools), Some("low"), false, true);
        assert!(rendered.starts_with("[gMASK]<sop><|system|>Reasoning Effort: Low<|system|>\n# Tools"));
        assert!(rendered.contains("<tool_call>bash<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call>"));
        assert!(rendered.contains("<|observation|><tool_response>README.md</tool_response><tool_response>/workspace</tool_response>"));
        assert!(rendered.ends_with("<|assistant|><think>"));
    }

    #[test]
    fn test_parse_think_and_parallel_tool_calls_and_streaming() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"},
                        "background": {"type": "boolean"}
                    }
                }
            }
        })];
        let arg_types = extract_tool_arg_types(Some(&tools));
        let raw = "Need to inspect files.</think>Checking now.<tool_call>bash<arg_key>command</arg_key><arg_value>123</arg_value><arg_key>timeout</arg_key><arg_value>30</arg_value><arg_key>background</arg_key><arg_value>false</arg_value></tool_call><tool_call>bash<arg_key>command</arg_key><arg_value>pwd</arg_value></tool_call>";

        let parsed = parse_glm54_output(raw, true, &arg_types, "t1");
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Need to inspect files."));
        assert_eq!(parsed.content, "Checking now.");
        assert_eq!(parsed.tool_calls.len(), 2);
        let a0: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(a0["command"], json!("123")); // kept string per schema!
        assert_eq!(a0["timeout"], json!(30)); // coerced integer!
        assert_eq!(a0["background"], json!(false)); // coerced boolean!

        // Streaming test with adversarial 3-byte chunks splitting tags mid-way!
        let mut sp = Glm54StreamParser::new(true, arg_types.clone(), "t1".into());
        let mut s_reason = String::new();
        let mut s_content = String::new();
        let mut s_calls = Vec::new();
        let mut streamed_args: HashMap<usize, String> = HashMap::new();
        let mut args_chunk_count = 0usize;
        for ch in raw.as_bytes().chunks(3) {
            let piece = std::str::from_utf8(ch).unwrap();
            for d in sp.push(piece) {
                match d {
                    StreamDelta::Reasoning(s) => s_reason.push_str(&s),
                    StreamDelta::Content(s) => s_content.push_str(&s),
                    StreamDelta::ToolCallStart { index, .. } => {
                        streamed_args.entry(index).or_default();
                    }
                    StreamDelta::ToolCallArgs { index, delta, .. } => {
                        args_chunk_count += 1;
                        streamed_args.entry(index).or_default().push_str(&delta);
                    }
                    StreamDelta::ToolCallComplete { call, .. } => s_calls.push(call),
                }
            }
        }
        for d in sp.finish() {
            match d {
                StreamDelta::Reasoning(s) => s_reason.push_str(&s),
                StreamDelta::Content(s) => s_content.push_str(&s),
                StreamDelta::ToolCallStart { index, .. } => {
                    streamed_args.entry(index).or_default();
                }
                StreamDelta::ToolCallArgs { index, delta, .. } => {
                    args_chunk_count += 1;
                    streamed_args.entry(index).or_default().push_str(&delta);
                }
                StreamDelta::ToolCallComplete { call, .. } => s_calls.push(call),
            }
        }
        assert_eq!(s_reason, "Need to inspect files.");
        assert_eq!(s_content, "Checking now.");
        assert_eq!(s_calls.len(), parsed.tool_calls.len());
        assert!(args_chunk_count >= 5);
        for (idx, (sc, pc)) in s_calls.iter().zip(parsed.tool_calls.iter()).enumerate() {
            assert_eq!(sc.id, pc.id);
            assert_eq!(sc.name, pc.name);
            let sv: Value = serde_json::from_str(&sc.arguments).unwrap();
            let pv: Value = serde_json::from_str(&pc.arguments).unwrap();
            assert_eq!(sv, pv);
            assert_eq!(streamed_args[&idx], sc.arguments);
        }

        // Large 5KB write_file streaming test (ensures live deltas stream mid-call -> zero 90s idle timeout!)
        let big_body = "def f(x):\n    return \"quote \\\\ and unicode — ok\"\n".repeat(120);
        let big_raw = format!(
            "Writing script.</think><tool_call>bash<arg_key>command</arg_key><arg_value>{big_body}</arg_value></tool_call>"
        );
        let mut sp3 = Glm54StreamParser::new(true, arg_types, "t3".into());
        let mut live_chunks_before_close = 0usize;
        let mut completed = Vec::new();
        let mut buf_args = String::new();
        let chars: Vec<char> = big_raw.chars().collect();
        for ch in chars.chunks(19) {
            let piece: String = ch.iter().collect();
            for d in sp3.push(&piece) {
                match d {
                    StreamDelta::ToolCallArgs { delta, .. } => {
                        if completed.is_empty() {
                            live_chunks_before_close += 1;
                        }
                        buf_args.push_str(&delta);
                    }
                    StreamDelta::ToolCallComplete { call, .. } => completed.push(call),
                    _ => {}
                }
            }
        }
        for d in sp3.finish() {
            if let StreamDelta::ToolCallComplete { call, .. } = d {
                completed.push(call);
            }
        }
        assert!(live_chunks_before_close > 200, "expected live streaming mid-tool-call, got {live_chunks_before_close}");
        assert_eq!(completed.len(), 1);
        let v: Value = serde_json::from_str(&buf_args).unwrap();
        assert_eq!(v["command"], json!(big_body));
    }

    #[test]
    fn test_glm54_multimodal_template_mrope_and_swa_cache() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(json!([
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "Describe this image."}
            ])),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let rendered = render_glm54_prompt(&msgs, None, Some("low"), false, true);
        assert!(rendered.contains("<|begin_of_image|><|image|><|end_of_image|>Describe this image."));
        assert!(!rendered.contains("unable to process"));

        // Verify exact 3D MRoPE positions for [3 text, 2x2 image (4 tokens), 2 text]
        let mm_types = [0u8, 0, 0, 1, 1, 1, 1, 0, 0];
        let (pos, delta) = crate::vision::compute_mrope_positions(&mm_types, &[[1, 4, 4]], 2).unwrap();
        pos.eval().unwrap();
        let p = pos.as_slice::<i32>();
        assert_eq!(&p[0..9], &[0, 1, 2, 3, 3, 3, 3, 5, 6]);
        assert_eq!(&p[9..18], &[0, 1, 2, 3, 3, 4, 4, 5, 6]);
        assert_eq!(&p[18..27], &[0, 1, 2, 3, 4, 3, 4, 5, 6]);
        assert_eq!(delta, 7 - 9);

        // Verify SwaLayerCache O(1) rollback across compaction + clone_prefix
        let mut swa = crate::cache::SwaLayerCache::new(8);
        for step in 0..40i32 {
            let kv = mlx_rs::Array::from_slice(&[step as f32; 4], &[1, 1, 1, 4])
                .as_dtype(mlx_rs::Dtype::Bfloat16)
                .unwrap();
            let pe = kv.clone();
            let (w_kv, _, w_start) = swa.update_swa(&kv, &pe).unwrap();
            assert_eq!(w_start, (step - 7).max(0));
            assert_eq!(w_kv.shape()[2], (step + 1).min(8));
        }
        assert_eq!(swa.offset, 40);
        // Simulate 4-token MTP rollback
        swa.truncate(36);
        assert_eq!(swa.offset, 36);
        let cloned = swa.clone_prefix(36).unwrap().expect("clone_prefix must succeed");
        assert_eq!(cloned.offset, 36);
        assert!(cloned.start_pos <= 29);
    }
}
