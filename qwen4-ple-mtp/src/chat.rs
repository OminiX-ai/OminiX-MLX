//! Qwen4 chat protocol encoder, control-token anti-injection segment IR,
//! thinking-block parser, and XML tool-call parser (batch + streaming).
//!
//! Faithfully implements `Qwen/Qwen4-35B-A3B`'s `encoding_qwen4.py` and `qwen4_detector.py`:
//! - `reasoning_effort` (`xhigh` / `high` / `low` / `off`) + `enable_thinking` normalization
//! - `preserve_thinking` (strips historical assistant reasoning before the last user turn when false)
//! - Segment IR (`EncodeSegment { text, allow_special, trainable, tag }`) preventing control-token injection
//! - Automatic `developer` -> `system` role normalization & `tool_call_id`-based tool result reordering
//! - Qwen4 XML tool-call formatting (`<tool_call>\n<function=...>\n<parameter=...>...</parameter>\n</function>\n</tool_call>`)
//! - Control-token-ID boundary response parsing (`parse_assistant_response_ids`) + schema-typed text/streaming parsing.

use std::collections::{HashMap, HashSet};
use std::str::FromStr;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{Error, Result};
use crate::tokenizer::{
    Qwen4TokenizerProtocol, AUDIO_END, AUDIO_PAD, AUDIO_START, IMAGE_PAD, IM_END, IM_START,
    THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN, VIDEO_PAD, VISION_END, VISION_START,
};

/// Training loss mask sentinel matching PyTorch / `encoding_qwen4.py` (`IGNORE_INDEX = -100`).
pub const IGNORE_INDEX: i64 = -100;

// ---------------------------------------------------------------------------
// Reasoning Effort & Thinking Control Normalization
// ---------------------------------------------------------------------------

/// Qwen4 reasoning effort level injected into the leading system turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    XHigh,
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }

    /// Exact system instruction emitted by Qwen4's chat encoder.
    pub fn system_instruction(self) -> String {
        format!("Reasoning effort is set to {}.", self.as_str())
    }
}

impl FromStr for ReasoningEffort {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "xhigh" => Ok(Self::XHigh),
            "high" => Ok(Self::High),
            "low" => Ok(Self::Low),
            "off" => Ok(Self::Off),
            other => Err(Error::Chat(format!(
                "unsupported reasoning_effort {other:?}, expected one of (xhigh, high, low, off)"
            ))),
        }
    }
}

/// Validate and resolve `(enable_thinking, reasoning_effort)` using the exact table from
/// `Qwen4ChatEncoder.THINKING_MAPPING`.
pub fn normalize_thinking_controls(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
) -> Result<ReasoningEffort> {
    match (enable_thinking, reasoning_effort) {
        (None, None) => Ok(ReasoningEffort::High),
        (None, Some(e)) => Ok(e),
        (Some(false), None | Some(ReasoningEffort::Off)) => Ok(ReasoningEffort::Off),
        (Some(false), Some(e)) => Err(Error::Chat(format!(
            "conflicting thinking settings: enable_thinking=false with reasoning_effort={}",
            e.as_str()
        ))),
        (Some(true), None) => Ok(ReasoningEffort::High),
        (Some(true), Some(ReasoningEffort::Off)) => Err(Error::Chat(
            "conflicting thinking settings: enable_thinking=true with reasoning_effort=off".into(),
        )),
        (Some(true), Some(e)) => Ok(e),
    }
}

// ---------------------------------------------------------------------------
// Chat Message, Tool Definition, and Segment IR Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    /// Normalized to `System` during rendering (matching `encoding_qwen4.py`).
    Developer,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    Image,
    Video,
    Audio,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub enum MessageContent {
    #[default]
    Empty,
    Text(String),
    Parts(Vec<ContentPart>),
    Json(Value),
}

impl From<&str> for MessageContent {
    fn from(s: &str) -> Self {
        Self::Text(s.to_string())
    }
}

impl From<String> for MessageContent {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

/// Tool-call arguments in OpenAI JSON-string, map, or ordered key-value form.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ToolArguments {
    JsonString(String),
    Map(Map<String, Value>),
    Pairs(Vec<(String, Value)>),
}

impl Default for ToolArguments {
    fn default() -> Self {
        Self::Map(Map::new())
    }
}

/// A single assistant tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: Option<String>,
    pub name: String,
    #[serde(default)]
    pub arguments: ToolArguments,
}

/// Function tool schema passed to `Qwen4ChatEncoder` and typed tool parsers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
}

impl ToolDefinition {
    /// Normalize to OpenAI `{"type": "function", "function": {...}}` JSON object.
    pub fn to_openai_json(&self) -> Value {
        let mut func = Map::new();
        func.insert("name".into(), Value::String(self.name.clone()));
        if let Some(desc) = &self.description {
            func.insert("description".into(), Value::String(desc.clone()));
        }
        if let Some(params) = &self.parameters {
            func.insert("parameters".into(), params.clone());
        }
        let mut root = Map::new();
        root.insert("type".into(), Value::String("function".into()));
        root.insert("function".into(), Value::Object(func));
        Value::Object(root)
    }
}

/// OpenAI-compatible conversation message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    #[serde(default)]
    pub content: MessageContent,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<MessageContent>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn developer(content: impl Into<MessageContent>) -> Self {
        Self {
            role: ChatRole::Developer,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn user(content: impl Into<MessageContent>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant(content: impl Into<MessageContent>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant_with_thinking(
        reasoning: impl Into<String>,
        content: impl Into<MessageContent>,
    ) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            reasoning_content: Some(reasoning.into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn tool(tool_call_id: Option<String>, content: impl Into<MessageContent>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id,
            name: None,
        }
    }
}

/// Encoding options matching `Qwen4ChatEncoder.encode(...)`.
#[derive(Debug, Clone)]
pub struct ChatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: bool,
    pub strict_arguments: bool,
    pub reorder_tool_results: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
            strict_arguments: true,
            reorder_tool_results: true,
        }
    }
}

/// One contiguous chunk of the rendered conversation.
///
/// Only protocol delimiters carry `allow_special = true`; all user/assistant/tool data carries
/// `allow_special = false` so message content cannot inject control tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
    pub trainable: bool,
    pub tag: &'static str,
}

// ---------------------------------------------------------------------------
// Qwen4ChatEncoder
// ---------------------------------------------------------------------------

/// Qwen4 chat protocol encoder mirroring `encoding_qwen4.Qwen4ChatEncoder`.
#[derive(Debug, Default, Clone)]
pub struct Qwen4ChatEncoder;

impl Qwen4ChatEncoder {
    pub fn new() -> Self {
        Self
    }

    /// Normalize roles (`Developer -> System`), apply `preserve_thinking` stripping, and
    /// reorder consecutive `Tool` turns to match the preceding assistant's `tool_calls[].id`.
    pub fn normalize_messages(
        &self,
        messages: &[ChatMessage],
        preserve_thinking: bool,
        reorder_tool_results: bool,
    ) -> Vec<ChatMessage> {
        let mut msgs: Vec<ChatMessage> = messages.to_vec();
        for m in &mut msgs {
            if m.role == ChatRole::Developer {
                m.role = ChatRole::System;
            }
        }

        if !preserve_thinking {
            // Retain all reasoning if there is no user turn; otherwise strip reasoning on all
            // assistant turns strictly before the last user turn.
            if let Some(last_user) = msgs.iter().rposition(|m| m.role == ChatRole::User) {
                for (i, m) in msgs.iter_mut().enumerate() {
                    if i < last_user && m.role == ChatRole::Assistant {
                        m.reasoning_content = None;
                    }
                }
            }
        }

        if reorder_tool_results {
            msgs = Self::reorder_tool_results(msgs);
        }
        msgs
    }

    fn reorder_tool_results(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
        let mut out = Vec::with_capacity(messages.len());
        let mut id_index: HashMap<String, (usize, String)> = HashMap::new();
        let mut i = 0usize;
        let n = messages.len();

        while i < n {
            match messages[i].role {
                ChatRole::Assistant => {
                    id_index.clear();
                    for (pos, tc) in messages[i].tool_calls.iter().enumerate() {
                        if let Some(cid) = &tc.id {
                            id_index
                                .entry(cid.clone())
                                .or_insert_with(|| (pos + 1, tc.name.clone()));
                        }
                    }
                    out.push(messages[i].clone());
                    i += 1;
                }
                ChatRole::Tool => {
                    let mut run: Vec<(Option<usize>, usize, ChatMessage, Option<String>)> =
                        Vec::new();
                    let mut unresolved = false;
                    let mut off = 0usize;
                    while i < n && messages[i].role == ChatRole::Tool {
                        let tm = messages[i].clone();
                        let matched = tm
                            .tool_call_id
                            .as_ref()
                            .and_then(|cid| id_index.get(cid));
                        match matched {
                            Some((pos, name)) => {
                                run.push((Some(*pos), off, tm, Some(name.clone())));
                            }
                            None => {
                                unresolved = true;
                                run.push((None, off, tm, None));
                            }
                        }
                        off += 1;
                        i += 1;
                    }
                    if unresolved {
                        for (_, _, tm, _) in run {
                            out.push(tm);
                        }
                    } else {
                        run.sort_by_key(|t| (t.0.unwrap(), t.1));
                        for (_, _, mut tm, name) in run {
                            if let Some(resolved_name) = name {
                                if tm.name.is_some() {
                                    tm.name = Some(resolved_name);
                                }
                            }
                            out.push(tm);
                        }
                    }
                }
                _ => {
                    out.push(messages[i].clone());
                    i += 1;
                }
            }
        }
        out
    }

    /// Encode a conversation + optional tool schemas into anti-injection [`EncodeSegment`]s.
    pub fn encode(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        options: &ChatOptions,
    ) -> Result<Vec<EncodeSegment>> {
        let effort =
            normalize_thinking_controls(options.enable_thinking, options.reasoning_effort)?;
        let mut msgs = self.normalize_messages(
            messages,
            options.preserve_thinking,
            options.reorder_tool_results,
        );

        // Prepend the Qwen4 reasoning-effort system turn.
        msgs.insert(0, ChatMessage::system(effort.system_instruction()));

        // Tools always attach to the leading system turn (which now exists at index 0).
        let tools_target = if !tools.is_empty() { Some(0usize) } else { None };

        let mut segs: Vec<EncodeSegment> = Vec::new();
        let thinking_off = effort == ReasoningEffort::Off;

        for (i, m) in msgs.iter().enumerate() {
            match m.role {
                ChatRole::System | ChatRole::Developer => {
                    let attach_tools = if tools_target == Some(i) {
                        Some(tools)
                    } else {
                        None
                    };
                    Self::render_system(&mut segs, m, attach_tools);
                }
                ChatRole::User => Self::render_user(&mut segs, m),
                ChatRole::Assistant => Self::render_assistant(
                    &mut segs,
                    m,
                    thinking_off,
                    options.strict_arguments,
                )?,
                ChatRole::Tool => Self::render_tool(&mut segs, m),
            }
        }

        if options.add_generation_prompt {
            Self::sp(&mut segs, &format!("{IM_START}assistant\n"), "gen", false);
            Self::sp(&mut segs, THINK_OPEN, "gen", false);
            if thinking_off {
                Self::sp(&mut segs, THINK_CLOSE, "gen", false);
            }
        }

        Ok(segs)
    }

    /// Render the full conversation as a debug/preview string.
    ///
    /// Note: For exact model token IDs with anti-injection guarantees, always use
    /// [`Self::render_tokens`] instead of re-tokenizing this string.
    pub fn render_string(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        options: &ChatOptions,
    ) -> Result<String> {
        let segs = self.encode(messages, tools, options)?;
        Ok(segs.into_iter().map(|s| s.text).collect())
    }

    /// Tokenize pre-built segments respecting each segment's `allow_special` flag.
    pub fn to_tokens<T: Qwen4TokenizerProtocol>(
        &self,
        segments: &[EncodeSegment],
        tokenizer: &T,
    ) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        for seg in segments {
            if !seg.text.is_empty() {
                ids.extend(tokenizer.tokenize_segment(&seg.text, seg.allow_special)?);
            }
        }
        Ok(ids)
    }

    /// Tokenize segments and produce training labels (`IGNORE_INDEX = -100` for non-trainable tokens).
    pub fn to_tokens_and_labels<T: Qwen4TokenizerProtocol>(
        &self,
        segments: &[EncodeSegment],
        tokenizer: &T,
    ) -> Result<(Vec<u32>, Vec<i64>)> {
        let mut ids = Vec::new();
        let mut labels = Vec::new();
        for seg in segments {
            if seg.text.is_empty() {
                continue;
            }
            let toks = tokenizer.tokenize_segment(&seg.text, seg.allow_special)?;
            if seg.trainable {
                labels.extend(toks.iter().map(|&id| id as i64));
            } else {
                labels.resize(labels.len() + toks.len(), IGNORE_INDEX);
            }
            ids.extend(toks);
        }
        Ok((ids, labels))
    }

    /// Encode messages and directly render exact Qwen4 token IDs.
    pub fn render_tokens<T: Qwen4TokenizerProtocol>(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        options: &ChatOptions,
        tokenizer: &T,
    ) -> Result<Vec<u32>> {
        let segs = self.encode(messages, tools, options)?;
        self.to_tokens(&segs, tokenizer)
    }

    /// Encode messages and render `(token_ids, labels)`.
    pub fn render_tokens_and_labels<T: Qwen4TokenizerProtocol>(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        options: &ChatOptions,
        tokenizer: &T,
    ) -> Result<(Vec<u32>, Vec<i64>)> {
        let segs = self.encode(messages, tools, options)?;
        self.to_tokens_and_labels(&segs, tokenizer)
    }

    fn sp(segs: &mut Vec<EncodeSegment>, text: &str, tag: &'static str, trainable: bool) {
        if !text.is_empty() {
            segs.push(EncodeSegment {
                text: text.to_string(),
                allow_special: true,
                trainable,
                tag,
            });
        }
    }

    fn dt(segs: &mut Vec<EncodeSegment>, text: &str, tag: &'static str, trainable: bool) {
        if !text.is_empty() {
            segs.push(EncodeSegment {
                text: text.to_string(),
                allow_special: false,
                trainable,
                tag,
            });
        }
    }

    fn render_system(
        segs: &mut Vec<EncodeSegment>,
        m: &ChatMessage,
        tools: Option<&[ToolDefinition]>,
    ) {
        Self::sp(segs, &format!("{IM_START}system\n"), "sys/role", false);
        let mut content_segs = Vec::new();
        Self::render_content(&mut content_segs, &m.content, "sys/content", false);
        let has_content = content_segs.iter().any(|s| !s.text.is_empty());
        segs.extend(content_segs);
        if let Some(tools) = tools {
            if !tools.is_empty() {
                if has_content {
                    Self::sp(segs, "\n\n", "sys/sep", false);
                }
                Self::render_tools_block(segs, tools);
            }
        }
        Self::sp(segs, &format!("{IM_END}\n"), "sys/role", false);
    }

    fn render_user(segs: &mut Vec<EncodeSegment>, m: &ChatMessage) {
        Self::sp(segs, &format!("{IM_START}user\n"), "user/role", false);
        Self::render_content(segs, &m.content, "user/content", false);
        Self::sp(segs, &format!("{IM_END}\n"), "user/role", false);
    }

    fn render_tool(segs: &mut Vec<EncodeSegment>, m: &ChatMessage) {
        Self::sp(segs, &format!("{IM_START}tool\n"), "tool/role", false);
        Self::render_content(segs, &m.content, "tool/content", false);
        Self::sp(segs, &format!("\n{IM_END}\n"), "tool/role", false);
    }

    fn render_assistant(
        segs: &mut Vec<EncodeSegment>,
        m: &ChatMessage,
        thinking_off: bool,
        strict_arguments: bool,
    ) -> Result<()> {
        Self::sp(segs, &format!("{IM_START}assistant\n"), "asst/role", false);

        // Canonicalize outer whitespace of leading/trailing non-special content segments.
        let mut content_block = Vec::new();
        Self::render_content(&mut content_block, &m.content, "asst/content", true);
        for seg in &mut content_block {
            if seg.text.is_empty() {
                continue;
            }
            if seg.allow_special {
                break;
            }
            seg.text = seg.text.trim_start().to_string();
            if !seg.text.is_empty() {
                break;
            }
        }
        for seg in content_block.iter_mut().rev() {
            if seg.text.is_empty() {
                continue;
            }
            if seg.allow_special {
                break;
            }
            seg.text = seg.text.trim_end().to_string();
            if !seg.text.is_empty() {
                break;
            }
        }

        let reasoning_text = m
            .reasoning_content
            .as_deref()
            .unwrap_or("")
            .trim();

        Self::sp(segs, THINK_OPEN, "asst/think", false);
        Self::dt(segs, reasoning_text, "asst/think", true);
        Self::sp(
            segs,
            THINK_CLOSE,
            "asst/think",
            !(thinking_off && reasoning_text.is_empty()),
        );

        segs.extend(content_block);
        for tc in &m.tool_calls {
            Self::render_tool_call(segs, tc, strict_arguments)?;
        }

        Self::sp(segs, IM_END, "asst/role", true);
        Self::sp(segs, "\n", "asst/role", false);
        Ok(())
    }

    fn render_tool_call(
        segs: &mut Vec<EncodeSegment>,
        tc: &ToolCall,
        strict_arguments: bool,
    ) -> Result<()> {
        let pairs = Self::normalize_arguments(&tc.arguments, strict_arguments)?;
        // Keep the entire XML-ish function/parameter body in ONE data segment so BPE merges
        // across `<function=`, `name`, `>` match continuous tokenization exactly.
        let mut body = String::new();
        body.push_str("<function=");
        body.push_str(&tc.name);
        body.push_str(">\n");
        for (k, v) in pairs {
            body.push_str("<parameter=");
            body.push_str(&k);
            body.push_str(">\n");
            body.push_str(&value_as_text(&v));
            body.push_str("\n</parameter>\n");
        }
        body.push_str("</function>\n");

        Self::sp(segs, &format!("{TOOL_CALL_OPEN}\n"), "tc/open", true);
        Self::dt(segs, &body, "tc/body", true);
        Self::sp(segs, TOOL_CALL_CLOSE, "tc/close", true);
        Ok(())
    }

    fn normalize_arguments(
        args: &ToolArguments,
        strict: bool,
    ) -> Result<Vec<(String, Value)>> {
        match args {
            ToolArguments::Map(map) => Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
            ToolArguments::Pairs(pairs) => Ok(pairs.clone()),
            ToolArguments::JsonString(s) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return Ok(Vec::new());
                }
                match serde_json::from_str::<Value>(trimmed) {
                    Ok(Value::Object(map)) => {
                        Ok(map.into_iter().collect())
                    }
                    Ok(Value::Array(items)) => {
                        let mut out = Vec::new();
                        for item in items {
                            if let Value::Object(map) = item {
                                out.extend(map);
                            } else if strict {
                                return Err(Error::Chat(format!(
                                    "list tool argument element must be object, got {item}"
                                )));
                            }
                        }
                        Ok(out)
                    }
                    Ok(other) => {
                        if strict {
                            Err(Error::Chat(format!(
                                "tool arguments JSON must be object or array of objects, got {other}"
                            )))
                        } else {
                            Ok(vec![(String::new(), other)])
                        }
                    }
                    Err(e) => {
                        if strict {
                            Err(Error::Chat(format!(
                                "tool arguments not valid JSON ({e}): {s:?}"
                            )))
                        } else {
                            Ok(vec![(String::new(), Value::String(s.clone()))])
                        }
                    }
                }
            }
        }
    }

    fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools: &[ToolDefinition]) {
        Self::sp(
            segs,
            "# Tools\n\n\
             You may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n",
            "tools/prose",
            false,
        );
        for tool in tools {
            let schema_json = serde_json::to_string(&tool.to_openai_json()).unwrap_or_default();
            Self::dt(segs, &schema_json, "tools/schema", false);
            Self::sp(segs, "\n", "tools/sep", false);
        }
        Self::sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            "tools/prose2",
            false,
        );
        Self::sp(segs, &format!("{TOOL_CALL_OPEN}\n"), "tools/ex", false);
        Self::dt(
            segs,
            "<function={function-name}>\n\
             <parameter={parameter-name}>\n\
             {parameter-value}\n\
             </parameter>\n\
             </function>\n",
            "tools/ex",
            false,
        );
        Self::sp(segs, TOOL_CALL_CLOSE, "tools/ex", false);
    }

    fn render_content(
        segs: &mut Vec<EncodeSegment>,
        content: &MessageContent,
        tag: &'static str,
        trainable: bool,
    ) {
        match content {
            MessageContent::Empty => {}
            MessageContent::Text(s) => Self::dt(segs, s, tag, trainable),
            MessageContent::Json(v) => Self::dt(segs, &value_as_text(v), tag, trainable),
            MessageContent::Parts(parts) => {
                for p in parts {
                    match p {
                        ContentPart::Text { text } => Self::dt(segs, text, tag, trainable),
                        ContentPart::Image => Self::sp(
                            segs,
                            &format!("{VISION_START}{IMAGE_PAD}{VISION_END}"),
                            "content/image",
                            false,
                        ),
                        ContentPart::Video => Self::sp(
                            segs,
                            &format!("{VISION_START}{VIDEO_PAD}{VISION_END}"),
                            "content/video",
                            false,
                        ),
                        ContentPart::Audio => Self::sp(
                            segs,
                            &format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}"),
                            "content/audio",
                            false,
                        ),
                    }
                }
            }
        }
    }
}

fn value_as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

// ---------------------------------------------------------------------------
// Assistant Response Parsing (Thinking Blocks + Tool Calls, ID & Text + Streaming)
// ---------------------------------------------------------------------------

/// A parsed XML tool call emitted by Qwen4.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// Structured assistant response parsed from generated token IDs or text.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ParsedAssistantResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

fn tool_call_regex() -> Regex {
    Regex::new(
        r"(?s)^<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>$",
    )
    .expect("valid tool call regex")
}

fn tool_call_find_regex() -> Regex {
    Regex::new(
        r"(?s)<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>",
    )
    .expect("valid tool call search regex")
}

fn parameter_regex() -> Regex {
    Regex::new(r"(?s)(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>")
        .expect("valid parameter regex")
}

/// Infer JSON Schema primitive type from a property schema (matching `qwen4_detector._schema_type`).
fn schema_type(schema: Option<&Value>) -> Option<&'static str> {
    let obj = schema?.as_object()?;
    if let Some(t) = obj.get("type") {
        if let Some(s) = t.as_str() {
            return match s.to_ascii_lowercase().as_str() {
                "string" => Some("string"),
                "integer" => Some("integer"),
                "number" => Some("number"),
                "boolean" => Some("boolean"),
                "object" => Some("object"),
                "array" => Some("array"),
                "null" => Some("null"),
                _ => None,
            };
        }
        if let Some(arr) = t.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.eq_ignore_ascii_case("null") {
                        return schema_type(Some(&serde_json::json!({"type": s})));
                    }
                }
            }
            return Some("null");
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(choices) = obj.get(union_key).and_then(Value::as_array) {
            for c in choices {
                if let Some(kind) = schema_type(Some(c)) {
                    if kind != "null" {
                        return Some(kind);
                    }
                }
            }
        }
    }
    if obj.contains_key("properties") {
        return Some("object");
    }
    if obj.contains_key("items") {
        return Some("array");
    }
    None
}

fn decode_parameter_value(raw: &str, prop_schema: Option<&Value>) -> Value {
    let kind = schema_type(prop_schema);
    if kind == Some("string") {
        return Value::String(raw.to_string());
    }
    let parsed: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(_) => return Value::String(raw.to_string()),
    };
    match kind {
        Some("integer") => {
            if parsed.is_i64() || parsed.is_u64() {
                parsed
            } else if let Some(f) = parsed.as_f64() {
                if f.fract() == 0.0 && f.is_finite() {
                    Value::from(f as i64)
                } else {
                    Value::String(raw.to_string())
                }
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("number") => {
            if parsed.is_number() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("boolean") => {
            if parsed.is_boolean() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("object") => {
            if parsed.is_object() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("array") => {
            if parsed.is_array() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("null") => {
            if parsed.is_null() {
                Value::Null
            } else {
                Value::String(raw.to_string())
            }
        }
        _ => parsed,
    }
}

fn tool_property_schemas<'a>(
    func_name: &str,
    tools: Option<&'a [ToolDefinition]>,
) -> Option<&'a Map<String, Value>> {
    let tools = tools?;
    let def = tools.iter().find(|t| t.name == func_name)?;
    def.parameters
        .as_ref()?
        .get("properties")?
        .as_object()
}

fn parse_parameters(body: &str, prop_schemas: Option<&Map<String, Value>>) -> Map<String, Value> {
    let re = parameter_regex();
    let mut args = Map::new();
    for cap in re.captures_iter(body) {
        let key = cap.name("key").map(|m| m.as_str()).unwrap_or("").to_string();
        let val = cap.name("value").map(|m| m.as_str()).unwrap_or("");
        let schema = prop_schemas.and_then(|m| m.get(&key));
        args.insert(key, decode_parameter_value(val, schema));
    }
    args
}

/// Parse an assistant response directly from generated token IDs using control-token boundaries,
/// matching `encoding_qwen4.parse_assistant_response_ids`.
///
/// - `prefilled_think = false`: expects full body starting with optional `<think>` token ID.
/// - `prefilled_think = true`: generation started right after prompt-prefilled `<think>`, so
///   the token stream begins inside the thinking block up to the first `</think>` token ID.
/// - Literal `<think>` / `<tool_call>` strings inside ordinary text are NOT control token IDs
///   and therefore cannot corrupt parsing.
pub fn parse_assistant_response_ids<T: Qwen4TokenizerProtocol>(
    token_ids: &[u32],
    tokenizer: &T,
    tools: Option<&[ToolDefinition]>,
    prefilled_think: bool,
) -> Result<ParsedAssistantResponse> {
    let resolve_ctrl = |tag: &str| -> Result<u32> {
        let encoded = tokenizer.tokenize_segment(tag, true)?;
        if encoded.len() != 1 {
            return Err(Error::Chat(format!(
                "control token {tag:?} must encode to 1 ID, got {encoded:?}"
            )));
        }
        Ok(encoded[0])
    };

    let think_o = resolve_ctrl(THINK_OPEN)?;
    let think_c = resolve_ctrl(THINK_CLOSE)?;
    let tc_o = resolve_ctrl(TOOL_CALL_OPEN)?;
    let tc_c = resolve_ctrl(TOOL_CALL_CLOSE)?;
    let im_end = resolve_ctrl(IM_END)?;

    let uniq: HashSet<u32> = [think_o, think_c, tc_o, tc_c, im_end].into_iter().collect();
    if uniq.len() != 5 {
        return Err(Error::Chat(
            "protocol control token IDs must be distinct".into(),
        ));
    }

    let ids = match token_ids.iter().position(|&id| id == im_end) {
        Some(end) => &token_ids[..end],
        None => token_ids,
    };

    let mut reasoning_content = None;
    let mut start = 0usize;

    if prefilled_think {
        let close = ids
            .iter()
            .position(|&id| id == think_c)
            .ok_or_else(|| Error::Chat("incomplete assistant block: missing </think> control ID".into()))?;
        reasoning_content = Some(tokenizer.decode(&ids[..close])?);
        start = close + 1;
    } else if !ids.is_empty() && ids[0] == think_o {
        let close = ids[1..]
            .iter()
            .position(|&id| id == think_c)
            .map(|rel| rel + 1)
            .ok_or_else(|| Error::Chat("incomplete assistant block: missing </think> control ID".into()))?;
        reasoning_content = Some(tokenizer.decode(&ids[1..close])?);
        start = close + 1;
    }

    let first_tc = ids[start..]
        .iter()
        .position(|&id| id == tc_o)
        .map(|rel| start + rel)
        .unwrap_or(ids.len());

    let prefix = tokenizer.decode(&ids[start..first_tc])?;
    let content = if prefix.is_empty() {
        None
    } else {
        Some(prefix)
    };

    let mut tool_calls = Vec::new();
    let tc_re = tool_call_regex();
    let mut pos = first_tc;
    while pos < ids.len() {
        let close = ids[pos + 1..]
            .iter()
            .position(|&id| id == tc_c)
            .map(|rel| pos + 1 + rel)
            .ok_or_else(|| {
                Error::Chat("incomplete assistant block: missing </tool_call> control ID".into())
            })?;
        let inner = tokenizer.decode(&ids[pos + 1..close])?;
        let full = format!("{TOOL_CALL_OPEN}{inner}{TOOL_CALL_CLOSE}");
        let cap = tc_re.captures(&full).ok_or_else(|| {
            Error::Chat(format!("invalid tool-call function/parameter markup: {full:?}"))
        })?;
        let name = cap.name("name").map(|m| m.as_str()).unwrap_or("").to_string();
        let body = cap.name("body").map(|m| m.as_str()).unwrap_or("");
        let prop_schemas = tool_property_schemas(&name, tools);
        tool_calls.push(ParsedToolCall {
            name,
            arguments: parse_parameters(body, prop_schemas),
        });

        pos = ids[close + 1..]
            .iter()
            .position(|&id| id == tc_o)
            .map(|rel| close + 1 + rel)
            .unwrap_or(ids.len());
    }

    Ok(ParsedAssistantResponse {
        reasoning_content,
        content,
        tool_calls,
    })
}

/// Parse an already-decoded assistant response string into thinking block, visible content,
/// and typed XML tool calls (matching `qwen4_detector.py`).
pub fn parse_assistant_response_text(
    text: &str,
    tools: Option<&[ToolDefinition]>,
    prefilled_think: bool,
) -> Result<ParsedAssistantResponse> {
    let trimmed = match text.find(IM_END) {
        Some(idx) => &text[..idx],
        None => text,
    };

    let (reasoning_content, rest) = if prefilled_think {
        if let Some(end) = trimmed.find(THINK_CLOSE) {
            (
                Some(trimmed[..end].to_string()),
                &trimmed[end + THINK_CLOSE.len()..],
            )
        } else {
            return Err(Error::Chat(
                "incomplete assistant text: missing </think>".into(),
            ));
        }
    } else if let Some(after_open) = trimmed.strip_prefix(THINK_OPEN) {
        if let Some(end) = after_open.find(THINK_CLOSE) {
            (
                Some(after_open[..end].to_string()),
                &after_open[end + THINK_CLOSE.len()..],
            )
        } else {
            return Err(Error::Chat(
                "incomplete assistant text: missing </think>".into(),
            ));
        }
    } else {
        (None, trimmed)
    };

    let Some(open_pos) = rest.find(TOOL_CALL_OPEN) else {
        return Ok(ParsedAssistantResponse {
            reasoning_content,
            content: if rest.is_empty() {
                None
            } else {
                Some(rest.to_string())
            },
            tool_calls: Vec::new(),
        });
    };

    let normal = &rest[..open_pos];
    let tc_region = &rest[open_pos..];
    let re = tool_call_find_regex();
    let mut tool_calls = Vec::new();
    for cap in re.captures_iter(tc_region) {
        let name = cap
            .name("name")
            .map(|m| m.as_str().trim())
            .unwrap_or("")
            .to_string();
        if name.is_empty() {
            continue;
        }
        let body = cap
            .name("body")
            .map(|m| m.as_str())
            .unwrap_or("")
            .replace("\r\n", "\n");
        let prop_schemas = tool_property_schemas(&name, tools);
        tool_calls.push(ParsedToolCall {
            name,
            arguments: parse_parameters(&body, prop_schemas),
        });
    }

    Ok(ParsedAssistantResponse {
        reasoning_content,
        content: if normal.is_empty() {
            None
        } else {
            Some(normal.to_string())
        },
        tool_calls,
    })
}

// ---------------------------------------------------------------------------
// Streaming Incremental Response Parser (Thinking + Content + Tool Calls)
// ---------------------------------------------------------------------------

/// Incremental delta emitted by [`StreamingResponseParser::push`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StreamingDelta {
    pub reasoning_delta: String,
    pub content_delta: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamPhase {
    Thinking,
    Content,
    ToolCalls,
}

/// Streaming parser for Qwen4 assistant generation that separates `<think>...</think>`,
/// visible text content, and `<tool_call>...</tool_call>` blocks without leaking partial tags.
#[derive(Debug)]
pub struct StreamingResponseParser {
    phase: StreamPhase,
    buffer: String,
    emitted_tool_calls: usize,
    tools: Vec<ToolDefinition>,
}

impl StreamingResponseParser {
    /// Create a new streaming parser.
    ///
    /// Set `in_thinking = true` when generation was prompted with `<think>` (i.e., `reasoning_effort != Off`),
    /// or `false` when `reasoning_effort == Off` (`<think></think>` already prefilled).
    pub fn new(in_thinking: bool, tools: Vec<ToolDefinition>) -> Self {
        Self {
            phase: if in_thinking {
                StreamPhase::Thinking
            } else {
                StreamPhase::Content
            },
            buffer: String::new(),
            emitted_tool_calls: 0,
            tools,
        }
    }

    /// Feed the next decoded text chunk and receive incremental reasoning/content/tool deltas.
    pub fn push(&mut self, chunk: &str) -> StreamingDelta {
        let mut delta = StreamingDelta::default();
        if chunk.is_empty() {
            return delta;
        }
        self.buffer.push_str(chunk);

        loop {
            match self.phase {
                StreamPhase::Thinking => {
                    if let Some(close_idx) = self.buffer.find(THINK_CLOSE) {
                        delta.reasoning_delta.push_str(&self.buffer[..close_idx]);
                        let after = close_idx + THINK_CLOSE.len();
                        self.buffer.drain(..after);
                        self.phase = StreamPhase::Content;
                        continue;
                    }
                    let hold = partial_suffix_len(&self.buffer, THINK_CLOSE);
                    let emit_len = self.buffer.len() - hold;
                    if emit_len > 0 {
                        delta.reasoning_delta.push_str(&self.buffer[..emit_len]);
                        self.buffer.drain(..emit_len);
                    }
                    break;
                }
                StreamPhase::Content => {
                    if let Some(open_idx) = self.buffer.find(TOOL_CALL_OPEN) {
                        delta.content_delta.push_str(&self.buffer[..open_idx]);
                        self.buffer.drain(..open_idx);
                        self.phase = StreamPhase::ToolCalls;
                        continue;
                    }
                    let hold = partial_suffix_len(&self.buffer, TOOL_CALL_OPEN);
                    let emit_len = self.buffer.len() - hold;
                    if emit_len > 0 {
                        delta.content_delta.push_str(&self.buffer[..emit_len]);
                        self.buffer.drain(..emit_len);
                    }
                    break;
                }
                StreamPhase::ToolCalls => {
                    let re = tool_call_find_regex();
                    let all: Vec<ParsedToolCall> = re
                        .captures_iter(&self.buffer)
                        .filter_map(|cap| {
                            let name = cap.name("name")?.as_str().trim().to_string();
                            if name.is_empty() {
                                return None;
                            }
                            let body = cap
                                .name("body")
                                .map(|m| m.as_str())
                                .unwrap_or("")
                                .replace("\r\n", "\n");
                            let schemas = tool_property_schemas(&name, Some(&self.tools));
                            Some(ParsedToolCall {
                                name,
                                arguments: parse_parameters(&body, schemas),
                            })
                        })
                        .collect();
                    if all.len() > self.emitted_tool_calls {
                        delta
                            .tool_calls
                            .extend(all[self.emitted_tool_calls..].iter().cloned());
                        self.emitted_tool_calls = all.len();
                    }
                    break;
                }
            }
        }
        delta
    }

    /// Flush any remaining buffered characters at end-of-stream.
    pub fn finish(&mut self) -> StreamingDelta {
        let mut delta = StreamingDelta::default();
        match self.phase {
            StreamPhase::Thinking => {
                if !self.buffer.is_empty() {
                    delta.reasoning_delta.push_str(&self.buffer);
                    self.buffer.clear();
                }
            }
            StreamPhase::Content => {
                if !self.buffer.is_empty() {
                    delta.content_delta.push_str(&self.buffer);
                    self.buffer.clear();
                }
            }
            StreamPhase::ToolCalls => {
                // Any complete tool calls were already emitted in `push`.
            }
        }
        delta
    }
}

/// Length of the longest suffix of `text` that is a proper prefix of `tag`.
fn partial_suffix_len(text: &str, tag: &str) -> usize {
    let max_len = text.len().min(tag.len().saturating_sub(1));
    for size in (1..=max_len).rev() {
        if text.is_char_boundary(text.len() - size) && tag.starts_with(&text[text.len() - size..]) {
            return size;
        }
    }
    0
}
