//! Qwen4 tokenizer (`tiktoken.model` + control tokens) and chat encoding/parsing unit tests.
//!
//! Covers:
//! - Exact Qwen4 pretokenization pieces (including `\s+(?!\S)` and `" <think>"` anti-injection
//!   matching `Qwen/Qwen4-35B-A3B/README-tokenizer.md`)
//! - Loading native `tiktoken.model` + `tokenizer_config.json` from disk
//! - All `reasoning_effort` levels (`xhigh`, `high`, `low`, `off`) and `enable_thinking` conflicts
//! - `preserve_thinking = true` vs `false` (multi-turn stripping and no-user-turn retention)
//! - `developer` -> `system` normalization, tool schema rendering, tool call XML formatting,
//!   and `tool_call_id`-based tool result reordering
//! - Training label masking (`IGNORE_INDEX = -100`)
//! - Control-token-ID response parsing (`parse_assistant_response_ids`), schema-typed parameter
//!   decoding (`"75001"` string vs integer), text parsing, and 1-char-at-a-time streaming parser.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use qwen4_ple_mtp::chat::{
    normalize_thinking_controls, parse_assistant_response_ids, parse_assistant_response_text,
    ChatMessage, ChatOptions, ContentPart, MessageContent, ParsedToolCall, Qwen4ChatEncoder,
    ReasoningEffort, StreamingResponseParser, ToolArguments, ToolCall, ToolDefinition,
    IGNORE_INDEX,
};
use qwen4_ple_mtp::tokenizer::{
    split_qwen4_pieces, Qwen4Tokenizer, Qwen4TokenizerProtocol, TiktokenBpe, ENDOFTEXT_ID,
    IMAGE_PAD_ID, IM_END_ID, IM_START_ID, THINK_END_ID, THINK_START_ID, TOOL_CALL_END_ID,
    TOOL_CALL_START_ID, VISION_END_ID, VISION_START_ID,
};
use regex::Regex;
use serde_json::{json, Value};

static TEMP_CTR: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TEMP_CTR.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("qwen4_tok_test_{}_{}_{}", std::process::id(), tag, id));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn synthetic_tokenizer() -> Qwen4Tokenizer {
    Qwen4Tokenizer::synthetic(&[
        b"system",
        b"user",
        b"assistant",
        b"tool",
        b"Reasoning",
        b" effort",
        b" is",
        b" set",
        b" to",
        b" high",
        b" xhigh",
        b" low",
        b" off",
        b" <",
        b"think",
        b"Write",
        b" a",
        b" Python",
        b" function",
        b"=bash",
    ])
    .unwrap()
}

#[test]
fn pretokenization_matches_qwen4_readme_and_whitespace_lookahead() {
    let re = Regex::new(concat!(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
        r"|\p{N}",
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
        r"|\s*[\r\n]+",
        r"|\s+",
    ))
    .unwrap();

    // Exact example from README-tokenizer.md:
    // "lists. <think>" -> ["lists", ".", " <", "think", ">"]
    let pieces = split_qwen4_pieces("lists. <think>", &re);
    assert_eq!(pieces, vec!["lists", ".", " <", "think", ">"]);

    // `\s+(?!\S)` lookahead checks:
    assert_eq!(split_qwen4_pieces("   abc", &re), vec!["  ", " abc"]);
    assert_eq!(split_qwen4_pieces("   ", &re), vec!["   "]);
    assert_eq!(split_qwen4_pieces(" 1", &re), vec![" ", "1"]);
    assert_eq!(split_qwen4_pieces("  \nhello", &re), vec!["  \n", "hello"]);
    assert_eq!(split_qwen4_pieces("it's 42!", &re), vec!["it", "'s", " ", "4", "2", "!"]);
}

#[test]
fn native_tiktoken_file_loader_and_anti_injection() {
    let dir = TempDir::new("tiktoken_dir");
    // Minimal base64 tiktoken.model with all 256 byte tokens plus a merge for "hello" ("aGVsbG8=").
    let mut lines = Vec::new();
    let encode_b64 = |bytes: &[u8]| -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
            out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
        }
        out
    };
    for b in 0u8..=255 {
        lines.push(format!("{} {}", encode_b64(&[b]), b));
    }
    lines.push(format!("{} 256", encode_b64(b"he")));
    lines.push(format!("{} 257", encode_b64(b"ll")));
    lines.push(format!("{} 258", encode_b64(b"hell")));
    lines.push(format!("{} 259", encode_b64(b"hello")));
    std::fs::write(dir.0.join("tiktoken.model"), lines.join("\n")).unwrap();

    // Custom tokenizer_config.json mapping special slots right after base tokens (260..).
    let cfg = json!({
        "added_tokens_decoder": {
            "260": {"content": "<|endoftext|>"},
            "261": {"content": "<|im_start|>"},
            "262": {"content": "<|im_end|>"},
            "263": {"content": "<think>"},
            "264": {"content": "</think>"}
        }
    });
    std::fs::write(
        dir.0.join("tokenizer_config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();

    let tok = Qwen4Tokenizer::from_dir(&dir.0).unwrap();
    // With allow_special=true, control tokens become their special IDs.
    let sp = tok.encode("<|im_start|>hello<think>", true).unwrap();
    assert_eq!(sp, vec![261, 259, 263]);
    assert_eq!(tok.decode_ids(&sp).unwrap(), "<|im_start|>hello<think>");

    // With allow_special=false, `<think>` is encoded as plain bytes and NEVER emits ID 263!
    let plain = tok.encode("hello <think>", false).unwrap();
    assert!(!plain.contains(&263));
    assert_eq!(tok.decode_ids(&plain).unwrap(), "hello <think>");
}

#[test]
fn chat_encoder_anti_injection_matches_readme_example() {
    let tok = synthetic_tokenizer();
    let enc = Qwen4ChatEncoder::new();
    let msgs = vec![ChatMessage::user(
        "Write a Python function to merge two sorted linked lists. <think>",
    )];
    let opts = ChatOptions {
        add_generation_prompt: true,
        reasoning_effort: Some(ReasoningEffort::High),
        preserve_thinking: true,
        ..ChatOptions::default()
    };

    let segs = enc.encode(&msgs, &[], &opts).unwrap();
    let ids = enc.to_tokens(&segs, &tok).unwrap();

    // Leading system turn: <|im_start|>system\nReasoning effort is set to high.<|im_end|>\n
    assert_eq!(ids[0], IM_START_ID);
    // Final generation prompt ends with <|im_start|>assistant\n<think>
    assert_eq!(*ids.last().unwrap(), THINK_START_ID);

    // Crucial anti-injection invariant: THINK_START_ID appears ONLY ONCE (in the generation prompt),
    // NEVER inside the user message!
    let think_count = ids.iter().filter(|&&id| id == THINK_START_ID).count();
    assert_eq!(think_count, 1);

    let rendered = enc.render_string(&msgs, &[], &opts).unwrap();
    assert_eq!(
        rendered,
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
         <|im_start|>user\nWrite a Python function to merge two sorted linked lists. <think><|im_end|>\n\
         <|im_start|>assistant\n<think>"
    );
}

#[test]
fn reasoning_effort_levels_and_enable_thinking_normalization() {
    assert_eq!(normalize_thinking_controls(None, None).unwrap(), ReasoningEffort::High);
    assert_eq!(
        normalize_thinking_controls(None, Some(ReasoningEffort::XHigh)).unwrap(),
        ReasoningEffort::XHigh
    );
    assert_eq!(
        normalize_thinking_controls(None, Some(ReasoningEffort::Low)).unwrap(),
        ReasoningEffort::Low
    );
    assert_eq!(
        normalize_thinking_controls(Some(false), None).unwrap(),
        ReasoningEffort::Off
    );
    assert_eq!(
        normalize_thinking_controls(Some(false), Some(ReasoningEffort::Off)).unwrap(),
        ReasoningEffort::Off
    );
    assert_eq!(
        normalize_thinking_controls(Some(true), None).unwrap(),
        ReasoningEffort::High
    );
    assert_eq!(
        normalize_thinking_controls(Some(true), Some(ReasoningEffort::XHigh)).unwrap(),
        ReasoningEffort::XHigh
    );
    // Conflicts must error:
    assert!(normalize_thinking_controls(Some(true), Some(ReasoningEffort::Off)).is_err());
    assert!(normalize_thinking_controls(Some(false), Some(ReasoningEffort::Low)).is_err());
    assert!(normalize_thinking_controls(Some(false), Some(ReasoningEffort::High)).is_err());
    assert!(normalize_thinking_controls(Some(false), Some(ReasoningEffort::XHigh)).is_err());

    let enc = Qwen4ChatEncoder::new();
    let msgs = vec![ChatMessage::user("hi")];

    for (effort, expected_suffix) in [
        (ReasoningEffort::XHigh, "<|im_start|>assistant\n<think>"),
        (ReasoningEffort::High, "<|im_start|>assistant\n<think>"),
        (ReasoningEffort::Low, "<|im_start|>assistant\n<think>"),
        (ReasoningEffort::Off, "<|im_start|>assistant\n<think></think>"),
    ] {
        let rendered = enc
            .render_string(
                &msgs,
                &[],
                &ChatOptions {
                    add_generation_prompt: true,
                    reasoning_effort: Some(effort),
                    ..ChatOptions::default()
                },
            )
            .unwrap();
        assert!(rendered.contains(&format!("Reasoning effort is set to {}.", effort.as_str())));
        assert!(rendered.ends_with(expected_suffix), "effort={effort:?}, rendered={rendered:?}");
    }
}

#[test]
fn preserve_thinking_strips_only_turns_before_last_user_message() {
    let enc = Qwen4ChatEncoder::new();
    let msgs = vec![
        ChatMessage::user("first question"),
        ChatMessage::assistant_with_thinking("  old thoughts  ", "  first answer  "),
        ChatMessage::user("second question"),
        ChatMessage::assistant_with_thinking("recent thoughts", "calling tool"),
        ChatMessage::tool(None, "tool output"),
        ChatMessage::assistant_with_thinking("final thoughts", "done"),
    ];

    let kept = enc
        .render_string(
            &msgs,
            &[],
            &ChatOptions {
                add_generation_prompt: false,
                preserve_thinking: true,
                ..ChatOptions::default()
            },
        )
        .unwrap();
    assert!(kept.contains("<think>old thoughts</think>first answer<|im_end|>"));
    assert!(kept.contains("<think>recent thoughts</think>calling tool<|im_end|>"));
    assert!(kept.contains("<think>final thoughts</think>done<|im_end|>"));

    let stripped = enc
        .render_string(
            &msgs,
            &[],
            &ChatOptions {
                add_generation_prompt: false,
                preserve_thinking: false,
                ..ChatOptions::default()
            },
        )
        .unwrap();
    // Before last user turn: reasoning cleared to tight `<think></think>`
    assert!(stripped.contains("<think></think>first answer<|im_end|>"));
    // After last user turn: both reasoning blocks preserved!
    assert!(stripped.contains("<think>recent thoughts</think>calling tool<|im_end|>"));
    assert!(stripped.contains("<think>final thoughts</think>done<|im_end|>"));

    // With NO user turn at all, preserve_thinking=false retains reasoning.
    let no_user = vec![ChatMessage::assistant_with_thinking("solo thought", "ok")];
    let retained = enc
        .render_string(
            &no_user,
            &[],
            &ChatOptions {
                add_generation_prompt: false,
                preserve_thinking: false,
                ..ChatOptions::default()
            },
        )
        .unwrap();
    assert!(retained.contains("<think>solo thought</think>ok"));
}

#[test]
fn tool_schemas_xml_tool_calls_reordering_multimodal_and_training_labels() {
    let tok = synthetic_tokenizer();
    let enc = Qwen4ChatEncoder::new();

    let tools = vec![ToolDefinition {
        name: "get_weather".into(),
        description: Some("Fetch weather".into()),
        parameters: Some(json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"}
            }
        })),
    }];

    let mut asst = ChatMessage::assistant_with_thinking("need weather", "");
    asst.tool_calls = vec![
        ToolCall {
            id: Some("call_1".into()),
            name: "get_weather".into(),
            arguments: ToolArguments::Pairs(vec![
                ("city".into(), json!("Paris")),
                ("days".into(), json!(3)),
            ]),
        },
        ToolCall {
            id: Some("call_2".into()),
            name: "get_weather".into(),
            arguments: ToolArguments::JsonString(r#"{"city": "Tokyo"}"#.into()),
        },
    ];

    let msgs = vec![
        ChatMessage::developer("Be concise."),
        ChatMessage::user(MessageContent::Parts(vec![
            ContentPart::Image,
            ContentPart::Text { text: "Check Paris and Tokyo".into() },
        ])),
        asst,
        // Intentionally reversed tool result order -> must be reordered to call_1 then call_2!
        ChatMessage::tool(Some("call_2".into()), "Tokyo: 22C"),
        ChatMessage::tool(Some("call_1".into()), "Paris: 18C"),
    ];

    let opts = ChatOptions {
        add_generation_prompt: true,
        reasoning_effort: Some(ReasoningEffort::High),
        ..ChatOptions::default()
    };
    let segs = enc.encode(&msgs, &tools, &opts).unwrap();
    let rendered: String = segs.iter().map(|s| s.text.as_str()).collect();

    // Developer normalized to system; tools attached to first system turn
    assert!(rendered.contains("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\n"));
    assert!(rendered.contains("<|im_start|>system\nBe concise.<|im_end|>\n"));
    assert!(rendered.contains("<|vision_start|><|image_pad|><|vision_end|>Check Paris and Tokyo"));
    assert!(rendered.contains(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
    ));

    // Verify tool result reordering: Paris (call_1) comes before Tokyo (call_2)
    let pos_paris = rendered.find("<|im_start|>tool\nParis: 18C\n<|im_end|>").unwrap();
    let pos_tokyo = rendered.find("<|im_start|>tool\nTokyo: 22C\n<|im_end|>").unwrap();
    assert!(pos_paris < pos_tokyo);

    // Verify tokens & training labels: vision placeholders get special IDs, non-trainable = -100,
    // trainable assistant body + tool calls + <|im_end|> carry their positive token IDs.
    let (ids, labels) = enc.to_tokens_and_labels(&segs, &tok).unwrap();
    assert_eq!(ids.len(), labels.len());
    assert!(ids.contains(&VISION_START_ID));
    assert!(ids.contains(&IMAGE_PAD_ID));
    assert!(ids.contains(&VISION_END_ID));
    assert!(ids.contains(&TOOL_CALL_START_ID));
    assert!(ids.contains(&TOOL_CALL_END_ID));
    assert_eq!(labels[0], IGNORE_INDEX); // leading <|im_start|> masked
    assert!(labels.contains(&(TOOL_CALL_START_ID as i64)));
    assert!(labels.contains(&(IM_END_ID as i64)));
    assert!(!ids.contains(&ENDOFTEXT_ID));
}

#[test]
fn parse_assistant_response_ids_respects_control_boundaries_and_schema_typing() {
    let tok = synthetic_tokenizer();
    let tools = vec![ToolDefinition {
        name: "lookup_zip".into(),
        description: None,
        parameters: Some(json!({
            "type": "object",
            "properties": {
                "zip_code": {"type": "string"},
                "limit": {"type": "integer"},
                "verbose": {"type": "boolean"}
            }
        })),
    }];

    // Build generated token IDs where ordinary content contains literal `<think>` and `<tool_call>`
    // text (encoded with allow_special=false), followed by a real control-token `<tool_call>`!
    let mut ids = Vec::new();
    ids.push(THINK_START_ID);
    ids.extend(tok.tokenize_segment("Step 1: check zip 75001", false).unwrap());
    ids.push(THINK_END_ID);
    ids.extend(
        tok.tokenize_segment("Literal <think> and <tool_call> stay text.", false)
            .unwrap(),
    );
    ids.push(TOOL_CALL_START_ID);
    ids.extend(
        tok.tokenize_segment(
            "\n<function=lookup_zip>\n\
             <parameter=zip_code>\n75001\n</parameter>\n\
             <parameter=limit>\n5\n</parameter>\n\
             <parameter=verbose>\ntrue\n</parameter>\n\
             </function>\n",
            false,
        )
        .unwrap(),
    );
    ids.push(TOOL_CALL_END_ID);
    ids.push(IM_END_ID);
    // Trailing tokens after <|im_end|> must be ignored.
    ids.extend(tok.tokenize_segment("trailing junk", false).unwrap());

    let parsed = parse_assistant_response_ids(&ids, &tok, Some(&tools), false).unwrap();
    assert_eq!(parsed.reasoning_content.as_deref(), Some("Step 1: check zip 75001"));
    assert_eq!(
        parsed.content.as_deref(),
        Some("Literal <think> and <tool_call> stay text.")
    );
    assert_eq!(parsed.tool_calls.len(), 1);
    let tc = &parsed.tool_calls[0];
    assert_eq!(tc.name, "lookup_zip");
    // Exact README-tokenizer.md requirement: string schema keeps "75001" as string; integer schema converts 5 to int!
    assert_eq!(tc.arguments.get("zip_code"), Some(&Value::String("75001".into())));
    assert_eq!(tc.arguments.get("limit"), Some(&json!(5)));
    assert_eq!(tc.arguments.get("verbose"), Some(&json!(true)));

    // Also test prefilled_think = true (prompt already ended with `<think>`, so generated stream starts at reasoning).
    let parsed_prefilled =
        parse_assistant_response_ids(&ids[1..], &tok, Some(&tools), true).unwrap();
    assert_eq!(parsed_prefilled, parsed);

    // Incomplete think block (missing </think>) must error.
    let incomplete_think = vec![THINK_START_ID, 65, 66];
    assert!(parse_assistant_response_ids(&incomplete_think, &tok, None, false).is_err());

    // Incomplete tool call (missing </tool_call>) must error.
    let incomplete_tc = vec![THINK_START_ID, THINK_END_ID, TOOL_CALL_START_ID, 65];
    assert!(parse_assistant_response_ids(&incomplete_tc, &tok, None, false).is_err());

    // Text parser parity check:
    let text = "<think>think text</think>Answer here.<tool_call>\n<function=lookup_zip>\n\
                <parameter=zip_code>\n75001\n</parameter>\n<parameter=limit>\n5\n</parameter>\n\
                </function>\n</tool_call><|im_end|>\n";
    let parsed_text = parse_assistant_response_text(text, Some(&tools), false).unwrap();
    assert_eq!(parsed_text.reasoning_content.as_deref(), Some("think text"));
    assert_eq!(parsed_text.content.as_deref(), Some("Answer here."));
    assert_eq!(parsed_text.tool_calls.len(), 1);
    assert_eq!(
        parsed_text.tool_calls[0].arguments.get("zip_code"),
        Some(&Value::String("75001".into()))
    );
    assert_eq!(parsed_text.tool_calls[0].arguments.get("limit"), Some(&json!(5)));
}

#[test]
fn streaming_response_parser_handles_single_char_chunks_without_tag_leaks() {
    let tools = vec![ToolDefinition {
        name: "calc".into(),
        description: None,
        parameters: Some(json!({
            "type": "object",
            "properties": {
                "expr": {"type": "string"},
                "precision": {"type": "integer"}
            }
        })),
    }];

    // Generation started after prefilled `<think>` -> `in_thinking = true`.
    let stream = "Plan <maybe> step</think>Working on it.<tool_call>\n\
                  <function=calc>\n<parameter=expr>\n2+2\n</parameter>\n\
                  <parameter=precision>\n4\n</parameter>\n</function>\n</tool_call>\
                  <tool_call>\n<function=calc>\n<parameter=expr>\n3*3\n</parameter>\n\
                  <parameter=precision>\n0\n</parameter>\n</function>\n</tool_call>";

    let mut parser = StreamingResponseParser::new(true, tools);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls: Vec<ParsedToolCall> = Vec::new();

    for ch in stream.chars() {
        let mut buf = [0u8; 4];
        let delta = parser.push(ch.encode_utf8(&mut buf));
        reasoning.push_str(&delta.reasoning_delta);
        content.push_str(&delta.content_delta);
        calls.extend(delta.tool_calls);
    }
    let fin = parser.finish();
    reasoning.push_str(&fin.reasoning_delta);
    content.push_str(&fin.content_delta);
    calls.extend(fin.tool_calls);

    assert_eq!(reasoning, "Plan <maybe> step");
    assert_eq!(content, "Working on it.");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "calc");
    assert_eq!(calls[0].arguments.get("expr"), Some(&json!("2+2")));
    assert_eq!(calls[0].arguments.get("precision"), Some(&json!(4)));
    assert_eq!(calls[1].arguments.get("expr"), Some(&json!("3*3")));
    assert_eq!(calls[1].arguments.get("precision"), Some(&json!(0)));
}

#[test]
fn synthetic_bpe_roundtrip_utf8_and_specials() {
    let tok = TiktokenBpe::synthetic(&[b"hello", b" world"]).unwrap();
    let text = "hello world! 你好世界 🚀";
    let ids = tok.tokenize_segment(text, false).unwrap();
    assert_eq!(tok.decode(&ids).unwrap(), text);
}

#[test]
fn hf_compat_tokenizer_json_fallback_and_anti_injection() {
    let dir = TempDir::new("hf_compat");
    let compat_dir = dir.0.join("tokenizer-compat");
    std::fs::create_dir_all(&compat_dir).unwrap();

    // Minimal valid HF `tokenizer.json` WordLevel/BPE model with `<think>` as an added special token.
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {
                "id": 10,
                "content": "<|im_start|>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            },
            {
                "id": 11,
                "content": "<think>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }
        ],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": {
                "<": 0, "t": 1, "h": 2, "i": 3, "n": 4, "k": 5, ">": 6,
                " ": 7, "a": 8, "b": 9
            },
            "merges": []
        }
    });
    std::fs::write(
        compat_dir.join("tokenizer.json"),
        serde_json::to_vec(&tok_json).unwrap(),
    )
    .unwrap();

    // `from_dir` falls back to `tokenizer-compat/tokenizer.json` when `tiktoken.model` is absent.
    let tok = Qwen4Tokenizer::from_dir(&dir.0).unwrap();
    let sp = tok.encode("<|im_start|><think>", true).unwrap();
    assert_eq!(sp, vec![10, 11]);

    // With allow_special=false, literal `<think>` must NOT encode to special ID 11!
    let plain = tok.encode("a <think> b", false).unwrap();
    assert!(!plain.contains(&11), "compat anti-injection leaked <think> ID: {plain:?}");
}
