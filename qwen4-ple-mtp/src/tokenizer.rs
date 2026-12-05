//! Qwen4 tokenizer supporting both native `tiktoken.model` (recommended by Qwen4)
//! and `tokenizer-compat/tokenizer.json` (HuggingFace compatibility fallback).
//!
//! Matches `Qwen/Qwen4-35B-A3B` (`tokenization_qwen4.py`, `tokenizer_config.json`,
//! `README-tokenizer.md`):
//! - 248,044 base BPE tokens + 276 special/reserved slots = `248,320` total vocab size.
//! - Segment-level `allow_special` flag so data text can NEVER inject protocol control tokens
//!   such as `<|im_end|>`, `<think>`, or `<tool_call>`.

use std::collections::HashMap;
use std::path::Path;

use regex::Regex;
use serde::Deserialize;

use crate::error::{Error, Result};

// ---------------------------------------------------------------------------
// Qwen4 Vocabulary & Control-Token Constants (verified from tokenizer_config.json)
// ---------------------------------------------------------------------------

pub const VOCAB_SIZE: usize = 248_320;
pub const NUM_BASE_TOKENS: usize = 248_044;
pub const NUM_RESERVED_SPECIAL_TOKENS: usize = 276;

pub const ENDOFTEXT_ID: u32 = 248_044;
pub const IM_START_ID: u32 = 248_045;
pub const IM_END_ID: u32 = 248_046;
pub const OBJECT_REF_START_ID: u32 = 248_047;
pub const OBJECT_REF_END_ID: u32 = 248_048;
pub const BOX_START_ID: u32 = 248_049;
pub const BOX_END_ID: u32 = 248_050;
pub const QUAD_START_ID: u32 = 248_051;
pub const QUAD_END_ID: u32 = 248_052;
pub const VISION_START_ID: u32 = 248_053;
pub const VISION_END_ID: u32 = 248_054;
pub const VISION_PAD_ID: u32 = 248_055;
pub const IMAGE_PAD_ID: u32 = 248_056;
pub const VIDEO_PAD_ID: u32 = 248_057;
pub const TOOL_CALL_START_ID: u32 = 248_058;
pub const TOOL_CALL_END_ID: u32 = 248_059;
pub const FIM_PREFIX_ID: u32 = 248_060;
pub const FIM_MIDDLE_ID: u32 = 248_061;
pub const FIM_SUFFIX_ID: u32 = 248_062;
pub const FIM_PAD_ID: u32 = 248_063;
pub const REPO_NAME_ID: u32 = 248_064;
pub const FILE_SEP_ID: u32 = 248_065;
pub const TOOL_RESPONSE_START_ID: u32 = 248_066;
pub const TOOL_RESPONSE_END_ID: u32 = 248_067;
pub const THINK_START_ID: u32 = 248_068;
pub const THINK_END_ID: u32 = 248_069;
pub const AUDIO_START_ID: u32 = 248_070;
pub const AUDIO_END_ID: u32 = 248_071;
pub const TTS_PAD_ID: u32 = 248_072;
pub const TTS_TEXT_BOS_ID: u32 = 248_073;
pub const TTS_TEXT_EOD_ID: u32 = 248_074;
pub const TTS_TEXT_BOS_SINGLE_ID: u32 = 248_075;
pub const AUDIO_PAD_ID: u32 = 248_076;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const ENDOFTEXT: &str = "<|endoftext|>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const TOOL_RESPONSE_OPEN: &str = "<tool_response>";
pub const TOOL_RESPONSE_CLOSE: &str = "</tool_response>";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

/// All canonical Qwen4 named special tokens `(id, surface_string)`.
pub const CANONICAL_SPECIAL_TOKENS: &[(u32, &str)] = &[
    (ENDOFTEXT_ID, "<|endoftext|>"),
    (IM_START_ID, "<|im_start|>"),
    (IM_END_ID, "<|im_end|>"),
    (OBJECT_REF_START_ID, "<|object_ref_start|>"),
    (OBJECT_REF_END_ID, "<|object_ref_end|>"),
    (BOX_START_ID, "<|box_start|>"),
    (BOX_END_ID, "<|box_end|>"),
    (QUAD_START_ID, "<|quad_start|>"),
    (QUAD_END_ID, "<|quad_end|>"),
    (VISION_START_ID, "<|vision_start|>"),
    (VISION_END_ID, "<|vision_end|>"),
    (VISION_PAD_ID, "<|vision_pad|>"),
    (IMAGE_PAD_ID, "<|image_pad|>"),
    (VIDEO_PAD_ID, "<|video_pad|>"),
    (TOOL_CALL_START_ID, "<tool_call>"),
    (TOOL_CALL_END_ID, "</tool_call>"),
    (FIM_PREFIX_ID, "<|fim_prefix|>"),
    (FIM_MIDDLE_ID, "<|fim_middle|>"),
    (FIM_SUFFIX_ID, "<|fim_suffix|>"),
    (FIM_PAD_ID, "<|fim_pad|>"),
    (REPO_NAME_ID, "<|repo_name|>"),
    (FILE_SEP_ID, "<|file_sep|>"),
    (TOOL_RESPONSE_START_ID, "<tool_response>"),
    (TOOL_RESPONSE_END_ID, "</tool_response>"),
    (THINK_START_ID, "<think>"),
    (THINK_END_ID, "</think>"),
    (AUDIO_START_ID, "<|audio_start|>"),
    (AUDIO_END_ID, "<|audio_end|>"),
    (TTS_PAD_ID, "<tts_pad>"),
    (TTS_TEXT_BOS_ID, "<tts_text_bos>"),
    (TTS_TEXT_EOD_ID, "<tts_text_eod>"),
    (TTS_TEXT_BOS_SINGLE_ID, "<tts_text_bos_single>"),
    (AUDIO_PAD_ID, "<|audio_pad|>"),
];

/// Generation stop token IDs (`<|im_end|>` and `<|endoftext|>`).
pub fn stop_token_ids() -> Vec<u32> {
    vec![IM_END_ID, ENDOFTEXT_ID]
}

// ---------------------------------------------------------------------------
// TokenizerProtocol (mirrors `encoding_qwen4.TokenizerProtocol`)
// ---------------------------------------------------------------------------

/// Contract required by [`crate::chat::Qwen4ChatEncoder`] and response parsers.
///
/// - `allow_special = true`: recognize protocol control tokens (`<|im_start|>`, `<think>`, etc.).
/// - `allow_special = false`: encode text as ordinary BPE bytes; special-looking substrings
///   are never mapped to control token IDs (anti-injection).
pub trait Qwen4TokenizerProtocol {
    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>>;
    fn decode(&self, token_ids: &[u32]) -> Result<String>;
}

// ---------------------------------------------------------------------------
// Exact Qwen4 Pretokenization Regex (matching `tokenization_qwen4.py`)
// ---------------------------------------------------------------------------

/// Base pretokenization pattern equivalent to Qwen4's `pat_str`:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
///
/// The negative lookahead `\s+(?!\S)` is applied explicitly in [`split_qwen4_pieces`]
/// so standard linear-time Rust `regex` handles the full Unicode pattern with zero backtracking.
const QWEN4_BASE_REGEX: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+",
);

/// Split `text` into exact Qwen4/tiktoken pretokenization pieces.
pub fn split_qwen4_pieces<'a>(text: &'a str, base_re: &Regex) -> Vec<&'a str> {
    let mut pieces = Vec::new();
    let mut pos = 0usize;
    let len = text.len();
    while pos < len {
        let Some(m) = base_re.find_at(text, pos) else {
            // Defensive fallback: advance by one UTF-8 char if regex ever failed to match.
            let ch = text[pos..].chars().next().unwrap();
            let next = pos + ch.len_utf8();
            pieces.push(&text[pos..next]);
            pos = next;
            continue;
        };
        let mut end = m.end();
        let slice = &text[pos..end];
        // Emulate `\s+(?!\S)|\s+`: if we matched a horizontal-whitespace run of >= 2 chars
        // immediately followed by a non-whitespace char, trim off the trailing whitespace char
        // so the next iteration can attach it (e.g. `" a"` or `" !"`).
        if end < len && slice.chars().all(|c| c.is_whitespace() && c != '\r' && c != '\n') {
            if let Some((last_idx, _)) = slice.char_indices().next_back() {
                if last_idx > 0 {
                    end = pos + last_idx;
                }
            }
        }
        pieces.push(&text[pos..end]);
        pos = end;
    }
    pieces
}

// ---------------------------------------------------------------------------
// Native Tiktoken BPE Implementation
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct AddedTokenEntry {
    content: String,
}

#[derive(Deserialize)]
struct TokenizerConfigJson {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedTokenEntry>,
}

/// Native pure-Rust `tiktoken` BPE tokenizer matching `Qwen4Tokenizer` in `tokenization_qwen4.py`.
#[derive(Debug)]
pub struct TiktokenBpe {
    encoder: HashMap<Vec<u8>, u32>,
    decoder: HashMap<u32, Vec<u8>>,
    special_tokens: HashMap<String, u32>,
    special_decoder: HashMap<u32, String>,
    base_re: Regex,
    special_re: Option<Regex>,
    vocab_size: usize,
}

impl TiktokenBpe {
    /// Load from `tiktoken.model` and optional `tokenizer_config.json`.
    pub fn from_files(tiktoken_path: &Path, tokenizer_config_path: Option<&Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(tiktoken_path)?;
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
        for (line_no, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let b64 = parts.next().ok_or_else(|| {
                Error::Tokenizer(format!("malformed tiktoken line {}", line_no + 1))
            })?;
            let rank_str = parts.next().ok_or_else(|| {
                Error::Tokenizer(format!("missing rank on tiktoken line {}", line_no + 1))
            })?;
            let bytes = decode_base64_standard(b64).map_err(|e| {
                Error::Tokenizer(format!("base64 decode error on line {}: {e}", line_no + 1))
            })?;
            let rank: u32 = rank_str.parse().map_err(|e| {
                Error::Tokenizer(format!("rank parse error on line {}: {e}", line_no + 1))
            })?;
            ranks.insert(bytes, rank);
        }

        let mut known_specials: HashMap<u32, String> = CANONICAL_SPECIAL_TOKENS
            .iter()
            .map(|&(id, s)| (id, s.to_string()))
            .collect();
        if let Some(cfg_path) = tokenizer_config_path {
            if cfg_path.is_file() {
                let cfg_str = std::fs::read_to_string(cfg_path)?;
                let cfg: TokenizerConfigJson = serde_json::from_str(&cfg_str)?;
                for (id_str, entry) in cfg.added_tokens_decoder {
                    if let Ok(id) = id_str.parse::<u32>() {
                        known_specials.insert(id, entry.content);
                    }
                }
            }
        }

        let first_special = ranks.len() as u32;
        let final_vocab = first_special + NUM_RESERVED_SPECIAL_TOKENS as u32;
        let mut special_tokens = HashMap::with_capacity(NUM_RESERVED_SPECIAL_TOKENS);
        for id in first_special..final_vocab {
            let surface = known_specials
                .get(&id)
                .cloned()
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            special_tokens.insert(surface, id);
        }

        Self::from_parts(ranks, special_tokens)
    }

    /// Construct from explicit base BPE ranks and special token mappings (ideal for unit tests
    /// and custom vocabularies).
    pub fn from_parts(
        mergeable_ranks: HashMap<Vec<u8>, u32>,
        special_tokens: HashMap<String, u32>,
    ) -> Result<Self> {
        let mut decoder = HashMap::with_capacity(mergeable_ranks.len());
        for (bytes, &rank) in &mergeable_ranks {
            decoder.insert(rank, bytes.clone());
        }
        let mut special_decoder = HashMap::with_capacity(special_tokens.len());
        for (s, &id) in &special_tokens {
            special_decoder.insert(id, s.clone());
        }

        let base_re = Regex::new(QWEN4_BASE_REGEX)
            .map_err(|e| Error::Tokenizer(format!("failed to compile Qwen4 regex: {e}")))?;

        let special_re = if special_tokens.is_empty() {
            None
        } else {
            let mut keys: Vec<&str> = special_tokens.keys().map(String::as_str).collect();
            // Longest-first ensures prefix-sharing specials never shadow longer tokens.
            keys.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
            let pattern = keys
                .into_iter()
                .map(regex::escape)
                .collect::<Vec<_>>()
                .join("|");
            Some(Regex::new(&pattern).map_err(|e| {
                Error::Tokenizer(format!("failed to compile special token regex: {e}"))
            })?)
        };

        let max_id = mergeable_ranks
            .values()
            .chain(special_tokens.values())
            .copied()
            .max()
            .map(|m| m as usize + 1)
            .unwrap_or(0);
        let vocab_size = max_id.max(mergeable_ranks.len() + special_tokens.len());

        Ok(Self {
            encoder: mergeable_ranks,
            decoder,
            special_tokens,
            special_decoder,
            base_re,
            special_re,
            vocab_size,
        })
    }

    /// Build a compact synthetic Qwen4-compatible BPE tokenizer with all 256 byte tokens,
    /// optional extra multi-byte merges, and all canonical Qwen4 control tokens at their
    /// real IDs (`248044..=248076`). Useful for fast, self-contained unit tests.
    pub fn synthetic(extra_merges: &[&[u8]]) -> Result<Self> {
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
        for b in 0u8..=255 {
            ranks.insert(vec![b], b as u32);
        }
        let mut next_rank = 256u32;
        for &tok in extra_merges {
            if !ranks.contains_key(tok) {
                ranks.insert(tok.to_vec(), next_rank);
                next_rank += 1;
            }
        }
        let specials: HashMap<String, u32> = CANONICAL_SPECIAL_TOKENS
            .iter()
            .map(|&(id, s)| (s.to_string(), id))
            .collect();
        Self::from_parts(ranks, specials)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        self.special_tokens.get(token).copied()
    }

    /// Run exact tiktoken byte-pair merge on a single pretokenized byte slice.
    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) -> Result<()> {
        if piece.is_empty() {
            return Ok(());
        }
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(rank);
            return Ok(());
        }
        if piece.len() == 1 {
            return Err(Error::Tokenizer(format!(
                "byte 0x{:02x} missing from BPE vocabulary",
                piece[0]
            )));
        }

        // `parts` stores `(byte_offset, pair_rank_for_slice_to_i+2)`.
        // Last sentinel entry `(piece.len(), u32::MAX)`.
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        let mut min_rank: (u32, usize) = (u32::MAX, usize::MAX);
        for i in 0..piece.len() - 1 {
            let r = self
                .encoder
                .get(&piece[i..i + 2])
                .copied()
                .unwrap_or(u32::MAX);
            if r < min_rank.0 {
                min_rank = (r, i);
            }
            parts.push((i, r));
        }
        parts.push((piece.len() - 1, u32::MAX));
        parts.push((piece.len(), u32::MAX));

        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 3 < parts.len() {
                self.encoder
                    .get(&piece[parts[i].0..parts[i + 3].0])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            }
        };

        while min_rank.0 != u32::MAX {
            let i = min_rank.1;
            if i > 0 {
                parts[i - 1].1 = get_rank(&parts, i - 1);
            }
            parts[i].1 = get_rank(&parts, i);
            parts.remove(i + 1);

            min_rank = (u32::MAX, usize::MAX);
            for (idx, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
                if r < min_rank.0 {
                    min_rank = (r, idx);
                }
            }
        }

        for w in parts.windows(2) {
            let sub = &piece[w[0].0..w[1].0];
            let &rank = self.encoder.get(sub).ok_or_else(|| {
                Error::Tokenizer(format!("sub-piece {:?} missing from BPE vocabulary", sub))
            })?;
            out.push(rank);
        }
        Ok(())
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        for piece in split_qwen4_pieces(text, &self.base_re) {
            self.bpe_encode_piece(piece.as_bytes(), out)?;
        }
        Ok(())
    }

    /// Decode a token sequence to raw bytes (lossless for both base and special tokens).
    pub fn decode_bytes(&self, token_ids: &[u32]) -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(token_ids.len() * 4);
        for &id in token_ids {
            if let Some(b) = self.decoder.get(&id) {
                bytes.extend_from_slice(b);
            } else if let Some(s) = self.special_decoder.get(&id) {
                bytes.extend_from_slice(s.as_bytes());
            } else {
                return Err(Error::Tokenizer(format!("unknown token id {id}")));
            }
        }
        Ok(bytes)
    }
}

impl Qwen4TokenizerProtocol for TiktokenBpe {
    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut ids = Vec::new();
        if !allow_special || self.special_re.is_none() {
            self.encode_ordinary(text, &mut ids)?;
            return Ok(ids);
        }

        let special_re = self.special_re.as_ref().unwrap();
        let mut last = 0usize;
        for m in special_re.find_iter(text) {
            if m.start() > last {
                self.encode_ordinary(&text[last..m.start()], &mut ids)?;
            }
            let &sp_id = self.special_tokens.get(m.as_str()).ok_or_else(|| {
                Error::Tokenizer(format!("matched unknown special token {:?}", m.as_str()))
            })?;
            ids.push(sp_id);
            last = m.end();
        }
        if last < text.len() {
            self.encode_ordinary(&text[last..], &mut ids)?;
        }
        Ok(ids)
    }

    fn decode(&self, token_ids: &[u32]) -> Result<String> {
        let bytes = self.decode_bytes(token_ids)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

// ---------------------------------------------------------------------------
// HuggingFace `tokenizer-compat/tokenizer.json` Wrapper
// ---------------------------------------------------------------------------

/// Wrapper around `tokenizers::Tokenizer` for `tokenizer-compat/tokenizer.json`.
#[derive(Debug)]
pub struct HfCompatTokenizer {
    inner: tokenizers::Tokenizer,
    special_re: Regex,
}

impl HfCompatTokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| Error::Tokenizer(format!("failed to load {}: {e}", path.display())))?;
        let mut keys: Vec<&str> = CANONICAL_SPECIAL_TOKENS.iter().map(|&(_, s)| s).collect();
        keys.sort_by(|a, b| b.len().cmp(&a.len()));
        let pat = keys.into_iter().map(regex::escape).collect::<Vec<_>>().join("|");
        let special_re = Regex::new(&pat)
            .map_err(|e| Error::Tokenizer(format!("failed to build compat special regex: {e}")))?;
        Ok(Self { inner, special_re })
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}

impl Qwen4TokenizerProtocol for HfCompatTokenizer {
    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        if allow_special || !self.special_re.is_match(text) {
            let enc = self
                .inner
                .encode(text, false)
                .map_err(|e| Error::Tokenizer(e.to_string()))?;
            return Ok(enc.get_ids().to_vec());
        }

        // Anti-injection for HF compat: prevent AddedToken matching inside data text by
        // splitting any literal control-token occurrence across its opening `<` delimiter
        // (matching `sanitize_control_tokens=True` in `README-tokenizer.md`).
        let mut ids = Vec::new();
        let mut cursor = 0usize;
        for m in self.special_re.find_iter(text) {
            let split_at = m.start() + 1; // keep `<` attached to prefix, rest in next chunk
            if split_at > cursor {
                let enc = self
                    .inner
                    .encode(&text[cursor..split_at], false)
                    .map_err(|e| Error::Tokenizer(e.to_string()))?;
                ids.extend_from_slice(enc.get_ids());
            }
            cursor = split_at;
        }
        if cursor < text.len() {
            let enc = self
                .inner
                .encode(&text[cursor..], false)
                .map_err(|e| Error::Tokenizer(e.to_string()))?;
            ids.extend_from_slice(enc.get_ids());
        }
        Ok(ids)
    }

    fn decode(&self, token_ids: &[u32]) -> Result<String> {
        self.inner
            .decode(token_ids, false)
            .map_err(|e| Error::Tokenizer(e.to_string()))
    }
}

// ---------------------------------------------------------------------------
// Unified Qwen4Tokenizer Facade
// ---------------------------------------------------------------------------

/// Unified Qwen4 tokenizer supporting native `tiktoken.model` (preferred) and
/// HF `tokenizer-compat/tokenizer.json` (fallback).
#[derive(Debug)]
pub enum Qwen4Tokenizer {
    Tiktoken(TiktokenBpe),
    HfCompat(HfCompatTokenizer),
}

impl Qwen4Tokenizer {
    /// Load from a Qwen4 model directory.
    ///
    /// Search order:
    /// 1. `tiktoken.model` (+ optional `tokenizer_config.json`) — native Qwen4 BPE protocol
    /// 2. `tokenizer-compat/tokenizer.json` — HF compatibility tokenizer
    /// 3. `tokenizer.json` — standard HF tokenizer
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let tiktoken_path = model_dir.join("tiktoken.model");
        if tiktoken_path.is_file() {
            let cfg_path = model_dir.join("tokenizer_config.json");
            let cfg_opt = cfg_path.is_file().then_some(cfg_path.as_path());
            return Ok(Self::Tiktoken(TiktokenBpe::from_files(
                &tiktoken_path,
                cfg_opt,
            )?));
        }

        let compat_json = model_dir.join("tokenizer-compat").join("tokenizer.json");
        if compat_json.is_file() {
            return Ok(Self::HfCompat(HfCompatTokenizer::from_file(&compat_json)?));
        }

        let root_json = model_dir.join("tokenizer.json");
        if root_json.is_file() {
            return Ok(Self::HfCompat(HfCompatTokenizer::from_file(&root_json)?));
        }

        Err(Error::Tokenizer(format!(
            "no tiktoken.model, tokenizer-compat/tokenizer.json, or tokenizer.json found in {}",
            model_dir.display()
        )))
    }

    pub fn from_tiktoken_files(
        tiktoken_path: &Path,
        tokenizer_config_path: Option<&Path>,
    ) -> Result<Self> {
        Ok(Self::Tiktoken(TiktokenBpe::from_files(
            tiktoken_path,
            tokenizer_config_path,
        )?))
    }

    pub fn from_hf_tokenizer_json(path: &Path) -> Result<Self> {
        Ok(Self::HfCompat(HfCompatTokenizer::from_file(path)?))
    }

    /// Build a synthetic native Qwen4 BPE tokenizer for tests.
    pub fn synthetic(extra_merges: &[&[u8]]) -> Result<Self> {
        Ok(Self::Tiktoken(TiktokenBpe::synthetic(extra_merges)?))
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Tiktoken(t) => t.vocab_size(),
            Self::HfCompat(t) => t.vocab_size(),
        }
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        self.tokenize_segment(text, allow_special)
    }

    pub fn decode_ids(&self, token_ids: &[u32]) -> Result<String> {
        self.decode(token_ids)
    }

    /// Stop token IDs (`<|im_end|>`, `<|endoftext|>`).
    pub fn stop_token_ids(&self) -> Vec<u32> {
        stop_token_ids()
    }
}

impl Qwen4TokenizerProtocol for Qwen4Tokenizer {
    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        match self {
            Self::Tiktoken(t) => t.tokenize_segment(text, allow_special),
            Self::HfCompat(t) => t.tokenize_segment(text, allow_special),
        }
    }

    fn decode(&self, token_ids: &[u32]) -> Result<String> {
        match self {
            Self::Tiktoken(t) => t.decode(token_ids),
            Self::HfCompat(t) => t.decode(token_ids),
        }
    }
}

/// Minimal RFC 4648 standard Base64 decoder used for parsing `tiktoken.model` rank lines.
pub(crate) fn decode_base64_standard(input: &str) -> std::result::Result<Vec<u8>, String> {
    let bytes = input.as_bytes();
    if bytes.len() % 4 != 0 {
        return Err(format!("invalid base64 length {}", bytes.len()));
    }
    let val = |b: u8| -> std::result::Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            other => Err(format!("invalid base64 byte 0x{other:02x}")),
        }
    };
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
        let is_last = (idx + 1) * 4 == bytes.len();
        let c0 = val(chunk[0])?;
        let c1 = val(chunk[1])?;
        out.push((c0 << 2) | (c1 >> 4));
        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return Err("misplaced base64 padding".into());
            }
        } else {
            let c2 = val(chunk[2])?;
            out.push((c1 << 4) | (c2 >> 2));
            if chunk[3] == b'=' {
                if !is_last {
                    return Err("misplaced base64 padding".into());
                }
            } else {
                let c3 = val(chunk[3])?;
                out.push((c2 << 6) | c3);
            }
        }
    }
    Ok(out)
}
