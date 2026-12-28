//! Generic OASP/1.0-draft semantic boundary & auto-anchor engine support.
//!
//! Shared across all `OminiX-Ascend` LLM engines (`deepseek-v41-ascend`, `glm53-ascend`,
//! `mistral5-ascend`) with zero hardware or model lock-in:
//! - Parses explicit agent-declared boundaries from `x_ominix_cache.semantic_boundaries`,
//!   top-level `semantic_boundaries`, and message-level `oasp_boundary` annotations.
//! - Provides a model-agnostic `SemanticTokenVocab` scanner (FreeToken-style automatic
//!   thinking/tool-call/turn-end anchors + prompt-end `retain_gap` protection).
//! - Maps boundaries onto any engine's physical KV block granularity (`block_tokens`, e.g.
//!   `256` for DeepSeek-V4.1 C2, `128` for GLM-5.3, `1` for Mistral-5 Mamba2/GDP) to emit:
//!   - Which chunks MUST retain recurrent/sliding-window state (`state_anchor_chunks`),
//!   - Per-chunk 3-tier KV spillover directives (`SkipSpill`, `RamOnly`, `RamAndSsd`),
//!   - Canonical OASP `SemanticAnchorRecord` and `SemanticCheckpointReport` payloads.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::RwLock;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Canonical OASP semantic boundary role (wire-compatible with `oasp-sdk` `SemanticBoundaryKind`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticBoundaryKind {
    ImmutablePrefix,
    BranchPoint,
    ToolTurn,
    ReasoningCut,
    TurnEnd,
    Ephemeral,
    #[serde(untagged)]
    Other(String),
}

impl SemanticBoundaryKind {
    pub fn as_str(&self) -> &str {
        match self {
            Self::ImmutablePrefix => "immutable_prefix",
            Self::BranchPoint => "branch_point",
            Self::ToolTurn => "tool_turn",
            Self::ReasoningCut => "reasoning_cut",
            Self::TurnEnd => "turn_end",
            Self::Ephemeral => "ephemeral",
            Self::Other(s) => s.as_str(),
        }
    }

    pub fn default_tier(&self) -> SpillTierDirective {
        match self {
            Self::ImmutablePrefix => SpillTierDirective::RamAndSsd,
            Self::BranchPoint | Self::ReasoningCut => SpillTierDirective::RamOnly,
            Self::ToolTurn | Self::TurnEnd | Self::Other(_) => SpillTierDirective::Default,
            Self::Ephemeral => SpillTierDirective::SkipSpill,
        }
    }

    pub fn default_keep_state(&self) -> bool {
        !matches!(self, Self::Ephemeral)
    }
}

/// Spillover persistence directive for a KV chunk or prefix segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SpillTierDirective {
    /// Inherit engine default policy (`write_through` / `write_back`).
    #[default]
    Default,
    /// Ephemeral segment (`tier = "none"`): keep in L1 HBM only, never spill to L2 RAM or L3 SSD.
    SkipSpill,
    /// Resident in L1 HBM only (do not actively spill to L2/L3).
    HbmOnly,
    /// Spill to L2 Host RAM (`l1.5`) only; avoid writing transient branches to NVMe SSD.
    RamOnly,
    /// Persist through L2 Host RAM and L3 NVMe SSD (`l2`).
    RamAndSsd,
}

impl SpillTierDirective {
    pub fn from_tier_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "ephemeral" | "skip" | "no_spill" => Self::SkipSpill,
            "l1" | "hbm" | "device" => Self::HbmOnly,
            "l1.5" | "l15" | "ram" | "l2_ram" | "host_ram" => Self::RamOnly,
            "l2" | "ssd" | "nvme" | "l3" | "l3_ssd" | "l2_striped_ssd" | "cold" => Self::RamAndSsd,
            _ => Self::Default,
        }
    }

    pub fn to_oasp_tier(self) -> &'static str {
        match self {
            Self::SkipSpill => "none",
            Self::HbmOnly => "l1",
            Self::RamOnly => "l1.5",
            Self::RamAndSsd => "l2",
            Self::Default => "l1",
        }
    }
}

/// Engine-side automatic semantic anchor trigger (FreeToken-style, model-agnostic).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticAutoAnchor {
    ThinkingStart,
    ThinkingEnd,
    ToolCall,
    TurnEnd,
    #[serde(untagged)]
    Other(String),
}

/// Generic auto-anchor configuration parsed from `x_ominix_cache.semantic_auto` or `oasp_semantics`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticAutoConfig {
    #[serde(default)]
    pub auto_anchors: Vec<SemanticAutoAnchor>,
    #[serde(default)]
    pub retain_before_thinking: Option<bool>,
    #[serde(default)]
    pub retain_gap_tokens: Option<u64>,
    #[serde(default)]
    pub checkpoint_stride_tokens: Option<u64>,
}

impl Default for SemanticAutoConfig {
    fn default() -> Self {
        Self::default_agentic()
    }
}

impl SemanticAutoConfig {
    pub fn default_agentic() -> Self {
        Self {
            auto_anchors: vec![
                SemanticAutoAnchor::ThinkingStart,
                SemanticAutoAnchor::ThinkingEnd,
                SemanticAutoAnchor::ToolCall,
                SemanticAutoAnchor::TurnEnd,
            ],
            retain_before_thinking: Some(true),
            retain_gap_tokens: Some(256),
            checkpoint_stride_tokens: None,
        }
    }

    pub fn has_trigger(&self, trigger: &SemanticAutoAnchor) -> bool {
        self.auto_anchors.iter().any(|t| t == trigger)
    }

    pub fn retain_before_thinking(&self) -> bool {
        self.retain_before_thinking.unwrap_or(true)
    }

    pub fn retain_gap_tokens(&self, block_tokens: usize) -> usize {
        self.retain_gap_tokens
            .map(|v| v as usize)
            .unwrap_or(block_tokens)
    }
}

/// Normalized explicit boundary parsed from either `semantic_boundaries[]` or `messages[i].oasp_boundary`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticBoundarySpec {
    pub boundary_id: String,
    #[serde(default)]
    pub prefix_token_estimate: Option<u64>,
    #[serde(default)]
    pub token_offset: Option<u64>,
    #[serde(default)]
    pub message_index: Option<usize>,
    #[serde(default)]
    pub kind: Option<SemanticBoundaryKind>,
    #[serde(default)]
    pub tier: Option<String>,
    #[serde(default)]
    pub keep_state: Option<bool>,
    #[serde(default)]
    pub pin_ttl_ms: Option<u64>,
}

impl SemanticBoundarySpec {
    pub fn from_json(v: &Value, default_msg_idx: Option<usize>) -> Option<Self> {
        let obj = v.as_object()?;
        let boundary_id = obj
            .get("boundary_id")
            .or_else(|| obj.get("anchor_id"))
            .or_else(|| obj.get("id"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from)?;
        let prefix_token_estimate = obj.get("prefix_token_estimate").and_then(Value::as_u64);
        let token_offset = obj
            .get("token_offset")
            .or_else(|| obj.get("token_pos"))
            .and_then(Value::as_u64);
        let message_index = obj
            .get("message_index")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .or(default_msg_idx);
        let kind = obj
            .get("kind")
            .and_then(|k| serde_json::from_value::<SemanticBoundaryKind>(k.clone()).ok());
        let tier = obj
            .get("tier")
            .and_then(Value::as_str)
            .map(String::from);
        let keep_state = obj
            .get("keep_state")
            .or_else(|| obj.get("keep_swa"))
            .and_then(Value::as_bool);
        let pin_ttl_ms = obj.get("pin_ttl_ms").and_then(Value::as_u64);
        Some(Self {
            boundary_id,
            prefix_token_estimate,
            token_offset,
            message_index,
            kind,
            tier,
            keep_state,
            pin_ttl_ms,
        })
    }

    pub fn effective_directive(&self) -> SpillTierDirective {
        if let Some(ref t) = self.tier {
            let d = SpillTierDirective::from_tier_str(t);
            if d != SpillTierDirective::Default {
                return d;
            }
        }
        self.kind
            .as_ref()
            .map(SemanticBoundaryKind::default_tier)
            .unwrap_or(SpillTierDirective::Default)
    }

    pub fn effective_keep_state(&self) -> bool {
        if let Some(ks) = self.keep_state {
            return ks;
        }
        self.kind
            .as_ref()
            .map(SemanticBoundaryKind::default_keep_state)
            .unwrap_or(true)
    }
}

/// Extract ALL explicit semantic boundaries + auto-anchor config from an OASP or OpenAI request JSON.
/// Supports:
/// - `x_ominix_cache.semantic_boundaries` (canonical OminiX-API / OASP gateway passthrough)
/// - top-level `semantic_boundaries` (direct engine OASP HTTP)
/// - `messages[i].oasp_boundary` & `delta_messages[i].oasp_boundary` (message-level inline markers)
/// - `x_ominix_cache.semantic_auto` / `oasp_semantics` / `semantic_auto`
pub fn parse_request_semantics(body: &Value) -> (Vec<SemanticBoundarySpec>, SemanticAutoConfig) {
    let mut specs = Vec::new();
    let mut seen_ids = HashSet::new();

    for ptr in [
        "/x_ominix_cache/semantic_boundaries",
        "/cache/semantic_boundaries",
        "/semantic_boundaries",
    ] {
        if let Some(arr) = body.pointer(ptr).and_then(Value::as_array) {
            for item in arr {
                if let Some(spec) = SemanticBoundarySpec::from_json(item, None) {
                    if seen_ids.insert(spec.boundary_id.clone()) {
                        specs.push(spec);
                    }
                }
            }
        }
    }

    for msg_key in ["messages", "delta_messages"] {
        if let Some(arr) = body.get(msg_key).and_then(Value::as_array) {
            for (idx, msg) in arr.iter().enumerate() {
                if let Some(bval) = msg.get("oasp_boundary").or_else(|| msg.get("semantic_boundary")) {
                    if let Some(spec) = SemanticBoundarySpec::from_json(bval, Some(idx)) {
                        if seen_ids.insert(spec.boundary_id.clone()) {
                            specs.push(spec);
                        }
                    }
                }
            }
        }
    }

    let auto_val = body
        .pointer("/x_ominix_cache/semantic_auto")
        .or_else(|| body.pointer("/cache/semantic_auto"))
        .or_else(|| body.get("oasp_semantics"))
        .or_else(|| body.get("semantic_auto"));
    let auto_cfg = match auto_val {
        Some(v) => {
            let mut parsed =
                serde_json::from_value::<SemanticAutoConfig>(v.clone()).unwrap_or_default();
            // If user specified `retain_before_thinking` or `retain_gap_tokens` without listing
            // `auto_anchors`, keep default agentic triggers unless `"auto_anchors": []` was explicit.
            if parsed.auto_anchors.is_empty() && v.get("auto_anchors").is_none() {
                parsed.auto_anchors = SemanticAutoConfig::default_agentic().auto_anchors;
            }
            parsed
        }
        None => SemanticAutoConfig::default_agentic(),
    };

    (specs, auto_cfg)
}

/// Compute cost-aware queue-depth slack for prefix-sticky DP replica routing.
///
/// When one DP replica holds an exclusive warm KV prefix (`exclusive_tokens = hits[d] - min_hit`)
/// and still physically fits the incoming request, queueing multiple warm delta branches
/// (`~200-500` new tokens each) on the warm replica is substantially faster than sending even one
/// branch to a cold idle DP (which would re-prefill the entire shared prefix).
///
/// - Small exclusive prefixes (`< 2048` tokens): slack = `2` (prevents head-of-line blocking).
/// - Large shared codebases / branch checkpoints (`2K..32K+` tokens): scales linearly up to `16`
///   concurrent branches so parallel subagent fan-out & concurrent L2/L3 restores stay sticky.
pub fn dp_cache_affinity_slack(exclusive_tokens: usize) -> usize {
    2 + (exclusive_tokens / 2048).min(14)
}

/// Model-agnostic special-token table populated once at engine startup from any tokenizer
/// (DeepSeek-V4.1, GLM-5.3, Mistral-5 / Tekken, Qwen3, Llama, etc.).
#[derive(Clone, Debug, Default)]
pub struct SemanticTokenVocab {
    pub thinking_start_ids: HashSet<i32>,
    pub thinking_end_ids: HashSet<i32>,
    pub tool_call_start_ids: HashSet<i32>,
    pub turn_end_ids: HashSet<i32>,
}

impl SemanticTokenVocab {
    /// Discover special semantic token IDs from any model tokenizer using a `token_str -> Option<i32>` lookup.
    pub fn from_lookup<F>(mut lookup: F) -> Self
    where
        F: FnMut(&str) -> Option<i32>,
    {
        let mut vocab = Self::default();
        for tok in ["<think>", "<|think|>", "[THINK]", "<thought>"] {
            if let Some(id) = lookup(tok) {
                vocab.thinking_start_ids.insert(id);
            }
        }
        for tok in ["</think>", "<|/think|>", "[/THINK]", "</thought>"] {
            if let Some(id) = lookup(tok) {
                vocab.thinking_end_ids.insert(id);
            }
        }
        for tok in [
            "<tool_call>",
            "<|tool_call|>",
            "[TOOL_CALLS]",
            "<｜DSML｜function_calls>",
            "<|DSML|function_calls>",
            "<function_calls>",
            "<|action_start|>",
        ] {
            if let Some(id) = lookup(tok) {
                vocab.tool_call_start_ids.insert(id);
            }
        }
        for tok in [
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜end▁of▁sentence｜>",
            "<|user|>",
            "<|assistant|>",
            "<|observation|>",
            "<|im_end|>",
            "<|im_start|>",
            "[/INST]",
            "[INST]",
            "<|eot_id|>",
        ] {
            if let Some(id) = lookup(tok) {
                vocab.turn_end_ids.insert(id);
            }
        }
        vocab
    }

    /// Classify a freshly decoded token ID for FreeToken-style live decode anchor detection.
    pub fn classify_decode_token(
        &self,
        token_id: i32,
        cfg: &SemanticAutoConfig,
    ) -> Option<SemanticBoundaryKind> {
        if self.tool_call_start_ids.contains(&token_id)
            && cfg.has_trigger(&SemanticAutoAnchor::ToolCall)
        {
            return Some(SemanticBoundaryKind::ToolTurn);
        }
        if self.thinking_start_ids.contains(&token_id)
            && (cfg.has_trigger(&SemanticAutoAnchor::ThinkingStart)
                || cfg.retain_before_thinking())
        {
            return Some(SemanticBoundaryKind::ReasoningCut);
        }
        if self.thinking_end_ids.contains(&token_id)
            && cfg.has_trigger(&SemanticAutoAnchor::ThinkingEnd)
        {
            return Some(SemanticBoundaryKind::ReasoningCut);
        }
        if self.turn_end_ids.contains(&token_id) && cfg.has_trigger(&SemanticAutoAnchor::TurnEnd) {
            return Some(SemanticBoundaryKind::TurnEnd);
        }
        None
    }
}

/// Engine-materialized semantic anchor (wire-compatible with `oasp-sdk::SemanticAnchor`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticAnchorRecord {
    pub boundary_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx_id: Option<String>,
    pub token_pos: u64,
    pub aligned_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<SemanticBoundaryKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    pub has_state: bool,
    pub auto_detected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_idx: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin_ttl_ms: Option<u64>,
}

/// Canonical OASP `semantic_checkpoint` report.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticCheckpointReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restored_boundary_id: Option<String>,
    pub restored_prefix_tokens: u64,
    pub re_prefill_tokens: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchors: Vec<SemanticAnchorRecord>,
}

/// Result of planning semantic anchors and 3-tier spillover directives for a single prompt.
#[derive(Clone, Debug, Default)]
pub struct SemanticScanPlan {
    /// Block-chunk indices (`0..total_full_chunks`) that MUST keep recurrent/SWA state alive.
    pub state_anchor_chunks: HashSet<usize>,
    /// Per-chunk spillover policy (`len == total_full_chunks`).
    pub chunk_spill_directives: Vec<SpillTierDirective>,
    /// All resolved explicit + auto-detected anchors for registry & response reporting.
    pub anchors: Vec<SemanticAnchorRecord>,
    /// Maximum `pin_ttl_ms` requested by any explicit semantic boundary.
    pub max_boundary_pin_ttl_ms: Option<u64>,
}

impl SemanticScanPlan {
    /// Returns true if EVERY full chunk in the prompt is marked `SkipSpill` (`ephemeral` / `tier: "none"`).
    pub fn all_skip_spill(&self) -> bool {
        !self.chunk_spill_directives.is_empty()
            && self
                .chunk_spill_directives
                .iter()
                .all(|&d| d == SpillTierDirective::SkipSpill)
    }

    pub fn spill_directive_for_chunk(&self, chunk_idx: usize) -> SpillTierDirective {
        self.chunk_spill_directives
            .get(chunk_idx)
            .copied()
            .unwrap_or(SpillTierDirective::Default)
    }
}

/// Plan semantic state checkpoints and 3-tier KV spillover directives for ANY model engine.
///
/// - `prompt_tokens`: full tokenized prompt IDs.
/// - `block_tokens`: engine's addressable KV chunk granularity (`256` for DSV4.1, `128` for GLM-5.3, `1` for Mistral-5).
/// - `max_state_anchors`: hard cap on retained state chunks per sequence (prevents 1M prompts from exhausting SWA/Mamba pools).
/// - `message_end_tokens`: optional per-message cumulative token positions (from prompt renderer) to resolve `message_index`.
/// - `default_stride_chunks`: optional periodic state checkpoint stride (in chunks, e.g. `32` = 8K tokens for 256-tok chunks) when `auto_cfg.checkpoint_stride_tokens` is unset.
#[allow(clippy::too_many_arguments)]
pub fn plan_request_semantics(
    ctx_id: Option<&str>,
    prompt_tokens: &[i32],
    block_tokens: usize,
    max_state_anchors: usize,
    message_end_tokens: Option<&[usize]>,
    explicit_specs: &[SemanticBoundarySpec],
    auto_cfg: &SemanticAutoConfig,
    vocab: &SemanticTokenVocab,
    default_stride_chunks: usize,
) -> SemanticScanPlan {
    let blk = block_tokens.max(1);
    let n_tokens = prompt_tokens.len();
    let total_chunks = n_tokens / blk;
    let mut plan = SemanticScanPlan {
        state_anchor_chunks: HashSet::new(),
        chunk_spill_directives: vec![SpillTierDirective::Default; total_chunks],
        anchors: Vec::new(),
        max_boundary_pin_ttl_ms: None,
    };
    if n_tokens == 0 {
        return plan;
    }

    let max_cap = max_state_anchors.max(2);
    let try_add_state_chunk = |chunks: &mut HashSet<usize>, c: usize| -> bool {
        if c >= total_chunks {
            return false;
        }
        if chunks.contains(&c) {
            return true;
        }
        if chunks.len() < max_cap {
            chunks.insert(c);
            true
        } else {
            false
        }
    };

    // Priority 1: trailing full chunk + FreeToken-style retain-gap chunk before prompt end!
    // Guards prompt-end template divergence (e.g. `<think>\n` stripped or last-chunk suffix edit).
    if total_chunks > 0 {
        let last_c = total_chunks - 1;
        try_add_state_chunk(&mut plan.state_anchor_chunks, last_c);
        let gap_tokens = auto_cfg.retain_gap_tokens(blk);
        if gap_tokens > 0 && last_c > 0 {
            let gap_chunks = (gap_tokens + blk - 1) / blk;
            let retain_c = last_c.saturating_sub(gap_chunks);
            try_add_state_chunk(&mut plan.state_anchor_chunks, retain_c);
        }
    }

    // Priority 2: Explicit agent-declared semantic boundaries!
    let mut sorted_explicit: Vec<(usize, &SemanticBoundarySpec)> = explicit_specs
        .iter()
        .filter_map(|spec| {
            let raw_pos = spec
                .token_offset
                .map(|v| v as usize)
                .or_else(|| {
                    spec.message_index
                        .and_then(|mi| message_end_tokens.and_then(|ends| ends.get(mi).copied()))
                })
                .or_else(|| spec.prefix_token_estimate.map(|v| v as usize))
                .unwrap_or(n_tokens);
            let pos = raw_pos.min(n_tokens);
            Some((pos, spec))
        })
        .collect();
    sorted_explicit.sort_by_key(|(pos, _)| *pos);

    let mut prev_chunk_end = 0usize;
    for (pos, spec) in sorted_explicit {
        let aligned = (pos / blk) * blk;
        let directive = spec.effective_directive();
        let end_chunk = (aligned / blk).min(total_chunks);
        // Apply segment directive to `[prev_chunk_end .. end_chunk)`.
        if directive != SpillTierDirective::Default {
            for d in &mut plan.chunk_spill_directives[prev_chunk_end..end_chunk] {
                *d = directive;
            }
        }
        prev_chunk_end = end_chunk;

        if let Some(ttl) = spec.pin_ttl_ms {
            plan.max_boundary_pin_ttl_ms = Some(
                plan.max_boundary_pin_ttl_ms
                    .map_or(ttl, |cur| cur.max(ttl)),
            );
        }

        let want_state = spec.effective_keep_state();
        let has_state = if want_state && end_chunk > 0 {
            try_add_state_chunk(&mut plan.state_anchor_chunks, end_chunk - 1)
        } else {
            false
        };

        plan.anchors.push(SemanticAnchorRecord {
            boundary_id: spec.boundary_id.clone(),
            ctx_id: ctx_id.map(String::from),
            token_pos: pos as u64,
            aligned_tokens: aligned as u64,
            kind: spec.kind.clone(),
            tier: Some(
                spec.tier
                    .clone()
                    .unwrap_or_else(|| directive.to_oasp_tier().to_string()),
            ),
            has_state,
            auto_detected: false,
            dp_idx: None,
            pin_ttl_ms: spec.pin_ttl_ms,
        });
    }

    // If the LAST explicit boundary was `Ephemeral` / `SkipSpill` and extended near the end,
    // also mark any remaining trailing full chunks as `SkipSpill` so transient tails stay off SSD.
    if let Some(last) = plan.anchors.last() {
        if last.kind == Some(SemanticBoundaryKind::Ephemeral)
            || last.tier.as_deref() == Some("none")
        {
            for d in &mut plan.chunk_spill_directives[prev_chunk_end..total_chunks] {
                *d = SpillTierDirective::SkipSpill;
            }
        }
    }

    // Priority 3: FreeToken-style engine automatic semantic anchors in prompt token stream!
    // Scan in reverse (deepest/most-recent turns first) so under tight `max_state_anchors` budgets
    // the active conversation frontier always wins over ancient history.
    if total_chunks > 0
        && (!auto_cfg.auto_anchors.is_empty() || auto_cfg.retain_before_thinking())
    {
        let mut auto_candidates: Vec<(usize, usize, SemanticBoundaryKind, &'static str)> =
            Vec::new();
        let mut seen_chunks: HashSet<usize> = plan.state_anchor_chunks.clone();

        for (pos, &tok) in prompt_tokens.iter().enumerate().rev() {
            let hit = if vocab.tool_call_start_ids.contains(&tok)
                && auto_cfg.has_trigger(&SemanticAutoAnchor::ToolCall)
            {
                Some((pos, SemanticBoundaryKind::ToolTurn, "auto_tool_call"))
            } else if vocab.thinking_start_ids.contains(&tok)
                && (auto_cfg.has_trigger(&SemanticAutoAnchor::ThinkingStart)
                    || auto_cfg.retain_before_thinking())
            {
                // Anchor strictly BEFORE `<think>` so stripping reasoning blocks stays 0-recompute!
                Some((pos, SemanticBoundaryKind::ReasoningCut, "auto_pre_think"))
            } else if vocab.thinking_end_ids.contains(&tok)
                && auto_cfg.has_trigger(&SemanticAutoAnchor::ThinkingEnd)
            {
                Some((pos + 1, SemanticBoundaryKind::ReasoningCut, "auto_post_think"))
            } else if vocab.turn_end_ids.contains(&tok)
                && auto_cfg.has_trigger(&SemanticAutoAnchor::TurnEnd)
            {
                Some((pos + 1, SemanticBoundaryKind::TurnEnd, "auto_turn"))
            } else {
                None
            };

            if let Some((anchor_pos, kind, tag)) = hit {
                let aligned_chunks = anchor_pos / blk;
                if aligned_chunks == 0 || aligned_chunks > total_chunks {
                    continue;
                }
                let c_idx = aligned_chunks - 1;
                if seen_chunks.insert(c_idx) {
                    auto_candidates.push((anchor_pos, c_idx, kind, tag));
                }
            }
        }

        // Keep chronological order for reporting while inserting most-recent first up to `max_cap`.
        let mut accepted = Vec::new();
        for (anchor_pos, c_idx, kind, tag) in auto_candidates {
            if try_add_state_chunk(&mut plan.state_anchor_chunks, c_idx) {
                accepted.push((anchor_pos, c_idx, kind, tag));
            }
            if plan.state_anchor_chunks.len() >= max_cap {
                break;
            }
        }
        accepted.sort_by_key(|(pos, _, _, _)| *pos);
        for (anchor_pos, c_idx, kind, tag) in accepted {
            let aligned_tokens = ((c_idx + 1) * blk) as u64;
            plan.anchors.push(SemanticAnchorRecord {
                boundary_id: format!("{tag}@{aligned_tokens}"),
                ctx_id: ctx_id.map(String::from),
                token_pos: anchor_pos as u64,
                aligned_tokens,
                kind: Some(kind),
                tier: Some(
                    plan.spill_directive_for_chunk(c_idx)
                        .to_oasp_tier()
                        .to_string(),
                ),
                has_state: true,
                auto_detected: true,
                dp_idx: None,
                pin_ttl_ms: None,
            });
        }
    }

    // Priority 4: Optional periodic lossless state checkpoint stride (fills remaining budget cleanly).
    let stride_chunks = auto_cfg
        .checkpoint_stride_tokens
        .map(|t| ((t as usize) / blk).max(1))
        .unwrap_or(default_stride_chunks);
    if stride_chunks > 0 && total_chunks > stride_chunks && plan.state_anchor_chunks.len() < max_cap
    {
        let mut c = stride_chunks - 1;
        while c < total_chunks && plan.state_anchor_chunks.len() < max_cap {
            try_add_state_chunk(&mut plan.state_anchor_chunks, c);
            c += stride_chunks;
        }
    }

    plan.anchors
        .sort_by_key(|a| (a.aligned_tokens, a.auto_detected));
    plan
}

/// Build a canonical `SemanticCheckpointReport` for a completed warm/chat request.
pub fn build_checkpoint_report(
    input_tokens: usize,
    cached_tokens: usize,
    anchors: &[SemanticAnchorRecord],
) -> SemanticCheckpointReport {
    let cached_u64 = cached_tokens as u64;
    let restored_boundary_id = if cached_tokens > 0 {
        // Prefer deepest explicit boundary <= cached_tokens; fall back to deepest auto anchor.
        anchors
            .iter()
            .filter(|a| !a.auto_detected && a.aligned_tokens > 0 && a.aligned_tokens <= cached_u64)
            .max_by_key(|a| a.aligned_tokens)
            .or_else(|| {
                anchors
                    .iter()
                    .filter(|a| a.aligned_tokens > 0 && a.aligned_tokens <= cached_u64)
                    .max_by_key(|a| a.aligned_tokens)
            })
            .map(|a| a.boundary_id.clone())
    } else {
        None
    };

    SemanticCheckpointReport {
        restored_boundary_id,
        restored_prefix_tokens: cached_u64,
        re_prefill_tokens: input_tokens.saturating_sub(cached_tokens) as u64,
        anchors: anchors.to_vec(),
    }
}

/// Stored anchor payload in the generic per-engine `AnchorRegistry`.
#[derive(Clone, Debug)]
pub struct StoredAnchorEntry {
    pub record: SemanticAnchorRecord,
    /// Exact token prefix up to `record.token_pos` so an agent can fork/prefetch directly by `boundary_id`.
    pub token_ids: Vec<i32>,
    pub updated_unix_ms: u64,
}

/// Thread-safe, bounded-LRU semantic anchor registry shared across OASP HTTP endpoints.
pub struct AnchorRegistry {
    max_entries: usize,
    inner: RwLock<AnchorRegistryInner>,
}

#[derive(Default)]
struct AnchorRegistryInner {
    by_boundary_id: HashMap<String, StoredAnchorEntry>,
    order: VecDeque<String>,
}

impl AnchorRegistry {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(64),
            inner: RwLock::new(AnchorRegistryInner::default()),
        }
    }

    /// Upsert all anchors from a completed request (retaining exact prefix token slices for fork/prefetch).
    pub fn record_anchors(
        &self,
        ctx_id: &str,
        dp_idx: Option<usize>,
        full_tokens: &[i32],
        anchors: &[SemanticAnchorRecord],
    ) {
        if anchors.is_empty() {
            return;
        }
        let now = now_unix_ms();
        let mut g = self.inner.write().unwrap();
        for a in anchors {
            let mut rec = a.clone();
            if rec.ctx_id.is_none() {
                rec.ctx_id = Some(ctx_id.to_string());
            }
            if dp_idx.is_some() {
                rec.dp_idx = dp_idx;
            }
            let end = (rec.token_pos as usize).min(full_tokens.len());
            let entry = StoredAnchorEntry {
                record: rec.clone(),
                token_ids: full_tokens[..end].to_vec(),
                updated_unix_ms: now,
            };
            let key = rec.boundary_id.clone();
            if !g.by_boundary_id.contains_key(&key) {
                g.order.push_back(key.clone());
            }
            g.by_boundary_id.insert(key, entry);
            while g.by_boundary_id.len() > self.max_entries {
                if let Some(old) = g.order.pop_front() {
                    g.by_boundary_id.remove(&old);
                } else {
                    break;
                }
            }
        }
    }

    pub fn get(&self, boundary_id: &str) -> Option<StoredAnchorEntry> {
        self.inner
            .read()
            .unwrap()
            .by_boundary_id
            .get(boundary_id)
            .cloned()
    }

    pub fn list(&self, ctx_id_filter: Option<&str>) -> Vec<SemanticAnchorRecord> {
        let g = self.inner.read().unwrap();
        let mut out: Vec<SemanticAnchorRecord> = g
            .by_boundary_id
            .values()
            .filter(|e| {
                ctx_id_filter
                    .map(|cid| e.record.ctx_id.as_deref() == Some(cid))
                    .unwrap_or(true)
            })
            .map(|e| e.record.clone())
            .collect();
        out.sort_by_key(|a| (a.aligned_tokens, a.boundary_id.clone()));
        out
    }

    pub fn remove(&self, boundary_id: &str) -> Option<StoredAnchorEntry> {
        let mut g = self.inner.write().unwrap();
        let removed = g.by_boundary_id.remove(boundary_id);
        if removed.is_some() {
            g.order.retain(|k| k != boundary_id);
        }
        removed
    }

    pub fn len(&self) -> usize {
        self.inner.read().unwrap().by_boundary_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub fn anchors_json(anchors: &[SemanticAnchorRecord]) -> Value {
    serde_json::to_value(anchors).unwrap_or_else(|_| json!([]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_explicit_and_message_level_boundaries_and_tiers() {
        let body = json!({
            "x_ominix_cache": {
                "semantic_boundaries": [
                    {"boundary_id": "b_sys", "prefix_token_estimate": 512, "kind": "immutable_prefix", "tier": "l2", "keep_state": true}
                ],
                "semantic_auto": {
                    "auto_anchors": ["thinking_start", "tool_call"],
                    "retain_before_thinking": true,
                    "retain_gap_tokens": 256
                }
            },
            "messages": [
                {"role": "system", "content": "sys"},
                {
                    "role": "user",
                    "content": "task",
                    "oasp_boundary": {"anchor_id": "turn_1", "kind": "branch_point", "tier": "l1.5", "keep_state": true}
                },
                {
                    "role": "tool",
                    "content": "stacktrace...",
                    "oasp_boundary": {"boundary_id": "scratch_1", "kind": "ephemeral", "tier": "none"}
                }
            ]
        });
        let (specs, auto) = parse_request_semantics(&body);
        assert_eq!(specs.len(), 3);
        assert_eq!(specs[0].boundary_id, "b_sys");
        assert_eq!(specs[0].effective_directive(), SpillTierDirective::RamAndSsd);
        assert_eq!(specs[1].boundary_id, "turn_1");
        assert_eq!(specs[1].message_index, Some(1));
        assert_eq!(specs[1].effective_directive(), SpillTierDirective::RamOnly);
        assert_eq!(specs[2].boundary_id, "scratch_1");
        assert_eq!(specs[2].effective_directive(), SpillTierDirective::SkipSpill);
        assert!(!specs[2].effective_keep_state());
        assert!(auto.has_trigger(&SemanticAutoAnchor::ThinkingStart));
        assert!(auto.has_trigger(&SemanticAutoAnchor::ToolCall));
    }

    #[test]
    fn plans_multi_model_auto_anchors_retain_gap_and_tier_ranges() {
        // Test across DeepSeek / GLM / Mistral / Qwen special tokens
        let vocab = SemanticTokenVocab::from_lookup(|s| match s {
            "<think>" => Some(90001),
            "</think>" => Some(90002),
            "<｜DSML｜function_calls>" => Some(90003),
            "<｜User｜>" => Some(90004),
            "[TOOL_CALLS]" => Some(90005),
            "<|im_end|>" => Some(90006),
            _ => None,
        });

        // Build a 1600-token prompt (6 full 256-token chunks: 0..6)
        let mut toks = vec![42i32; 1600];
        toks[520] = 90001; // <think> inside chunk 2 -> pre-think anchor at chunk 1 (512 tok)
        toks[1030] = 90003; // tool_call inside chunk 4 -> anchor at chunk 3 (1024 tok)

        let specs = vec![
            SemanticBoundarySpec {
                boundary_id: "repo_v1".into(),
                token_offset: Some(512),
                kind: Some(SemanticBoundaryKind::ImmutablePrefix),
                tier: Some("l2".into()),
                keep_state: Some(true),
                ..Default::default()
            },
            SemanticBoundarySpec {
                boundary_id: "branch_1".into(),
                token_offset: Some(1024),
                kind: Some(SemanticBoundaryKind::BranchPoint),
                tier: Some("l1.5".into()),
                keep_state: Some(true),
                ..Default::default()
            },
            SemanticBoundarySpec {
                boundary_id: "ephemeral_tail".into(),
                token_offset: Some(1536),
                kind: Some(SemanticBoundaryKind::Ephemeral),
                tier: Some("none".into()),
                keep_state: Some(false),
                ..Default::default()
            },
        ];

        let plan = plan_request_semantics(
            Some("ctx_1"),
            &toks,
            256,
            16,
            None,
            &specs,
            &SemanticAutoConfig::default_agentic(),
            &vocab,
            0,
        );

        // Chunks 0..2 = RamAndSsd (repo_v1), 2..4 = RamOnly (branch_1), 4..6 = SkipSpill (ephemeral_tail)
        assert_eq!(plan.spill_directive_for_chunk(0), SpillTierDirective::RamAndSsd);
        assert_eq!(plan.spill_directive_for_chunk(1), SpillTierDirective::RamAndSsd);
        assert_eq!(plan.spill_directive_for_chunk(2), SpillTierDirective::RamOnly);
        assert_eq!(plan.spill_directive_for_chunk(3), SpillTierDirective::RamOnly);
        assert_eq!(plan.spill_directive_for_chunk(4), SpillTierDirective::SkipSpill);
        assert_eq!(plan.spill_directive_for_chunk(5), SpillTierDirective::SkipSpill);

        // State anchors include trailing chunk 5, retain-gap chunk 4, repo_v1 chunk 1, branch_1 chunk 3!
        assert!(plan.state_anchor_chunks.contains(&5));
        assert!(plan.state_anchor_chunks.contains(&4));
        assert!(plan.state_anchor_chunks.contains(&1));
        assert!(plan.state_anchor_chunks.contains(&3));

        // Checkpoint report picks deepest explicit boundary covered by cached_tokens
        let cp = build_checkpoint_report(1600, 1024, &plan.anchors);
        assert_eq!(cp.restored_boundary_id.as_deref(), Some("branch_1"));
        assert_eq!(cp.restored_prefix_tokens, 1024);
        assert_eq!(cp.re_prefill_tokens, 576);

        // Decode token classification works across models
        let cfg = SemanticAutoConfig::default_agentic();
        assert_eq!(
            vocab.classify_decode_token(90005, &cfg),
            Some(SemanticBoundaryKind::ToolTurn)
        );
        assert_eq!(
            vocab.classify_decode_token(90001, &cfg),
            Some(SemanticBoundaryKind::ReasoningCut)
        );
    }

    #[test]
    fn anchor_registry_records_filters_and_drops() {
        let reg = AnchorRegistry::new(64);
        let toks: Vec<i32> = (0..1024).collect();
        let anchors = vec![
            SemanticAnchorRecord {
                boundary_id: "repo_v1".into(),
                ctx_id: Some("ctx_a".into()),
                token_pos: 512,
                aligned_tokens: 512,
                kind: Some(SemanticBoundaryKind::ImmutablePrefix),
                tier: Some("l2".into()),
                has_state: true,
                auto_detected: false,
                dp_idx: Some(0),
                pin_ttl_ms: Some(60_000),
            },
            SemanticAnchorRecord {
                boundary_id: "branch_b".into(),
                ctx_id: Some("ctx_b".into()),
                token_pos: 768,
                aligned_tokens: 768,
                kind: Some(SemanticBoundaryKind::BranchPoint),
                tier: Some("l1.5".into()),
                has_state: true,
                auto_detected: false,
                dp_idx: Some(1),
                pin_ttl_ms: None,
            },
        ];
        reg.record_anchors("ctx_a", Some(0), &toks, &anchors[..1]);
        reg.record_anchors("ctx_b", Some(1), &toks, &anchors[1..]);
        assert_eq!(reg.len(), 2);
        assert_eq!(reg.list(Some("ctx_a")).len(), 1);
        assert_eq!(reg.get("repo_v1").unwrap().token_ids.len(), 512);
        assert!(reg.remove("repo_v1").is_some());
        assert_eq!(reg.len(), 1);
    }
}
