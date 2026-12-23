//! Specialized Qwen4-35B-A3B subsystems for Apple Silicon MLX.
//!
//! Designed as a standalone workspace crate whose modules cleanly merge into `qwen4-mlx`:
//! - [`ple`]: Per-Layer N-gram Embedding (PLE) with both In-RAM and SSD (`memmap2`) on-demand
//!   row lookup from sharded safetensors (dense and affine-quantized).
//! - [`mtp`]: 1-layer hybrid Multi-Token Prediction (MTP) drafter + speculative verification loop
//!   with exact greedy & lossless stochastic rejection sampling and cache rollback.
//! - [`tokenizer`]: Native Qwen4 `tiktoken.model` BPE + `tokenizer-compat/tokenizer.json` wrapper
//!   with segment-level `allow_special` control-token anti-injection.
//! - [`chat`]: Qwen4 chat/control-token formatting (`reasoning_effort`, `preserve_thinking`,
//!   XML tool calls, thinking-block & streaming response parsing).

pub mod chat;
pub mod config;
pub mod error;
pub mod mtp;
pub mod norm;
pub mod ple;
pub mod tokenizer;
pub mod weights;

pub use chat::{
    normalize_thinking_controls, parse_assistant_response_ids, parse_assistant_response_text,
    ChatMessage, ChatOptions, ChatRole, ContentPart, EncodeSegment, MessageContent,
    ParsedAssistantResponse, ParsedToolCall, Qwen4ChatEncoder, ReasoningEffort, StreamingDelta,
    StreamingResponseParser, ToolArguments, ToolCall, ToolDefinition, IGNORE_INDEX,
};
pub use config::{MtpConfig, QuantConfig, QuantSpec, Qwen4Config, Qwen4TextConfig, RopeParameters};
pub use error::{Error, Result};
pub use mtp::{
    MtpDecoderSnapshot, MtpSpeculativeDecoder, MtpTargetModel, Qwen4GatedResidual,
    Qwen4MtpAttention, Qwen4MtpLayer, Qwen4MtpModule, Qwen4QsaIndexer, Qwen4SparseMoeBlock,
    Qwen4SwitchLinear, SpeculativeConfig, SpeculativeRoundResult, SpeculativeStats,
    TargetForwardOutput, TrimmableKvCache,
};
pub use norm::Qwen4RmsNorm;
pub use ple::{
    build_layer_multipliers, compute_ngram_indices, even_shard_sizes, find_nth_prime_after,
    is_prime, shift_right_ignore_eos, splitmix64, InRamShard, InRamShardedEmbedding,
    NgramEmbeddingBackend, PleCache, PleConfig, PleLoadMode, PleSpeculativeSnapshot,
    Qwen4NGramEmbedding, Qwen4PleLayer, SsdLookupStats, SsdShardedEmbedding,
};
pub use tokenizer::{
    stop_token_ids, HfCompatTokenizer, Qwen4Tokenizer, Qwen4TokenizerProtocol, TiktokenBpe,
    ENDOFTEXT_ID, IM_END_ID, IM_START_ID, THINK_END_ID, THINK_START_ID, TOOL_CALL_END_ID,
    TOOL_CALL_START_ID, VOCAB_SIZE,
};
