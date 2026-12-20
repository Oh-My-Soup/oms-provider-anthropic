//! `oms-provider-anthropic` — Anthropic Messages API Provider for OMS v2 (Slot 1,
//! RFC-0001 v5 §§4.4 Slot 1, 5.2, 7 Phase 2, R9–R11, R19, B4).
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]`
//! - **Brokered HTTP & Credential Isolation (`R19`)**: Uses exclusively
//!   [`oms_sdk::HttpCredentialBroker`] + opaque [`oms_contracts::SecretHandleId`]
//!   with `x-api-key` (or `authorization: Bearer ` for OAuth), `anthropic-version: 2023-06-01`,
//!   contextual `anthropic-beta` tokens, and [`oms_contracts::RedirectPolicy::DenyAll`]
//!   (or `SameOriginOnly`). Never holds or logs raw API keys or bearer tokens.
//! - **20-Block Lookback & 4-Breakpoint Cache Planner (`cache.rs`)**: Counts provider-visible
//!   content blocks separately from tokens, places at most 4 ephemeral `cache_control`
//!   breakpoints across `(system, tools, historical warm prefix / bridge, continuation edge)`,
//!   and reports exact [`oms_contracts::ProjectionConstraints`].
//! - **Verbatim Signed Thinking, Redacted Thinking & Signed Compaction (`replay.rs`, `encode.rs`,
//!   `parse.rs`)**: Preserves signed `thinking` (even when visible thinking text is empty!),
//!   `redacted_thinking`, and signed `compaction` + verbatim `tool_changes` byte-for-byte via
//!   [`VerbatimJson`] without reformatting, key reordering, or pretty-printing; safely strips
//!   foreign or compatibility-mismatched attachments.
//! - **Non-Empty Error `tool_result` Invariant & Refusal Isolation**: Guarantees non-empty,
//!   non-whitespace content whenever `is_error: true`, and isolates `stop_reason == "refusal"`
//!   into `ProviderEvent::RefusalDiagnostic` rather than ordinary user-visible replay.
//! - **RFC-0001 B4 Enforcement**: Rejects batches with duplicate or missing/empty `tool_use.id`
//!   before execution without fabricating synthetic native IDs.

#![forbid(unsafe_code)]

pub mod cache;
pub mod config;
pub mod encode;
pub mod error;
pub mod parse;
pub mod provider;
pub mod replay;

pub use cache::{
    apply_cache_breakpoints, cache_control_value, compute_projection_constraints,
    is_cacheable_json_block, plan_cache_breakpoints, BreakpointTarget, CacheBreakpointPlan,
    EncodedWireBlock, EncodedWireMessage,
};
pub use config::{
    AnthropicAuthMode, AnthropicCacheTtl, AnthropicMessagesConfig, AnthropicThinkingConfig,
    AtomicEpochProvider, Clock, EpochProvider, EpochSnapshot, FixedClock, LogicalCallIdAllocator,
    StaticEpochProvider, SystemClock, ANTHROPIC_MESSAGES_API_FAMILY, CACHE_LOOKBACK_BLOCKS,
    COMPACTION_BETA, DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT, DEFAULT_ANTHROPIC_VERSION,
    DEFAULT_COMPAT_CLASS, DEFAULT_ENCODING_REV, DEFAULT_MAX_TOKENS, DEFAULT_TIMEOUT_MS,
    EXTENDED_CACHE_TTL_BETA, INTERLEAVED_THINKING_BETA, LEGACY_COMPACTION_BETA,
    MAX_CACHE_BREAKPOINTS, PROVIDER_MODULE_ID, PROVIDER_VERSION,
};
pub use encode::{
    compute_projection_digest, effective_model, encode_messages_request,
    encode_messages_request_with_options, encode_tool_descriptor, encode_tool_outcome,
    ContributionResolver, EncodeOptions, EncodedMessagesRequest, InMemoryContributionResolver,
};
pub use error::{AnthropicError, MalformedCorrelationKind};
pub use parse::{
    is_sse_response, parse_messages_body, parse_messages_stream, ParseContext, MAX_SSE_BODY_BYTES,
    MAX_SSE_LINE_BYTES,
};
pub use provider::AnthropicMessagesProvider;
pub use replay::{
    load_verified_payload, store_verified_payload, AnthropicCallCorrelation,
    AnthropicCorrelationPayload, AnthropicNativeCompactionPayload, AnthropicSignedBlockKind,
    AnthropicSignedBlocksPayload, InMemoryReplayPayloadStore, ReplayPayloadStore, VerbatimJson,
    VerbatimSignedBlock,
};
