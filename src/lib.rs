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
//!   and reports exact [`oms_contracts::ProjectionConstraints`] (`projection_constraints.rs`).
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
//! - **Recovery After a Provider Switch**: Calls in the history that came from a provider without
//!   native IDs are replayed as `oms_call_<LogicalCallId>`, in the call and its result. These IDs
//!   exist only in the request.

#![forbid(unsafe_code)]

pub mod cache;
pub mod config;
pub mod encode;
pub mod error;
pub mod parse;
pub mod projection_constraints;
pub mod provider;
pub mod replay;
pub mod thinking;

pub use cache::{
    BreakpointTarget, CacheBreakpointPlan, EncodedWireBlock, EncodedWireMessage,
    apply_cache_breakpoints, cache_control_value, is_cacheable_json_block, plan_cache_breakpoints,
};
pub use config::{
    ANTHROPIC_MESSAGES_API_FAMILY, AnthropicAuthMode, AnthropicCacheTtl, AnthropicMessagesConfig,
    AnthropicThinkingConfig, AtomicEpochProvider, CACHE_LOOKBACK_BLOCKS, COMPACTION_BETA, Clock,
    DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT, DEFAULT_ANTHROPIC_VERSION, DEFAULT_COMPAT_CLASS,
    DEFAULT_ENCODING_REV, DEFAULT_MAX_TOKENS, DEFAULT_TIMEOUT_MS, EXTENDED_CACHE_TTL_BETA,
    EpochProvider, EpochSnapshot, FixedClock, INTERLEAVED_THINKING_BETA, LEGACY_COMPACTION_BETA,
    LogicalCallIdAllocator, MAX_CACHE_BREAKPOINTS, PROVIDER_MODULE_ID, PROVIDER_VERSION,
    RetryPolicy, StaticEpochProvider, SystemClock, model_family,
};
pub use encode::{
    ANTHROPIC_MAX_IMAGE_BASE64_BYTES, ANTHROPIC_MAX_IMAGE_RAW_BYTES,
    ANTHROPIC_MAX_REQUEST_IMAGE_BASE64_BYTES, ANTHROPIC_MAX_REQUEST_IMAGES,
    ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT, ContributionResolver, EncodeOptions,
    EncodedImageBlock, EncodedMessagesRequest, ImageEncodeError, ImagePayloadResolver,
    InMemoryContributionResolver, InMemoryImagePayloadResolver, anthropic_service_tier,
    compute_projection_digest, effective_model, encode_messages_request,
    encode_messages_request_with_options, encode_tool_descriptor, encode_tool_outcome,
};
pub use error::{AnthropicError, MalformedCorrelationKind};
pub use parse::{
    MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, ParseContext, is_sse_response, parse_messages_body,
    parse_messages_stream,
};
pub use projection_constraints::compute_projection_constraints;
pub use provider::AnthropicMessagesProvider;
pub use replay::{
    AnthropicCallCorrelation, AnthropicCorrelationPayload, AnthropicNativeCompactionPayload,
    AnthropicReplyBlock, AnthropicSignedBlockKind, AnthropicSignedBlocksPayload,
    InMemoryReplayPayloadStore, ReplayPayloadStore, VerbatimJson, VerbatimSignedBlock,
    load_verified_payload, store_verified_payload,
};
pub use thinking::{AnthropicEffort, anthropic_max_request_images};
