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
//! - **Prompt-Cache Keepalive (`keepalive.rs`)**: Bounded lightweight `cache_touch` refresh
//!   controller keeping warm prefix caches alive during idle intervals with strict cancellation,
//!   stop-on-drop, and hard tick budget caps.
//! - **`/slow` Service Tier & `/extended-context` (`slow_mode.rs`, `encode.rs`)**: Wires
//!   `ServiceTier::Slow` / `anthropic-usage-limit: slow` headers, slow-lane response header
//!   parsing & retry hooks, and opt-in 1M extended context (`context-1m-2025-08-07`).
//! - **Anthropic Beta Remote Compaction (`compaction.rs`)**: On-demand `compact_remote` over
//!   the Messages compaction beta (`compact-2026-09-04`), persisting verbatim signed compaction
//!   blocks as durable `ReplayMode::NativeCompaction` attachments.
//! - **Configurable Stream Filters (`stream_filter.rs`)**: Integrates `ThinkingLoopDetector`
//!   and `StreamMarkupHealer` from `oms-provider-support` without altering valid Anthropic
//!   signed `thinking` or `redacted_thinking` blocks or signatures.
//! - **Quota Fetcher & Header Parser (`quota.rs`)**: Parses `anthropic-ratelimit-*` headers
//!   and optional `/api/oauth/usage` payloads into typed [`ProviderQuotaSnapshot`] values.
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
pub mod compaction;
pub mod config;
pub mod encode;
mod endpoint_url;
pub mod error;
pub mod keepalive;
pub mod parse;
pub mod projection_constraints;
pub mod provider;
pub mod quota;
pub mod replay;
pub mod slow_mode;
pub mod stream_filter;
pub mod thinking;

pub use cache::{
    BreakpointTarget, CacheBreakpointPlan, EncodedWireBlock, EncodedWireMessage,
    apply_cache_breakpoints, cache_control_value, is_cacheable_json_block, plan_cache_breakpoints,
};
pub use compaction::{
    AnthropicCompactionOptions, AnthropicCompactionResult, EncodedCompactionRequest,
    MAX_COMPACTION_INSTRUCTIONS_BYTES, encode_compaction_request, parse_compaction_response,
};
pub use config::{
    ANTHROPIC_MESSAGES_API_FAMILY, AnthropicAuthMode, AnthropicCacheTtl, AnthropicMessagesConfig,
    AnthropicThinkingConfig, AtomicEpochProvider, CACHE_KEEPALIVE_BETA, CACHE_LOOKBACK_BLOCKS,
    COMPACTION_BETA, Clock, DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT, DEFAULT_ANTHROPIC_VERSION,
    DEFAULT_COMPAT_CLASS, DEFAULT_ENCODING_REV, DEFAULT_MAX_TOKENS, DEFAULT_TIMEOUT_MS,
    EXTENDED_CACHE_TTL_BETA, EXTENDED_CONTEXT_1M_BETA, EpochProvider, EpochSnapshot,
    FAST_MODE_BETA, FixedClock, INTERLEAVED_THINKING_BETA, LEGACY_COMPACTION_BETA,
    LogicalCallIdAllocator, MAX_CACHE_BREAKPOINTS, OAUTH_AUTH_BETA, PROVIDER_MODULE_ID,
    PROVIDER_VERSION, RetryPolicy, StaticEpochProvider, SystemClock, model_family,
};
pub use encode::{
    ANTHROPIC_MAX_IMAGE_BASE64_BYTES, ANTHROPIC_MAX_IMAGE_RAW_BYTES, ANTHROPIC_MAX_REQUEST_BYTES,
    ANTHROPIC_MAX_REQUEST_IMAGE_BASE64_BYTES, ANTHROPIC_MAX_REQUEST_IMAGES,
    ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT, ANTHROPIC_REQUEST_NON_IMAGE_HEADROOM_BYTES,
    ContributionResolver, EncodeOptions, EncodedImageBlock, EncodedMessagesRequest,
    ImageEncodeError, ImagePayloadResolver, InMemoryContributionResolver,
    InMemoryImagePayloadResolver, anthropic_service_tier, compute_projection_digest,
    effective_model, encode_messages_request, encode_messages_request_with_options,
    encode_tool_descriptor, encode_tool_outcome,
};
pub use error::{AnthropicError, MalformedCorrelationKind};
pub use keepalive::{
    AnthropicCacheKeepalive, AnthropicCacheKeepaliveMode, CACHE_KEEPALIVE_ACTIVE_VALUE,
    CACHE_KEEPALIVE_HEADER, CACHE_TOUCH_PATH, CacheKeepaliveConfig,
    DEFAULT_KEEPALIVE_ACTIVITY_WINDOW, DEFAULT_KEEPALIVE_FAILURE_COOLDOWN,
    DEFAULT_KEEPALIVE_INTERVAL, DEFAULT_KEEPALIVE_MAX_CONSECUTIVE_FAILURES,
    DEFAULT_KEEPALIVE_MAX_NOT_FOUND, DEFAULT_KEEPALIVE_MAX_TICKS,
    DEFAULT_KEEPALIVE_RECORD_LIFETIME, DEFAULT_KEEPALIVE_TOUCH_TIMEOUT_MS,
    HARD_MAX_KEEPALIVE_CONSECUTIVE_FAILURES, HARD_MAX_KEEPALIVE_INTERVAL, HARD_MAX_KEEPALIVE_TICKS,
    HARD_MAX_KEEPALIVE_TOUCH_TIMEOUT_MS, KeepaliveSnapshot, KeepaliveStopReason,
    KeepaliveTickOutcome, MAX_KEEPALIVE_REQUEST_ID_LEN, MIN_KEEPALIVE_INTERVAL,
    cache_touch_endpoint_url, extract_anthropic_request_id, response_has_active_cache_keepalive,
};
pub use parse::{
    MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, ParseContext, is_sse_response, parse_messages_body,
    parse_messages_body_with_filters, parse_messages_stream, parse_messages_stream_with_filters,
};
pub use projection_constraints::compute_projection_constraints;
pub use provider::AnthropicMessagesProvider;
pub use quota::{
    ANTHROPIC_USAGE_ENDPOINT_PATH, AnthropicQuotaFetcher, DEFAULT_QUOTA_WARNING_THRESHOLD,
    MAX_QUOTA_LIMITS, MAX_QUOTA_RESPONSE_BYTES, ProviderQuotaSnapshot, QuotaLimit, QuotaSource,
    QuotaStatus, QuotaUnit, QuotaWindow, usage_endpoint_url,
};
pub use replay::{
    AnthropicCallCorrelation, AnthropicCorrelationPayload, AnthropicNativeCompactionPayload,
    AnthropicReplyBlock, AnthropicSignedBlockKind, AnthropicSignedBlocksPayload,
    InMemoryReplayPayloadStore, ReplayPayloadStore, VerbatimJson, VerbatimSignedBlock,
    load_verified_payload, store_verified_payload,
};
pub use slow_mode::{
    ANTHROPIC_SLOW_USAGE_LIMIT, ANTHROPIC_USAGE_LIMIT_HEADER, AnthropicContextWindow,
    AnthropicGraceUtilization, AnthropicSlowMode, AnthropicSlowModeFailure, AnthropicSlowModeHooks,
    AnthropicSlowModeRetry, AnthropicSlowModeSignal, AnthropicSlowOffer, AnthropicSlowStatus,
    MAX_SLOW_MODE_CAPACITY_ATTEMPTS, MAX_SLOW_MODE_WAIT_MS, parse_anthropic_slow_mode_headers,
};
pub use stream_filter::{
    AnthropicStreamFilterConfig, DsmlHealMode, StreamFilterReport, StreamHealChunk,
    StreamHealConfig, StreamMarkupHealer, ThinkingLoopAction, ThinkingLoopConfig,
    ThinkingLoopDetection, ThinkingLoopDetector, ThinkingLoopKind, ThinkingLoopObservation,
};
pub use thinking::{AnthropicEffort, anthropic_max_request_images};
