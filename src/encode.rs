//! Anthropic Messages API request encoder (RFC-0001 §4.4 Slot 1, R9–R11, B4).
//!
//! Guarantees:
//! - Verbatim signed `thinking` (even with empty visible text!), `redacted_thinking`,
//!   and signed `compaction` (including verbatim `tool_changes`) blocks from compatible
//!   [`oms_contracts::ReplayAttachment`]s are emitted **byte-for-byte** directly into
//!   `body_bytes` via [`VerbatimJson`] without reformatting, key reordering, or pretty-printing.
//! - Foreign or incompatible signed/compaction attachments (where `owner` or
//!   `compatibility_key` mismatches) are cleanly stripped/ignored without failing.
//! - Error `tool_result` blocks (`is_error: true` for `Failed`, `Denied`, `Cancelled`,
//!   `OutcomeUnknown`, or `Completed` with `output.is_error == true`) strictly guarantee
//!   non-empty, non-whitespace content.
//! - Contiguous `MessageRole::Tool` results are merged into a single `"user"` message with
//!   `tool_result` blocks ordered strictly in canonical `tool_use` call order.
//! - Ephemeral cache breakpoints are planned and applied via [`crate::cache`] respecting the
//!   hard 4-breakpoint cap and ~20-block lookback window.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
};

use oms_contracts::{
    CacheRetention, ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, MessageRole,
    ModelRequestOptions, ProviderCallId, ProviderRequestPlan, ReplayCompatibilityKey,
    SamplingParams, ServiceTier, ToolCallSpec, ToolDescriptor, ToolResultBlock,
};
pub use oms_provider_support::{
    EncodedImageBlock, ImageEncodeError, ImagePayloadResolver, InMemoryImagePayloadResolver,
};
use oms_provider_support::{
    extract_host_call_order, full_history_call_ids, plain_text, projection_digest,
    resolve_request_contributions, scrub_error_label, turn_local_position,
};
use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    cache::{
        CacheBreakpointPlan, EncodedWireBlock, EncodedWireMessage, apply_cache_breakpoints,
        plan_cache_breakpoints,
    },
    config::{
        AnthropicAuthMode, AnthropicCacheTtl, AnthropicMessagesConfig, CACHE_KEEPALIVE_BETA,
        COMPACTION_BETA, EXTENDED_CACHE_TTL_BETA, EXTENDED_CONTEXT_1M_BETA,
        INTERLEAVED_THINKING_BETA, LEGACY_COMPACTION_BETA, OAUTH_AUTH_BETA,
    },
    error::{AnthropicError, MalformedCorrelationKind},
    replay::{ReplayPayloadStore, VerbatimJson},
    slow_mode::{ANTHROPIC_SLOW_USAGE_LIMIT, ANTHROPIC_USAGE_LIMIT_HEADER},
    thinking::{anthropic_max_request_images_for_config, validate_sampling_options},
};

mod images;
mod prefix;
mod replay_resolution;
mod reply;
mod tool_results;

pub use images::{
    ANTHROPIC_MAX_IMAGE_BASE64_BYTES, ANTHROPIC_MAX_IMAGE_RAW_BYTES, ANTHROPIC_MAX_REQUEST_BYTES,
    ANTHROPIC_MAX_REQUEST_IMAGE_BASE64_BYTES, ANTHROPIC_MAX_REQUEST_IMAGES,
    ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT, ANTHROPIC_REQUEST_NON_IMAGE_HEADROOM_BYTES,
};
use images::{ImageSlotKey, encode_image_slot, pre_resolve_newest_images};
pub use oms_sdk::{ContributionResolver, InMemoryContributionResolver};
use prefix::PrefixDigest;
use replay_resolution::resolve_replay_attachments;
use reply::restore_reply_order;
pub(crate) use reply::{REDACTED_THINKING_REASON, content_layout, text_block, tool_use_block};
use tool_results::encode_ordered_tool_results;
pub use tool_results::encode_tool_outcome;

/// Options controlling Anthropic request encoding (contribution lookup, verbatim replay store,
/// inline image resolution, per-request [`ModelRequestOptions`], and `/slow` & `/extended-context`
/// overrides).
#[derive(Default)]
pub struct EncodeOptions<'a> {
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
    pub replay_store: Option<&'a dyn ReplayPayloadStore>,
    pub image_resolver: Option<&'a dyn ImagePayloadResolver>,
    pub request_options: Option<&'a ModelRequestOptions>,
    /// Optional per-request override for `/extended-context` (`context-1m-2025-08-07` beta).
    pub extended_context: Option<bool>,
    /// Optional per-request override for `/slow` (`anthropic-usage-limit: slow`).
    pub slow_mode: Option<bool>,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new() -> Self {
        Self {
            contribution_resolver: None,
            replay_store: None,
            image_resolver: None,
            request_options: None,
            extended_context: None,
            slow_mode: None,
        }
    }

    pub const fn with_contribution_resolver(
        mut self,
        resolver: &'a dyn ContributionResolver,
    ) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    pub const fn with_replay_store(mut self, store: &'a dyn ReplayPayloadStore) -> Self {
        self.replay_store = Some(store);
        self
    }

    /// Supply an [`ImagePayloadResolver`] to wire-encode [`ContentBlock::ImageRef`] as native
    /// Anthropic base64 `"image"` blocks.
    pub const fn with_image_resolver(mut self, resolver: &'a dyn ImagePayloadResolver) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Attach [`ModelRequestOptions`] (`ServiceTier`, `CacheRetention`, `SamplingParams`).
    pub const fn with_request_options(mut self, request_options: &'a ModelRequestOptions) -> Self {
        self.request_options = Some(request_options);
        self
    }

    /// Override `/extended-context` (1M context window beta header opt-in) for this request.
    pub const fn with_extended_context(mut self, enabled: bool) -> Self {
        self.extended_context = Some(enabled);
        self
    }

    /// Override `/slow` (slow serving lane header & tier) for this request.
    pub const fn with_slow_mode(mut self, enabled: bool) -> Self {
        self.slow_mode = Some(enabled);
        self
    }
}

/// Map a [`ServiceTier`] hint onto Anthropic's `service_tier` request field.
///
/// - [`ServiceTier::Default`] -> `None` (omit field; preserve provider default)
/// - [`ServiceTier::Fast`] and [`ServiceTier::UltraFast`] -> `Some("auto")` (Priority Tier when available)
/// - [`ServiceTier::Slow`] -> `Some("standard_only")` (Standard Tier only)
pub const fn anthropic_service_tier(service_tier: ServiceTier) -> Option<&'static str> {
    match service_tier {
        ServiceTier::Default => None,
        ServiceTier::Fast | ServiceTier::UltraFast => Some("auto"),
        ServiceTier::Slow => Some("standard_only"),
    }
}

/// Output of [`encode_messages_request`] / [`encode_messages_request_with_options`].
#[derive(Clone, PartialEq)]
pub struct EncodedMessagesRequest {
    /// Exact serialized wire UTF-8 JSON bytes sent directly to `HttpCredentialBroker`,
    /// preserving verbatim signed blocks (`thinking`, `redacted_thinking`, `compaction`,
    /// and `tool_changes`) byte-for-byte with zero reformatting or key reordering.
    pub body_bytes: Vec<u8>,
    /// Computed 4-breakpoint, 20-block lookback cache plan applied to this request.
    pub cache_plan: CacheBreakpointPlan,
    /// Deduplicated `anthropic-beta` header tokens required for this request.
    pub required_betas: Vec<String>,
    /// Additional non-credential HTTP headers required for this request (e.g.
    /// `anthropic-usage-limit: slow` when `/slow` is active).
    pub extra_headers: BTreeMap<String, String>,
    /// Effective resolved [`ServiceTier`] applied to the wire request.
    pub(crate) effective_service_tier: ServiceTier,
    /// Projection digest covering all messages in `plan.messages`.
    pub next_projection_digest: ContentDigest,
    /// Digest of `system`, `tools` and all messages of the request without cache breakpoints.
    /// The signed blocks of the reply are bound to this content.
    pub prefix_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping this projection and replay attachments.
    pub compatibility_key: ReplayCompatibilityKey,
    /// Number of foreign or incompatible `ReplayAttachment`s safely stripped/ignored.
    pub stripped_foreign_attachments: usize,
}

impl EncodedMessagesRequest {
    /// Parse the structured request body on demand without retaining a second copy of inline
    /// base64 image payloads in every encoded request.
    pub fn body(&self) -> Result<Value, AnthropicError> {
        serde_json::from_slice(&self.body_bytes)
            .map_err(|error| AnthropicError::Json(error.to_string()))
    }
}

impl fmt::Debug for EncodedMessagesRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EncodedMessagesRequest")
            .field("body_bytes_len", &self.body_bytes.len())
            .field("cache_plan", &self.cache_plan)
            .field("required_betas", &self.required_betas)
            .field("extra_headers", &self.extra_headers)
            .field("effective_service_tier", &self.effective_service_tier)
            .field("next_projection_digest", &self.next_projection_digest)
            .field("prefix_digest", &self.prefix_digest)
            .field("covered_entries", &self.covered_entries)
            .field("compatibility_key", &self.compatibility_key)
            .field(
                "stripped_foreign_attachments",
                &self.stripped_foreign_attachments,
            )
            .finish()
    }
}

/// Resolve the effective model name (`plan.model` falls back to `config.model`).
pub fn effective_model<'a>(
    config: &'a AnthropicMessagesConfig,
    plan: &'a ProviderRequestPlan,
) -> &'a str {
    if plan.model.is_empty() {
        &config.model
    } else {
        &plan.model
    }
}

pub(crate) fn validate_model_name(field: &str, model: &str) -> Result<(), AnthropicError> {
    if model.is_empty()
        || model != model.trim()
        || model.chars().any(char::is_whitespace)
        || model.chars().any(char::is_control)
    {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field} must be non-empty and contain no whitespace or control characters"
        )));
    }
    Ok(())
}

/// Deterministically compute the projection digest for `covered_entries` under `config`.
pub fn compute_projection_digest(
    config: &AnthropicMessagesConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
) -> ContentDigest {
    projection_digest::compute_projection_digest(
        plan,
        covered_entries,
        &config.compatibility_key_for_model(effective_model(config, plan)),
        [
            ("model", json!(effective_model(config, plan))),
            ("system_override", json!(config.system_override)),
        ],
    )
}

/// Map a canonical [`ToolDescriptor`] to an Anthropic Messages tool definition (`input_schema`).
pub fn encode_tool_descriptor(desc: &ToolDescriptor) -> Value {
    json!({
        "name": desc.tool_id,
        "description": desc.description,
        "input_schema": desc.input_schema_json,
    })
}

/// Convenience wrapper around [`encode_messages_request_with_options`].
pub fn encode_messages_request(
    config: &AnthropicMessagesConfig,
    plan: &ProviderRequestPlan,
) -> Result<EncodedMessagesRequest, AnthropicError> {
    encode_messages_request_with_options(config, plan, &EncodeOptions::new())
}

/// Internal override used by [`crate::compaction::encode_compaction_request`] to reuse the
/// exact verbatim replay, tool-order, and cache-planning pipeline for on-demand compaction.
pub(crate) struct CompactionEncodeOverride<'a> {
    pub(crate) instructions: Option<&'a str>,
    pub(crate) max_tokens: Option<u32>,
    pub(crate) model: Option<&'a str>,
}

/// Encode a frozen [`ProviderRequestPlan`] into an Anthropic Messages API request with
/// verbatim signed replay, non-empty error `tool_result` guarantees, and 4-breakpoint /
/// 20-block lookback prompt caching.
pub fn encode_messages_request_with_options(
    config: &AnthropicMessagesConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<EncodedMessagesRequest, AnthropicError> {
    encode_messages_request_internal(config, plan, options, None)
}

pub(crate) fn encode_messages_request_internal(
    config: &AnthropicMessagesConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
    compaction_override: Option<&CompactionEncodeOverride<'_>>,
) -> Result<EncodedMessagesRequest, AnthropicError> {
    config.validate()?;
    if !plan.model.is_empty() {
        validate_model_name("plan.model", &plan.model)?;
    }
    let model_name = compaction_override
        .and_then(|ov| ov.model)
        .unwrap_or_else(|| effective_model(config, plan));
    validate_model_name("effective model", model_name)?;
    if let Some(request_options) = options.request_options {
        request_options.validate()?;
        if let Some(sampling) = request_options.sampling.as_ref() {
            validate_sampling_options(
                model_name,
                &config.anthropic_version,
                config.thinking.as_ref(),
                config.max_tokens,
                &config.extra_betas,
                sampling,
            )?;
        }
    }

    let compat_key = config.compatibility_key_for_model(model_name);
    let covered_entries: Vec<u64> = plan.messages.iter().map(|msg| msg.entry_id).collect();
    let next_projection_digest = compute_projection_digest(config, plan, &covered_entries);

    // 1. Resolve compatible durable ReplayAttachments (SignedBlock & NativeCompaction)
    //    and safely strip/ignore any foreign or compatibility_key-mismatched attachments.
    let resolved_replay = resolve_replay_attachments(plan, &compat_key, options.replay_store)?;

    // 2. Look up the call IDs. The request replays the full history, so calls of providers
    //    without native IDs get a derived one, which is not stored (recovery rule for B4 after
    //    a provider switch).
    let call_id_by_logical = full_history_call_ids(&plan.messages)?;

    // 3. Deduplicate frozen InjectionReceipts not already embedded inside canonical messages.
    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }
    let contributions = resolve_request_contributions(
        plan,
        &embedded_injection_ids,
        options.contribution_resolver,
        None,
    )?;

    // 4. Assemble top-level `system` blocks from config override, leading System messages,
    //    and SystemInstructions frozen contributions.
    let mut system_blocks: Vec<Value> = Vec::new();
    if let Some(sys) = config
        .system_override
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
    {
        system_blocks.push(json!({ "type": "text", "text": sys }));
    }

    let mut msg_start_idx = 0usize;
    while let Some(msg) = plan
        .messages
        .get(msg_start_idx)
        .filter(|msg| msg.role == MessageRole::System)
    {
        let sys_text = plain_text(msg);
        if !sys_text.trim().is_empty() {
            system_blocks.push(json!({ "type": "text", "text": sys_text }));
        }
        msg_start_idx += 1;
    }

    for contrib in contributions.system {
        if !contrib.trim().is_empty() {
            system_blocks.push(json!({ "type": "text", "text": contrib }));
        }
    }

    // 5. Encode tool descriptors and pre-resolve newest images within model/byte limits.
    let mut tools: Vec<Value> = plan.tools.iter().map(encode_tool_descriptor).collect();
    let extended_context_enabled = options
        .extended_context
        .unwrap_or_else(|| config.extended_context.is_extended_1m());
    let max_request_images = if extended_context_enabled {
        ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT
    } else {
        anthropic_max_request_images_for_config(model_name, &config.extra_betas)
    };
    let mut resolved_images = pre_resolve_newest_images(
        plan,
        msg_start_idx,
        max_request_images,
        options.image_resolver,
    )?;

    // 6. Encode messages with verbatim signed thinking/redacted/compaction preservation
    //    and canonical tool_result ordering.
    let mut wire_messages: Vec<EncodedWireMessage> = Vec::new();
    let mut prefix = PrefixDigest::new(&system_blocks, &tools)?;

    push_user_texts(&mut wire_messages, &contributions.prefix);

    for compaction in &resolved_replay.standalone_compactions {
        wire_messages.push(EncodedWireMessage {
            role: "assistant",
            content: vec![EncodedWireBlock::VerbatimNonCacheable(
                compaction.raw_compaction_block_json.clone(),
            )],
            source_entries: compaction.covered_entries.clone(),
            is_exchange_boundary: true,
        });
    }

    let mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>)> = Vec::new();
    let mut idx = msg_start_idx;

    // Recall for the current run follows the older history, so that the history stays the same.
    let turn_local_idx = turn_local_position(&plan.messages);

    while let Some(msg) = plan.messages.get(idx) {
        if idx == turn_local_idx {
            push_user_texts(&mut wire_messages, &contributions.turn_local);
        }
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                let mut blocks: Vec<EncodedWireBlock> = Vec::new();
                let mut inline_results: Vec<(usize, usize, &ToolResultBlock)> = Vec::new();

                for (block_idx, block) in msg.content.iter().enumerate() {
                    match block {
                        ContentBlock::Text { text } => {
                            if !text.trim().is_empty() {
                                blocks.push(EncodedWireBlock::CacheableJson(
                                    json!({ "type": "text", "text": text }),
                                ));
                            }
                        }
                        ContentBlock::Reasoning { .. } | ContentBlock::ToolCall(_) => {
                            // Non-assistant turns never emit signed thinking blocks.
                        }
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            let image_block = encode_image_slot(
                                ImageSlotKey {
                                    message: idx,
                                    block: block_idx,
                                    sub_block: None,
                                },
                                blob_ref,
                                media_type,
                                &mut resolved_images,
                            );
                            blocks.push(EncodedWireBlock::CacheableJson(image_block));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display = label.as_deref().unwrap_or(blob_ref.as_str());
                            blocks.push(EncodedWireBlock::CacheableJson(json!({
                                "type": "text",
                                "text": format!("[artifact: {display} ({media_type})]"),
                            })));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            blocks.push(EncodedWireBlock::CacheableJson(json!({
                                "type": "text",
                                "text": format!("[redacted: {reason}]"),
                            })));
                        }
                        ContentBlock::ToolResult(res) => {
                            inline_results.push((idx, block_idx, res));
                        }
                    }
                }

                if !inline_results.is_empty() {
                    let mut result_blocks = encode_ordered_tool_results(
                        &inline_results,
                        &call_id_by_logical,
                        &expected_call_order,
                        &mut resolved_images,
                    )?;
                    result_blocks.extend(blocks);
                    push_or_merge_user_message(
                        &mut wire_messages,
                        result_blocks,
                        vec![msg.entry_id],
                        true,
                        true,
                    );
                    expected_call_order.clear();
                } else if !blocks.is_empty() {
                    push_or_merge_user_message(
                        &mut wire_messages,
                        blocks,
                        vec![msg.entry_id],
                        false,
                        false,
                    );
                }

                idx += 1;
            }

            MessageRole::Assistant => {
                expected_call_order = extract_host_call_order(msg);

                let checkpoint = prefix.checkpoint();
                let prefix_digest = prefix.add_messages(&wire_messages)?;
                let mut combined: Vec<EncodedWireBlock> = Vec::new();
                let mut content: Vec<Value> = Vec::new();

                // Emit any compatible NativeCompaction block opening this assistant turn.
                if let Some(compactions) = resolved_replay.compactions_by_msg_idx.get(&idx) {
                    for comp in compactions {
                        combined.push(EncodedWireBlock::VerbatimNonCacheable(
                            comp.raw_compaction_block_json.clone(),
                        ));
                    }
                }

                for block in &msg.content {
                    match block {
                        // The API refuses a request with a text block of white space only.
                        ContentBlock::Text { text } if !text.trim().is_empty() => {
                            content.push(text_block(text));
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::Reasoning { .. }
                        | ContentBlock::ImageRef { .. }
                        | ContentBlock::ToolResult(_) => {
                            // Compatible signed thinking blocks are emitted verbatim via the
                            // verified SignedBlock ReplayAttachment above. Foreign or unsigned
                            // reasoning is NEVER replayed as fake signed Anthropic thinking and
                            // NEVER silently downgraded to plaintext!
                        }
                        ContentBlock::ToolCall(spec) => {
                            if spec.execution_owner == ExecutionOwner::Host {
                                let native_id = require_tool_use_id(spec, &call_id_by_logical)?;
                                content.push(tool_use_block(native_id, spec));
                            }
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display = label.as_deref().unwrap_or(blob_ref.as_str());
                            content
                                .push(text_block(&format!("[artifact: {display} ({media_type})]")));
                        }
                        // The raw block is replayed from its attachment or not at all.
                        ContentBlock::Redacted { reason, .. }
                            if reason == REDACTED_THINKING_REASON => {}
                        ContentBlock::Redacted { reason, .. } => {
                            content.push(text_block(&format!("[redacted: {reason}]")));
                        }
                    }
                }

                combined.extend(restore_reply_order(
                    content,
                    resolved_replay.signed_replies_by_msg_idx.get(&idx),
                    prefix_digest,
                )?);

                if combined.is_empty() {
                    // The next user content is merged into the last message.
                    prefix.restore(checkpoint);
                } else {
                    let has_tool_use = !expected_call_order.is_empty();
                    wire_messages.push(EncodedWireMessage {
                        role: "assistant",
                        content: combined,
                        source_entries: vec![msg.entry_id],
                        is_exchange_boundary: !has_tool_use,
                    });
                }

                idx += 1;
            }

            MessageRole::Tool => {
                // Merge contiguous Tool messages into a single Anthropic `"user"` message with
                // `tool_result` blocks ordered strictly in canonical `tool_use` call order!
                let mut grouped_results: Vec<(usize, usize, &ToolResultBlock)> = Vec::new();
                let mut entry_ids: Vec<u64> = Vec::new();
                while let Some(tool_msg) = plan
                    .messages
                    .get(idx)
                    .filter(|next| next.role == MessageRole::Tool)
                {
                    entry_ids.push(tool_msg.entry_id);
                    for (block_idx, block) in tool_msg.content.iter().enumerate() {
                        if let ContentBlock::ToolResult(res) = block {
                            grouped_results.push((idx, block_idx, res));
                        }
                    }
                    idx += 1;
                }

                let result_blocks = encode_ordered_tool_results(
                    &grouped_results,
                    &call_id_by_logical,
                    &expected_call_order,
                    &mut resolved_images,
                )?;
                if !result_blocks.is_empty() {
                    push_or_merge_user_message(
                        &mut wire_messages,
                        result_blocks,
                        entry_ids,
                        true,
                        true,
                    );
                }
                expected_call_order.clear();
            }
        }
    }
    if turn_local_idx >= plan.messages.len() {
        push_user_texts(&mut wire_messages, &contributions.turn_local);
    }

    if wire_messages.is_empty() {
        return Err(AnthropicError::InvalidConfig(
            "Anthropic Messages requests require at least one user or assistant message".to_owned(),
        ));
    }

    let prefix_digest = prefix.add_messages(&wire_messages)?.clone();

    // 7. Compute 4-breakpoint, 20-block lookback cache plan and apply if caching is enabled.
    let effective_cache_ttl = resolve_cache_settings(config, options.request_options);
    let ack_entries = plan
        .continuation
        .as_ref()
        .map(|continuation| continuation.acknowledged_input.as_slice());
    let cache_plan = plan_cache_breakpoints(&system_blocks, &tools, &wire_messages, ack_entries);
    if let Some(ttl) = effective_cache_ttl {
        apply_cache_breakpoints(
            &mut system_blocks,
            &mut tools,
            &mut wire_messages,
            &cache_plan,
            ttl,
        );
    }

    // 8. Compute required `anthropic-beta` header tokens and extra non-credential headers.
    let (effective_service_tier, slow_lane_active) = resolve_service_tier(config, options);
    let active_cache_ttl = effective_cache_ttl.filter(|_| !cache_plan.breakpoints.is_empty());
    let required_betas = compute_required_betas(
        config,
        resolved_replay.carries_signed_compaction || compaction_override.is_some(),
        resolved_replay.carries_legacy_compaction,
        active_cache_ttl,
        extended_context_enabled,
    );
    let mut extra_headers = BTreeMap::new();
    if slow_lane_active {
        extra_headers.insert(
            ANTHROPIC_USAGE_LIMIT_HEADER.to_owned(),
            ANTHROPIC_SLOW_USAGE_LIMIT.to_owned(),
        );
    }

    // 9. Serialize wire body DIRECTLY using `VerbatimJson` for signed blocks so signed bytes
    //    NEVER pass through `serde_json::Value`!
    let thinking_wire = config.thinking.as_ref().and_then(|thinking| {
        if !thinking.enabled {
            return None;
        }
        if let Some(budget) = thinking.budget_tokens {
            Some(json!({ "type": "enabled", "budget_tokens": budget }))
        } else {
            // Newer models leave the thinking text out by default.
            Some(json!({ "type": "adaptive", "display": "summarized" }))
        }
    });
    let output_config = config
        .thinking
        .as_ref()
        .filter(|thinking| thinking.enabled)
        .and_then(|thinking| thinking.effort)
        .map(|effort| json!({ "effort": effort.as_wire_str() }));

    let sampling = options
        .request_options
        .and_then(|req_opts| req_opts.sampling.as_ref());
    let effective_max_tokens = compaction_override
        .and_then(|ov| ov.max_tokens)
        .or_else(|| sampling.and_then(SamplingParams::max_output_tokens))
        .unwrap_or(config.max_tokens);
    let temperature = sampling.and_then(SamplingParams::temperature);
    let top_p = sampling.and_then(SamplingParams::top_p);
    let top_k = sampling.and_then(SamplingParams::top_k);
    // Anthropic rejects `stop_sequences` on on-demand compaction requests.
    let stop_sequences = if compaction_override.is_some() {
        None
    } else {
        sampling
            .map(SamplingParams::stop_sequences)
            .filter(|seqs| !seqs.is_empty())
    };
    let service_tier = anthropic_service_tier(effective_service_tier);
    let compaction_wire = compaction_override.map(|ov| WireOnDemandCompaction {
        r#type: "summarize",
        instructions: ov.instructions,
    });
    let effective_stream = if compaction_override.is_some() {
        false
    } else {
        config.stream
    };

    let wire_request = WireAnthropicRequest {
        model: model_name,
        max_tokens: effective_max_tokens,
        stream: effective_stream,
        service_tier,
        temperature,
        top_p,
        top_k,
        stop_sequences,
        system: if system_blocks.is_empty() {
            None
        } else {
            Some(&system_blocks)
        },
        tools: if tools.is_empty() { None } else { Some(&tools) },
        thinking: thinking_wire.as_ref(),
        output_config: output_config.as_ref(),
        compaction: compaction_wire.as_ref(),
        messages: wire_messages
            .iter()
            .map(|message| WireAnthropicMessage {
                role: message.role,
                content: message
                    .content
                    .iter()
                    .map(|block| match block {
                        EncodedWireBlock::CacheableJson(value) => WireContentBlockRef::Json(value),
                        EncodedWireBlock::VerbatimNonCacheable(raw) => {
                            WireContentBlockRef::Raw(raw)
                        }
                    })
                    .collect(),
            })
            .collect(),
    };

    let body_bytes = serde_json::to_vec(&wire_request)
        .map_err(|error| AnthropicError::Json(error.to_string()))?;
    enforce_request_body_limit(body_bytes.len(), ANTHROPIC_MAX_REQUEST_BYTES)?;
    Ok(EncodedMessagesRequest {
        body_bytes,
        cache_plan,
        required_betas,
        extra_headers,
        effective_service_tier,
        next_projection_digest,
        prefix_digest,
        covered_entries,
        compatibility_key: compat_key,
        stripped_foreign_attachments: resolved_replay.stripped_foreign_attachments,
    })
}

fn enforce_request_body_limit(body_len: usize, max_bytes: usize) -> Result<(), AnthropicError> {
    if body_len > max_bytes {
        return Err(AnthropicError::InvalidConfig(format!(
            "serialized Anthropic request body exceeds maximum {max_bytes} bytes"
        )));
    }
    Ok(())
}

#[derive(Serialize)]
struct WireOnDemandCompaction<'a> {
    r#type: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    instructions: Option<&'a str>,
}

#[derive(Serialize)]
struct WireAnthropicRequest<'a> {
    model: &'a str,
    max_tokens: u32,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    service_tier: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_sequences: Option<&'a [String]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<&'a [Value]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [Value]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_config: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    compaction: Option<&'a WireOnDemandCompaction<'a>>,
    messages: Vec<WireAnthropicMessage<'a>>,
}

#[derive(Serialize)]
struct WireAnthropicMessage<'a> {
    role: &'static str,
    content: Vec<WireContentBlockRef<'a>>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum WireContentBlockRef<'a> {
    Json(&'a Value),
    Raw(&'a VerbatimJson),
}

const fn resolve_cache_settings(
    config: &AnthropicMessagesConfig,
    request_options: Option<&ModelRequestOptions>,
) -> Option<AnthropicCacheTtl> {
    let default_ttl = if config.enable_prompt_caching {
        Some(config.cache_ttl)
    } else {
        None
    };
    match request_options {
        None => default_ttl,
        Some(opts) => match opts.cache_retention {
            CacheRetention::Default => default_ttl,
            CacheRetention::Ephemeral => Some(AnthropicCacheTtl::Default5m),
            CacheRetention::Persistent => Some(AnthropicCacheTtl::Extended1h),
        },
    }
}

fn resolve_service_tier(
    config: &AnthropicMessagesConfig,
    options: &EncodeOptions<'_>,
) -> (ServiceTier, bool) {
    let req_tier = options
        .request_options
        .map_or(ServiceTier::Default, |req_opts| req_opts.service_tier);

    let base_tier = if req_tier != ServiceTier::Default {
        req_tier
    } else if config.service_tier != ServiceTier::Default {
        config.service_tier
    } else if config.slow_mode.is_enabled() {
        ServiceTier::Slow
    } else {
        ServiceTier::Default
    };

    let effective_tier = match options.slow_mode {
        Some(true) => ServiceTier::Slow,
        Some(false) if base_tier == ServiceTier::Slow => ServiceTier::Default,
        Some(false) | None => base_tier,
    };

    let slow_lane_active = effective_tier == ServiceTier::Slow;
    (effective_tier, slow_lane_active)
}

fn compute_required_betas(
    config: &AnthropicMessagesConfig,
    carries_signed_compaction: bool,
    carries_legacy_compaction: bool,
    active_cache_ttl: Option<AnthropicCacheTtl>,
    extended_context_enabled: bool,
) -> Vec<String> {
    let mut betas: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push_beta = |token: &str| {
        let trimmed = token.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_owned()) {
            betas.push(trimmed.to_owned());
        }
    };

    for extra in &config.extra_betas {
        push_beta(extra);
    }
    if let Some(ref thinking) = config.thinking {
        if thinking.enabled && thinking.interleaved {
            push_beta(INTERLEAVED_THINKING_BETA);
        }
    }
    if config.enable_compaction_beta || carries_signed_compaction {
        push_beta(COMPACTION_BETA);
    }
    if carries_legacy_compaction && !carries_signed_compaction {
        push_beta(LEGACY_COMPACTION_BETA);
    }
    if active_cache_ttl == Some(AnthropicCacheTtl::Extended1h) {
        push_beta(EXTENDED_CACHE_TTL_BETA);
    }
    if active_cache_ttl.is_some() && config.cache_keepalive.is_enabled() {
        if config.auth_mode == AnthropicAuthMode::OAuthBearer {
            push_beta(OAUTH_AUTH_BETA);
        }
        push_beta(CACHE_KEEPALIVE_BETA);
    }
    if extended_context_enabled {
        push_beta(EXTENDED_CONTEXT_1M_BETA);
    }

    betas
}

fn push_user_texts(wire_messages: &mut Vec<EncodedWireMessage>, texts: &[String]) {
    for text in texts {
        push_or_merge_user_message(
            wire_messages,
            vec![EncodedWireBlock::CacheableJson(text_block(text))],
            Vec::new(),
            false,
            false,
        );
    }
}

fn push_or_merge_user_message(
    wire_messages: &mut Vec<EncodedWireMessage>,
    blocks: Vec<EncodedWireBlock>,
    entry_ids: Vec<u64>,
    is_tool_result_batch: bool,
    is_exchange_boundary: bool,
) {
    if let Some(last) = wire_messages.last_mut() {
        if last.role == "user" {
            if is_tool_result_batch {
                // Anthropic requires `tool_result` blocks to lead a user turn when merged
                // with subsequent user content.
                let mut merged = blocks;
                merged.append(&mut last.content);
                last.content = merged;
            } else {
                last.content.extend(blocks);
            }
            last.source_entries.extend(entry_ids);
            last.is_exchange_boundary = last.is_exchange_boundary || is_exchange_boundary;
            return;
        }
    }
    wire_messages.push(EncodedWireMessage {
        role: "user",
        content: blocks,
        source_entries: entry_ids,
        is_exchange_boundary,
    });
}

fn require_tool_use_id<'a>(
    spec: &'a ToolCallSpec,
    call_id_by_logical: &'a HashMap<LogicalCallId, ProviderCallId>,
) -> Result<&'a str, AnthropicError> {
    call_id_by_logical
        .get(&spec.logical_call_id)
        .or(spec.provider_call_id.as_ref())
        .map(|id| id.as_str().trim())
        .filter(|native| !native.is_empty())
        .ok_or_else(|| AnthropicError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
            logical_call_ids: vec![spec.logical_call_id],
            native_call_id: None,
            detail: format!(
                "cannot replay host tool_use `{}` ({}) without native ProviderCallId",
                scrub_error_label(&spec.tool_name),
                spec.logical_call_id
            ),
        })
}

#[cfg(test)]
mod tests {
    use super::{ANTHROPIC_MAX_REQUEST_BYTES, enforce_request_body_limit};

    #[test]
    fn serialized_request_body_limit_is_inclusive() {
        let max = ANTHROPIC_MAX_REQUEST_BYTES;
        assert!(enforce_request_body_limit(max, max).is_ok());
        assert!(enforce_request_body_limit(max.saturating_add(1), max).is_err());
    }
}
