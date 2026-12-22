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

use std::collections::{BTreeMap, HashMap, HashSet};

use oms_contracts::{
    BlobRef, CanonicalMessage, ContentBlock, ContentDigest, ExecutionOwner, InjectionReceipt,
    LogicalCallId, MessageRole, PromptRegion, ProviderCallId, ProviderRequestPlan,
    ReplayCompatibilityKey, ToolCallSpec, ToolDescriptor, ToolOutcome, ToolResultBlock, TurnId,
};
use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    cache::{
        CacheBreakpointPlan, EncodedWireBlock, EncodedWireMessage, apply_cache_breakpoints,
        plan_cache_breakpoints,
    },
    config::{
        AnthropicCacheTtl, AnthropicMessagesConfig, COMPACTION_BETA, EXTENDED_CACHE_TTL_BETA,
        INTERLEAVED_THINKING_BETA, LEGACY_COMPACTION_BETA, PROVIDER_MODULE_ID,
    },
    error::{AnthropicError, MalformedCorrelationKind},
    replay::{
        AnthropicNativeCompactionPayload, AnthropicSignedBlocksPayload, ReplayPayloadStore,
        VerbatimJson, VerbatimSignedBlock, load_verified_payload,
    },
};

/// Optional resolver for frozen [`InjectionReceipt`] payload bytes not already inlined
/// inside [`ProviderRequestPlan::messages`].
pub trait ContributionResolver: Send + Sync {
    fn resolve_contribution(&self, receipt: &InjectionReceipt) -> Option<String>;
}

/// Simple in-memory [`ContributionResolver`] keyed by [`BlobRef`].
#[derive(Debug, Default, Clone)]
pub struct InMemoryContributionResolver {
    blobs: BTreeMap<BlobRef, String>,
}

impl InMemoryContributionResolver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, blob_ref: BlobRef, rendered_text: impl Into<String>) {
        self.blobs.insert(blob_ref, rendered_text.into());
    }
}

impl ContributionResolver for InMemoryContributionResolver {
    fn resolve_contribution(&self, receipt: &InjectionReceipt) -> Option<String> {
        self.blobs.get(&receipt.rendered_content_ref).cloned()
    }
}

/// Options controlling Anthropic request encoding (contribution lookup & verbatim replay store).
#[derive(Default)]
pub struct EncodeOptions<'a> {
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
    pub replay_store: Option<&'a dyn ReplayPayloadStore>,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new() -> Self {
        Self {
            contribution_resolver: None,
            replay_store: None,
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
}

/// Output of [`encode_messages_request`] / [`encode_messages_request_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedMessagesRequest {
    /// Exact serialized wire UTF-8 JSON bytes sent directly to `HttpCredentialBroker`,
    /// preserving verbatim signed blocks (`thinking`, `redacted_thinking`, `compaction`,
    /// and `tool_changes`) byte-for-byte with zero reformatting or key reordering.
    pub body_bytes: Vec<u8>,
    /// Parsed JSON view of `body_bytes` for structured inspection and diagnostics.
    pub body: Value,
    /// Computed 4-breakpoint, 20-block lookback cache plan applied to this request.
    pub cache_plan: CacheBreakpointPlan,
    /// Deduplicated `anthropic-beta` header tokens required for this request.
    pub required_betas: Vec<String>,
    /// Projection digest covering all messages in `plan.messages`.
    pub next_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping this projection and replay attachments.
    pub compatibility_key: ReplayCompatibilityKey,
    /// Number of foreign or incompatible `ReplayAttachment`s safely stripped/ignored.
    pub stripped_foreign_attachments: usize,
}

/// Resolve the effective model name (`plan.model` falls back to `config.model`).
pub fn effective_model<'a>(
    config: &'a AnthropicMessagesConfig,
    plan: &'a ProviderRequestPlan,
) -> &'a str {
    let plan_model = plan.model.trim();
    if plan_model.is_empty() {
        config.model.trim()
    } else {
        plan_model
    }
}

/// Deterministically compute the projection digest for `covered_entries` under `config`.
pub fn compute_projection_digest(
    config: &AnthropicMessagesConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
) -> ContentDigest {
    let compat_key = config.compatibility_key();
    let model = effective_model(config, plan);

    let msg_by_id: HashMap<u64, &CanonicalMessage> = plan
        .messages
        .iter()
        .map(|msg| (msg.entry_id, msg))
        .collect();

    let covered_msgs: Vec<Value> = covered_entries
        .iter()
        .filter_map(|id| msg_by_id.get(id))
        .map(|msg| {
            let receipt_fingerprints: Vec<Value> = msg
                .injection_receipts
                .iter()
                .map(receipt_immutable_fingerprint)
                .collect();
            json!({
                "entry_id": msg.entry_id,
                "parent_entry_id": msg.parent_entry_id,
                "role": msg.role,
                "content": msg.content,
                "receipts": receipt_fingerprints,
            })
        })
        .collect();

    let tools_fingerprint: Vec<Value> = plan
        .tools
        .iter()
        .map(|tool| {
            json!({
                "tool_id": tool.tool_id,
                "description": tool.description,
                "input_schema_json": tool.input_schema_json,
            })
        })
        .collect();

    let mut prefix_receipts: Vec<&InjectionReceipt> = plan
        .rendered_contributions
        .iter()
        .filter(|receipt| {
            matches!(
                receipt.placement,
                PromptRegion::SystemInstructions
                    | PromptRegion::ToolDefs
                    | PromptRegion::SessionStartMemory
                    | PromptRegion::CompactionEpoch
            )
        })
        .collect();
    prefix_receipts.sort_by(|left, right| {
        (
            left.placement,
            left.ordering_key.as_str(),
            left.injection_id.as_str(),
        )
            .cmp(&(
                right.placement,
                right.ordering_key.as_str(),
                right.injection_id.as_str(),
            ))
    });
    let receipts_fingerprint: Vec<Value> = prefix_receipts
        .into_iter()
        .map(receipt_immutable_fingerprint)
        .collect();

    let canonical_payload = json!({
        "compatibility_key": compat_key,
        "model": model,
        "system_override": config.system_override,
        "tools": tools_fingerprint,
        "prefix_contributions": receipts_fingerprint,
        "messages": covered_msgs,
    });

    let bytes = serde_json::to_vec(&canonical_payload).unwrap_or_default();
    ContentDigest::sha256_of(&bytes)
}

fn receipt_immutable_fingerprint(receipt: &InjectionReceipt) -> Value {
    json!({
        "injection_id": receipt.injection_id,
        "module_digest": receipt.module_digest,
        "config_digest": receipt.config_digest,
        "renderer_version": receipt.renderer_version,
        "placement": receipt.placement,
        "ordering_key": receipt.ordering_key,
        "rendered_content_digest": receipt.rendered_content_digest,
        "visibility_scope": receipt.visibility_scope,
    })
}

/// Map a canonical [`ToolDescriptor`] to an Anthropic Messages tool definition (`input_schema`).
pub fn encode_tool_descriptor(desc: &ToolDescriptor) -> Value {
    json!({
        "name": desc.tool_id,
        "description": desc.description,
        "input_schema": desc.input_schema_json,
    })
}

/// Encode a canonical [`ToolOutcome`] into `(content_string, is_error)` for Anthropic `tool_result`.
///
/// Strictly guarantees the non-empty, non-whitespace content invariant whenever `is_error == true`
/// (`ToolOutcome::Failed`, `Denied`, `Cancelled`, `OutcomeUnknown`, or `Completed` with
/// `output.is_error == true`).
pub fn encode_tool_outcome(outcome: &ToolOutcome) -> (String, bool) {
    match outcome {
        ToolOutcome::Completed { output } => {
            let mut text_segments: Vec<String> = Vec::new();
            for block in &output.content_blocks {
                match block {
                    ContentBlock::Text { text } => text_segments.push(text.clone()),
                    ContentBlock::Redacted { reason, .. } => {
                        text_segments.push(format!("[redacted: {reason}]"));
                    }
                    ContentBlock::ArtifactRef {
                        blob_ref,
                        media_type,
                        label,
                    } => {
                        let display = label.as_deref().unwrap_or(blob_ref.as_str());
                        text_segments.push(format!("[artifact: {display} ({media_type})]"));
                    }
                    ContentBlock::ImageRef {
                        blob_ref,
                        media_type,
                    } => {
                        text_segments.push(format!("[image_ref: {media_type} {blob_ref}]"));
                    }
                    ContentBlock::Reasoning { .. }
                    | ContentBlock::ToolCall(_)
                    | ContentBlock::ToolResult(_) => {}
                }
            }
            let joined = text_segments.join("\n");
            let content = if !joined.trim().is_empty() {
                joined
            } else if !output.details_json.is_null() {
                serde_json::to_string(&output.details_json).unwrap_or_else(|_| "{}".to_owned())
            } else if output.is_error {
                "tool execution failed".to_owned()
            } else {
                joined
            };
            if output.is_error {
                (
                    ensure_non_empty_error(content, "tool execution failed"),
                    true,
                )
            } else {
                (content, false)
            }
        }
        ToolOutcome::Failed {
            error_code,
            message,
            retryable,
        } => {
            let non_empty_msg = if message.trim().is_empty() {
                "tool execution failed"
            } else {
                message.as_str()
            };
            let code = if error_code.trim().is_empty() {
                "tool_failed"
            } else {
                error_code.as_str()
            };
            let encoded = serde_json::to_string(&json!({
                "status": "failed",
                "error_code": code,
                "message": non_empty_msg,
                "retryable": retryable,
            }))
            .unwrap_or_else(|_| non_empty_msg.to_owned());
            (
                ensure_non_empty_error(encoded, "tool execution failed"),
                true,
            )
        }
        ToolOutcome::Denied {
            reason,
            hard_denial,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution denied"
            } else {
                reason.as_str()
            };
            let encoded = serde_json::to_string(&json!({
                "status": "denied",
                "reason": non_empty,
                "hard_denial": hard_denial,
            }))
            .unwrap_or_else(|_| non_empty.to_owned());
            (
                ensure_non_empty_error(encoded, "tool execution denied"),
                true,
            )
        }
        ToolOutcome::Cancelled {
            reason,
            non_execution_proven,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution cancelled"
            } else {
                reason.as_str()
            };
            let encoded = serde_json::to_string(&json!({
                "status": "cancelled",
                "reason": non_empty,
                "non_execution_proven": non_execution_proven,
            }))
            .unwrap_or_else(|_| non_empty.to_owned());
            (
                ensure_non_empty_error(encoded, "tool execution cancelled"),
                true,
            )
        }
        ToolOutcome::OutcomeUnknown {
            reason,
            last_observed_state,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution outcome unknown"
            } else {
                reason.as_str()
            };
            let encoded = serde_json::to_string(&json!({
                "status": "outcome_unknown",
                "reason": non_empty,
                "last_observed_state": last_observed_state,
            }))
            .unwrap_or_else(|_| non_empty.to_owned());
            (
                ensure_non_empty_error(encoded, "tool execution outcome unknown"),
                true,
            )
        }
    }
}

fn ensure_non_empty_error(candidate: String, fallback: &str) -> String {
    if candidate.trim().is_empty() {
        fallback.to_owned()
    } else {
        candidate
    }
}

/// Convenience wrapper around [`encode_messages_request_with_options`].
pub fn encode_messages_request(
    config: &AnthropicMessagesConfig,
    plan: &ProviderRequestPlan,
) -> Result<EncodedMessagesRequest, AnthropicError> {
    encode_messages_request_with_options(config, plan, &EncodeOptions::new())
}

struct ResolvedReplayAttachments {
    /// Assistant message index -> verbatim signed blocks (`thinking`, `redacted_thinking`).
    signed_blocks_by_msg_idx: HashMap<usize, Vec<VerbatimSignedBlock>>,
    /// Message index -> verbatim signed/legacy `compaction` payloads attached to that message.
    compactions_by_msg_idx: HashMap<usize, Vec<AnthropicNativeCompactionPayload>>,
    /// Standalone compaction blocks whose covered entries were already pruned from `plan.messages`.
    standalone_compactions: Vec<AnthropicNativeCompactionPayload>,
    /// True if any compatible signed compaction block is being replayed.
    carries_signed_compaction: bool,
    /// True if any compatible legacy encrypted compaction block is being replayed.
    carries_legacy_compaction: bool,
    /// Count of foreign or incompatible attachments safely stripped/ignored.
    stripped_foreign_attachments: usize,
}

/// Encode a frozen [`ProviderRequestPlan`] into an Anthropic Messages API request with
/// verbatim signed replay, non-empty error `tool_result` guarantees, and 4-breakpoint /
/// 20-block lookback prompt caching.
pub fn encode_messages_request_with_options(
    config: &AnthropicMessagesConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<EncodedMessagesRequest, AnthropicError> {
    config.validate()?;

    let compat_key = config.compatibility_key();
    let covered_entries: Vec<u64> = plan.messages.iter().map(|msg| msg.entry_id).collect();
    let next_projection_digest = compute_projection_digest(config, plan, &covered_entries);

    // 1. Resolve compatible durable ReplayAttachments (SignedBlock & NativeCompaction)
    //    and safely strip/ignore any foreign or compatibility_key-mismatched attachments.
    let resolved_replay = resolve_replay_attachments(plan, &compat_key, options.replay_store)?;

    // 2. Build global LogicalCallId -> ProviderCallId lookup across canonical transcript.
    let mut call_id_by_logical: HashMap<LogicalCallId, ProviderCallId> = HashMap::new();
    for msg in &plan.messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall(spec) = block {
                if spec.execution_owner == ExecutionOwner::Host {
                    if let Some(ref native_id) = spec.provider_call_id {
                        call_id_by_logical.insert(spec.logical_call_id, native_id.clone());
                    }
                }
            }
        }
    }

    // 3. Deduplicate frozen InjectionReceipts not already embedded inside canonical messages.
    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }
    let (system_contributions, developer_contributions) =
        collect_extra_contributions(plan, &embedded_injection_ids, options.contribution_resolver);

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
        let sys_text = extract_plain_text(msg);
        if !sys_text.trim().is_empty() {
            system_blocks.push(json!({ "type": "text", "text": sys_text }));
        }
        msg_start_idx += 1;
    }

    for contrib in system_contributions {
        if !contrib.trim().is_empty() {
            system_blocks.push(json!({ "type": "text", "text": contrib }));
        }
    }

    // 5. Encode tool descriptors.
    let mut tools: Vec<Value> = plan.tools.iter().map(encode_tool_descriptor).collect();

    // 6. Encode messages with verbatim signed thinking/redacted/compaction preservation
    //    and canonical tool_result ordering.
    let mut wire_messages: Vec<EncodedWireMessage> = Vec::new();

    for contrib in developer_contributions {
        if !contrib.trim().is_empty() {
            push_or_merge_user_message(
                &mut wire_messages,
                vec![EncodedWireBlock::CacheableJson(
                    json!({ "type": "text", "text": contrib }),
                )],
                Vec::new(),
                false,
                false,
            );
        }
    }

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

    while let Some(msg) = plan.messages.get(idx) {
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                // If a compatible NativeCompaction attachment is anchored to this message
                // (e.g. compaction summary turn stored with user/developer role), emit the
                // verbatim compaction block as an assistant message cleanly.
                if let Some(compactions) = resolved_replay.compactions_by_msg_idx.get(&idx) {
                    let blocks: Vec<EncodedWireBlock> = compactions
                        .iter()
                        .map(|compaction| {
                            EncodedWireBlock::VerbatimNonCacheable(
                                compaction.raw_compaction_block_json.clone(),
                            )
                        })
                        .collect();
                    if !blocks.is_empty() {
                        wire_messages.push(EncodedWireMessage {
                            role: "assistant",
                            content: blocks,
                            source_entries: vec![msg.entry_id],
                            is_exchange_boundary: true,
                        });
                    }
                    idx += 1;
                    continue;
                }

                let mut blocks: Vec<EncodedWireBlock> = Vec::new();
                let mut inline_results: Vec<&ToolResultBlock> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } => {
                            if !text.is_empty() {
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
                            blocks.push(EncodedWireBlock::CacheableJson(json!({
                                "type": "text",
                                "text": format!("[image_ref: {media_type} {blob_ref}]"),
                            })));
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
                            inline_results.push(res);
                        }
                    }
                }

                if !inline_results.is_empty() {
                    let mut result_blocks = encode_ordered_tool_results(
                        &inline_results,
                        &call_id_by_logical,
                        &expected_call_order,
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

                let mut opening_verbatim: Vec<EncodedWireBlock> = Vec::new();
                let mut text_blocks: Vec<EncodedWireBlock> = Vec::new();
                let mut tool_use_blocks: Vec<EncodedWireBlock> = Vec::new();

                // Emit any compatible NativeCompaction block opening this assistant turn.
                if let Some(compactions) = resolved_replay.compactions_by_msg_idx.get(&idx) {
                    for comp in compactions {
                        opening_verbatim.push(EncodedWireBlock::VerbatimNonCacheable(
                            comp.raw_compaction_block_json.clone(),
                        ));
                    }
                }

                // Emit any compatible SignedBlock verbatim `thinking` / `redacted_thinking` blocks!
                // These are emitted byte-for-byte directly from the verified immutable store,
                // including empty-text signed `thinking` blocks!
                if let Some(signed_blocks) = resolved_replay.signed_blocks_by_msg_idx.get(&idx) {
                    let mut sorted = signed_blocks.clone();
                    sorted.sort_by_key(|block| block.block_index);
                    for sb in sorted {
                        opening_verbatim
                            .push(EncodedWireBlock::VerbatimNonCacheable(sb.raw_block_json));
                    }
                }

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            text_blocks.push(EncodedWireBlock::CacheableJson(
                                json!({ "type": "text", "text": text }),
                            ));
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
                                let native_id = require_native_tool_use_id(spec)?;
                                tool_use_blocks.push(EncodedWireBlock::CacheableJson(json!({
                                    "type": "tool_use",
                                    "id": native_id,
                                    "name": spec.tool_name,
                                    "input": spec.arguments_json,
                                })));
                            }
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display = label.as_deref().unwrap_or(blob_ref.as_str());
                            text_blocks.push(EncodedWireBlock::CacheableJson(json!({
                                "type": "text",
                                "text": format!("[artifact: {display} ({media_type})]"),
                            })));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            text_blocks.push(EncodedWireBlock::CacheableJson(json!({
                                "type": "text",
                                "text": format!("[redacted: {reason}]"),
                            })));
                        }
                    }
                }

                // Anthropic ordering rule: signed compaction / thinking / redacted_thinking
                // first, followed by text blocks, followed by tool_use blocks.
                let mut combined: Vec<EncodedWireBlock> = Vec::with_capacity(
                    opening_verbatim.len() + text_blocks.len() + tool_use_blocks.len(),
                );
                combined.extend(opening_verbatim);
                combined.extend(text_blocks);
                combined.extend(tool_use_blocks);

                if !combined.is_empty() {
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
                let mut grouped_results: Vec<&ToolResultBlock> = Vec::new();
                let mut entry_ids: Vec<u64> = Vec::new();
                while let Some(tool_msg) = plan
                    .messages
                    .get(idx)
                    .filter(|next| next.role == MessageRole::Tool)
                {
                    entry_ids.push(tool_msg.entry_id);
                    for block in &tool_msg.content {
                        if let ContentBlock::ToolResult(res) = block {
                            grouped_results.push(res);
                        }
                    }
                    idx += 1;
                }

                let result_blocks = encode_ordered_tool_results(
                    &grouped_results,
                    &call_id_by_logical,
                    &expected_call_order,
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

    // 7. Compute 4-breakpoint, 20-block lookback cache plan and apply if caching is enabled.
    let ack_entries = plan
        .continuation
        .as_ref()
        .map(|continuation| continuation.acknowledged_input.as_slice());
    let cache_plan = plan_cache_breakpoints(&system_blocks, &tools, &wire_messages, ack_entries);
    if config.enable_prompt_caching {
        apply_cache_breakpoints(
            &mut system_blocks,
            &mut tools,
            &mut wire_messages,
            &cache_plan,
            config.cache_ttl,
        );
    }

    // 8. Compute required `anthropic-beta` header tokens.
    let required_betas = compute_required_betas(
        config,
        resolved_replay.carries_signed_compaction,
        resolved_replay.carries_legacy_compaction,
        config.enable_prompt_caching && !cache_plan.breakpoints.is_empty(),
    );

    // 9. Serialize wire body DIRECTLY using `VerbatimJson` for signed blocks so signed bytes
    //    NEVER pass through `serde_json::Value`!
    let thinking_wire = config.thinking.as_ref().and_then(|thinking| {
        if !thinking.enabled {
            return None;
        }
        if let Some(budget) = thinking.budget_tokens {
            Some(json!({ "type": "enabled", "budget_tokens": budget }))
        } else {
            Some(json!({ "type": "adaptive" }))
        }
    });

    let wire_request = WireAnthropicRequest {
        model: effective_model(config, plan),
        max_tokens: config.max_tokens,
        stream: config.stream,
        system: if system_blocks.is_empty() {
            None
        } else {
            Some(&system_blocks)
        },
        tools: if tools.is_empty() { None } else { Some(&tools) },
        thinking: thinking_wire.as_ref(),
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
    let body: Value = serde_json::from_slice(&body_bytes)
        .map_err(|error| AnthropicError::Json(error.to_string()))?;

    Ok(EncodedMessagesRequest {
        body_bytes,
        body,
        cache_plan,
        required_betas,
        next_projection_digest,
        covered_entries,
        compatibility_key: compat_key,
        stripped_foreign_attachments: resolved_replay.stripped_foreign_attachments,
    })
}

#[derive(Serialize)]
struct WireAnthropicRequest<'a> {
    model: &'a str,
    max_tokens: u32,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<&'a [Value]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [Value]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<&'a Value>,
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

fn resolve_replay_attachments(
    plan: &ProviderRequestPlan,
    compat_key: &ReplayCompatibilityKey,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<ResolvedReplayAttachments, AnthropicError> {
    let mut signed_blocks_by_msg_idx: HashMap<usize, Vec<VerbatimSignedBlock>> = HashMap::new();
    let mut compactions_by_msg_idx: HashMap<usize, Vec<AnthropicNativeCompactionPayload>> =
        HashMap::new();
    let mut standalone_compactions: Vec<AnthropicNativeCompactionPayload> = Vec::new();
    let mut carries_signed_compaction = false;
    let mut carries_legacy_compaction = false;
    let mut stripped_foreign_attachments = 0usize;

    let entry_to_index: HashMap<u64, usize> = plan
        .messages
        .iter()
        .enumerate()
        .map(|(index, msg)| (msg.entry_id, index))
        .collect();

    for att in &plan.replay_attachments {
        // Only replay attachments owned by this provider AND matching the exact compatibility key.
        // Foreign or incompatible signed attachments are cleanly stripped/ignored!
        if att.owner.as_str() != PROVIDER_MODULE_ID || &att.compatibility_key != compat_key {
            stripped_foreign_attachments += 1;
            continue;
        }

        let Some(store) = replay_store else {
            continue;
        };

        match att.replay_mode {
            oms_contracts::ReplayMode::SignedBlock => {
                let Some(raw_bytes) = load_verified_payload(store, &att.payload_ref)? else {
                    continue;
                };
                let payload: AnthropicSignedBlocksPayload = serde_json::from_slice(&raw_bytes)
                    .map_err(|error| {
                        AnthropicError::ReplayIntegrityError(format!(
                            "failed to decode SignedBlock payload {}: {error}",
                            att.payload_ref
                        ))
                    })?;
                if payload.blocks.is_empty() {
                    continue;
                }
                if let Some(target_idx) = find_target_assistant_index(
                    &plan.messages,
                    &entry_to_index,
                    &att.covered_entries,
                    payload.turn_id,
                ) {
                    signed_blocks_by_msg_idx
                        .entry(target_idx)
                        .or_default()
                        .extend(payload.blocks);
                }
            }

            oms_contracts::ReplayMode::NativeCompaction => {
                let Some(raw_bytes) = load_verified_payload(store, &att.payload_ref)? else {
                    continue;
                };
                let payload: AnthropicNativeCompactionPayload = serde_json::from_slice(&raw_bytes)
                    .map_err(|error| {
                        AnthropicError::ReplayIntegrityError(format!(
                            "failed to decode NativeCompaction payload {}: {error}",
                            att.payload_ref
                        ))
                    })?;

                if payload.is_signed {
                    carries_signed_compaction = true;
                }
                if payload.is_legacy_encrypted {
                    carries_legacy_compaction = true;
                }

                if let Some(target_idx) = find_target_compaction_index(
                    &plan.messages,
                    &entry_to_index,
                    &att.covered_entries,
                    payload.turn_id,
                ) {
                    compactions_by_msg_idx
                        .entry(target_idx)
                        .or_default()
                        .push(payload);
                } else {
                    standalone_compactions.push(payload);
                }
            }

            oms_contracts::ReplayMode::CorrelationMetadata
            | oms_contracts::ReplayMode::AppendDelta
            | oms_contracts::ReplayMode::ReplacePrefix => {}
        }
    }

    Ok(ResolvedReplayAttachments {
        signed_blocks_by_msg_idx,
        compactions_by_msg_idx,
        standalone_compactions,
        carries_signed_compaction,
        carries_legacy_compaction,
        stripped_foreign_attachments,
    })
}

fn find_target_assistant_index(
    messages: &[CanonicalMessage],
    entry_to_index: &HashMap<u64, usize>,
    covered_entries: &[u64],
    turn_id: TurnId,
) -> Option<usize> {
    // 1. Direct match: last Assistant message explicitly listed in `covered_entries`.
    for entry_id in covered_entries.iter().rev() {
        if let Some(&idx) = entry_to_index.get(entry_id) {
            if messages
                .get(idx)
                .is_some_and(|msg| msg.role == MessageRole::Assistant)
            {
                return Some(idx);
            }
        }
    }

    // 2. Turn match: Assistant message with matching `turn_id`.
    if let Some(idx) = messages
        .iter()
        .rposition(|msg| msg.role == MessageRole::Assistant && msg.turn_id == turn_id)
    {
        return Some(idx);
    }

    // 3. Adjacent match: first Assistant message immediately following `covered_entries.last()`.
    if let Some(last_covered) = covered_entries.last() {
        if let Some(&idx) = entry_to_index.get(last_covered) {
            if let Some(next_msg) = messages.get(idx + 1) {
                if next_msg.role == MessageRole::Assistant {
                    return Some(idx + 1);
                }
            }
        }
    }

    None
}

fn find_target_compaction_index(
    messages: &[CanonicalMessage],
    entry_to_index: &HashMap<u64, usize>,
    covered_entries: &[u64],
    turn_id: TurnId,
) -> Option<usize> {
    // 1. Direct match on Assistant message in `covered_entries`.
    for entry_id in covered_entries.iter().rev() {
        if let Some(&idx) = entry_to_index.get(entry_id) {
            if messages
                .get(idx)
                .is_some_and(|msg| msg.role == MessageRole::Assistant)
            {
                return Some(idx);
            }
        }
    }
    // 2. Turn match on Assistant message.
    if let Some(idx) = messages
        .iter()
        .rposition(|msg| msg.role == MessageRole::Assistant && msg.turn_id == turn_id)
    {
        return Some(idx);
    }
    None
}

fn compute_required_betas(
    config: &AnthropicMessagesConfig,
    carries_signed_compaction: bool,
    carries_legacy_compaction: bool,
    has_active_cache_breakpoints: bool,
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
    if has_active_cache_breakpoints && config.cache_ttl == AnthropicCacheTtl::Extended1h {
        push_beta(EXTENDED_CACHE_TTL_BETA);
    }

    betas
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

fn require_native_tool_use_id(spec: &ToolCallSpec) -> Result<&str, AnthropicError> {
    spec.provider_call_id
        .as_ref()
        .map(|id| id.as_str().trim())
        .filter(|native| !native.is_empty())
        .ok_or_else(|| AnthropicError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
            logical_call_ids: vec![spec.logical_call_id],
            native_call_id: None,
            detail: format!(
                "cannot replay host tool_use `{}` ({}) without native ProviderCallId",
                spec.tool_name, spec.logical_call_id
            ),
        })
}

fn extract_host_call_order(msg: &CanonicalMessage) -> Vec<(LogicalCallId, Option<ProviderCallId>)> {
    msg.content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall(spec) if spec.execution_owner == ExecutionOwner::Host => {
                Some((spec.logical_call_id, spec.provider_call_id.clone()))
            }
            _ => None,
        })
        .collect()
}

fn encode_ordered_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
) -> Result<Vec<EncodedWireBlock>, AnthropicError> {
    let mut resolved: Vec<(usize, &ToolResultBlock, String)> = Vec::with_capacity(results.len());
    for (orig_idx, result) in results.iter().enumerate() {
        let native_id = result
            .provider_call_id
            .as_ref()
            .or_else(|| call_id_by_logical.get(&result.logical_call_id))
            .map(|id| id.as_str().trim().to_owned())
            .filter(|native| !native.is_empty())
            .ok_or_else(|| AnthropicError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
                logical_call_ids: vec![result.logical_call_id],
                native_call_id: None,
                detail: format!(
                    "cannot encode Anthropic tool_result for `{}` ({}) without native tool_use_id",
                    result.tool_name, result.logical_call_id
                ),
            })?;
        resolved.push((orig_idx, result, native_id));
    }

    // Order strictly by preceding assistant `tool_use` canonical order.
    resolved.sort_by_key(|(orig_idx, result, native_id)| {
        let canonical_pos = expected_call_order
            .iter()
            .position(|(expected_logical, expected_native)| {
                *expected_logical == result.logical_call_id
                    || expected_native
                        .as_ref()
                        .is_some_and(|n| n.as_str() == native_id.as_str())
            })
            .unwrap_or(usize::MAX);
        (canonical_pos, *orig_idx)
    });

    let mut emitted_ids: HashSet<String> = HashSet::new();
    let mut blocks: Vec<EncodedWireBlock> = Vec::with_capacity(resolved.len());

    for (_orig_idx, result, native_id) in resolved {
        if !emitted_ids.insert(native_id.clone()) {
            continue;
        }
        let (content, is_error) = encode_tool_outcome(&result.outcome);
        let mut obj = serde_json::Map::new();
        obj.insert("type".to_owned(), Value::String("tool_result".to_owned()));
        obj.insert("tool_use_id".to_owned(), Value::String(native_id));
        obj.insert("content".to_owned(), Value::String(content));
        if is_error {
            obj.insert("is_error".to_owned(), Value::Bool(true));
        }
        blocks.push(EncodedWireBlock::CacheableJson(Value::Object(obj)));
    }

    Ok(blocks)
}

fn collect_extra_contributions(
    plan: &ProviderRequestPlan,
    embedded_injection_ids: &HashSet<&str>,
    resolver: Option<&dyn ContributionResolver>,
) -> (Vec<String>, Vec<String>) {
    let Some(resolver) = resolver else {
        return (Vec::new(), Vec::new());
    };

    let mut ordered: Vec<&InjectionReceipt> = plan.rendered_contributions.iter().collect();
    ordered.sort_by(|left, right| {
        (
            left.placement,
            left.ordering_key.as_str(),
            left.injection_id.as_str(),
        )
            .cmp(&(
                right.placement,
                right.ordering_key.as_str(),
                right.injection_id.as_str(),
            ))
    });

    let mut seen_keys: HashSet<(&str, &str)> = HashSet::new();
    let mut system_parts = Vec::new();
    let mut developer_parts = Vec::new();

    for receipt in ordered {
        if embedded_injection_ids.contains(receipt.injection_id.as_str()) {
            continue;
        }
        let dedup_key = (
            receipt.injection_id.as_str(),
            receipt.rendered_content_digest.as_hex(),
        );
        if !seen_keys.insert(dedup_key) {
            continue;
        }
        let Some(text) = resolver.resolve_contribution(receipt) else {
            continue;
        };
        if text.is_empty() {
            continue;
        }

        match receipt.placement {
            PromptRegion::SystemInstructions => system_parts.push(text),
            PromptRegion::ToolDefs
            | PromptRegion::SessionStartMemory
            | PromptRegion::HistoricalExchanges
            | PromptRegion::TurnLocalRecall
            | PromptRegion::VolatileTail
            | PromptRegion::CompactionEpoch => developer_parts.push(text),
        }
    }

    (system_parts, developer_parts)
}

fn extract_plain_text(msg: &CanonicalMessage) -> String {
    let mut parts = Vec::new();
    for block in &msg.content {
        if let ContentBlock::Text { text } = block {
            if !text.is_empty() {
                parts.push(text.as_str());
            }
        }
    }
    parts.join("\n")
}
