//! Durable attachments with which a later request replays a reply (RFC-0001 §4.4 Slot 1).

use oms_contracts::{
    ModuleId, PROVIDER_ATTACHMENT_VERSION, ReplayAttachment, ReplayMode, ToolCallSpec,
};

use super::ParseContext;
use crate::{
    config::PROVIDER_MODULE_ID,
    error::AnthropicError,
    replay::{
        AnthropicCallCorrelation, AnthropicCorrelationPayload, AnthropicNativeCompactionPayload,
        AnthropicReplyBlock, AnthropicSignedBlocksPayload, ReplayPayloadStore, VerbatimJson,
        VerbatimSignedBlock, store_verified_payload,
    },
};

pub(super) fn build_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    (signed_blocks, layout): (Vec<VerbatimSignedBlock>, Vec<AnthropicReplyBlock>),
    compaction_blocks: Vec<(bool, bool, VerbatimJson)>,
    tool_calls: &[ToolCallSpec],
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<Vec<ReplayAttachment>, AnthropicError> {
    let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
    let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
        .unwrap_or_else(|_| semver::Version::new(0, 1, 0));

    let mut attachments: Vec<ReplayAttachment> = Vec::new();

    if !signed_blocks.is_empty() {
        let payload = AnthropicSignedBlocksPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            blocks: signed_blocks,
            layout,
        };
        let bytes = serde_json::to_vec(&payload)
            .map_err(|error| AnthropicError::Json(error.to_string()))?;
        let payload_ref = store_verified_payload(replay_store, bytes)?;

        attachments.push(ReplayAttachment {
            owner: owner.clone(),
            format_version: format_version.clone(),
            scope: format!("turn:{}:signed_blocks", ctx.turn_id.as_u64()),
            covered_entries: ctx.covered_entries.clone(),
            base_projection_digest: ctx.base_projection_digest.clone(),
            compatibility_key: ctx.compatibility_key.clone(),
            payload_ref,
            replay_mode: ReplayMode::SignedBlock,
        });
    }

    for (idx, (is_signed, is_legacy_encrypted, raw_compaction_block_json)) in
        compaction_blocks.into_iter().enumerate()
    {
        let payload = AnthropicNativeCompactionPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            is_signed,
            is_legacy_encrypted,
            raw_compaction_block_json,
        };
        let bytes = serde_json::to_vec(&payload)
            .map_err(|error| AnthropicError::Json(error.to_string()))?;
        let payload_ref = store_verified_payload(replay_store, bytes)?;

        attachments.push(ReplayAttachment {
            owner: owner.clone(),
            format_version: format_version.clone(),
            scope: format!("turn:{}:native_compaction:{idx}", ctx.turn_id.as_u64()),
            covered_entries: ctx.covered_entries.clone(),
            base_projection_digest: ctx.base_projection_digest.clone(),
            compatibility_key: ctx.compatibility_key.clone(),
            payload_ref,
            replay_mode: ReplayMode::NativeCompaction,
        });
    }

    if !tool_calls.is_empty() {
        let correlations: Vec<AnthropicCallCorrelation> = tool_calls
            .iter()
            .map(|tc| AnthropicCallCorrelation {
                logical_call_id: tc.logical_call_id,
                provider_call_id: tc.provider_call_id.clone(),
                execution_owner: tc.execution_owner,
                tool_name: tc.tool_name.clone(),
            })
            .collect();
        let payload = AnthropicCorrelationPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            correlations,
        };
        let bytes = serde_json::to_vec(&payload)
            .map_err(|error| AnthropicError::Json(error.to_string()))?;
        let payload_ref = store_verified_payload(replay_store, bytes)?;

        attachments.push(ReplayAttachment {
            owner,
            format_version,
            scope: format!("turn:{}:correlation_metadata", ctx.turn_id.as_u64()),
            covered_entries: ctx.covered_entries.clone(),
            base_projection_digest: ctx.base_projection_digest.clone(),
            compatibility_key: ctx.compatibility_key.clone(),
            payload_ref,
            replay_mode: ReplayMode::CorrelationMetadata,
        });
    }

    Ok(attachments)
}
