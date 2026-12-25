//! Lookup of the verbatim signed and compaction blocks that a request replays.

use std::collections::HashMap;

use oms_contracts::{
    CanonicalMessage, MessageRole, ProviderRequestPlan, ReplayCompatibilityKey, ReplayMode, TurnId,
};

use super::reply::SignedReply;
use crate::{
    config::PROVIDER_MODULE_ID,
    error::AnthropicError,
    replay::{
        AnthropicNativeCompactionPayload, AnthropicSignedBlocksPayload, ReplayPayloadStore,
        load_verified_payload,
    },
};

pub(super) struct ResolvedReplayAttachments {
    /// Assistant message index -> verbatim signed blocks (`thinking`, `redacted_thinking`).
    pub(super) signed_replies_by_msg_idx: HashMap<usize, SignedReply>,
    /// Message index -> verbatim signed/legacy `compaction` payloads attached to that message.
    pub(super) compactions_by_msg_idx: HashMap<usize, Vec<AnthropicNativeCompactionPayload>>,
    /// Standalone compaction blocks whose covered entries were already pruned from `plan.messages`.
    pub(super) standalone_compactions: Vec<AnthropicNativeCompactionPayload>,
    /// True if any compatible signed compaction block is being replayed.
    pub(super) carries_signed_compaction: bool,
    /// True if any compatible legacy encrypted compaction block is being replayed.
    pub(super) carries_legacy_compaction: bool,
    /// Count of foreign or incompatible attachments safely stripped/ignored.
    pub(super) stripped_foreign_attachments: usize,
}

pub(super) fn resolve_replay_attachments(
    plan: &ProviderRequestPlan,
    compat_key: &ReplayCompatibilityKey,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<ResolvedReplayAttachments, AnthropicError> {
    let mut signed_replies_by_msg_idx: HashMap<usize, SignedReply> = HashMap::new();
    let mut compactions_by_msg_idx: HashMap<usize, Vec<AnthropicNativeCompactionPayload>> =
        HashMap::new();
    let mut standalone_compactions: Vec<AnthropicNativeCompactionPayload> = Vec::new();
    let mut carries_signed_compaction = false;
    let mut carries_legacy_compaction = false;
    let mut stripped_foreign_attachments = 0usize;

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
            ReplayMode::SignedBlock => {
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
                if let Some(target_idx) =
                    find_reply_index(&plan.messages, &att.covered_entries, payload.turn_id)
                {
                    let mut blocks = payload.blocks;
                    blocks.sort_by_key(|block| block.block_index);
                    signed_replies_by_msg_idx.insert(
                        target_idx,
                        SignedReply {
                            prefix_digest: att.base_projection_digest.clone(),
                            blocks,
                            layout: payload.layout,
                        },
                    );
                }
            }

            ReplayMode::NativeCompaction => {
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
                } else if payload.is_legacy_encrypted {
                    carries_legacy_compaction = true;
                } else {
                    // Unsigned non-legacy `compaction` blocks still require `compact-2026-09-04`
                    // on replay so Anthropic accepts the `"type": "compaction"` wire block.
                    carries_signed_compaction = true;
                }

                if let Some(target_idx) =
                    find_reply_index(&plan.messages, &att.covered_entries, payload.turn_id)
                {
                    compactions_by_msg_idx
                        .entry(target_idx)
                        .or_default()
                        .push(payload);
                } else {
                    standalone_compactions.push(payload);
                }
            }

            ReplayMode::CorrelationMetadata
            | ReplayMode::AppendDelta
            | ReplayMode::ReplacePrefix => {}
        }
    }

    Ok(ResolvedReplayAttachments {
        signed_replies_by_msg_idx,
        compactions_by_msg_idx,
        standalone_compactions,
        carries_signed_compaction,
        carries_legacy_compaction,
        stripped_foreign_attachments,
    })
}

/// Index of the reply that a payload came with.
///
/// `covered_entries` are the entries of the request, so the reply is never one of them. It has
/// the turn ID of the request, or else directly follows the last covered entry.
fn find_reply_index(
    messages: &[CanonicalMessage],
    covered_entries: &[u64],
    turn_id: TurnId,
) -> Option<usize> {
    let same_turn = messages
        .iter()
        .rposition(|msg| msg.role == MessageRole::Assistant && msg.turn_id == turn_id);
    if same_turn.is_some() {
        return same_turn;
    }

    let last_covered = *covered_entries.last()?;
    let next_index = messages
        .iter()
        .position(|msg| msg.entry_id == last_covered)?
        .checked_add(1)?;
    // After a compaction the next message can be a later reply, which has another parent.
    let is_reply = messages.get(next_index).is_some_and(|msg| {
        msg.role == MessageRole::Assistant
            && msg
                .parent_entry_id
                .is_none_or(|parent| parent == last_covered)
    });
    is_reply.then_some(next_index)
}
