//! Lookup of the verbatim signed and compaction blocks that a request replays.

use std::collections::HashMap;

use oms_contracts::{
    CanonicalMessage, MessageRole, ProviderRequestPlan, ReplayCompatibilityKey, ReplayMode, TurnId,
};

use crate::{
    config::PROVIDER_MODULE_ID,
    error::AnthropicError,
    replay::{
        AnthropicNativeCompactionPayload, AnthropicSignedBlocksPayload, ReplayPayloadStore,
        VerbatimSignedBlock, load_verified_payload,
    },
};

pub(super) struct ResolvedReplayAttachments {
    /// Assistant message index -> verbatim signed blocks (`thinking`, `redacted_thinking`).
    pub(super) signed_blocks_by_msg_idx: HashMap<usize, Vec<VerbatimSignedBlock>>,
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

            ReplayMode::CorrelationMetadata
            | ReplayMode::AppendDelta
            | ReplayMode::ReplacePrefix => {}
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
