//! Checks of the `tool_use` blocks of a reply before any of them is proposed (RFC-0001 B4).

use std::collections::BTreeMap;

use oms_provider_support::{
    NativeCall, NativeCallIdFault, check_native_call_ids, scrub_error_label,
};
use serde_json::{Value, json};

use super::{BlockState, PendingToolUse, StreamAccumulator};
use crate::error::{AnthropicError, MalformedCorrelationKind};

pub(super) fn resolve_tool_use_input(tu: &PendingToolUse) -> Result<Value, AnthropicError> {
    let trimmed = tu.input_buf.trim();
    if !trimmed.is_empty() {
        serde_json::from_str(trimmed).map_err(|error| {
            AnthropicError::MalformedResponse(format!(
                "invalid JSON input for tool_use `{}` ({}): {error}",
                scrub_error_label(&tu.tool_name),
                tu.logical_call_id
            ))
        })
    } else if let Some(ref initial) = tu.initial_input {
        Ok(initial.clone())
    } else {
        Ok(json!({}))
    }
}

/// Refuse a reply with a call whose arguments are cut off, so that the call never runs.
pub(super) fn reject_incomplete_call(acc: &StreamAccumulator) -> Result<(), AnthropicError> {
    let is_cut_off = matches!(
        acc.stop_reason.as_deref(),
        Some("max_tokens" | "model_context_window_exceeded")
    );
    let last_block = acc.blocks.keys().next_back();
    for (index, block) in &acc.blocks {
        let BlockState::ToolUse(tu) = block else {
            continue;
        };
        if !tu.is_complete || (is_cut_off && Some(index) == last_block) {
            return Err(AnthropicError::MalformedResponse(format!(
                "the reply ended inside the arguments of tool call `{}` (stop_reason={:?}), so \
                 no call was run",
                scrub_error_label(&tu.tool_name),
                acc.stop_reason
            )));
        }
    }
    Ok(())
}

/// Strictly enforce RFC-0001 B4 on all host-owned `tool_use` blocks in the batch.
pub(super) fn validate_tool_use_batch(
    blocks: &BTreeMap<usize, BlockState>,
) -> Result<(), AnthropicError> {
    let calls = blocks.values().filter_map(|state| match state {
        BlockState::ToolUse(tu) => Some(NativeCall {
            logical_call_id: tu.logical_call_id,
            native_call_id: tu.raw_id.as_deref(),
            tool_name: &tu.tool_name,
        }),
        _ => None,
    });
    check_native_call_ids(calls).map_err(|fault| match fault {
        NativeCallIdFault::MissingOrEmpty { call } => AnthropicError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
            logical_call_ids: vec![call.logical_call_id],
            native_call_id: None,
            detail: format!(
                "host-owned tool_use `{}` assigned {} has missing or empty native id; batch rejected before execution",
                scrub_error_label(call.tool_name),
                call.logical_call_id
            ),
        },
        NativeCallIdFault::Invalid {
            call,
            native_call_id,
            error,
        } => AnthropicError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
            logical_call_ids: vec![call.logical_call_id],
            native_call_id: Some(scrub_error_label(native_call_id)),
            detail: format!(
                "host-owned tool_use `{}` assigned {} has invalid native id: {error}",
                scrub_error_label(call.tool_name),
                call.logical_call_id
            ),
        },
        NativeCallIdFault::Duplicate {
            native_call_id,
            logical_call_ids,
        } => {
            let native_call_id = scrub_error_label(native_call_id);
            AnthropicError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::DuplicateToolUseId,
                detail: format!(
                    "duplicate native tool_use.id `{native_call_id}` across {} host-owned tool calls ({logical_call_ids:?}); batch rejected before execution",
                    logical_call_ids.len()
                ),
                logical_call_ids,
                native_call_id: Some(native_call_id),
            }
        }
    })
}
