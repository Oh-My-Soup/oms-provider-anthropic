//! Encoding of host tool results as Anthropic `tool_result` blocks.

use std::collections::HashMap;

use oms_contracts::{ContentBlock, LogicalCallId, ProviderCallId, ToolOutcome, ToolResultBlock};
use oms_provider_support::{order_tool_results, scrub_error_label};
use serde_json::{Map, Value, json};

use crate::{
    cache::EncodedWireBlock,
    error::{AnthropicError, MalformedCorrelationKind},
};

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

/// Encode `results` in the order of the preceding assistant turn's `tool_use` blocks.
pub(super) fn encode_ordered_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
) -> Result<Vec<EncodedWireBlock>, AnthropicError> {
    let ordered = order_tool_results(results, call_id_by_logical, expected_call_order).map_err(
        |missing| AnthropicError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
            logical_call_ids: vec![missing.result.logical_call_id],
            native_call_id: None,
            detail: format!(
                "cannot encode Anthropic tool_result for `{}` ({}) without native tool_use_id",
                scrub_error_label(&missing.result.tool_name),
                missing.result.logical_call_id
            ),
        },
    )?;

    Ok(ordered
        .into_iter()
        .map(|(native_id, result)| {
            let (content, is_error) = encode_tool_outcome(&result.outcome);
            let mut block = Map::new();
            block.insert("type".to_owned(), Value::String("tool_result".to_owned()));
            block.insert(
                "tool_use_id".to_owned(),
                Value::String(native_id.to_owned()),
            );
            block.insert("content".to_owned(), Value::String(content));
            if is_error {
                block.insert("is_error".to_owned(), Value::Bool(true));
            }
            EncodedWireBlock::CacheableJson(Value::Object(block))
        })
        .collect())
}
