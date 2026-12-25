//! Stop-reason classification, refusal diagnostics, and verbatim thinking JSON construction.

use std::collections::BTreeMap;

use oms_contracts::ProviderFinishReason;
use serde_json::Value;

use super::BlockState;
use crate::{error::AnthropicError, replay::VerbatimJson};

pub(super) fn build_verbatim_thinking_json(
    thinking: &str,
    signature: &str,
) -> Result<VerbatimJson, AnthropicError> {
    let thinking_quoted =
        serde_json::to_string(thinking).map_err(|error| AnthropicError::Json(error.to_string()))?;
    let sig_quoted = serde_json::to_string(signature)
        .map_err(|error| AnthropicError::Json(error.to_string()))?;
    VerbatimJson::from_raw_json(format!(
        "{{\"type\":\"thinking\",\"thinking\":{thinking_quoted},\"signature\":{sig_quoted}}}"
    ))
}

pub(super) fn build_refusal_diagnostic(
    stop_reason: Option<&str>,
    stop_details: Option<&Value>,
    blocks: &BTreeMap<usize, BlockState>,
) -> (String, String) {
    let default_code = stop_reason.unwrap_or("refusal").to_owned();
    let category = stop_details
        .and_then(|details| details.get("category"))
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty());
    let explanation = stop_details
        .and_then(|details| details.get("explanation"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());

    let code = category.map_or(default_code, ToOwned::to_owned);

    if let Some(expl) = explanation {
        let msg = if let Some(cat) = category {
            format!("Refusal ({cat}): {expl}")
        } else {
            format!("Refusal: {expl}")
        };
        return (code, msg);
    }

    // Collect any partial refusal text solely for the isolated diagnostic event (never replay).
    let partial_text: String = blocks
        .values()
        .filter_map(|block| match block {
            BlockState::Text { text, .. } if !text.trim().is_empty() => Some(text.trim()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");

    if !partial_text.is_empty() {
        return (code, format!("Refusal: {partial_text}"));
    }

    if stop_reason == Some("sensitive") {
        (code, "Content flagged by safety filters".to_owned())
    } else if let Some(cat) = category {
        (code, format!("Refusal ({cat})"))
    } else {
        (code, "Anthropic stream ended with refusal".to_owned())
    }
}

pub(super) const fn json_value_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Non-normal termination reasons (other than refusal/sensitive isolation) that must never
/// propose or execute tool calls or persist replay attachments.
pub(super) fn aborted_stop_reason(stop_reason: Option<&str>) -> Option<ProviderFinishReason> {
    match stop_reason? {
        "end_turn"
        | "stop_sequence"
        | "compaction"
        | "pause_turn"
        | "tool_use"
        | "max_tokens"
        | "model_context_window_exceeded"
        | "refusal"
        | "sensitive" => None,
        "cancelled" => Some(ProviderFinishReason::Cancelled),
        // Unrecognized stop reasons fail closed so abnormal endings are never reported as Stop.
        _ => Some(ProviderFinishReason::Error),
    }
}

pub(super) fn determine_finish_reason(
    has_host_tool_calls: bool,
    stop_reason: Option<&str>,
) -> ProviderFinishReason {
    match stop_reason {
        Some("refusal") => return ProviderFinishReason::Refusal,
        Some("sensitive") => return ProviderFinishReason::ContentFilter,
        _ => {}
    }
    if let Some(aborted) = aborted_stop_reason(stop_reason) {
        return aborted;
    }
    if has_host_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    match stop_reason {
        Some("tool_use") => ProviderFinishReason::ToolCalls,
        Some("max_tokens" | "model_context_window_exceeded") => ProviderFinishReason::Length,
        Some("end_turn" | "stop_sequence" | "compaction" | "pause_turn") | None => {
            ProviderFinishReason::Stop
        }
        // Unrecognized stop reasons fail closed so abnormal endings are never reported as Stop.
        Some(_) => ProviderFinishReason::Error,
    }
}

#[cfg(test)]
mod tests {
    use oms_contracts::ProviderFinishReason;

    use super::determine_finish_reason;

    #[test]
    fn aborted_and_refusal_stop_reasons_override_host_tool_calls() {
        for (stop_reason, expected) in [
            (Some("cancelled"), ProviderFinishReason::Cancelled),
            (Some("error"), ProviderFinishReason::Error),
            (Some("guardrail_intervened"), ProviderFinishReason::Error),
            (Some("content_filtered"), ProviderFinishReason::Error),
            (Some(""), ProviderFinishReason::Error),
            (Some("refusal"), ProviderFinishReason::Refusal),
            (Some("sensitive"), ProviderFinishReason::ContentFilter),
            (Some("tool_use"), ProviderFinishReason::ToolCalls),
            (Some("end_turn"), ProviderFinishReason::ToolCalls),
            (None, ProviderFinishReason::ToolCalls),
        ] {
            assert_eq!(
                determine_finish_reason(true, stop_reason),
                expected,
                "has_host_tool_calls=true stop_reason={stop_reason:?}"
            );
        }
    }
}
