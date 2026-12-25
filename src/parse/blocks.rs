//! Content-block ingestion and text-block stream-filter flushing for Anthropic responses.

use oms_contracts::ProviderEvent;
use serde_json::{Value, value::RawValue};

use super::{AttemptEventSink, BlockState, PendingToolUse, StreamAccumulator};
use crate::{
    config::LogicalCallIdAllocator, error::AnthropicError, replay::VerbatimJson,
    stream_filter::FilteredTextOutput,
};

pub(super) async fn apply_filtered_text_to_block(
    acc: &mut StreamAccumulator,
    index: usize,
    raw_bytes_in: usize,
    filtered: FilteredTextOutput,
    sink: &mut AttemptEventSink<'_>,
) -> Result<(), AnthropicError> {
    match acc.blocks.entry(index) {
        std::collections::btree_map::Entry::Occupied(mut occ) => {
            if let BlockState::Text {
                text,
                healed_thinking,
                raw_bytes_in: block_raw_bytes_in,
                was_healed,
                flushed,
            } = occ.get_mut()
            {
                text.push_str(&filtered.text_delta);
                healed_thinking.push_str(&filtered.healed_thinking_delta);
                *block_raw_bytes_in = block_raw_bytes_in.saturating_add(raw_bytes_in);
                *was_healed |= filtered.modified;
                if raw_bytes_in > 0 {
                    *flushed = false;
                }
            }
        }
        std::collections::btree_map::Entry::Vacant(vac) => {
            vac.insert(BlockState::Text {
                text: filtered.text_delta.clone(),
                healed_thinking: filtered.healed_thinking_delta.clone(),
                raw_bytes_in,
                was_healed: filtered.modified,
                flushed: false,
            });
        }
    }

    if !filtered.healed_thinking_delta.is_empty() {
        sink.emit_delta(ProviderEvent::ReasoningDelta {
            delta: filtered.healed_thinking_delta,
        })
        .await?;
    }
    if !filtered.text_delta.is_empty() {
        sink.emit_delta(ProviderEvent::TextDelta {
            delta: filtered.text_delta,
        })
        .await?;
    }
    Ok(())
}

pub(super) fn discard_active_text_block(acc: &mut StreamAccumulator) {
    if let Some(active_idx) = acc.active_text_block_index.take() {
        if let Some(BlockState::Text { flushed, .. }) = acc.blocks.get_mut(&active_idx) {
            *flushed = true;
        }
    }
}

pub(super) async fn flush_text_block(
    acc: &mut StreamAccumulator,
    index: usize,
    sink: &mut AttemptEventSink<'_>,
) -> Result<(), AnthropicError> {
    if acc.is_isolated_refusal() {
        if let Some(BlockState::Text { flushed, .. }) = acc.blocks.get_mut(&index) {
            *flushed = true;
        }
        if acc.active_text_block_index == Some(index) {
            acc.active_text_block_index = None;
        }
        return Ok(());
    }
    let needs_flush = matches!(
        acc.blocks.get(&index),
        Some(BlockState::Text { flushed: false, .. })
    );
    if !needs_flush {
        if acc.active_text_block_index == Some(index) {
            acc.active_text_block_index = None;
        }
        return Ok(());
    }
    if let Some(BlockState::Text { flushed, .. }) = acc.blocks.get_mut(&index) {
        *flushed = true;
    }
    if acc.active_text_block_index == Some(index) {
        acc.active_text_block_index = None;
    }
    let filtered = acc.filters.flush_text_block()?;
    apply_filtered_text_to_block(acc, index, 0, filtered, sink).await
}

pub(super) async fn flush_active_text_block(
    acc: &mut StreamAccumulator,
    sink: &mut AttemptEventSink<'_>,
) -> Result<(), AnthropicError> {
    if acc.is_isolated_refusal() {
        discard_active_text_block(acc);
        return Ok(());
    }
    if let Some(active_idx) = acc.active_text_block_index {
        flush_text_block(acc, active_idx, sink).await?;
    }
    Ok(())
}

pub(super) async fn ingest_content_block(
    acc: &mut StreamAccumulator,
    index: usize,
    raw_block_box: Box<RawValue>,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut AttemptEventSink<'_>,
    is_complete: bool,
) -> Result<(), AnthropicError> {
    if acc.is_isolated_refusal() {
        discard_active_text_block(acc);
        return ingest_refusal_content_block(acc, index, &raw_block_box);
    }

    let parsed: Value = serde_json::from_str(raw_block_box.get()).map_err(|error| {
        AnthropicError::MalformedResponse(format!("invalid content_block JSON: {error}"))
    })?;

    flush_active_text_block(acc, sink).await?;

    let block_type = parsed.get("type").and_then(Value::as_str).unwrap_or("");
    match block_type {
        "text" => {
            let initial_text = parsed
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            acc.blocks.insert(
                index,
                BlockState::Text {
                    text: String::new(),
                    healed_thinking: String::new(),
                    raw_bytes_in: 0,
                    was_healed: false,
                    flushed: false,
                },
            );
            acc.active_text_block_index = Some(index);
            if !initial_text.is_empty() {
                let filtered = acc.filters.filter_text_delta(&initial_text)?;
                apply_filtered_text_to_block(acc, index, initial_text.len(), filtered, sink)
                    .await?;
            }
            if is_complete {
                flush_text_block(acc, index, sink).await?;
            }
        }

        "thinking" => {
            // NEVER run StreamMarkupHealer on Anthropic signed thinking blocks!
            // ThinkingLoopDetector observes reasoning deltas strictly read-only.
            let thinking = parsed
                .get("thinking")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let signature = parsed
                .get("signature")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(ToOwned::to_owned);
            if !thinking.is_empty() {
                acc.filters.observe_thinking(&thinking)?;
                sink.emit_delta(ProviderEvent::ReasoningDelta {
                    delta: thinking.clone(),
                })
                .await?;
            }
            acc.blocks.insert(
                index,
                BlockState::Thinking {
                    thinking,
                    signature,
                    signature_delta_started: false,
                    received_any_delta: false,
                    initial_raw_block: Some(VerbatimJson::from_raw_value(raw_block_box)),
                },
            );
        }

        "redacted_thinking" => {
            let data = parsed
                .get("data")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if data.is_empty() {
                return Err(AnthropicError::MalformedResponse(
                    "redacted_thinking block missing non-empty data".to_owned(),
                ));
            }
            acc.blocks.insert(
                index,
                BlockState::RedactedThinking {
                    data,
                    raw_block: VerbatimJson::from_raw_value(raw_block_box),
                },
            );
        }

        "compaction" => {
            let content = parsed.get("content").and_then(Value::as_str).unwrap_or("");
            if content.is_empty() {
                return Err(AnthropicError::MalformedResponse(
                    "compaction block missing non-empty content".to_owned(),
                ));
            }
            if let Some(tool_changes) = parsed.get("tool_changes") {
                let valid = tool_changes
                    .as_array()
                    .is_some_and(|arr| arr.iter().all(Value::is_object));
                if !valid {
                    return Err(AnthropicError::MalformedResponse(
                        "compaction block tool_changes must be an array of JSON objects".to_owned(),
                    ));
                }
            }
            let is_signed = parsed
                .get("signature")
                .and_then(Value::as_str)
                .is_some_and(|text| !text.is_empty());
            let is_legacy_encrypted = parsed
                .get("encrypted_content")
                .and_then(Value::as_str)
                .is_some_and(|text| !text.is_empty());

            acc.blocks.insert(
                index,
                BlockState::Compaction {
                    is_signed,
                    is_legacy_encrypted,
                    raw_block: VerbatimJson::from_raw_value(raw_block_box),
                },
            );
        }

        "tool_use" => {
            let logical_call_id = id_alloc.allocate()?;
            let raw_id = parsed
                .get("id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let tool_name = parsed
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let initial_input = parsed
                .get("input")
                .filter(|value| !value.is_null())
                .cloned();
            acc.blocks.insert(
                index,
                BlockState::ToolUse(PendingToolUse {
                    logical_call_id,
                    raw_id,
                    tool_name,
                    input_buf: String::new(),
                    initial_input,
                    is_complete,
                }),
            );
        }

        "server_tool_use" => {
            let logical_call_id = id_alloc.allocate()?;
            let tool_name = parsed
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("server_tool_use")
                .to_owned();
            let initial_input = parsed.get("input").cloned();
            acc.blocks.insert(
                index,
                BlockState::ServerToolUse {
                    logical_call_id,
                    tool_name,
                    input_buf: String::new(),
                    initial_input,
                },
            );
        }

        _ => {
            acc.blocks.insert(index, BlockState::Ignored);
        }
    }

    Ok(())
}

fn ingest_refusal_content_block(
    acc: &mut StreamAccumulator,
    index: usize,
    raw_block: &RawValue,
) -> Result<(), AnthropicError> {
    let parsed: Value = serde_json::from_str(raw_block.get()).map_err(|error| {
        AnthropicError::MalformedResponse(format!("invalid content_block JSON: {error}"))
    })?;
    if parsed.get("type").and_then(Value::as_str) == Some("text") {
        let text = parsed
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        acc.blocks.insert(
            index,
            BlockState::Text {
                text,
                healed_thinking: String::new(),
                raw_bytes_in: 0,
                was_healed: false,
                flushed: true,
            },
        );
    }
    Ok(())
}
