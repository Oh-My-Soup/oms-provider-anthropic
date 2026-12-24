//! Anthropic Messages SSE streaming parser, non-streaming JSON fallback parser,
//! verbatim signed/compaction replay capture, refusal isolation, and RFC-0001 B4
//! native `tool_use.id` correlation enforcement.

use std::collections::BTreeMap;

use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderTurnResult, ReplayCompatibilityKey, ToolCallSpec, TurnId,
};
use oms_provider_support::scrub_error_label;
pub use oms_provider_support::{MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, is_sse_response};
use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};
use tokio::sync::mpsc;

use crate::{
    config::LogicalCallIdAllocator,
    encode::{REDACTED_THINKING_REASON, content_layout, text_block, tool_use_block},
    error::{AnthropicError, ERROR_FORMAT, MalformedCorrelationKind},
    replay::{
        AnthropicReplyBlock, AnthropicSignedBlockKind, ReplayPayloadStore, VerbatimJson,
        VerbatimSignedBlock,
    },
};

mod replay_attachments;
mod stream;
mod tool_calls;
mod usage;

use replay_attachments::build_replay_attachments;
pub(crate) use stream::MessagesStreamParser;
pub use stream::parse_messages_stream;
use tool_calls::{reject_incomplete_call, resolve_tool_use_input, validate_tool_use_batch};
use usage::UsageAccumulator;

/// Contextual metadata needed to mint durable [`oms_contracts::ReplayAttachment`]s during
/// response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    pub now_unix_ms: u64,
}

#[derive(Debug, Clone)]
enum BlockState {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        signature: Option<String>,
        signature_delta_started: bool,
        received_any_delta: bool,
        initial_raw_block: Option<VerbatimJson>,
    },
    RedactedThinking {
        data: String,
        raw_block: VerbatimJson,
    },
    ToolUse(PendingToolUse),
    ServerToolUse {
        logical_call_id: LogicalCallId,
        tool_name: String,
        input_buf: String,
        initial_input: Option<Value>,
    },
    Compaction {
        is_signed: bool,
        is_legacy_encrypted: bool,
        raw_block: VerbatimJson,
    },
    Ignored,
}

#[derive(Debug, Clone)]
struct PendingToolUse {
    logical_call_id: LogicalCallId,
    raw_id: Option<String>,
    tool_name: String,
    input_buf: String,
    initial_input: Option<Value>,
    /// All arguments have arrived.
    is_complete: bool,
}

#[derive(Debug, Default)]
struct StreamAccumulator {
    acknowledged: bool,
    response_id: Option<String>,
    stop_reason: Option<String>,
    stop_details: Option<Value>,
    usage: UsageAccumulator,
    blocks: BTreeMap<usize, BlockState>,
    seen_any_event: bool,
}

#[derive(Deserialize)]
struct ContentBlockStartEnvelope {
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    content_block: Option<Box<RawValue>>,
}

#[derive(Deserialize)]
struct MessagesBodyEnvelope {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    r#type: Option<String>,
    #[serde(default)]
    content: Option<Vec<Box<RawValue>>>,
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    stop_details: Option<Value>,
    #[serde(default)]
    usage: Option<Value>,
    #[serde(default)]
    error: Option<Value>,
}

async fn process_sse_frame(
    sse_event_name: Option<&str>,
    data: &str,
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<bool, AnthropicError> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        return Ok(true);
    }

    let payload: Value = serde_json::from_str(trimmed).map_err(|error| {
        AnthropicError::MalformedResponse(format!("invalid Anthropic SSE JSON frame: {error}"))
    })?;
    acc.seen_any_event = true;

    let event_type = payload
        .get("type")
        .and_then(Value::as_str)
        .or(sse_event_name)
        .unwrap_or_default();

    #[expect(
        clippy::match_same_arms,
        reason = "known no-op events stay listed apart from the forward-compatible fallback"
    )]
    match event_type {
        "ping" => {
            // Keepalive event; acknowledge only when message_start or content arrives.
        }

        "message_start" => {
            if let Some(msg) = payload.get("message") {
                if let Some(id) = msg
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|text| !text.trim().is_empty())
                {
                    acc.response_id = Some(id.to_owned());
                }
                if let Some(usage) = msg.get("usage") {
                    acc.usage.ingest(usage);
                }
            }
            ensure_acknowledged(acc, ctx, event_tx).await?;
        }

        "content_block_start" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            // Capture the EXACT raw JSON substring of `content_block` without reformatting!
            let env: ContentBlockStartEnvelope =
                serde_json::from_str(trimmed).map_err(|error| {
                    AnthropicError::MalformedResponse(format!(
                        "malformed content_block_start frame: {error}"
                    ))
                })?;
            let next_index = match acc.blocks.keys().next_back() {
                Some(last) => last.checked_add(1),
                None => Some(0),
            };
            let index = env.index.or(next_index).ok_or_else(|| {
                AnthropicError::MalformedResponse(
                    "content_block_start has no index and follows the highest one".to_owned(),
                )
            })?;
            let Some(raw_block_box) = env.content_block else {
                return Err(AnthropicError::MalformedResponse(
                    "content_block_start missing content_block".to_owned(),
                ));
            };
            ingest_content_block(acc, index, raw_block_box, id_alloc, event_tx, false).await?;
        }

        "content_block_delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let index = payload
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| {
                    AnthropicError::MalformedResponse(
                        "content_block_delta missing index".to_owned(),
                    )
                })?;
            let Some(delta) = payload.get("delta") else {
                return Err(AnthropicError::MalformedResponse(
                    "content_block_delta missing delta".to_owned(),
                ));
            };
            let delta_type = delta.get("type").and_then(Value::as_str).unwrap_or("");
            match delta_type {
                "text_delta" => {
                    let piece = delta.get("text").and_then(Value::as_str).unwrap_or("");
                    match acc.blocks.entry(index) {
                        std::collections::btree_map::Entry::Occupied(mut occ) => {
                            if let BlockState::Text { text } = occ.get_mut() {
                                text.push_str(piece);
                            }
                        }
                        std::collections::btree_map::Entry::Vacant(vac) => {
                            vac.insert(BlockState::Text {
                                text: piece.to_owned(),
                            });
                        }
                    }
                    if !piece.is_empty() {
                        send_event(
                            event_tx,
                            ProviderEvent::TextDelta {
                                delta: piece.to_owned(),
                            },
                        )
                        .await?;
                    }
                }

                "thinking_delta" => {
                    let piece = delta.get("thinking").and_then(Value::as_str).unwrap_or("");
                    match acc.blocks.entry(index) {
                        std::collections::btree_map::Entry::Occupied(mut occ) => {
                            if let BlockState::Thinking {
                                thinking,
                                received_any_delta,
                                ..
                            } = occ.get_mut()
                            {
                                thinking.push_str(piece);
                                *received_any_delta = true;
                            }
                        }
                        std::collections::btree_map::Entry::Vacant(vac) => {
                            vac.insert(BlockState::Thinking {
                                thinking: piece.to_owned(),
                                signature: None,
                                signature_delta_started: false,
                                received_any_delta: true,
                                initial_raw_block: None,
                            });
                        }
                    }
                    if !piece.is_empty() {
                        send_event(
                            event_tx,
                            ProviderEvent::ReasoningDelta {
                                delta: piece.to_owned(),
                            },
                        )
                        .await?;
                    }
                }

                "signature_delta" => {
                    let sig_piece = delta.get("signature").and_then(Value::as_str).unwrap_or("");
                    if let Some(BlockState::Thinking {
                        signature,
                        signature_delta_started,
                        received_any_delta,
                        ..
                    }) = acc.blocks.get_mut(&index)
                    {
                        if *signature_delta_started {
                            signature
                                .get_or_insert_with(String::new)
                                .push_str(sig_piece);
                        } else {
                            // First signature_delta replaces any fallback block-start placeholder.
                            *signature = Some(sig_piece.to_owned());
                            *signature_delta_started = true;
                        }
                        *received_any_delta = true;
                    }
                }

                "input_json_delta" => {
                    let partial = delta
                        .get("partial_json")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    match acc.blocks.get_mut(&index) {
                        Some(BlockState::ToolUse(tu)) => {
                            tu.input_buf.push_str(partial);
                            let logical_id = tu.logical_call_id;
                            if !partial.is_empty() {
                                send_event(
                                    event_tx,
                                    ProviderEvent::ToolCallArgumentsDelta {
                                        logical_call_id: logical_id,
                                        delta_json: partial.to_owned(),
                                    },
                                )
                                .await?;
                            }
                        }
                        Some(BlockState::ServerToolUse { input_buf, .. }) => {
                            input_buf.push_str(partial);
                        }
                        _ => {}
                    }
                }

                _ => {
                    // Forward-compatible: ignore unknown delta types (e.g. citations_delta).
                }
            }
        }

        "content_block_stop" => {
            // Other blocks need no marker; all are finalized after B4 validation.
            let index = payload
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|value| usize::try_from(value).ok());
            if let Some(BlockState::ToolUse(tu)) =
                index.and_then(|index| acc.blocks.get_mut(&index))
            {
                tu.is_complete = true;
            }
        }

        "message_delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            if let Some(delta) = payload.get("delta") {
                match delta {
                    Value::Null => {}
                    Value::Object(delta_obj) => {
                        match delta_obj.get("stop_reason") {
                            None | Some(Value::Null) => {}
                            Some(Value::String(reason)) => {
                                acc.stop_reason = Some(reason.clone());
                            }
                            Some(
                                other @ (Value::Bool(_)
                                | Value::Number(_)
                                | Value::Array(_)
                                | Value::Object(_)),
                            ) => {
                                return Err(AnthropicError::MalformedResponse(format!(
                                    "message_delta stop_reason must be a string or null, got {}",
                                    json_value_kind(other)
                                )));
                            }
                        }
                        if let Some(details) = delta_obj
                            .get("stop_details")
                            .filter(|value| !value.is_null())
                        {
                            acc.stop_details = Some(details.clone());
                        }
                    }
                    other @ (Value::Bool(_)
                    | Value::Number(_)
                    | Value::String(_)
                    | Value::Array(_)) => {
                        return Err(AnthropicError::MalformedResponse(format!(
                            "message_delta delta must be an object or null, got {}",
                            json_value_kind(other)
                        )));
                    }
                }
            }
            if let Some(usage) = payload.get("usage") {
                acc.usage.ingest(usage);
            }
        }

        "message_stop" => {
            return Ok(true);
        }

        "error" => {
            let err_obj = payload.get("error").unwrap_or(&payload);
            let (code, message) =
                ERROR_FORMAT.read_error(Some(err_obj), "Anthropic SSE stream error");
            return Err(AnthropicError::ProviderResponseFailed { code, message });
        }

        _ => {
            // Forward-compatible: ignore unknown informational SSE events.
        }
    }

    Ok(false)
}

/// Parse a non-streaming Anthropic Messages JSON body (`application/json`), preserving
/// verbatim signed/compaction block bytes and applying identical B4 & refusal rules.
pub async fn parse_messages_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, AnthropicError> {
    if json_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(AnthropicError::MalformedResponse(format!(
            "Anthropic JSON body length {} exceeds maximum allowed {} bytes",
            json_bytes.len(),
            MAX_SSE_BODY_BYTES
        )));
    }
    let env: MessagesBodyEnvelope = serde_json::from_slice(json_bytes).map_err(|error| {
        AnthropicError::MalformedResponse(format!("invalid Anthropic JSON body: {error}"))
    })?;

    if env.r#type.as_deref() == Some("error") || (env.error.is_some() && env.content.is_none()) {
        let (code, message) = ERROR_FORMAT.read_error(env.error.as_ref(), "Anthropic API error");
        return Err(AnthropicError::ProviderResponseFailed { code, message });
    }

    let mut acc = StreamAccumulator {
        seen_any_event: true,
        response_id: env.id.filter(|text| !text.trim().is_empty()),
        stop_reason: env.stop_reason,
        stop_details: env.stop_details,
        ..StreamAccumulator::default()
    };

    ensure_acknowledged(&mut acc, ctx, event_tx).await?;

    if let Some(ref usage_val) = env.usage {
        acc.usage.ingest(usage_val);
    }

    if let Some(raw_blocks) = env.content {
        for (idx, raw_block) in raw_blocks.into_iter().enumerate() {
            ingest_content_block(&mut acc, idx, raw_block, id_alloc, event_tx, true).await?;
        }
    }

    finalize_turn(acc, ctx, replay_store, event_tx).await
}

async fn ingest_content_block(
    acc: &mut StreamAccumulator,
    index: usize,
    raw_block_box: Box<RawValue>,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    is_complete: bool,
) -> Result<(), AnthropicError> {
    let parsed: Value = serde_json::from_str(raw_block_box.get()).map_err(|error| {
        AnthropicError::MalformedResponse(format!("invalid content_block JSON: {error}"))
    })?;

    let block_type = parsed.get("type").and_then(Value::as_str).unwrap_or("");
    match block_type {
        "text" => {
            let initial_text = parsed
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if !initial_text.is_empty() {
                send_event(
                    event_tx,
                    ProviderEvent::TextDelta {
                        delta: initial_text.clone(),
                    },
                )
                .await?;
            }
            acc.blocks
                .insert(index, BlockState::Text { text: initial_text });
        }

        "thinking" => {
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
                send_event(
                    event_tx,
                    ProviderEvent::ReasoningDelta {
                        delta: thinking.clone(),
                    },
                )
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
            if let Some(tc) = parsed.get("tool_changes") {
                let valid = tc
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

async fn finalize_turn(
    acc: StreamAccumulator,
    ctx: &ParseContext,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, AnthropicError> {
    let usage = acc.usage.to_token_usage();
    let has_usage = acc.usage.seen;

    // ------------------------------------------------------------------------
    // Refusal Continuation Isolation:
    // When `stop_reason == "refusal"` (or `"sensitive"`), emit an isolated
    // `ProviderEvent::RefusalDiagnostic` and DO NOT inject refusal prose or
    // refused client tool calls into ordinary user-visible `assistant_content`
    // or `tool_calls`.
    // ------------------------------------------------------------------------
    if matches!(acc.stop_reason.as_deref(), Some("refusal" | "sensitive")) {
        let is_sensitive = acc.stop_reason.as_deref() == Some("sensitive");
        let (provider_code, diagnostic_msg) = build_refusal_diagnostic(
            acc.stop_reason.as_deref(),
            acc.stop_details.as_ref(),
            &acc.blocks,
        );

        send_event(
            event_tx,
            ProviderEvent::RefusalDiagnostic {
                message: diagnostic_msg,
                provider_code: Some(provider_code),
            },
        )
        .await?;

        if has_usage {
            send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
        }

        let result = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content: Vec::new(),
            tool_calls: Vec::new(),
            finish_reason: if is_sensitive {
                ProviderFinishReason::ContentFilter
            } else {
                ProviderFinishReason::Refusal
            },
            usage,
            replay_attachments: Vec::new(),
            continuation: None,
        };
        send_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
        return Ok(result);
    }

    // ------------------------------------------------------------------------
    // Aborted / Unrecognized Stop-Reason Fail-Closed Handling:
    // When `stop_reason` is `"cancelled"` or any unrecognized/abnormal value,
    // preserve arrived text (and unsigned reasoning) while suppressing tool
    // calls and replay attachments so no tool call is proposed or executed.
    // ------------------------------------------------------------------------
    if let Some(finish_reason) = aborted_stop_reason(acc.stop_reason.as_deref()) {
        let mut assistant_content: Vec<ContentBlock> = Vec::new();
        for state in acc.blocks.into_values() {
            match state {
                BlockState::Text { text } if !text.is_empty() => {
                    assistant_content.push(ContentBlock::Text { text });
                }
                BlockState::Thinking { thinking, .. } if !thinking.is_empty() => {
                    assistant_content.push(ContentBlock::Reasoning {
                        text: thinking,
                        signature: None,
                    });
                }
                BlockState::Text { .. }
                | BlockState::Thinking { .. }
                | BlockState::RedactedThinking { .. }
                | BlockState::ToolUse(_)
                | BlockState::ServerToolUse { .. }
                | BlockState::Compaction { .. }
                | BlockState::Ignored => {}
            }
        }

        if has_usage {
            send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
        }

        let result = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content,
            tool_calls: Vec::new(),
            finish_reason,
            usage,
            replay_attachments: Vec::new(),
            continuation: None,
        };
        send_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
        return Ok(result);
    }

    // ------------------------------------------------------------------------
    // RFC-0001 B4: Validate native `tool_use.id` correlation across the ENTIRE
    // host-owned batch BEFORE emitting ANY `ToolCallProposed` or `Completed`.
    // Never fabricate synthetic native call IDs!
    // ------------------------------------------------------------------------
    validate_tool_use_batch(&acc.blocks)?;
    reject_incomplete_call(&acc)?;

    let mut assistant_content: Vec<ContentBlock> = Vec::new();
    let mut tool_calls: Vec<ToolCallSpec> = Vec::new();
    let mut signed_blocks: Vec<VerbatimSignedBlock> = Vec::new();
    let mut layout: Vec<AnthropicReplyBlock> = Vec::new();
    let mut compaction_blocks: Vec<(bool, bool, VerbatimJson)> = Vec::new();
    let mut has_host_tool_calls = false;

    for (block_index, state) in acc.blocks {
        match state {
            BlockState::Text { text } => {
                if !text.is_empty() {
                    layout.push(if text.trim().is_empty() {
                        // The encoder leaves it out.
                        AnthropicReplyBlock::Omitted
                    } else {
                        content_layout(&text_block(&text))?
                    });
                    assistant_content.push(ContentBlock::Text { text });
                }
            }

            BlockState::Thinking {
                thinking,
                signature,
                received_any_delta,
                initial_raw_block,
                ..
            } => {
                let sig = signature.filter(|text| !text.is_empty());
                if let Some(ref sig_str) = sig {
                    // Preserve signed thinking EVEN when visible thinking text is empty (`""`)!
                    let raw_block_json = if received_any_delta {
                        build_verbatim_thinking_json(&thinking, sig_str)?
                    } else if let Some(initial) = initial_raw_block {
                        initial
                    } else {
                        build_verbatim_thinking_json(&thinking, sig_str)?
                    };
                    signed_blocks.push(VerbatimSignedBlock {
                        block_index,
                        kind: AnthropicSignedBlockKind::Thinking,
                        raw_block_json,
                    });
                    layout.push(AnthropicReplyBlock::Signed);
                    assistant_content.push(ContentBlock::Reasoning {
                        text: thinking,
                        signature: sig,
                    });
                } else if !thinking.is_empty() {
                    layout.push(AnthropicReplyBlock::Omitted);
                    assistant_content.push(ContentBlock::Reasoning {
                        text: thinking,
                        signature: None,
                    });
                }
            }

            BlockState::RedactedThinking { data, raw_block } => {
                let digest = ContentDigest::sha256_of(data.as_bytes());
                signed_blocks.push(VerbatimSignedBlock {
                    block_index,
                    kind: AnthropicSignedBlockKind::RedactedThinking,
                    raw_block_json: raw_block,
                });
                layout.push(AnthropicReplyBlock::Signed);
                assistant_content.push(ContentBlock::Redacted {
                    reason: REDACTED_THINKING_REASON.to_owned(),
                    digest: Some(digest),
                });
            }

            BlockState::Compaction {
                is_signed,
                is_legacy_encrypted,
                raw_block,
            } => {
                // It is replayed before all other blocks.
                if !layout.is_empty() {
                    layout.push(AnthropicReplyBlock::Omitted);
                }
                compaction_blocks.push((is_signed, is_legacy_encrypted, raw_block));
            }

            BlockState::ToolUse(tu) => {
                let native_id_str = tu
                    .raw_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                    .ok_or_else(|| AnthropicError::MalformedNativeCorrelation {
                        kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
                        logical_call_ids: vec![tu.logical_call_id],
                        native_call_id: None,
                        detail: format!(
                            "host tool_use `{}` ({}) missing native id",
                            scrub_error_label(&tu.tool_name),
                            tu.logical_call_id
                        ),
                    })?;
                let provider_call_id = ProviderCallId::new(native_id_str).map_err(|error| {
                    AnthropicError::MalformedNativeCorrelation {
                        kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
                        logical_call_ids: vec![tu.logical_call_id],
                        native_call_id: Some(scrub_error_label(native_id_str)),
                        detail: format!("invalid native tool_use.id: {error}"),
                    }
                })?;

                if tu.tool_name.trim().is_empty() {
                    return Err(AnthropicError::MalformedResponse(format!(
                        "tool_use ({}) missing tool name",
                        tu.logical_call_id
                    )));
                }

                let arguments_json = resolve_tool_use_input(&tu)?;

                let spec = ToolCallSpec {
                    logical_call_id: tu.logical_call_id,
                    provider_call_id: Some(provider_call_id),
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: tu.tool_name,
                    arguments_json,
                };
                layout.push(content_layout(&tool_use_block(native_id_str, &spec))?);
                has_host_tool_calls = true;
                assistant_content.push(ContentBlock::ToolCall(spec.clone()));
                tool_calls.push(spec);
            }

            BlockState::ServerToolUse {
                logical_call_id,
                tool_name,
                input_buf,
                initial_input,
            } => {
                let args = if input_buf.trim().is_empty() {
                    initial_input.unwrap_or_else(|| json!({}))
                } else {
                    serde_json::from_str(input_buf.trim()).unwrap_or_else(|_| json!({}))
                };
                let spec = ToolCallSpec {
                    logical_call_id,
                    provider_call_id: None,
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Provider,
                    tool_name,
                    arguments_json: args,
                };
                layout.push(AnthropicReplyBlock::Omitted);
                assistant_content.push(ContentBlock::ToolCall(spec.clone()));
                tool_calls.push(spec);
            }

            BlockState::Ignored => layout.push(AnthropicReplyBlock::Omitted),
        }
    }

    // Batch passed B4 validation: emit ToolCallProposed events in canonical order.
    for spec in &tool_calls {
        send_event(event_tx, ProviderEvent::ToolCallProposed(spec.clone())).await?;
    }

    if has_usage {
        send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
    }

    // Build and persist durable ReplayAttachments (SignedBlock, NativeCompaction, CorrelationMetadata).
    let replay_attachments = build_replay_attachments(
        ctx,
        acc.response_id.as_deref(),
        (signed_blocks, layout),
        compaction_blocks,
        &tool_calls,
        replay_store,
    )?;
    for att in &replay_attachments {
        send_event(
            event_tx,
            ProviderEvent::ReplayAttachmentProduced(att.clone()),
        )
        .await?;
    }

    let finish_reason = determine_finish_reason(has_host_tool_calls, acc.stop_reason.as_deref());

    let result = ProviderTurnResult {
        response_id: acc.response_id,
        assistant_content,
        tool_calls,
        finish_reason,
        usage,
        replay_attachments,
        continuation: None,
    };

    send_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
    Ok(result)
}

fn build_verbatim_thinking_json(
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

fn build_refusal_diagnostic(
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
            BlockState::Text { text } if !text.trim().is_empty() => Some(text.trim()),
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

const fn json_value_kind(value: &Value) -> &'static str {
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
fn aborted_stop_reason(stop_reason: Option<&str>) -> Option<ProviderFinishReason> {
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

fn determine_finish_reason(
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

async fn ensure_acknowledged(
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), AnthropicError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        send_event(
            event_tx,
            ProviderEvent::RequestAcknowledged {
                response_id: acc.response_id.clone(),
                acknowledged_at_unix_ms: ctx.now_unix_ms,
            },
        )
        .await?;
    }
    Ok(())
}

async fn send_event(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), AnthropicError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| AnthropicError::StreamReceiverClosed)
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
