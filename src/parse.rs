//! Anthropic Messages SSE streaming parser, non-streaming JSON fallback parser,
//! verbatim signed/compaction replay capture, refusal isolation, and RFC-0001 B4
//! native `tool_use.id` correlation enforcement.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
};

use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderTurnResult, ReplayAttachment, ReplayCompatibilityKey, ReplayMode, TokenUsage,
    ToolCallSpec, TurnId,
};
use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};
use tokio::sync::mpsc;

use crate::{
    config::{LogicalCallIdAllocator, PROVIDER_MODULE_ID},
    error::{AnthropicError, MalformedCorrelationKind},
    replay::{
        AnthropicCallCorrelation, AnthropicCorrelationPayload, AnthropicNativeCompactionPayload,
        AnthropicSignedBlockKind, AnthropicSignedBlocksPayload, ReplayPayloadStore, VerbatimJson,
        VerbatimSignedBlock, store_verified_payload,
    },
};

/// Hard upper bound on a single SSE/JSON response body (32 MiB) to prevent memory exhaustion.
pub const MAX_SSE_BODY_BYTES: usize = 32 * 1024 * 1024;

/// Hard upper bound on a single SSE line or accumulated SSE frame payload (4 MiB).
pub const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Contextual metadata needed to mint durable [`ReplayAttachment`]s during response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    pub now_unix_ms: u64,
}

/// Determine whether an HTTP response should be parsed as Server-Sent Events (SSE)
/// versus non-streaming JSON fallback.
pub fn is_sse_response(headers: &BTreeMap<String, String>, body: &[u8]) -> bool {
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("content-type") {
            let lower = value.to_ascii_lowercase();
            if lower.contains("text/event-stream") {
                return true;
            }
            if lower.contains("application/json") {
                return false;
            }
        }
    }
    let rest = body.trim_ascii_start();
    !rest.starts_with(b"{")
        && (rest.starts_with(b"event:") || rest.starts_with(b"data:") || rest.starts_with(b":"))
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
}

#[derive(Debug, Default)]
struct UsageAccumulator {
    seen: bool,
    uncached_input_tokens: u64,
    cache_creation_input_tokens: u64,
    cache_read_input_tokens: u64,
    output_tokens: u64,
    reasoning_tokens: u64,
}

impl UsageAccumulator {
    fn ingest(&mut self, val: &Value) {
        if !val.is_object() {
            return;
        }
        self.seen = true;

        // On compaction responses, sum across sampling iterations when `iterations` includes
        // a `"compaction"` iteration (per Anthropic billing semantics).
        if let Some(iterations) = val.get("iterations").and_then(Value::as_array) {
            if iterations
                .iter()
                .any(|it| it.get("type").and_then(Value::as_str) == Some("compaction"))
            {
                let mut inp = 0u64;
                let mut out = 0u64;
                let mut read = 0u64;
                let mut write = 0u64;
                for it in iterations {
                    inp = inp.saturating_add(
                        it.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
                    );
                    out = out.saturating_add(
                        it.get("output_tokens").and_then(Value::as_u64).unwrap_or(0),
                    );
                    read = read.saturating_add(
                        it.get("cache_read_input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0),
                    );
                    write = write.saturating_add(
                        it.get("cache_creation_input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0),
                    );
                }
                self.uncached_input_tokens = inp;
                self.output_tokens = out;
                self.cache_read_input_tokens = read;
                self.cache_creation_input_tokens = write;
            }
        } else {
            if let Some(tokens) = val.get("input_tokens").and_then(Value::as_u64) {
                self.uncached_input_tokens = tokens;
            }
            if let Some(tokens) = val
                .get("cache_creation_input_tokens")
                .and_then(Value::as_u64)
            {
                self.cache_creation_input_tokens = tokens;
            }
            if let Some(tokens) = val.get("cache_read_input_tokens").and_then(Value::as_u64) {
                self.cache_read_input_tokens = tokens;
            }
            if let Some(tokens) = val.get("output_tokens").and_then(Value::as_u64) {
                self.output_tokens = tokens;
            }
        }

        if let Some(tokens) = val
            .pointer("/output_tokens_details/thinking_tokens")
            .or_else(|| val.pointer("/output_tokens_details/reasoning_tokens"))
            .and_then(Value::as_u64)
        {
            self.reasoning_tokens = tokens;
        }
    }

    fn to_token_usage(&self) -> TokenUsage {
        let total_input = self
            .uncached_input_tokens
            .saturating_add(self.cache_creation_input_tokens)
            .saturating_add(self.cache_read_input_tokens);
        TokenUsage {
            input_tokens: total_input,
            output_tokens: self.output_tokens,
            cached_input_tokens: self.cache_read_input_tokens,
            reasoning_tokens: self.reasoning_tokens,
        }
    }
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

/// Parse an Anthropic Messages SSE (`text/event-stream`) byte payload, emitting canonical
/// [`ProviderEvent`]s onto `event_tx`, storing verbatim signed/compaction replay payloads
/// into `replay_store`, isolating refusal diagnostics, and enforcing RFC-0001 B4 before
/// emitting any `ToolCallProposed` or `Completed`.
pub async fn parse_messages_stream(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, AnthropicError> {
    if sse_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(AnthropicError::MalformedResponse(format!(
            "Anthropic SSE body length {} exceeds maximum allowed {} bytes",
            sse_bytes.len(),
            MAX_SSE_BODY_BYTES
        )));
    }

    let text = std::str::from_utf8(sse_bytes).map_err(|error| {
        AnthropicError::MalformedResponse(format!("SSE body is not valid UTF-8: {error}"))
    })?;

    let mut acc = StreamAccumulator::default();

    let mut current_event: Option<&str> = None;
    let mut current_data_lines: Vec<&str> = Vec::new();
    let mut current_frame_bytes: usize = 0;

    for line in text.lines().flat_map(|segment| segment.split('\r')) {
        if line.len() > MAX_SSE_LINE_BYTES {
            return Err(AnthropicError::MalformedResponse(format!(
                "Anthropic SSE line length {} exceeds maximum allowed {} bytes",
                line.len(),
                MAX_SSE_LINE_BYTES
            )));
        }
        if line.is_empty() {
            if !current_data_lines.is_empty() || current_event.is_some() {
                current_frame_bytes = 0;
                let done = process_sse_frame(
                    current_event.take(),
                    &current_data_lines,
                    &mut acc,
                    ctx,
                    id_alloc,
                    event_tx,
                )
                .await?;
                current_data_lines.clear();
                if done {
                    break;
                }
            }
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            current_event = Some(rest.strip_prefix(' ').unwrap_or(rest).trim());
        } else if let Some(rest) = line.strip_prefix("data:") {
            let data = rest.strip_prefix(' ').unwrap_or(rest);
            let added = data
                .len()
                .saturating_add(usize::from(!current_data_lines.is_empty()));
            current_frame_bytes = current_frame_bytes.saturating_add(added);
            if current_frame_bytes > MAX_SSE_LINE_BYTES {
                return Err(AnthropicError::MalformedResponse(format!(
                    "Anthropic SSE frame data length {current_frame_bytes} exceeds maximum allowed {MAX_SSE_LINE_BYTES} bytes"
                )));
            }
            current_data_lines.push(data);
        }
    }

    if !current_data_lines.is_empty() || current_event.is_some() {
        let _ = process_sse_frame(
            current_event.take(),
            &current_data_lines,
            &mut acc,
            ctx,
            id_alloc,
            event_tx,
        )
        .await?;
    }

    if !acc.seen_any_event {
        return Err(AnthropicError::MalformedResponse(
            "Anthropic SSE stream contained zero response events".to_owned(),
        ));
    }

    finalize_turn(acc, ctx, replay_store, event_tx).await
}

async fn process_sse_frame(
    sse_event_name: Option<&str>,
    data_lines: &[&str],
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<bool, AnthropicError> {
    if data_lines.is_empty() {
        return Ok(false);
    }
    let raw_data: Cow<'_, str> = if let &[line] = data_lines {
        Cow::Borrowed(line)
    } else {
        Cow::Owned(data_lines.join("\n"))
    };
    let trimmed = raw_data.trim();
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
            let index = env
                .index
                .unwrap_or_else(|| acc.blocks.keys().next_back().map_or(0, |last| last + 1));
            let Some(raw_block_box) = env.content_block else {
                return Err(AnthropicError::MalformedResponse(
                    "content_block_start missing content_block".to_owned(),
                ));
            };
            ingest_content_block(acc, index, raw_block_box, id_alloc, event_tx, true).await?;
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
            // Block completion marker; finalized during turn completion after B4 validation.
        }

        "message_delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            if let Some(delta) = payload.get("delta") {
                if let Some(reason) = delta.get("stop_reason").and_then(Value::as_str) {
                    acc.stop_reason = Some(reason.to_owned());
                }
                if let Some(details) = delta.get("stop_details").filter(|value| !value.is_null()) {
                    acc.stop_details = Some(details.clone());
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
            let (code, message) = extract_error_fields(Some(err_obj), "Anthropic SSE stream error");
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
        let (code, message) = extract_error_fields(env.error.as_ref(), "Anthropic API error");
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
    emit_initial_deltas: bool,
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
            if emit_initial_deltas && !initial_text.is_empty() {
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
            if emit_initial_deltas && !thinking.is_empty() {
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
    // RFC-0001 B4: Validate native `tool_use.id` correlation across the ENTIRE
    // host-owned batch BEFORE emitting ANY `ToolCallProposed` or `Completed`.
    // Never fabricate synthetic native call IDs!
    // ------------------------------------------------------------------------
    validate_tool_use_batch(&acc.blocks)?;

    let mut assistant_content: Vec<ContentBlock> = Vec::new();
    let mut tool_calls: Vec<ToolCallSpec> = Vec::new();
    let mut signed_blocks: Vec<VerbatimSignedBlock> = Vec::new();
    let mut compaction_blocks: Vec<(bool, bool, VerbatimJson)> = Vec::new();
    let mut has_host_tool_calls = false;

    for (block_index, state) in acc.blocks {
        match state {
            BlockState::Text { text } => {
                if !text.is_empty() {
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
                    assistant_content.push(ContentBlock::Reasoning {
                        text: thinking,
                        signature: sig,
                    });
                } else if !thinking.is_empty() {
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
                assistant_content.push(ContentBlock::Redacted {
                    reason: "anthropic_redacted_thinking".to_owned(),
                    digest: Some(digest),
                });
            }

            BlockState::Compaction {
                is_signed,
                is_legacy_encrypted,
                raw_block,
            } => {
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
                            tu.tool_name, tu.logical_call_id
                        ),
                    })?;
                let provider_call_id = ProviderCallId::new(native_id_str).map_err(|error| {
                    AnthropicError::MalformedNativeCorrelation {
                        kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
                        logical_call_ids: vec![tu.logical_call_id],
                        native_call_id: Some(native_id_str.to_owned()),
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
                assistant_content.push(ContentBlock::ToolCall(spec.clone()));
                tool_calls.push(spec);
            }

            BlockState::Ignored => {}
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
        signed_blocks,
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

fn resolve_tool_use_input(tu: &PendingToolUse) -> Result<Value, AnthropicError> {
    let trimmed = tu.input_buf.trim();
    if !trimmed.is_empty() {
        serde_json::from_str(trimmed).map_err(|error| {
            AnthropicError::MalformedResponse(format!(
                "invalid JSON input for tool_use `{}` ({}): {error}",
                tu.tool_name, tu.logical_call_id
            ))
        })
    } else if let Some(ref initial) = tu.initial_input {
        Ok(initial.clone())
    } else {
        Ok(json!({}))
    }
}

/// Strictly enforce RFC-0001 B4 on all host-owned `tool_use` blocks in the batch.
fn validate_tool_use_batch(blocks: &BTreeMap<usize, BlockState>) -> Result<(), AnthropicError> {
    let mut id_order: Vec<String> = Vec::new();
    let mut logical_ids_by_native: HashMap<String, Vec<LogicalCallId>> = HashMap::new();

    for state in blocks.values() {
        let BlockState::ToolUse(tu) = state else {
            continue;
        };

        let trimmed_opt = tu
            .raw_id
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty());

        let Some(native_id) = trimmed_opt else {
            return Err(AnthropicError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
                logical_call_ids: vec![tu.logical_call_id],
                native_call_id: None,
                detail: format!(
                    "host-owned tool_use `{}` assigned {} has missing or empty native id; batch rejected before execution",
                    tu.tool_name, tu.logical_call_id
                ),
            });
        };

        if let Err(err) = ProviderCallId::new(native_id) {
            return Err(AnthropicError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyToolUseId,
                logical_call_ids: vec![tu.logical_call_id],
                native_call_id: Some(native_id.to_owned()),
                detail: format!(
                    "host-owned tool_use `{}` assigned {} has invalid native id: {err}",
                    tu.tool_name, tu.logical_call_id
                ),
            });
        }

        let entry = logical_ids_by_native
            .entry(native_id.to_owned())
            .or_insert_with(|| {
                id_order.push(native_id.to_owned());
                Vec::new()
            });
        entry.push(tu.logical_call_id);
    }

    for native_id in id_order {
        if let Some(logical_ids) = logical_ids_by_native.get(&native_id) {
            if logical_ids.len() > 1 {
                return Err(AnthropicError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::DuplicateToolUseId,
                    logical_call_ids: logical_ids.clone(),
                    native_call_id: Some(native_id.clone()),
                    detail: format!(
                        "duplicate native tool_use.id `{native_id}` across {} host-owned tool calls ({:?}); batch rejected before execution",
                        logical_ids.len(),
                        logical_ids
                    ),
                });
            }
        }
    }

    Ok(())
}

fn build_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    signed_blocks: Vec<VerbatimSignedBlock>,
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

fn determine_finish_reason(
    has_host_tool_calls: bool,
    stop_reason: Option<&str>,
) -> ProviderFinishReason {
    if has_host_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    match stop_reason {
        Some("tool_use") => ProviderFinishReason::ToolCalls,
        Some("max_tokens") => ProviderFinishReason::Length,
        Some("refusal") => ProviderFinishReason::Refusal,
        Some("sensitive") => ProviderFinishReason::ContentFilter,
        Some("end_turn" | "stop_sequence" | "compaction" | "pause_turn") | None => {
            ProviderFinishReason::Stop
        }
        Some(_) => ProviderFinishReason::Stop,
    }
}

fn extract_error_fields(err_val: Option<&Value>, default_msg: &str) -> (Option<String>, String) {
    let Some(val) = err_val else {
        return (None, default_msg.to_owned());
    };
    let code = val
        .get("type")
        .or_else(|| val.get("code"))
        .and_then(Value::as_str)
        .map(crate::scrub::scrub_error_label);
    let message = val
        .get("message")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map_or_else(|| default_msg.to_owned(), crate::scrub::scrub_error_message);
    (code, message)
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
