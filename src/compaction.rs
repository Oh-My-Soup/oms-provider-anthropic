//! Anthropic Beta on-demand remote compaction (`compact-2026-09-04`), preserving signed
//! `compaction` blocks and verbatim `tool_changes` as durable
//! `ReplayMode::NativeCompaction` attachments (`RFC-0001 §4.4 Slot 1, R9`).

use std::{collections::BTreeMap, fmt};

use oms_contracts::{
    ContentDigest, ModelRequestOptions, ModuleId, PROVIDER_ATTACHMENT_VERSION, ProviderRequestPlan,
    ReplayAttachment, ReplayCompatibilityKey, ReplayMode, TokenUsage, TurnId,
};
use oms_provider_support::{
    MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, SseDecoder, scrub_error_label, store_verified_payload,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, value::RawValue};

use crate::{
    config::{AnthropicMessagesConfig, PROVIDER_MODULE_ID, validate_credential_free_endpoint},
    encode::{
        CompactionEncodeOverride, EncodeOptions, encode_messages_request_internal,
        validate_model_name,
    },
    error::{AnthropicError, ERROR_FORMAT},
    parse::usage::UsageAccumulator,
    replay::{AnthropicNativeCompactionPayload, ReplayPayloadStore, VerbatimJson},
};

/// Maximum accepted byte length of caller-supplied compaction instructions (`CS-37`).
pub const MAX_COMPACTION_INSTRUCTIONS_BYTES: usize = 16 * 1_024;

/// Options controlling an Anthropic Beta on-demand remote compaction request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AnthropicCompactionOptions {
    /// Optional custom summarization instructions forwarded inside `compaction.instructions`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Optional output token ceiling override for the compaction summary call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Optional explicit compaction endpoint URL override (validated `https://` or `http://`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_override: Option<String>,
    /// Optional model override for the compaction call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_override: Option<String>,
    /// Optional per-request [`ModelRequestOptions`] (service tier, cache retention).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_options: Option<ModelRequestOptions>,
}

impl AnthropicCompactionOptions {
    /// Construct default compaction options (`{"type": "summarize"}`).
    pub const fn new() -> Self {
        Self {
            instructions: None,
            max_tokens: None,
            endpoint_override: None,
            model_override: None,
            request_options: None,
        }
    }

    /// Supply custom summarization guidance (`compaction.instructions`).
    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }

    /// Override `max_tokens` for the remote compaction request.
    pub const fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Override the target compaction endpoint URL (validated fail-closed).
    pub fn with_endpoint_override(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint_override = Some(endpoint.into());
        self
    }

    /// Override the model identifier used for remote compaction.
    pub fn with_model_override(mut self, model: impl Into<String>) -> Self {
        self.model_override = Some(model.into());
        self
    }

    /// Attach per-request [`ModelRequestOptions`] (e.g. `ServiceTier::Slow` or `CacheRetention`).
    pub fn with_request_options(mut self, request_options: ModelRequestOptions) -> Self {
        self.request_options = Some(request_options);
        self
    }

    /// Validate compaction options fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), AnthropicError> {
        if let Some(ref instr) = self.instructions {
            if instr.len() > MAX_COMPACTION_INSTRUCTIONS_BYTES {
                return Err(AnthropicError::InvalidConfig(format!(
                    "compaction instructions exceed maximum {MAX_COMPACTION_INSTRUCTIONS_BYTES} bytes"
                )));
            }
            if instr.bytes().any(|byte| byte == 0) {
                return Err(AnthropicError::InvalidConfig(
                    "compaction instructions must not contain NUL bytes".to_owned(),
                ));
            }
        }
        if let Some(max_tokens) = self.max_tokens {
            if max_tokens == 0 {
                return Err(AnthropicError::InvalidConfig(
                    "compaction max_tokens must be greater than zero".to_owned(),
                ));
            }
        }
        if let Some(endpoint) = &self.endpoint_override {
            validate_credential_free_endpoint(endpoint, "compaction endpoint_override")?;
        }
        if let Some(model) = &self.model_override {
            validate_model_name("compaction model_override", model)?;
        }
        if let Some(req_opts) = &self.request_options {
            req_opts.validate()?;
        }
        Ok(())
    }
}

/// Encoded wire request for an Anthropic Beta on-demand compaction call.
#[derive(Clone, PartialEq)]
pub struct EncodedCompactionRequest {
    /// Target endpoint URL (default `config.endpoint_url`, or validated `endpoint_override`).
    pub endpoint_url: String,
    /// Exact serialized UTF-8 JSON body bytes preserving verbatim signed blocks byte-for-byte.
    pub body_bytes: Vec<u8>,
    /// Deduplicated `anthropic-beta` header tokens (always includes `compact-2026-09-04`).
    pub required_betas: Vec<String>,
    /// Additional non-credential headers (e.g. `anthropic-usage-limit: slow`).
    pub extra_headers: BTreeMap<String, String>,
    /// Prefix digest binding the compaction output to this request history.
    pub prefix_digest: ContentDigest,
    /// Ordered canonical transcript entry IDs covered by the compacted history.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping the resulting `NativeCompaction` replay attachment.
    pub compatibility_key: ReplayCompatibilityKey,
}

impl EncodedCompactionRequest {
    /// Parse the structured request body only when inspection is needed.
    pub fn body(&self) -> Result<Value, AnthropicError> {
        serde_json::from_slice(&self.body_bytes)
            .map_err(|error| AnthropicError::Json(error.to_string()))
    }
}

impl fmt::Debug for EncodedCompactionRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EncodedCompactionRequest")
            .field("endpoint_url", &self.endpoint_url)
            .field("body_bytes_len", &self.body_bytes.len())
            .field("required_betas", &self.required_betas)
            .field("extra_headers", &self.extra_headers)
            .field("prefix_digest", &self.prefix_digest)
            .field("covered_entries", &self.covered_entries)
            .field("compatibility_key", &self.compatibility_key)
            .finish()
    }
}

/// Parsed result of an Anthropic Beta remote compaction (`compact_remote`) call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnthropicCompactionResult {
    /// Anthropic message ID (`msg_...`), if returned.
    pub response_id: Option<String>,
    /// Compaction summary prose (`compaction.content`).
    pub summary: String,
    /// Cryptographic compaction signature (`compaction.signature`), when signed.
    pub signature: Option<String>,
    /// Legacy encrypted compaction payload (`compaction.encrypted_content`), if present.
    pub encrypted_content: Option<String>,
    /// True when the wire compaction block carried a non-empty `signature`.
    pub is_signed: bool,
    /// True when the wire compaction block carried a non-empty `encrypted_content`.
    pub is_legacy_encrypted: bool,
    /// Exact immutable wire JSON of the returned `compaction` block (including verbatim
    /// `tool_changes`) ready for byte-for-byte replay.
    pub raw_compaction_block: VerbatimJson,
    /// Terminal `stop_reason` reported by Anthropic (typically `"compaction"`).
    pub stop_reason: Option<String>,
    /// Token usage summed across compaction `iterations` when present.
    pub usage: TokenUsage,
    /// Durable `ReplayMode::NativeCompaction` attachment persisted into [`ReplayPayloadStore`].
    pub replay_attachment: ReplayAttachment,
}

/// Encode a frozen [`ProviderRequestPlan`] into an Anthropic Beta on-demand compaction request.
pub fn encode_compaction_request(
    config: &AnthropicMessagesConfig,
    plan: &ProviderRequestPlan,
    encode_options: &EncodeOptions<'_>,
    compaction_options: &AnthropicCompactionOptions,
) -> Result<EncodedCompactionRequest, AnthropicError> {
    config.validate()?;
    compaction_options.validate()?;

    let endpoint_url = compaction_options.endpoint_override.as_deref().map_or_else(
        || config.endpoint_url.clone(),
        |override_url| override_url.trim().to_owned(),
    );

    let trimmed_instructions = compaction_options
        .instructions
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty());

    let effective_encode_options = EncodeOptions {
        contribution_resolver: encode_options.contribution_resolver,
        replay_store: encode_options.replay_store,
        image_resolver: encode_options.image_resolver,
        request_options: compaction_options
            .request_options
            .as_ref()
            .or(encode_options.request_options),
        extended_context: encode_options.extended_context,
        slow_mode: encode_options.slow_mode,
    };

    let override_spec = CompactionEncodeOverride {
        instructions: trimmed_instructions,
        max_tokens: compaction_options.max_tokens,
        model: compaction_options.model_override.as_deref(),
    };

    let encoded = encode_messages_request_internal(
        config,
        plan,
        &effective_encode_options,
        Some(&override_spec),
    )?;

    Ok(EncodedCompactionRequest {
        endpoint_url,
        body_bytes: encoded.body_bytes,
        required_betas: encoded.required_betas,
        extra_headers: encoded.extra_headers,
        prefix_digest: encoded.prefix_digest,
        covered_entries: encoded.covered_entries,
        compatibility_key: encoded.compatibility_key,
    })
}

#[derive(Deserialize)]
struct CompactionJsonEnvelope {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    r#type: Option<String>,
    #[serde(default)]
    content: Option<Vec<Box<RawValue>>>,
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    usage: Option<Value>,
    #[serde(default)]
    error: Option<Value>,
}

#[derive(Deserialize)]
struct CompactionSseStartEnvelope {
    #[serde(default)]
    content_block: Option<Box<RawValue>>,
}

struct ExtractedCompactionBlock {
    summary: String,
    signature: Option<String>,
    encrypted_content: Option<String>,
    is_signed: bool,
    is_legacy_encrypted: bool,
    raw_block: VerbatimJson,
}

/// Parse an Anthropic remote compaction response (non-streaming JSON or SSE stream) fail-closed
/// (`CS-34`, `CS-37`) and persist its verbatim [`AnthropicNativeCompactionPayload`] into
/// `replay_store`.
pub fn parse_compaction_response(
    response_bytes: &[u8],
    is_sse: bool,
    turn_id: TurnId,
    encoded: &EncodedCompactionRequest,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<AnthropicCompactionResult, AnthropicError> {
    if response_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(AnthropicError::MalformedResponse(format!(
            "Anthropic compaction response length {} exceeds maximum allowed {} bytes",
            response_bytes.len(),
            MAX_SSE_BODY_BYTES
        )));
    }

    let (response_id, stop_reason, usage, extracted) = if is_sse {
        parse_compaction_sse(response_bytes)?
    } else {
        parse_compaction_json(response_bytes)?
    };

    let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
    let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
        .unwrap_or_else(|_| semver::Version::new(0, 1, 0));

    let replay_payload = AnthropicNativeCompactionPayload {
        response_id: response_id.clone(),
        turn_id,
        covered_entries: encoded.covered_entries.clone(),
        is_signed: extracted.is_signed,
        is_legacy_encrypted: extracted.is_legacy_encrypted,
        raw_compaction_block_json: extracted.raw_block.clone(),
    };
    let payload_bytes = serde_json::to_vec(&replay_payload)
        .map_err(|error| AnthropicError::Json(error.to_string()))?;
    let payload_ref = store_verified_payload(replay_store, payload_bytes)?;

    let replay_attachment = ReplayAttachment {
        owner,
        format_version,
        scope: format!("turn:{}:native_compaction:remote", turn_id.as_u64()),
        covered_entries: encoded.covered_entries.clone(),
        base_projection_digest: encoded.prefix_digest.clone(),
        compatibility_key: encoded.compatibility_key.clone(),
        payload_ref,
        replay_mode: ReplayMode::NativeCompaction,
    };

    Ok(AnthropicCompactionResult {
        response_id,
        summary: extracted.summary,
        signature: extracted.signature,
        encrypted_content: extracted.encrypted_content,
        is_signed: extracted.is_signed,
        is_legacy_encrypted: extracted.is_legacy_encrypted,
        raw_compaction_block: extracted.raw_block,
        stop_reason,
        usage,
        replay_attachment,
    })
}

fn parse_compaction_json(
    json_bytes: &[u8],
) -> Result<
    (
        Option<String>,
        Option<String>,
        TokenUsage,
        ExtractedCompactionBlock,
    ),
    AnthropicError,
> {
    let env: CompactionJsonEnvelope = serde_json::from_slice(json_bytes).map_err(|error| {
        AnthropicError::MalformedResponse(format!(
            "invalid Anthropic compaction JSON response: {error}"
        ))
    })?;

    if env.r#type.as_deref() == Some("error") || (env.error.is_some() && env.content.is_none()) {
        let (code, message) = ERROR_FORMAT.read_error(env.error.as_ref(), "Anthropic API error");
        return Err(AnthropicError::ProviderResponseFailed { code, message });
    }
    validate_compaction_stop_reason(env.stop_reason.as_deref())?;

    let response_id = env.id.filter(|value| !value.trim().is_empty());
    let mut usage_acc = UsageAccumulator::default();
    if let Some(ref usage_val) = env.usage {
        usage_acc.ingest(usage_val);
    }

    let mut extracted: Option<ExtractedCompactionBlock> = None;
    if let Some(raw_blocks) = env.content {
        for raw_block in raw_blocks {
            if let Some(found) = try_extract_compaction_block(raw_block)? {
                extracted = Some(found);
            }
        }
    }

    let block = extracted.ok_or_else(|| {
        AnthropicError::MalformedResponse(
            "Anthropic compaction response missing valid `compaction` content block".to_owned(),
        )
    })?;

    Ok((
        response_id,
        env.stop_reason,
        usage_acc.to_token_usage(),
        block,
    ))
}

fn parse_compaction_sse(
    sse_bytes: &[u8],
) -> Result<
    (
        Option<String>,
        Option<String>,
        TokenUsage,
        ExtractedCompactionBlock,
    ),
    AnthropicError,
> {
    let mut decoder = SseDecoder::default();
    decoder.push(sse_bytes);

    let mut response_id: Option<String> = None;
    let mut stop_reason: Option<String> = None;
    let mut usage_acc = UsageAccumulator::default();
    let mut extracted: Option<ExtractedCompactionBlock> = None;
    let mut seen_any_event = false;
    let mut done = false;

    while !done {
        let next_frame = decoder
            .next_frame()
            .map_err(|err| AnthropicError::MalformedResponse(format!("Anthropic {err}")))?;
        let Some(frame) = next_frame else {
            break;
        };
        done = ingest_compaction_sse_frame(
            frame.event.as_deref(),
            &frame.data,
            &mut response_id,
            &mut stop_reason,
            &mut usage_acc,
            &mut extracted,
            &mut seen_any_event,
        )?;
    }

    if !done {
        if let Some(frame) = decoder
            .finish()
            .map_err(|err| AnthropicError::MalformedResponse(format!("Anthropic {err}")))?
        {
            done = ingest_compaction_sse_frame(
                frame.event.as_deref(),
                &frame.data,
                &mut response_id,
                &mut stop_reason,
                &mut usage_acc,
                &mut extracted,
                &mut seen_any_event,
            )?;
        }
    }

    if !seen_any_event {
        return Err(AnthropicError::MalformedResponse(
            "Anthropic compaction SSE stream contained zero response events".to_owned(),
        ));
    }
    if !done {
        return Err(AnthropicError::MalformedResponse(
            "Anthropic compaction SSE stream ended before `message_stop`, so the compaction reply is incomplete"
                .to_owned(),
        ));
    }
    validate_compaction_stop_reason(stop_reason.as_deref())?;

    let block = extracted.ok_or_else(|| {
        AnthropicError::MalformedResponse(
            "Anthropic compaction SSE stream missing valid `compaction` content block".to_owned(),
        )
    })?;

    Ok((response_id, stop_reason, usage_acc.to_token_usage(), block))
}

fn ingest_compaction_sse_frame(
    sse_event_name: Option<&str>,
    data: &str,
    response_id: &mut Option<String>,
    stop_reason: &mut Option<String>,
    usage_acc: &mut UsageAccumulator,
    extracted: &mut Option<ExtractedCompactionBlock>,
    seen_any_event: &mut bool,
) -> Result<bool, AnthropicError> {
    if data.len() > MAX_SSE_LINE_BYTES {
        return Err(AnthropicError::MalformedResponse(format!(
            "Anthropic compaction SSE frame length {} exceeds maximum allowed {MAX_SSE_LINE_BYTES}",
            data.len()
        )));
    }
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        return Err(AnthropicError::MalformedResponse(
            "Anthropic compaction SSE stream received `[DONE]` before required `message_stop`"
                .to_owned(),
        ));
    }

    let payload: Value = serde_json::from_str(trimmed).map_err(|error| {
        AnthropicError::MalformedResponse(format!(
            "invalid Anthropic compaction SSE JSON frame: {error}"
        ))
    })?;
    *seen_any_event = true;

    let event_type = payload
        .get("type")
        .and_then(Value::as_str)
        .or(sse_event_name)
        .unwrap_or_default();

    match event_type {
        "message_start" => {
            if let Some(msg) = payload.get("message") {
                if let Some(id) = msg
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|text| !text.trim().is_empty())
                {
                    *response_id = Some(id.to_owned());
                }
                if let Some(reason_val) = msg.get("stop_reason") {
                    parse_optional_stop_reason_field(
                        reason_val,
                        "compaction message_start stop_reason",
                        stop_reason,
                    )?;
                }
                if let Some(usage) = msg.get("usage") {
                    usage_acc.ingest(usage);
                }
            }
        }
        "content_block_start" => {
            let env: CompactionSseStartEnvelope =
                serde_json::from_str(trimmed).map_err(|error| {
                    AnthropicError::MalformedResponse(format!(
                        "malformed compaction content_block_start frame: {error}"
                    ))
                })?;
            if let Some(raw_block) = env.content_block {
                if let Some(found) = try_extract_compaction_block(raw_block)? {
                    *extracted = Some(found);
                }
            }
        }
        "message_delta" => {
            if let Some(delta) = payload.get("delta") {
                match delta {
                    Value::Null => {}
                    Value::Object(delta_obj) => {
                        if let Some(reason_val) = delta_obj.get("stop_reason") {
                            parse_optional_stop_reason_field(
                                reason_val,
                                "compaction message_delta stop_reason",
                                stop_reason,
                            )?;
                        }
                    }
                    other => {
                        return Err(AnthropicError::MalformedResponse(format!(
                            "compaction message_delta delta must be an object or null, got {}",
                            json_value_kind(other)
                        )));
                    }
                }
            }
            if let Some(usage) = payload.get("usage") {
                usage_acc.ingest(usage);
            }
        }
        "message_stop" => return Ok(true),
        "error" => {
            let err_obj = payload.get("error").unwrap_or(&payload);
            let (code, message) =
                ERROR_FORMAT.read_error(Some(err_obj), "Anthropic compaction SSE error");
            return Err(AnthropicError::ProviderResponseFailed { code, message });
        }
        _ => {}
    }

    Ok(false)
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

fn parse_optional_stop_reason_field(
    value: &Value,
    field_label: &str,
    target: &mut Option<String>,
) -> Result<(), AnthropicError> {
    match value {
        Value::Null => Ok(()),
        Value::String(reason) => {
            *target = Some(reason.clone());
            Ok(())
        }
        other => Err(AnthropicError::MalformedResponse(format!(
            "{field_label} must be a string or null, got {}",
            json_value_kind(other)
        ))),
    }
}

fn validate_compaction_stop_reason(stop_reason: Option<&str>) -> Result<(), AnthropicError> {
    let Some(reason) = stop_reason else {
        return Ok(());
    };
    match reason {
        "compaction"
        | "end_turn"
        | "stop_sequence"
        | "pause_turn"
        | "max_tokens"
        | "model_context_window_exceeded" => Ok(()),
        "refusal" | "sensitive" => Err(AnthropicError::ProviderResponseFailed {
            code: Some(reason.to_owned()),
            message: format!("Anthropic compaction aborted with stop_reason `{reason}`"),
        }),
        "cancelled" => Err(AnthropicError::Cancelled(
            "Anthropic compaction aborted with stop_reason `cancelled`".to_owned(),
        )),
        other => Err(AnthropicError::MalformedResponse(format!(
            "Anthropic compaction returned abnormal stop_reason `{}`",
            scrub_error_label(other)
        ))),
    }
}

fn try_extract_compaction_block(
    raw_block_box: Box<RawValue>,
) -> Result<Option<ExtractedCompactionBlock>, AnthropicError> {
    let parsed: Value = serde_json::from_str(raw_block_box.get()).map_err(|error| {
        AnthropicError::MalformedResponse(format!("invalid compaction block JSON: {error}"))
    })?;
    if parsed.get("type").and_then(Value::as_str) != Some("compaction") {
        return Ok(None);
    }

    let content = parsed.get("content").and_then(Value::as_str).unwrap_or("");
    if content.trim().is_empty() {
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

    let signature = parse_optional_non_empty_string_field(&parsed, "signature")?;
    let encrypted_content = parse_optional_non_empty_string_field(&parsed, "encrypted_content")?;

    Ok(Some(ExtractedCompactionBlock {
        summary: content.to_owned(),
        is_signed: signature.is_some(),
        is_legacy_encrypted: encrypted_content.is_some(),
        signature,
        encrypted_content,
        raw_block: VerbatimJson::from_raw_value(raw_block_box),
    }))
}

fn parse_optional_non_empty_string_field(
    parsed: &Value,
    field: &str,
) -> Result<Option<String>, AnthropicError> {
    match parsed.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok((!text.is_empty()).then(|| text.clone())),
        Some(other) => Err(AnthropicError::MalformedResponse(format!(
            "compaction block `{field}` must be a string or null, got {}",
            json_value_kind(other)
        ))),
    }
}
