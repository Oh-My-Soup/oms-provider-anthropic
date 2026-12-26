//! Error definitions for `oms-provider-anthropic` (RFC-0001 §4.4 Slot 1, B4, R19).

use std::{fmt, time::Duration};

use oms_contracts::{ContractError, LogicalCallId};
use oms_provider_support::{
    ErrorCodeField, ImageEncodeError, JsonErrorFormat, LogicalCallIdsExhausted,
    ReplayDigestMismatch, StreamReceiverClosed, ThinkingLoopDetection, ThinkingLoopKind,
    UnresolvedContribution, WireCallIdConflict, is_retryable_http_status,
};
use oms_sdk::SdkError;
use thiserror::Error;

/// How the Messages API reports errors.
pub(crate) const ERROR_FORMAT: JsonErrorFormat = JsonErrorFormat::new(ErrorCodeField::TypeOrCode);

/// Classification of an RFC-0001 B4 malformed native correlation failure for Anthropic `tool_use` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MalformedCorrelationKind {
    /// Host-owned `tool_use` omitted or sent an empty/whitespace/invalid native `id`.
    MissingOrEmptyToolUseId,
    /// Two or more host-owned `tool_use` blocks in the same batch shared a native `id`.
    DuplicateToolUseId,
}

impl fmt::Display for MalformedCorrelationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingOrEmptyToolUseId => f.write_str("missing_or_empty_tool_use_id"),
            Self::DuplicateToolUseId => f.write_str("duplicate_tool_use_id"),
        }
    }
}

/// Typed errors produced by [`crate::AnthropicMessagesProvider`], request encoding,
/// cache planning, verbatim replay verification, and SSE/JSON response parsing.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AnthropicError {
    /// RFC-0001 B4: Provider batch contained duplicate or missing/empty native `tool_use.id`s.
    ///
    /// Distinct internal [`LogicalCallId`]s are assigned for diagnostics, and the
    /// malformed batch is rejected BEFORE execution without fabricating synthetic native IDs.
    #[error("MalformedNativeCorrelation ({kind}): {detail}")]
    MalformedNativeCorrelation {
        kind: MalformedCorrelationKind,
        logical_call_ids: Vec<LogicalCallId>,
        native_call_id: Option<String>,
        detail: String,
    },

    /// Checked non-wrapping identifier counter overflowed `u64::MAX`.
    #[error("checked identifier overflow: {0}")]
    IdOverflow(String),

    /// Invalid provider configuration or forbidden redirect policy.
    #[error("invalid Anthropic Messages provider config: {0}")]
    InvalidConfig(String),

    /// Request-level sampling parameter or output budget is incompatible with the target model,
    /// API version, or active thinking mode (`CS-32`).
    #[error("unsupported sampling option `{parameter}` for model `{model}`: {reason}")]
    UnsupportedSampling {
        parameter: String,
        model: String,
        reason: String,
    },

    /// HTTP credential broker returned a non-2xx status code.
    #[error(
        "Anthropic Messages HTTP error {status} (code={provider_code:?}, retryable={retryable}): {body_excerpt}"
    )]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
        retryable: bool,
        retry_after: Option<Duration>,
    },

    /// Provider emitted an explicit SSE or JSON `error` payload.
    #[error("Anthropic Messages provider failed (code={code:?}): {message}")]
    ProviderResponseFailed {
        code: Option<String>,
        message: String,
    },

    /// Response body or SSE stream was syntactically or semantically malformed.
    #[error("malformed Anthropic Messages payload: {0}")]
    MalformedResponse(String),

    /// Verbatim signed or native-compaction replay payload failed integrity verification.
    #[error("replay payload integrity error: {0}")]
    ReplayIntegrityError(String),

    /// A prompt contribution that the request must contain has no stored text.
    #[error(transparent)]
    UnresolvedContribution(#[from] UnresolvedContribution),

    /// Inline `ImageRef` validation, payload resolution, or base64 wire encoding failed closed.
    #[error("inline image encoding error: {0}")]
    ImageEncode(#[from] ImageEncodeError),

    /// JSON encoding or decoding failure.
    #[error("JSON codec error: {0}")]
    Json(String),

    /// Pre-delta retry wait or turn execution was cancelled before completion.
    #[error("Anthropic Messages request cancelled: {0}")]
    Cancelled(String),

    /// Downstream `mpsc::Sender<ProviderEvent>` receiver was dropped mid-stream.
    #[error("provider event stream receiver dropped")]
    StreamReceiverClosed,

    /// Configured [`oms_provider_support::ThinkingLoopDetector`] aborted a degenerate reasoning loop.
    #[error("degenerate thinking loop detected ({kind}): {detection}")]
    ThinkingLoopDetected {
        kind: ThinkingLoopKind,
        detection: ThinkingLoopDetection,
    },

    /// Underlying `oms-contracts` validation failure.
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),

    /// Underlying `oms-sdk` / `HttpCredentialBroker` transport or capability failure.
    #[error("broker error: {0}")]
    Broker(#[from] SdkError),
}

impl AnthropicError {
    /// Returns `true` if this error is an RFC-0001 B4 malformed native correlation rejection.
    pub const fn is_malformed_native_correlation(&self) -> bool {
        matches!(self, Self::MalformedNativeCorrelation { .. })
    }

    /// Returns `true` if this error was caused by a detected degenerate reasoning loop.
    pub const fn is_thinking_loop_detected(&self) -> bool {
        matches!(self, Self::ThinkingLoopDetected { .. })
    }
}

impl From<LogicalCallIdsExhausted> for AnthropicError {
    fn from(error: LogicalCallIdsExhausted) -> Self {
        Self::IdOverflow(error.to_string())
    }
}

impl From<WireCallIdConflict> for AnthropicError {
    fn from(error: WireCallIdConflict) -> Self {
        Self::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateToolUseId,
            logical_call_ids: vec![error.logical_call_id],
            native_call_id: Some(error.call_id.as_str().to_owned()),
            detail: error.to_string(),
        }
    }
}

impl From<ReplayDigestMismatch> for AnthropicError {
    fn from(error: ReplayDigestMismatch) -> Self {
        Self::ReplayIntegrityError(error.to_string())
    }
}

impl From<StreamReceiverClosed> for AnthropicError {
    fn from(_: StreamReceiverClosed) -> Self {
        Self::StreamReceiverClosed
    }
}

impl From<AnthropicError> for SdkError {
    fn from(err: AnthropicError) -> Self {
        match err {
            AnthropicError::Broker(sdk_err) => sdk_err,
            AnthropicError::Contract(contract_err) => Self::Contract(contract_err),
            AnthropicError::InvalidConfig(msg) => Self::InvalidArgument(msg),
            AnthropicError::UnsupportedSampling { .. } => Self::InvalidArgument(err.to_string()),
            AnthropicError::HttpStatus {
                status,
                ref provider_code,
                ref body_excerpt,
                retryable,
                retry_after,
            } => {
                let context_overflow =
                    is_anthropic_context_overflow(status, provider_code.as_deref(), body_excerpt);
                Self::ProviderRejected {
                    status,
                    retryable: retryable && !context_overflow,
                    retry_after,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            AnthropicError::ProviderResponseFailed {
                ref code,
                ref message,
            } => {
                let status = anthropic_error_status(code.as_deref());
                let retryable = is_retryable_http_status(status);
                let context_overflow =
                    is_anthropic_context_overflow(status, code.as_deref(), message);
                Self::ProviderRejected {
                    status,
                    retryable: retryable && !context_overflow,
                    retry_after: None,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            AnthropicError::ImageEncode(ref img_err) => match img_err {
                ImageEncodeError::MissingPayload { .. } => Self::NotFound(err.to_string()),
                ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::NotContentAddressed { .. }
                | ImageEncodeError::DigestMismatch(_) => Self::InvalidArgument(err.to_string()),
            },
            AnthropicError::Cancelled(msg) => Self::Cancelled(msg),
            AnthropicError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            AnthropicError::MalformedNativeCorrelation { .. }
            | AnthropicError::IdOverflow(_)
            | AnthropicError::MalformedResponse(_)
            | AnthropicError::ReplayIntegrityError(_)
            | AnthropicError::UnresolvedContribution(_)
            | AnthropicError::Json(_)
            | AnthropicError::ThinkingLoopDetected { .. } => Self::Internal(err.to_string()),
        }
    }
}

/// Map Anthropic error payload types to their HTTP-equivalent status.
///
/// This is shared by buffered/SSE conversion and retry classification so stream errors cannot
/// drift from ordinary HTTP status behavior.
pub(crate) fn anthropic_error_status(code: Option<&str>) -> u16 {
    match code {
        Some("billing_error") => 402,
        Some("authentication_error") => 401,
        Some("permission_error") => 403,
        Some("not_found_error") => 404,
        Some("request_too_large") => 413,
        Some("rate_limit_error") => 429,
        Some("api_error") => 500,
        Some("timeout_error") => 504,
        Some("overloaded_error") => 529,
        _ => 400,
    }
}

/// Detect Anthropic context-window overflow rejections without misclassifying rate-limit messages.
pub(crate) fn is_anthropic_context_overflow(
    status: u16,
    code: Option<&str>,
    message: &str,
) -> bool {
    if status == 429 || code == Some("rate_limit_error") {
        return false;
    }
    if !matches!(status, 400 | 413)
        && !matches!(code, Some("invalid_request_error" | "request_too_large"))
    {
        return false;
    }
    let lower = message.to_ascii_lowercase();
    if lower.contains("per min") || lower.contains("per minute") || lower.contains("rate limit") {
        return false;
    }
    lower.contains("prompt is too long")
        || lower.contains("input is too long")
        || lower.contains("exceeds context")
        || lower.contains("exceed the model's maximum context")
        || lower.contains("maximum context length")
        || lower.contains("context_length_exceeded")
        || lower.contains("context window")
}
