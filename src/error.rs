//! Error definitions for `oms-provider-anthropic` (RFC-0001 §4.4 Slot 1, B4, R19).

use std::fmt;

use oms_contracts::{ContractError, LogicalCallId};
use oms_provider_support::{
    ErrorCodeField, ImageEncodeError, JsonErrorFormat, LogicalCallIdsExhausted,
    ReplayDigestMismatch, ThinkingLoopDetection, ThinkingLoopKind, UnresolvedContribution,
    WireCallIdConflict,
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

    /// HTTP credential broker returned a non-2xx status code.
    #[error("Anthropic Messages HTTP error {status} (code={provider_code:?}): {body_excerpt}")]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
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

impl From<AnthropicError> for SdkError {
    fn from(err: AnthropicError) -> Self {
        match err {
            AnthropicError::Broker(sdk_err) => sdk_err,
            AnthropicError::Contract(contract_err) => Self::Contract(contract_err),
            AnthropicError::InvalidConfig(msg) => Self::InvalidArgument(msg),
            AnthropicError::ImageEncode(ref img_err) => match img_err {
                ImageEncodeError::MissingPayload { .. } => Self::NotFound(err.to_string()),
                ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::DigestMismatch(_) => Self::InvalidArgument(err.to_string()),
            },
            AnthropicError::Cancelled(msg) => Self::Cancelled(msg),
            AnthropicError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            other => Self::Internal(other.to_string()),
        }
    }
}
