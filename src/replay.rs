//! Immutable verbatim replay payload storage and typed envelopes for
//! signed thinking, redacted thinking, and signed native compaction blocks
//! (RFC-0001 §4.4 Slot 1, R9).
//!
//! Signed wire blocks are stored and re-emitted via [`VerbatimJson`] (wrapping
//! [`serde_json::value::RawValue`]) so cryptographic signatures and verbatim
//! `tool_changes` bytes are NEVER reformatted, key-reordered, or pretty-printed.

use std::fmt;

use oms_contracts::{ContentDigest, ExecutionOwner, LogicalCallId, ProviderCallId, TurnId};
pub use oms_provider_support::{
    InMemoryReplayPayloadStore, ReplayPayloadStore, load_verified_payload, store_verified_payload,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;

use crate::error::AnthropicError;

/// Immutable raw JSON value preserved byte-for-byte without parsing, reformatting,
/// key reordering, or pretty-printing.
#[derive(Clone)]
pub struct VerbatimJson(Box<RawValue>);

impl VerbatimJson {
    /// Wrap a syntactically valid raw JSON string without mutating a single byte.
    pub fn from_raw_json(raw: impl Into<String>) -> Result<Self, AnthropicError> {
        let raw_json = raw.into();
        let boxed = RawValue::from_string(raw_json).map_err(|error| {
            AnthropicError::Json(format!("invalid verbatim JSON block: {error}"))
        })?;
        Ok(Self(boxed))
    }

    /// Wrap an already-validated [`Box<RawValue>`].
    pub fn from_raw_value(raw: Box<RawValue>) -> Self {
        Self(raw)
    }

    /// Borrow the exact immutable UTF-8 JSON bytes as `&str`.
    pub fn as_raw_str(&self) -> &str {
        self.0.get()
    }

    /// Borrow the underlying [`RawValue`].
    pub fn as_raw_value(&self) -> &RawValue {
        &self.0
    }
}

impl fmt::Debug for VerbatimJson {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("VerbatimJson").field(&self.0.get()).finish()
    }
}

impl PartialEq for VerbatimJson {
    fn eq(&self, other: &Self) -> bool {
        self.0.get() == other.0.get()
    }
}

impl Eq for VerbatimJson {}

impl Serialize for VerbatimJson {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for VerbatimJson {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        Ok(Self(raw))
    }
}

/// Kind of immutable signed Anthropic assistant block preserved verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnthropicSignedBlockKind {
    /// `{"type":"thinking","thinking":"...","signature":"..."}` (even when `thinking` is empty!).
    Thinking,
    /// `{"type":"redacted_thinking","data":"..."}`.
    RedactedThinking,
}

/// Single verbatim signed block stored inside an [`AnthropicSignedBlocksPayload`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerbatimSignedBlock {
    /// Original 0-based content block index inside the Anthropic assistant turn.
    pub block_index: usize,
    /// Block kind (`thinking` vs `redacted_thinking`).
    pub kind: AnthropicSignedBlockKind,
    /// Exact immutable wire JSON block bytes, replayed without mutation.
    pub raw_block_json: VerbatimJson,
}

/// Durable payload for `ReplayMode::SignedBlock` attachments produced by `oms/provider-anthropic`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicSignedBlocksPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    #[serde(default)]
    pub covered_entries: Vec<u64>,
    pub blocks: Vec<VerbatimSignedBlock>,
    /// All blocks of the reply in wire order.
    #[serde(default)]
    pub layout: Vec<AnthropicReplyBlock>,
}

/// One block of a reply, in the layout of an [`AnthropicSignedBlocksPayload`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AnthropicReplyBlock {
    /// The next of the payload's `blocks`.
    Signed,
    /// The next text or tool call of the reply in the history, with the digest of its wire JSON.
    Content { digest: ContentDigest },
    /// A block that the history does not have. Signed blocks after it are no longer valid.
    Omitted,
}

/// Durable payload for `ReplayMode::NativeCompaction` attachments produced by `oms/provider-anthropic`.
///
/// Preserves the entire wire `compaction` block — including `content`, `signature`,
/// `encrypted_content`, and verbatim signed `tool_changes` — completely untouched.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicNativeCompactionPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    #[serde(default)]
    pub covered_entries: Vec<u64>,
    /// True when the wire `compaction` block carries a cryptographic `signature`.
    pub is_signed: bool,
    /// True when the wire `compaction` block carries legacy `encrypted_content`.
    pub is_legacy_encrypted: bool,
    /// Exact immutable wire JSON of the `compaction` block (including verbatim `tool_changes`).
    pub raw_compaction_block_json: VerbatimJson,
}

/// Correlation record persisted inside a durable `ReplayMode::CorrelationMetadata` attachment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicCallCorrelation {
    pub logical_call_id: LogicalCallId,
    pub provider_call_id: Option<ProviderCallId>,
    pub execution_owner: ExecutionOwner,
    pub tool_name: String,
}

/// Durable payload for `ReplayMode::CorrelationMetadata` attachments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicCorrelationPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    #[serde(default)]
    pub covered_entries: Vec<u64>,
    pub correlations: Vec<AnthropicCallCorrelation>,
}
