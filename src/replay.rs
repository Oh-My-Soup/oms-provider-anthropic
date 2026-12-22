//! Immutable verbatim replay payload storage and typed envelopes for
//! signed thinking, redacted thinking, and signed native compaction blocks
//! (RFC-0001 §4.4 Slot 1, R9).
//!
//! Signed wire blocks are stored and re-emitted via [`VerbatimJson`] (wrapping
//! [`serde_json::value::RawValue`]) so cryptographic signatures and verbatim
//! `tool_changes` bytes are NEVER reformatted, key-reordered, or pretty-printed.

use std::{collections::BTreeMap, fmt, sync::RwLock};

use oms_contracts::{
    BlobRef, ContentDigest, ExecutionOwner, LogicalCallId, ProviderCallId, TurnId,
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

/// Content-addressed blob store used to persist and resolve immutable
/// [`oms_contracts::ReplayAttachment`] payloads referenced by [`BlobRef`].
pub trait ReplayPayloadStore: Send + Sync {
    /// Persist immutable raw payload bytes under `blob_ref`.
    fn store_bytes(&self, blob_ref: BlobRef, bytes: Vec<u8>);

    /// Load immutable raw payload bytes for `blob_ref`, if present.
    fn load_bytes(&self, blob_ref: &BlobRef) -> Option<Vec<u8>>;
}

/// Thread-safe in-memory [`ReplayPayloadStore`] keyed by content-addressed [`BlobRef`].
#[derive(Debug, Default)]
pub struct InMemoryReplayPayloadStore {
    blobs: RwLock<BTreeMap<BlobRef, Vec<u8>>>,
}

impl InMemoryReplayPayloadStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.blobs.read().map_or(0, |blobs| blobs.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn contains(&self, blob_ref: &BlobRef) -> bool {
        self.blobs
            .read()
            .is_ok_and(|blobs| blobs.contains_key(blob_ref))
    }
}

impl ReplayPayloadStore for InMemoryReplayPayloadStore {
    fn store_bytes(&self, blob_ref: BlobRef, bytes: Vec<u8>) {
        if let Ok(mut guard) = self.blobs.write() {
            guard.insert(blob_ref, bytes);
        }
    }

    fn load_bytes(&self, blob_ref: &BlobRef) -> Option<Vec<u8>> {
        self.blobs
            .read()
            .ok()
            .and_then(|blobs| blobs.get(blob_ref).cloned())
    }
}

/// Content-address raw payload bytes with SHA-256 (`blob:sha256:<hex>`) and persist them
/// in `store` (if provided).
pub fn store_verified_payload(
    store: Option<&dyn ReplayPayloadStore>,
    bytes: Vec<u8>,
) -> Result<BlobRef, AnthropicError> {
    let digest = ContentDigest::sha256_of(&bytes);
    let blob_ref = BlobRef::new(format!("blob:sha256:{}", digest.as_hex()))?;
    if let Some(payload_store) = store {
        payload_store.store_bytes(blob_ref.clone(), bytes);
    }
    Ok(blob_ref)
}

/// Load raw payload bytes from `store` and verify SHA-256 integrity whenever `blob_ref`
/// carries a `blob:sha256:<hex>` content digest.
pub fn load_verified_payload(
    store: &dyn ReplayPayloadStore,
    blob_ref: &BlobRef,
) -> Result<Option<Vec<u8>>, AnthropicError> {
    let Some(bytes) = store.load_bytes(blob_ref) else {
        return Ok(None);
    };
    if let Some(expected_hex) = blob_ref.as_str().strip_prefix("blob:sha256:") {
        let actual = ContentDigest::sha256_of(&bytes);
        if actual.as_hex() != expected_hex {
            return Err(AnthropicError::ReplayIntegrityError(format!(
                "digest mismatch for {blob_ref}: expected {expected_hex}, got {}",
                actual.as_hex()
            )));
        }
    }
    Ok(Some(bytes))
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
