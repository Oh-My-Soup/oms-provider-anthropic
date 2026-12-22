//! Digest of everything that a request sends before a reply.

use oms_contracts::ContentDigest;
use serde::Serialize;
use serde_json::Value;

use crate::{
    cache::{EncodedWireBlock, EncodedWireMessage},
    error::AnthropicError,
};

/// Running digest of `system`, `tools` and the messages.
///
/// The API ties a thinking block to exactly this content. Cache breakpoints do not count, so the
/// digest is taken before they are set. Each message is hashed once, on top of the digest before
/// it.
#[derive(Debug)]
pub(super) struct PrefixDigest {
    digest: ContentDigest,
    message_count: usize,
    buffer: Vec<u8>,
}

/// State to go back to when a message that was already hashed can still grow.
#[derive(Debug)]
pub(super) struct PrefixCheckpoint {
    digest: ContentDigest,
    message_count: usize,
}

impl PrefixDigest {
    pub(super) fn new(system: &[Value], tools: &[Value]) -> Result<Self, AnthropicError> {
        let mut buffer = Vec::new();
        write_json(&mut buffer, &(system, tools))?;
        Ok(Self {
            digest: ContentDigest::sha256_of(&buffer),
            message_count: 0,
            buffer,
        })
    }

    /// Add the messages after the ones that were added before, and return the digest.
    pub(super) fn add_messages(
        &mut self,
        messages: &[EncodedWireMessage],
    ) -> Result<&ContentDigest, AnthropicError> {
        for message in messages.iter().skip(self.message_count) {
            self.buffer.clear();
            self.buffer
                .extend_from_slice(self.digest.as_hex().as_bytes());
            self.buffer.extend_from_slice(message.role.as_bytes());
            for block in &message.content {
                match block {
                    EncodedWireBlock::CacheableJson(value) => {
                        write_json(&mut self.buffer, value)?;
                    }
                    EncodedWireBlock::VerbatimNonCacheable(raw) => {
                        self.buffer.extend_from_slice(raw.as_raw_str().as_bytes());
                    }
                }
                self.buffer.push(b'\n');
            }
            self.digest = ContentDigest::sha256_of(&self.buffer);
        }
        self.message_count = messages.len();
        Ok(&self.digest)
    }

    pub(super) fn checkpoint(&self) -> PrefixCheckpoint {
        PrefixCheckpoint {
            digest: self.digest.clone(),
            message_count: self.message_count,
        }
    }

    pub(super) fn restore(&mut self, checkpoint: PrefixCheckpoint) {
        self.digest = checkpoint.digest;
        self.message_count = checkpoint.message_count;
    }
}

fn write_json(buffer: &mut Vec<u8>, value: &impl Serialize) -> Result<(), AnthropicError> {
    serde_json::to_writer(buffer, value).map_err(|error| AnthropicError::Json(error.to_string()))
}
