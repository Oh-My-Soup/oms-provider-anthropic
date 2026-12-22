//! Blocks of an assistant message, in the order in which the model wrote them.

use oms_contracts::{ContentDigest, ToolCallSpec};
use serde_json::{Value, json};

use crate::{
    cache::EncodedWireBlock,
    error::AnthropicError,
    replay::{AnthropicReplyBlock, VerbatimSignedBlock},
};

/// `reason` of the content block that stands for a redacted thinking block in the history.
pub(crate) const REDACTED_THINKING_REASON: &str = "anthropic_redacted_thinking";

/// Signed blocks of a reply and what they were made with.
#[derive(Debug)]
pub(super) struct SignedReply {
    /// Digest of the request that the reply answered.
    pub(super) prefix_digest: ContentDigest,
    pub(super) blocks: Vec<VerbatimSignedBlock>,
    pub(super) layout: Vec<AnthropicReplyBlock>,
}

pub(crate) fn text_block(text: &str) -> Value {
    json!({ "type": "text", "text": text })
}

pub(crate) fn tool_use_block(native_id: &str, spec: &ToolCallSpec) -> Value {
    json!({
        "type": "tool_use",
        "id": native_id,
        "name": spec.tool_name,
        "input": spec.arguments_json,
    })
}

/// Layout entry of a block that is rebuilt from the history.
pub(crate) fn content_layout(block: &Value) -> Result<AnthropicReplyBlock, AnthropicError> {
    Ok(AnthropicReplyBlock::Content {
        digest: block_digest(block)?,
    })
}

/// Put the signed blocks of a reply back between its other blocks.
///
/// A signed block is only valid after exactly the content it was made with. From the first
/// difference on, in the request before the reply or in the reply itself, the signed blocks are
/// left out.
pub(super) fn restore_reply_order(
    content: Vec<Value>,
    signed: Option<&SignedReply>,
    prefix_digest: &ContentDigest,
) -> Result<Vec<EncodedWireBlock>, AnthropicError> {
    let mut blocks = Vec::with_capacity(content.len());
    let mut content = content.into_iter();
    if let Some(reply) = signed.filter(|reply| reply.prefix_digest == *prefix_digest) {
        let mut signed_blocks = reply.blocks.iter();
        for entry in &reply.layout {
            match entry {
                AnthropicReplyBlock::Signed => {
                    let Some(block) = signed_blocks.next() else {
                        break;
                    };
                    blocks.push(EncodedWireBlock::VerbatimNonCacheable(
                        block.raw_block_json.clone(),
                    ));
                }
                AnthropicReplyBlock::Content { digest } => {
                    let Some(block) = content.next() else {
                        break;
                    };
                    let is_unchanged = block_digest(&block)? == *digest;
                    blocks.push(EncodedWireBlock::CacheableJson(block));
                    if !is_unchanged {
                        break;
                    }
                }
                AnthropicReplyBlock::Omitted => break,
            }
        }
    }
    blocks.extend(content.map(EncodedWireBlock::CacheableJson));
    Ok(blocks)
}

fn block_digest(block: &Value) -> Result<ContentDigest, AnthropicError> {
    let bytes =
        serde_json::to_vec(block).map_err(|error| AnthropicError::Json(error.to_string()))?;
    Ok(ContentDigest::sha256_of(&bytes))
}
