//! Newest-first inline `ImageRef` resolution, per-image / per-request byte and count limits
//! (`CS-37`), and graceful text-placeholder fallback for `oms-provider-anthropic`.

use std::collections::HashMap;

use oms_contracts::{BlobRef, ContentBlock, MessageRole, ProviderRequestPlan, ToolOutcome};
use oms_provider_support::{
    ImageEncodeError, ImagePayloadResolver, resolve_and_encode_image_ref_with_limit,
};
use serde_json::Value;

use super::reply::text_block;
use crate::error::AnthropicError;

/// Maximum base64-encoded size Anthropic accepts for a single inline image (10 MB).
pub const ANTHROPIC_MAX_IMAGE_BASE64_BYTES: usize = 10_000_000;

/// Maximum raw byte length for a single inline image whose base64 encoding fits within
/// [`ANTHROPIC_MAX_IMAGE_BASE64_BYTES`] (7.5 MB raw -> 10 MB base64).
pub const ANTHROPIC_MAX_IMAGE_RAW_BYTES: usize = (ANTHROPIC_MAX_IMAGE_BASE64_BYTES / 4) * 3;

/// Maximum number of inline images permitted in a single Anthropic Messages request for
/// 200k-context models (`CS-37`).
pub const ANTHROPIC_MAX_REQUEST_IMAGES: usize = 100;

/// Maximum number of inline images permitted in a single Anthropic Messages request for
/// 1M-context models (`CS-37`).
pub const ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT: usize = 600;

/// Maximum aggregate base64 image payload budget across a single Anthropic Messages request
/// (128 MB, `CS-37`).
pub const ANTHROPIC_MAX_REQUEST_IMAGE_BASE64_BYTES: usize = 128_000_000;

/// Stable position key identifying a [`ContentBlock::ImageRef`] inside a [`ProviderRequestPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ImageSlotKey {
    pub(crate) message: usize,
    pub(crate) block: usize,
    pub(crate) sub_block: Option<usize>,
}

/// Pre-resolved native image blocks keyed by [`ImageSlotKey`], chosen newest-first within
/// per-image, per-request count, and per-request aggregate base64 byte caps (`CS-37`).
#[derive(Debug, Default)]
pub(crate) struct ResolvedImageTable {
    blocks: HashMap<ImageSlotKey, Value>,
}

impl ResolvedImageTable {
    pub(crate) fn take(&mut self, key: ImageSlotKey) -> Option<Value> {
        self.blocks.remove(&key)
    }

    pub(crate) fn contains(&self, key: ImageSlotKey) -> bool {
        self.blocks.contains_key(&key)
    }
}

pub(crate) fn image_placeholder_text(blob_ref: &BlobRef, media_type: &str) -> String {
    format!("[image_ref: {media_type} {blob_ref}]")
}

/// Resolve inline images newest-first within `max_request_images` and
/// [`ANTHROPIC_MAX_REQUEST_IMAGE_BASE64_BYTES`], stopping before loading older images once the
/// count cap is reached (`CS-37`).
///
/// Missing, empty, oversized, unsupported-MIME, non-content-addressed, or over-budget images are
/// omitted from the returned table so forward encoding emits explicit text placeholders rather
/// than wedging the session. SHA-256 [`ImageEncodeError::DigestMismatch`] still fails closed.
pub(super) fn pre_resolve_newest_images(
    plan: &ProviderRequestPlan,
    msg_start_idx: usize,
    max_request_images: usize,
    image_resolver: Option<&dyn ImagePayloadResolver>,
) -> Result<ResolvedImageTable, AnthropicError> {
    let mut table = ResolvedImageTable::default();
    let Some(resolver) = image_resolver else {
        return Ok(table);
    };

    let mut image_count = 0usize;
    let mut total_base64_bytes = 0usize;

    let mut try_resolve_slot =
        |key: ImageSlotKey, blob_ref: &BlobRef, media_type: &str| -> Result<bool, AnthropicError> {
            if image_count >= max_request_images {
                return Ok(false);
            }
            let remaining_base64 =
                ANTHROPIC_MAX_REQUEST_IMAGE_BASE64_BYTES.saturating_sub(total_base64_bytes);
            let remaining_raw = (remaining_base64 / 4).saturating_mul(3);
            let max_raw_bytes = ANTHROPIC_MAX_IMAGE_RAW_BYTES.min(remaining_raw);
            if max_raw_bytes == 0 {
                return Ok(true);
            }
            match resolve_and_encode_image_ref_with_limit(
                blob_ref,
                media_type,
                resolver,
                max_raw_bytes,
                None,
            ) {
                Ok(encoded) => {
                    image_count = image_count.saturating_add(1);
                    total_base64_bytes =
                        total_base64_bytes.saturating_add(encoded.base64_data().len());
                    table.blocks.insert(key, encoded.to_anthropic_image_block());
                    Ok(true)
                }
                Err(ImageEncodeError::DigestMismatch(mismatch)) => Err(
                    AnthropicError::ImageEncode(ImageEncodeError::DigestMismatch(mismatch)),
                ),
                Err(
                    ImageEncodeError::MissingPayload { .. }
                    | ImageEncodeError::EmptyPayload { .. }
                    | ImageEncodeError::PayloadTooLarge { .. }
                    | ImageEncodeError::UnsupportedMediaType { .. }
                    | ImageEncodeError::NotContentAddressed { .. },
                ) => Ok(true),
            }
        };

    'messages: for msg_idx in (msg_start_idx..plan.messages.len()).rev() {
        let Some(msg) = plan.messages.get(msg_idx) else {
            continue;
        };
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                for (block_idx, block) in msg.content.iter().enumerate().rev() {
                    match block {
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            let key = ImageSlotKey {
                                message: msg_idx,
                                block: block_idx,
                                sub_block: None,
                            };
                            if !try_resolve_slot(key, blob_ref, media_type)? {
                                break 'messages;
                            }
                        }
                        ContentBlock::ToolResult(res) => {
                            if let ToolOutcome::Completed { output } = &res.outcome {
                                if !output.is_error {
                                    for (sub_idx, sub) in
                                        output.content_blocks.iter().enumerate().rev()
                                    {
                                        if let ContentBlock::ImageRef {
                                            blob_ref,
                                            media_type,
                                        } = sub
                                        {
                                            let key = ImageSlotKey {
                                                message: msg_idx,
                                                block: block_idx,
                                                sub_block: Some(sub_idx),
                                            };
                                            if !try_resolve_slot(key, blob_ref, media_type)? {
                                                break 'messages;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            MessageRole::Tool => {
                for (block_idx, block) in msg.content.iter().enumerate().rev() {
                    if let ContentBlock::ToolResult(res) = block {
                        if let ToolOutcome::Completed { output } = &res.outcome {
                            if !output.is_error {
                                for (sub_idx, sub) in output.content_blocks.iter().enumerate().rev()
                                {
                                    if let ContentBlock::ImageRef {
                                        blob_ref,
                                        media_type,
                                    } = sub
                                    {
                                        let key = ImageSlotKey {
                                            message: msg_idx,
                                            block: block_idx,
                                            sub_block: Some(sub_idx),
                                        };
                                        if !try_resolve_slot(key, blob_ref, media_type)? {
                                            break 'messages;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            MessageRole::Assistant => {}
        }
    }

    Ok(table)
}

pub(crate) fn encode_image_slot(
    key: ImageSlotKey,
    blob_ref: &BlobRef,
    media_type: &str,
    resolved_images: &mut ResolvedImageTable,
) -> Value {
    resolved_images
        .take(key)
        .unwrap_or_else(|| text_block(&image_placeholder_text(blob_ref, media_type)))
}
