//! Newest-first inline `ImageRef` resolution, per-image / per-request byte and count limits
//! (`CS-37`), and graceful text-placeholder fallback for `oms-provider-anthropic`.

use std::collections::HashMap;

use oms_contracts::{
    BlobRef, BlobVerificationError, ContentBlock, MessageRole, ProviderRequestPlan, ToolOutcome,
};
use oms_provider_support::{
    EncodedImageBlock, ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver,
    ReplayDigestMismatch, validate_image_media_type,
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

/// Maximum total Anthropic Messages HTTP request size (128 MB).
pub const ANTHROPIC_MAX_REQUEST_BYTES: usize = 128_000_000;

/// Fixed space reserved for serialized text, tools, JSON structure, and image metadata.
pub const ANTHROPIC_REQUEST_NON_IMAGE_HEADROOM_BYTES: usize = 8_000_000;

/// Maximum aggregate base64 image payload budget across one request after reserving non-image
/// headroom so inline images cannot consume Anthropic's entire 128 MB request limit (`CS-37`).
pub const ANTHROPIC_MAX_REQUEST_IMAGE_BASE64_BYTES: usize =
    ANTHROPIC_MAX_REQUEST_BYTES - ANTHROPIC_REQUEST_NON_IMAGE_HEADROOM_BYTES;

/// Image-count eviction bucket. When a request exceeds its image cap, old images are replaced in
/// groups of ten so consecutive tool-loop requests retain a stable cacheable prefix.
const IMAGE_EVICTION_BATCH: usize = 10;

/// Maximum image side accepted by Anthropic for requests containing at most 20 images.
const MAX_IMAGE_SIDE: u32 = 8_000;

/// Maximum image side accepted by Anthropic for requests containing more than 20 images.
const MAX_IMAGE_SIDE_MANY: u32 = 3_000;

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

/// Resolve inline images newest-first within batched count eviction and the aggregate image byte
/// budget. Missing, malformed, over-dimension, oversized, unsupported-MIME,
/// non-content-addressed, or over-budget images are omitted so forward encoding emits explicit
/// placeholders rather than wedging the session. SHA-256 digest mismatches still fail closed.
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

    let candidates = collect_image_candidates(plan, msg_start_idx);
    let keep_count = batched_keep_count(candidates.len(), max_request_images);
    let max_side = if candidates.len() > 20 {
        MAX_IMAGE_SIDE_MANY
    } else {
        MAX_IMAGE_SIDE
    };
    let mut total_base64_bytes = 0usize;

    for candidate in candidates.into_iter().take(keep_count) {
        let remaining_base64 =
            ANTHROPIC_MAX_REQUEST_IMAGE_BASE64_BYTES.saturating_sub(total_base64_bytes);
        let remaining_raw = (remaining_base64 / 4).saturating_mul(3);
        let max_raw_bytes = ANTHROPIC_MAX_IMAGE_RAW_BYTES.min(remaining_raw);
        if max_raw_bytes == 0 {
            break;
        }

        match resolve_image(
            candidate.blob_ref,
            candidate.media_type,
            resolver,
            max_raw_bytes,
            max_side,
        ) {
            Ok(Some(encoded)) => {
                total_base64_bytes = total_base64_bytes.saturating_add(encoded.base64_data().len());
                table
                    .blocks
                    .insert(candidate.key, encoded.to_anthropic_image_block());
            }
            Err(ImageEncodeError::DigestMismatch(mismatch)) => {
                return Err(AnthropicError::ImageEncode(
                    ImageEncodeError::DigestMismatch(mismatch),
                ));
            }
            Ok(None)
            | Err(
                ImageEncodeError::MissingPayload { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::NotContentAddressed { .. },
            ) => {}
        }
    }

    Ok(table)
}

#[derive(Clone, Copy)]
struct ImageCandidate<'a> {
    key: ImageSlotKey,
    blob_ref: &'a BlobRef,
    media_type: &'a str,
}

fn collect_image_candidates(
    plan: &ProviderRequestPlan,
    msg_start_idx: usize,
) -> Vec<ImageCandidate<'_>> {
    let mut candidates = Vec::new();
    for (msg_idx, message) in plan.messages.iter().enumerate().skip(msg_start_idx).rev() {
        for (block_idx, block) in message.content.iter().enumerate().rev() {
            match block {
                ContentBlock::ImageRef {
                    blob_ref,
                    media_type,
                } if matches!(
                    message.role,
                    MessageRole::System | MessageRole::Developer | MessageRole::User
                ) =>
                {
                    candidates.push(ImageCandidate {
                        key: ImageSlotKey {
                            message: msg_idx,
                            block: block_idx,
                            sub_block: None,
                        },
                        blob_ref,
                        media_type,
                    });
                }
                ContentBlock::ToolResult(result) if message.role != MessageRole::Assistant => {
                    if let ToolOutcome::Completed { output } = &result.outcome {
                        if !output.is_error {
                            for (sub_idx, sub_block) in
                                output.content_blocks.iter().enumerate().rev()
                            {
                                match sub_block {
                                    ContentBlock::ImageRef {
                                        blob_ref,
                                        media_type,
                                    } => candidates.push(ImageCandidate {
                                        key: ImageSlotKey {
                                            message: msg_idx,
                                            block: block_idx,
                                            sub_block: Some(sub_idx),
                                        },
                                        blob_ref,
                                        media_type,
                                    }),
                                    ContentBlock::Text { .. }
                                    | ContentBlock::Reasoning { .. }
                                    | ContentBlock::ToolCall(_)
                                    | ContentBlock::ToolResult(_)
                                    | ContentBlock::ArtifactRef { .. }
                                    | ContentBlock::Redacted { .. } => {}
                                }
                            }
                        }
                    }
                }
                ContentBlock::Text { .. }
                | ContentBlock::Reasoning { .. }
                | ContentBlock::ToolCall(_)
                | ContentBlock::ToolResult(_)
                | ContentBlock::ImageRef { .. }
                | ContentBlock::ArtifactRef { .. }
                | ContentBlock::Redacted { .. } => {}
            }
        }
    }
    candidates
}

const fn batched_keep_count(candidate_count: usize, max_request_images: usize) -> usize {
    let excess = candidate_count.saturating_sub(max_request_images);
    if excess == 0 {
        return candidate_count;
    }
    let eviction_count = excess.saturating_add(IMAGE_EVICTION_BATCH - 1) / IMAGE_EVICTION_BATCH
        * IMAGE_EVICTION_BATCH;
    candidate_count.saturating_sub(eviction_count)
}

fn resolve_image(
    blob_ref: &BlobRef,
    media_type: &str,
    resolver: &dyn ImagePayloadResolver,
    max_raw_bytes: usize,
    max_side: u32,
) -> Result<Option<EncodedImageBlock>, ImageEncodeError> {
    let parsed_mime = validate_image_media_type(media_type)?;
    let bytes =
        match resolver.resolve_image_bytes(blob_ref, parsed_mime.as_mime_str(), max_raw_bytes) {
            ImagePayloadLookup::Found(bytes) => bytes,
            ImagePayloadLookup::Missing => {
                return Err(ImageEncodeError::MissingPayload {
                    blob_ref: blob_ref.clone(),
                });
            }
            ImagePayloadLookup::TooLarge { byte_len } => {
                return Err(ImageEncodeError::PayloadTooLarge {
                    byte_len,
                    max_bytes: max_raw_bytes,
                });
            }
        };
    if bytes.is_empty() {
        return Err(ImageEncodeError::EmptyPayload {
            blob_ref: Some(blob_ref.clone()),
        });
    }
    if bytes.len() > max_raw_bytes {
        return Err(ImageEncodeError::PayloadTooLarge {
            byte_len: bytes.len(),
            max_bytes: max_raw_bytes,
        });
    }
    blob_ref
        .verify_sha256_bytes(&bytes)
        .map_err(|error| match error {
            BlobVerificationError::NotContentAddressed { blob_ref } => {
                ImageEncodeError::NotContentAddressed { blob_ref }
            }
            BlobVerificationError::Mismatch(mismatch) => {
                ImageEncodeError::DigestMismatch(ReplayDigestMismatch::from(mismatch))
            }
        })?;
    let Some((width, height)) = image_dimensions(&bytes, parsed_mime.as_mime_str()) else {
        return Ok(None);
    };
    if width == 0 || height == 0 || width > max_side || height > max_side {
        return Ok(None);
    }
    EncodedImageBlock::from_bytes_with_limit(parsed_mime.as_mime_str(), &bytes, max_raw_bytes, None)
        .map(Some)
}

fn image_dimensions(bytes: &[u8], media_type: &str) -> Option<(u32, u32)> {
    match media_type {
        "image/png"
            if bytes.get(..8)? == b"\x89PNG\r\n\x1a\n"
                && bytes.get(8..12)? == 13u32.to_be_bytes()
                && bytes.get(12..16)? == b"IHDR"
                && bytes.len() >= 33
                && valid_png_ihdr(bytes) =>
        {
            Some((
                u32::from_be_bytes(bytes.get(16..20)?.try_into().ok()?),
                u32::from_be_bytes(bytes.get(20..24)?.try_into().ok()?),
            ))
        }
        "image/gif"
            if bytes.len() >= 13
                && bytes
                    .get(..6)
                    .is_some_and(|header| header == b"GIF87a" || header == b"GIF89a") =>
        {
            Some((
                u32::from(u16::from_le_bytes(bytes.get(6..8)?.try_into().ok()?)),
                u32::from(u16::from_le_bytes(bytes.get(8..10)?.try_into().ok()?)),
            ))
        }
        "image/jpeg" => jpeg_dimensions(bytes),
        "image/webp" => webp_dimensions(bytes),
        _ => None,
    }
}

fn valid_png_ihdr(bytes: &[u8]) -> bool {
    let Some(&[bit_depth, color_type, compression, filter, interlace]) = bytes.get(24..29) else {
        return false;
    };
    let valid_depth = match color_type {
        0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
        2 | 4 | 6 => matches!(bit_depth, 8 | 16),
        3 => matches!(bit_depth, 1 | 2 | 4 | 8),
        _ => false,
    };
    valid_depth && compression == 0 && filter == 0 && interlace <= 1
}

fn jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.get(..2)? != b"\xff\xd8" {
        return None;
    }
    let mut offset = 2usize;
    while offset < bytes.len() {
        if bytes.get(offset) != Some(&0xff) {
            return None;
        }
        while bytes.get(offset) == Some(&0xff) {
            offset = offset.checked_add(1)?;
        }
        let marker = *bytes.get(offset)?;
        offset = offset.checked_add(1)?;
        match marker {
            0x00 | 0x01 | 0xd0..=0xd8 => continue,
            0xd9 | 0xda => return None,
            _ => {}
        }

        let segment_len = usize::from(u16::from_be_bytes(
            bytes.get(offset..offset.checked_add(2)?)?.try_into().ok()?,
        ));
        if segment_len < 2 {
            return None;
        }
        let segment_end = offset.checked_add(segment_len)?;
        if segment_end > bytes.len() {
            return None;
        }
        if matches!(
            marker,
            0xc0 | 0xc1
                | 0xc2
                | 0xc3
                | 0xc5
                | 0xc6
                | 0xc7
                | 0xc9
                | 0xca
                | 0xcb
                | 0xcd
                | 0xce
                | 0xcf
        ) {
            if segment_len < 8 {
                return None;
            }
            let component_count = usize::from(*bytes.get(offset.checked_add(7)?)?);
            if component_count == 0
                || segment_len != 8usize.checked_add(component_count.checked_mul(3)?)?
            {
                return None;
            }
            let height = u32::from(u16::from_be_bytes(
                bytes
                    .get(offset.checked_add(3)?..offset.checked_add(5)?)?
                    .try_into()
                    .ok()?,
            ));
            let width = u32::from(u16::from_be_bytes(
                bytes
                    .get(offset.checked_add(5)?..offset.checked_add(7)?)?
                    .try_into()
                    .ok()?,
            ));
            return Some((width, height));
        }
        offset = segment_end;
    }
    None
}

fn webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.get(..4)? != b"RIFF" || bytes.get(8..12)? != b"WEBP" {
        return None;
    }
    let riff_size = usize::try_from(u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?)).ok()?;
    let riff_end = riff_size.checked_add(8)?;
    if riff_end > bytes.len() || riff_end < 20 {
        return None;
    }
    let chunk_len =
        usize::try_from(u32::from_le_bytes(bytes.get(16..20)?.try_into().ok()?)).ok()?;
    let chunk_end = 20usize.checked_add(chunk_len)?;
    if chunk_end > riff_end {
        return None;
    }

    match bytes.get(12..16)? {
        b"VP8X" if chunk_len >= 10 => {
            let flags = *bytes.get(20)?;
            if flags & 0xc1 != 0 || bytes.get(21..24)? != b"\0\0\0" {
                return None;
            }
            Some((
                1 + read_u24_le(bytes.get(24..27)?)?,
                1 + read_u24_le(bytes.get(27..30)?)?,
            ))
        }
        b"VP8 "
            if chunk_len >= 10
                && bytes.get(20).is_some_and(|frame_tag| frame_tag & 1 == 0)
                && bytes.get(23..26)? == b"\x9d\x01\x2a" =>
        {
            Some((
                u32::from(u16::from_le_bytes(bytes.get(26..28)?.try_into().ok()?) & 0x3fff),
                u32::from(u16::from_le_bytes(bytes.get(28..30)?.try_into().ok()?) & 0x3fff),
            ))
        }
        b"VP8L"
            if chunk_len >= 5
                && bytes.get(20) == Some(&0x2f)
                && bytes.get(24).is_some_and(|packed| packed & 0xe0 == 0) =>
        {
            let b1 = u32::from(*bytes.get(21)?);
            let b2 = u32::from(*bytes.get(22)?);
            let b3 = u32::from(*bytes.get(23)?);
            let b4 = u32::from(*bytes.get(24)?);
            Some((
                1 + b1 + ((b2 & 0x3f) << 8),
                1 + (b2 >> 6) + (b3 << 2) + ((b4 & 0x0f) << 10),
            ))
        }
        _ => None,
    }
}

fn read_u24_le(bytes: &[u8]) -> Option<u32> {
    Some(
        u32::from(*bytes.first()?)
            | (u32::from(*bytes.get(1)?) << 8)
            | (u32::from(*bytes.get(2)?) << 16),
    )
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
#[cfg(test)]
mod tests {
    use super::image_dimensions;

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
        bytes
    }

    fn webp(chunk_type: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let riff_size = u32::try_from(12 + payload.len()).unwrap_or(u32::MAX);
        let chunk_size = u32::try_from(payload.len()).unwrap_or(u32::MAX);
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&riff_size.to_le_bytes());
        bytes.extend_from_slice(b"WEBP");
        bytes.extend_from_slice(&chunk_type);
        bytes.extend_from_slice(&chunk_size.to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    #[test]
    fn parses_png_dimensions() {
        assert_eq!(
            image_dimensions(&png(640, 480), "image/png"),
            Some((640, 480))
        );
        assert_eq!(image_dimensions(&png(640, 480), "image/jpeg"), None);
        assert_eq!(
            image_dimensions(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR", "image/png"),
            None
        );
    }

    #[test]
    fn parses_jpeg_dimensions_and_rejects_bad_marker_sequences() {
        let jpeg = b"\xff\xd8\xff\xd0\xff\x00\xff\xff\xc0\0\x0b\x08\x01\xe0\x02\x80\x01\x01\x11\0";
        assert_eq!(image_dimensions(jpeg, "image/jpeg"), Some((640, 480)));
        assert_eq!(
            image_dimensions(
                b"\xff\xd8\xc0\0\x0b\x08\x01\xe0\x02\x80\x01\x01\x11\0",
                "image/jpeg"
            ),
            None
        );
        assert_eq!(
            image_dimensions(b"\xff\xd8\xff\xc0\0\x06\x08\x01\xe0\x02", "image/jpeg"),
            None
        );
        assert_eq!(
            image_dimensions(
                b"\xff\xd8\xff\xd9\xff\xc0\0\x0b\x08\x01\xe0\x02\x80\x01\x01\x11\0",
                "image/jpeg"
            ),
            None
        );
        assert_eq!(
            image_dimensions(
                b"\xff\xd8\xff\xda\0\x02\xff\xc0\0\x0b\x08\x01\xe0\x02\x80\x01\x01\x11\0",
                "image/jpeg"
            ),
            None
        );
    }

    #[test]
    fn parses_gif_dimensions() {
        assert_eq!(
            image_dimensions(b"GIF89a\x80\x02\xe0\x01\x80\0\0", "image/gif"),
            Some((640, 480))
        );
        assert_eq!(
            image_dimensions(b"GIF89a\x80\x02\xe0\x01", "image/gif"),
            None
        );
    }

    #[test]
    fn parses_vp8_keyframe_dimensions() {
        let keyframe = webp(*b"VP8 ", b"\x00\0\0\x9d\x01\x2a\x80\x02\xe0\x01");
        assert_eq!(image_dimensions(&keyframe, "image/webp"), Some((640, 480)));
        let interframe = webp(*b"VP8 ", b"\x01\0\0\x9d\x01\x2a\x80\x02\xe0\x01");
        assert_eq!(image_dimensions(&interframe, "image/webp"), None);
    }

    #[test]
    fn parses_vp8l_dimensions() {
        let lossless = webp(*b"VP8L", b"\x2f\x2b\xc1\x31\0");
        assert_eq!(image_dimensions(&lossless, "image/webp"), Some((300, 200)));
        let invalid_version = webp(*b"VP8L", b"\x2f\x2b\xc1\x31\x20");
        assert_eq!(image_dimensions(&invalid_version, "image/webp"), None);
    }

    #[test]
    fn parses_vp8x_dimensions() {
        let extended = webp(*b"VP8X", b"\0\0\0\0\x7f\x02\0\xdf\x01\0");
        assert_eq!(image_dimensions(&extended, "image/webp"), Some((640, 480)));
        let reserved_flag = webp(*b"VP8X", b"\x01\0\0\0\x7f\x02\0\xdf\x01\0");
        assert_eq!(image_dimensions(&reserved_flag, "image/webp"), None);
    }
}
