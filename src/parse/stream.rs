//! Parsing of a Messages SSE stream while it arrives.

use oms_contracts::{ProviderEvent, ProviderTurnResult};
use oms_provider_support::{
    MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, SseBodyError, SseDecoder, SseFrame, SseUtf8Error,
};
use tokio::sync::mpsc;

use super::{
    AttemptEventSink, ParseContext, PreparedTurn, StreamAccumulator,
    blocks::flush_active_text_block, finalize_turn, process_sse_frame,
};
use crate::{
    config::LogicalCallIdAllocator,
    error::AnthropicError,
    replay::ReplayPayloadStore,
    stream_filter::{AnthropicStreamFilterConfig, StreamFilterReport},
};

/// Parser for a stream that arrives in chunks of any size.
#[derive(Debug, Default)]
pub(crate) struct MessagesStreamParser {
    decoder: SseDecoder,
    acc: StreamAccumulator,
    done: bool,
}

impl MessagesStreamParser {
    /// Construct a parser with explicit [`AnthropicStreamFilterConfig`].
    pub(crate) fn with_filters(filter_config: AnthropicStreamFilterConfig) -> Self {
        Self {
            decoder: SseDecoder::default(),
            acc: StreamAccumulator::with_filters(filter_config),
            done: false,
        }
    }

    /// Parse the next bytes and emit delta events into `sink`. Returns `true` when the
    /// message is complete, and ignores everything after that.
    pub(crate) async fn push_chunk(
        &mut self,
        chunk: &[u8],
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        sink: &mut AttemptEventSink<'_>,
    ) -> Result<bool, AnthropicError> {
        self.decoder.push(chunk);
        while !self.done {
            let Some(frame) = self.decoder.next_frame().map_err(utf8_error)? else {
                break;
            };
            self.process_frame(&frame, ctx, id_alloc, sink).await?;
        }
        Ok(self.done)
    }

    /// Parse a last frame without an end, and finalize into a [`PreparedTurn`] without
    /// yet flushing deferred terminal events downstream.
    pub(crate) async fn finish(
        mut self,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        replay_store: Option<&dyn ReplayPayloadStore>,
        sink: &mut AttemptEventSink<'_>,
    ) -> Result<PreparedTurn, AnthropicError> {
        if !self.done {
            if let Some(frame) = self.decoder.finish().map_err(utf8_error)? {
                self.process_frame(&frame, ctx, id_alloc, sink).await?;
            }
        }
        if !self.acc.seen_any_event {
            return Err(AnthropicError::MalformedResponse(
                "Anthropic SSE stream contained zero response events".to_owned(),
            ));
        }
        if !self.done {
            return Err(AnthropicError::MalformedResponse(
                "Anthropic SSE stream ended before `message_stop`, so the reply is incomplete"
                    .to_owned(),
            ));
        }
        if !self.acc.is_isolated_refusal() {
            flush_active_text_block(&mut self.acc, sink).await?;
        }
        finalize_turn(self.acc, ctx, replay_store, sink)
    }

    async fn process_frame(
        &mut self,
        frame: &SseFrame<'_>,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        sink: &mut AttemptEventSink<'_>,
    ) -> Result<(), AnthropicError> {
        let length = frame.data.len();
        if length > MAX_SSE_LINE_BYTES {
            return Err(limit_error(SseBodyError::FrameTooLong { length }));
        }
        self.done = process_sse_frame(
            frame.event.as_deref(),
            &frame.data,
            &mut self.acc,
            ctx,
            id_alloc,
            sink,
        )
        .await?;
        Ok(())
    }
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
    let (result, _report) = parse_messages_stream_with_filters(
        sse_bytes,
        ctx,
        id_alloc,
        replay_store,
        AnthropicStreamFilterConfig::disabled(),
        event_tx,
    )
    .await?;
    Ok(result)
}

/// Parse an Anthropic Messages SSE stream with configurable [`AnthropicStreamFilterConfig`]
/// (`ThinkingLoopDetector` and `StreamMarkupHealer`), never mutating signed Anthropic thinking
/// blocks or signatures.
pub async fn parse_messages_stream_with_filters(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    filter_config: AnthropicStreamFilterConfig,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(ProviderTurnResult, StreamFilterReport), AnthropicError> {
    if sse_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(limit_error(SseBodyError::BodyTooLong {
            length: sse_bytes.len(),
        }));
    }
    let mut sink = AttemptEventSink::new(event_tx);
    let mut parser = MessagesStreamParser::with_filters(filter_config);
    parser
        .push_chunk(sse_bytes, ctx, id_alloc, &mut sink)
        .await?;
    let prepared = parser
        .finish(ctx, id_alloc, replay_store, &mut sink)
        .await?;
    let report = prepared.filter_report;
    let result = prepared.commit(event_tx).await?;
    Ok((result, report))
}

fn limit_error(error: SseBodyError) -> AnthropicError {
    AnthropicError::MalformedResponse(error.describe("Anthropic"))
}

fn utf8_error(error: SseUtf8Error) -> AnthropicError {
    AnthropicError::MalformedResponse(format!("Anthropic {error}"))
}
