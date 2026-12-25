//! Pre-delta event gating and deferred turn finalization for retry-safe streaming
//! (RFC-0001 §4.4 Slot 1, R9, R13).

use oms_contracts::{ProviderEvent, ProviderTurnResult};
use tokio::sync::mpsc;

use crate::{error::AnthropicError, stream_filter::StreamFilterReport};

/// Completed turn whose terminal events have not yet been committed downstream.
///
/// Holding terminal events (and any un-flushed `RequestAcknowledged`) until the retry
/// coordinator decides whether to discard a benign empty completion prevents duplicate
/// `RequestAcknowledged`, `UsageUpdate`, or `Completed` events across retry attempts.
#[derive(Debug)]
pub(crate) struct PreparedTurn {
    pub(crate) result: ProviderTurnResult,
    pub(crate) filter_report: StreamFilterReport,
    pending_ack: Option<ProviderEvent>,
    terminal_events: Vec<ProviderEvent>,
    emitted_any_delta: bool,
}

impl PreparedTurn {
    pub(crate) const fn emitted_any_delta(&self) -> bool {
        self.emitted_any_delta
    }

    /// Flush any deferred acknowledgement and terminal events downstream and return the result.
    pub(crate) async fn commit(
        self,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AnthropicError> {
        if let Some(ack) = self.pending_ack {
            send_event(event_tx, ack).await?;
        }
        for event in self.terminal_events {
            send_event(event_tx, event).await?;
        }
        Ok(self.result)
    }
}

/// Per-attempt event sink that buffers `RequestAcknowledged` until the first observable
/// assistant delta arrives (or until [`PreparedTurn::commit`]), and tracks whether any
/// assistant output delta has been emitted downstream (`R9`, `R13`).
pub(crate) struct AttemptEventSink<'a> {
    event_tx: &'a mpsc::Sender<ProviderEvent>,
    pending_ack: Option<ProviderEvent>,
    emitted_any_delta: bool,
}

impl<'a> AttemptEventSink<'a> {
    pub(crate) const fn new(event_tx: &'a mpsc::Sender<ProviderEvent>) -> Self {
        Self {
            event_tx,
            pending_ack: None,
            emitted_any_delta: false,
        }
    }

    pub(crate) const fn emitted_any_delta(&self) -> bool {
        self.emitted_any_delta
    }

    /// Record `RequestAcknowledged` without emitting it yet so pre-delta retries and
    /// empty-completion retries never emit duplicate acknowledgements downstream.
    ///
    /// Fails closed immediately if the downstream receiver has already been dropped.
    pub(crate) fn record_acknowledged(
        &mut self,
        response_id: Option<String>,
        acknowledged_at_unix_ms: u64,
    ) -> Result<(), AnthropicError> {
        if self.event_tx.is_closed() {
            return Err(AnthropicError::StreamReceiverClosed);
        }
        self.pending_ack = Some(ProviderEvent::RequestAcknowledged {
            response_id,
            acknowledged_at_unix_ms,
        });
        Ok(())
    }

    /// Flush any pending acknowledgement and emit an observable assistant output delta
    /// (`TextDelta`, `ReasoningDelta`, or `ToolCallArgumentsDelta`), latching
    /// `emitted_any_delta = true` so no subsequent retry may occur (`R9`, `R13`).
    pub(crate) async fn emit_delta(&mut self, event: ProviderEvent) -> Result<(), AnthropicError> {
        if let Some(ack) = self.pending_ack.take() {
            send_event(self.event_tx, ack).await?;
        }
        send_event(self.event_tx, event).await?;
        self.emitted_any_delta = true;
        Ok(())
    }

    /// Package the finalized turn result and its terminal events for commit or retry discard.
    pub(crate) fn take_prepared(
        &mut self,
        result: ProviderTurnResult,
        terminal_events: Vec<ProviderEvent>,
        filter_report: StreamFilterReport,
    ) -> PreparedTurn {
        PreparedTurn {
            result,
            filter_report,
            pending_ack: self.pending_ack.take(),
            terminal_events,
            emitted_any_delta: self.emitted_any_delta,
        }
    }
}

pub(crate) async fn send_event(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), AnthropicError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| AnthropicError::StreamReceiverClosed)
}
