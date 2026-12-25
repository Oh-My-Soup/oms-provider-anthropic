//! Per-turn bounded slow-mode retry budget and pre-delta error classification helpers
//! backing [`super::AnthropicMessagesProvider`].

use std::{
    future::{Future, poll_fn},
    pin::pin,
    sync::Mutex,
    task::Poll,
    time::Duration,
};

use oms_contracts::ProviderEvent;
use oms_provider_support::PreDeltaAttemptOutcome;
use oms_sdk::SdkError;
use tokio::sync::mpsc;

use crate::{
    compaction::AnthropicCompactionResult,
    error::AnthropicError,
    parse::PreparedTurn,
    slow_mode::{AnthropicSlowModeRetry, MAX_SLOW_MODE_CAPACITY_ATTEMPTS, MAX_SLOW_MODE_WAIT_MS},
};

#[derive(Debug, Default)]
struct SlowModeBudgetInner {
    total_attempts: u32,
    total_waited_ms: u64,
    capacity_attempts: u32,
    capacity_waited_ms: u64,
}

/// Turn-scoped hard budget bounding all [`crate::AnthropicSlowModeHooks`] retries and sleep
/// durations across every outer `execute_pre_delta_with_retry` attempt (`CS-37`).
#[derive(Debug, Default)]
pub(super) struct SlowModeTurnBudget {
    inner: Mutex<SlowModeBudgetInner>,
}

impl SlowModeTurnBudget {
    /// Return `(capacity_waited_ms, capacity_attempts)` accumulated so far on this turn.
    pub(super) fn capacity_snapshot(&self) -> (u64, u32) {
        self.inner.lock().map_or((u64::MAX, u32::MAX), |guard| {
            (guard.capacity_waited_ms, guard.capacity_attempts)
        })
    }

    /// Validate and consume a slow-mode hook retry decision against per-turn ceilings.
    ///
    /// Every retry — regardless of `capacity_wait` — increments `total_attempts` and adds
    /// `delay_ms` to `total_waited_ms` using checked arithmetic so neither an infinite
    /// `capacity_wait: false` retry loop nor an unbounded `delay_ms` sleep can occur (`CS-37`).
    pub(super) fn try_consume(&self, decision: AnthropicSlowModeRetry) -> Option<Duration> {
        let Ok(mut guard) = self.inner.lock() else {
            return None;
        };
        let next_total_attempts = guard.total_attempts.checked_add(1)?;
        let next_total_waited_ms = guard.total_waited_ms.checked_add(decision.delay_ms)?;
        if next_total_attempts > MAX_SLOW_MODE_CAPACITY_ATTEMPTS
            || next_total_waited_ms > MAX_SLOW_MODE_WAIT_MS
        {
            return None;
        }
        guard.total_attempts = next_total_attempts;
        guard.total_waited_ms = next_total_waited_ms;
        if decision.capacity_wait {
            guard.capacity_attempts = guard.capacity_attempts.saturating_add(1);
            guard.capacity_waited_ms = guard.capacity_waited_ms.saturating_add(decision.delay_ms);
        }
        Some(Duration::from_millis(decision.delay_ms))
    }
}

pub(super) fn classify_broker_error(
    sdk_err: SdkError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<PreparedTurn, AnthropicError> {
    let retryable = matches!(sdk_err, SdkError::TimedOut(_) | SdkError::ConnectionLost(_));
    let error = AnthropicError::Broker(sdk_err);
    if retryable {
        PreDeltaAttemptOutcome::RetryableError {
            error,
            emitted_any_delta,
            retry_after: None,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(error)
    }
}

pub(super) fn classify_broker_error_generic<T>(
    sdk_err: SdkError,
) -> PreDeltaAttemptOutcome<T, AnthropicError> {
    let retryable = matches!(sdk_err, SdkError::TimedOut(_) | SdkError::ConnectionLost(_));
    let error = AnthropicError::Broker(sdk_err);
    if retryable {
        PreDeltaAttemptOutcome::RetryableError {
            error,
            emitted_any_delta: false,
            retry_after: None,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(error)
    }
}

pub(super) fn classify_parse_error(
    err: AnthropicError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<PreparedTurn, AnthropicError> {
    let retryable_sse_error = matches!(
        &err,
        AnthropicError::ProviderResponseFailed {
            code: Some(code),
            ..
        } if matches!(
            code.as_str(),
            "overloaded_error" | "rate_limit_error" | "api_error"
        )
    );
    if retryable_sse_error {
        PreDeltaAttemptOutcome::RetryableError {
            error: err,
            emitted_any_delta,
            retry_after: None,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(err)
    }
}

pub(super) fn classify_compaction_parse_error(
    err: AnthropicError,
) -> PreDeltaAttemptOutcome<AnthropicCompactionResult, AnthropicError> {
    let retryable_sse_error = matches!(
        &err,
        AnthropicError::ProviderResponseFailed {
            code: Some(code),
            ..
        } if matches!(
            code.as_str(),
            "overloaded_error" | "rate_limit_error" | "api_error"
        )
    );
    if retryable_sse_error {
        PreDeltaAttemptOutcome::RetryableError {
            error: err,
            emitted_any_delta: false,
            retry_after: None,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(err)
    }
}

pub(super) async fn sleep_or_receiver_closed(
    delay: Duration,
    event_tx: mpsc::Sender<ProviderEvent>,
) {
    if delay.is_zero() || event_tx.is_closed() {
        return;
    }
    let mut sleep_fut = pin!(tokio::time::sleep(delay));
    let mut closed_fut = pin!(event_tx.closed());
    poll_fn(|cx| {
        if closed_fut.as_mut().poll(cx).is_ready() || sleep_fut.as_mut().poll(cx).is_ready() {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
}
