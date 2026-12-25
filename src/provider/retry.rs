//! Per-turn bounded slow-mode retry budget and pre-delta error classification helpers
//! backing [`super::AnthropicMessagesProvider`].

use std::{sync::Mutex, time::Duration};

use oms_provider_support::{PendingTurnCommit, PreDeltaAttemptOutcome, is_retryable_sdk_error};
use oms_sdk::SdkError;

use crate::{
    compaction::AnthropicCompactionResult,
    error::AnthropicError,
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
/// durations across every outer `run_pre_delta_turn` attempt (`CS-37`).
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

pub(super) fn classify_pre_response_broker_error(
    sdk_err: SdkError,
) -> PreDeltaAttemptOutcome<PendingTurnCommit, AnthropicError> {
    classify_broker_error_generic(sdk_err)
}

pub(super) fn classify_broker_error_generic<T>(
    sdk_err: SdkError,
) -> PreDeltaAttemptOutcome<T, AnthropicError> {
    if !is_retryable_sdk_error(&sdk_err) {
        return PreDeltaAttemptOutcome::FatalError(AnthropicError::Broker(sdk_err));
    }

    let retry_after = match &sdk_err {
        SdkError::ProviderRejected { retry_after, .. } => *retry_after,
        _ => None,
    };
    PreDeltaAttemptOutcome::RetryableError {
        error: AnthropicError::Broker(sdk_err),
        emitted_any_delta: false,
        retry_after,
    }
}

pub(super) fn classify_parse_error(
    err: AnthropicError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<PendingTurnCommit, AnthropicError> {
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
