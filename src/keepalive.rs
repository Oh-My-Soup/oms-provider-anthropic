//! Bounded lightweight Anthropic prompt-cache keepalive controller
//! (`cache-keepalive-2026-09-03`).
//!
//! Keeps warm prompt-cache prefixes alive during idle intervals by issuing brokered
//! `POST /v1/messages/cache_touch` renewals with strict cancellation, stop-on-drop,
//! explicit tick budget caps (`CS-37`), activity windows, and backoff/circuit-breaker
//! failure limits (`CS-34`).
//!
//! # Security Boundaries (RFC-0001 R19, B5)
//! - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an [`AnthropicMessagesConfig`]
//!   carrying an opaque [`oms_contracts::SecretHandleId`].
//! - Never holds, inspects, or logs raw API keys or OAuth bearer tokens.

use std::{
    collections::BTreeMap,
    fmt,
    future::{Future, poll_fn},
    pin::pin,
    sync::{Arc, Mutex},
    task::Poll,
};

use oms_contracts::{CredentialScope, HttpBrokerRequest};
use oms_sdk::{CancelSignal, HttpCredentialBroker};
use serde_json::json;
use tokio::{sync::watch, task::JoinHandle};

mod config;

pub use self::config::{
    AnthropicCacheKeepaliveMode, CACHE_KEEPALIVE_ACTIVE_VALUE, CACHE_KEEPALIVE_BETA,
    CACHE_KEEPALIVE_HEADER, CACHE_TOUCH_PATH, CacheKeepaliveConfig,
    DEFAULT_KEEPALIVE_ACTIVITY_WINDOW, DEFAULT_KEEPALIVE_FAILURE_COOLDOWN,
    DEFAULT_KEEPALIVE_INTERVAL, DEFAULT_KEEPALIVE_MAX_CONSECUTIVE_FAILURES,
    DEFAULT_KEEPALIVE_MAX_NOT_FOUND, DEFAULT_KEEPALIVE_MAX_TICKS,
    DEFAULT_KEEPALIVE_RECORD_LIFETIME, DEFAULT_KEEPALIVE_TOUCH_TIMEOUT_MS,
    HARD_MAX_KEEPALIVE_CONSECUTIVE_FAILURES, HARD_MAX_KEEPALIVE_INTERVAL, HARD_MAX_KEEPALIVE_TICKS,
    HARD_MAX_KEEPALIVE_TOUCH_TIMEOUT_MS, KeepaliveSnapshot, KeepaliveStopReason,
    KeepaliveTickOutcome, MAX_KEEPALIVE_REQUEST_ID_LEN, MIN_KEEPALIVE_INTERVAL, OAUTH_AUTH_BETA,
};
use self::config::{duration_to_ms_saturating, lapse_cutoff_ms};
use crate::{
    config::{
        AnthropicAuthMode, AnthropicMessagesConfig, Clock, EpochProvider, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock,
    },
    error::AnthropicError,
    slow_mode::find_header_case_insensitive,
};

struct KeepaliveState {
    stream_open: bool,
    ticks_sent: u32,
    consecutive_failures: u32,
    not_found_count: u32,
    last_activity_unix_ms: u64,
    renewed_at_unix_ms: u64,
    skip_until_unix_ms: u64,
    refused_until_unix_ms: Option<u64>,
    stop_reason: Option<KeepaliveStopReason>,
}

struct KeepaliveContext {
    provider_config: AnthropicMessagesConfig,
    touch_url: String,
    request_id: String,
    config: CacheKeepaliveConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    cancel: CancelSignal,
    tick_gate: tokio::sync::Mutex<()>,
    state: Mutex<KeepaliveState>,
}

/// Bounded prompt-cache keepalive controller keeping warm Anthropic prefix caches alive
/// during idle intervals with strict cancellation, stop-on-drop, and hard budget caps.
pub struct AnthropicCacheKeepalive {
    ctx: Arc<KeepaliveContext>,
    stop_tx: watch::Sender<bool>,
    task: Option<JoinHandle<()>>,
}

impl fmt::Debug for AnthropicCacheKeepalive {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let snap = self.snapshot();
        formatter
            .debug_struct("AnthropicCacheKeepalive")
            .field("request_id", &snap.request_id)
            .field("running", &snap.running)
            .field("ticks_sent", &snap.ticks_sent)
            .field("max_ticks", &snap.max_ticks)
            .field("stop_reason", &snap.stop_reason)
            .finish_non_exhaustive()
    }
}

impl Drop for AnthropicCacheKeepalive {
    fn drop(&mut self) {
        self.stop_internal();
        if let Some(handle) = self.task.take() {
            handle.abort();
        }
    }
}

impl AnthropicCacheKeepalive {
    /// Construct a validated keepalive controller without spawning a background task yet.
    ///
    /// Callers can drive ticks deterministically via [`Self::tick_once`] or launch the
    /// background interval loop via [`Self::start`].
    pub fn new(
        provider_config: AnthropicMessagesConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
        request_id: impl Into<String>,
        config: CacheKeepaliveConfig,
    ) -> Result<Self, AnthropicError> {
        provider_config.validate()?;
        let touch_url = cache_touch_endpoint_url(&provider_config.endpoint_url)?;
        let validated_request_id = validate_request_id(&request_id.into())?;
        let clock: Arc<dyn Clock> = Arc::new(SystemClock);
        let now = clock.now_unix_ms();

        let (stop_tx, _stop_rx) = watch::channel(false);
        let ctx = Arc::new(KeepaliveContext {
            provider_config,
            touch_url,
            request_id: validated_request_id,
            config,
            http_broker,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock,
            cancel: CancelSignal::never(),
            tick_gate: tokio::sync::Mutex::new(()),
            state: Mutex::new(KeepaliveState {
                stream_open: true,
                ticks_sent: 0,
                consecutive_failures: 0,
                not_found_count: 0,
                last_activity_unix_ms: now,
                renewed_at_unix_ms: now,
                skip_until_unix_ms: 0,
                refused_until_unix_ms: None,
                stop_reason: None,
            }),
        });

        Ok(Self {
            ctx,
            stop_tx,
            task: None,
        })
    }

    /// Supply a deterministic [`Clock`] (must be called before [`Self::start`]).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        let now = clock.now_unix_ms();
        if let Some(inner) = Arc::get_mut(&mut self.ctx) {
            inner.clock = clock;
            if let Ok(mut guard) = inner.state.lock() {
                guard.last_activity_unix_ms = now;
                guard.renewed_at_unix_ms = now;
            }
        }
        self
    }

    /// Supply a live runtime [`EpochProvider`] (must be called before [`Self::start`]).
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        if let Some(inner) = Arc::get_mut(&mut self.ctx) {
            inner.epoch_provider = epoch_provider;
        }
        self
    }

    /// Supply a cooperative [`CancelSignal`] (must be called before [`Self::start`]).
    pub fn with_cancel_signal(mut self, cancel: CancelSignal) -> Self {
        if let Some(inner) = Arc::get_mut(&mut self.ctx) {
            inner.cancel = cancel;
        }
        self
    }

    /// Spawn the background keepalive interval task on the current Tokio runtime.
    ///
    /// Dropping the returned [`AnthropicCacheKeepalive`] immediately signals cancellation and
    /// aborts the spawned task so no further HTTP calls occur.
    pub fn start(mut self) -> Self {
        if self.task.is_some() {
            return self;
        }
        let ctx = Arc::clone(&self.ctx);
        let mut stop_rx = self.stop_tx.subscribe();
        let mut ext_cancel = ctx.cancel.clone();
        let interval = ctx.config.interval;

        let handle = {
            let mut next_deadline = tokio::time::Instant::now() + interval;
            tokio::spawn(async move {
                loop {
                    if *stop_rx.borrow() || ext_cancel.is_cancelled() {
                        ctx.mark_stopped(KeepaliveStopReason::Cancelled);
                        break;
                    }
                    if ctx.is_stopped() {
                        break;
                    }
                    if run_or_cancelled(
                        tokio::time::sleep_until(next_deadline),
                        &mut stop_rx,
                        &mut ext_cancel,
                    )
                    .await
                    .is_none()
                    {
                        ctx.mark_stopped(KeepaliveStopReason::Cancelled);
                        break;
                    }
                    let Some(outcome) =
                        run_or_cancelled(ctx.tick_once(), &mut stop_rx, &mut ext_cancel).await
                    else {
                        ctx.mark_stopped(KeepaliveStopReason::Cancelled);
                        break;
                    };
                    if matches!(outcome, KeepaliveTickOutcome::Stopped(_)) || ctx.is_stopped() {
                        break;
                    }
                    next_deadline = tokio::time::Instant::now() + interval;
                }
            })
        };
        self.task = Some(handle);
        self
    }

    /// Construct and immediately start a background keepalive controller.
    pub fn spawn(
        provider_config: AnthropicMessagesConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
        epoch_provider: Arc<dyn EpochProvider>,
        clock: Arc<dyn Clock>,
        cancel: CancelSignal,
        request_id: impl Into<String>,
        config: CacheKeepaliveConfig,
    ) -> Result<Self, AnthropicError> {
        Ok(Self::new(provider_config, http_broker, request_id, config)?
            .with_epoch_provider(epoch_provider)
            .with_clock(clock)
            .with_cancel_signal(cancel)
            .start())
    }

    /// Execute one bounded keepalive tick (evaluates guards, budget cap, and issues a single
    /// brokered `POST /v1/messages/cache_touch` when eligible).
    pub async fn tick_once(&self) -> KeepaliveTickOutcome {
        let mut stop_rx = self.stop_tx.subscribe();
        let mut ext_cancel = self.ctx.cancel.clone();
        if let Some(outcome) =
            run_or_cancelled(self.ctx.tick_once(), &mut stop_rx, &mut ext_cancel).await
        {
            outcome
        } else {
            self.ctx.mark_stopped(KeepaliveStopReason::Cancelled);
            KeepaliveTickOutcome::Stopped(KeepaliveStopReason::Cancelled)
        }
    }

    /// Record user or agent activity so idle keepalive touches continue within `activity_window`.
    pub fn note_activity(&self) {
        let now = self.ctx.clock.now_unix_ms();
        if let Ok(mut guard) = self.ctx.state.lock() {
            guard.last_activity_unix_ms = now;
        }
    }

    /// Mark the originating response stream as settled so record-lifetime lapse tracking begins.
    pub fn mark_stream_settled(&self) {
        let now = self.ctx.clock.now_unix_ms();
        if let Ok(mut guard) = self.ctx.state.lock() {
            guard.stream_open = false;
            guard.renewed_at_unix_ms = now;
            guard.last_activity_unix_ms = now;
        }
    }

    /// Unix timestamp (ms) until which this keepalive record remains warm unless renewed again.
    /// Returns `None` once the controller has stopped.
    pub fn held_until_unix_ms(&self) -> Option<u64> {
        let lifetime_ms = duration_to_ms_saturating(self.ctx.config.record_lifetime);
        let guard = self.ctx.state.lock().ok()?;
        guard
            .stop_reason
            .is_none()
            .then_some(guard.renewed_at_unix_ms.saturating_add(lifetime_ms))
    }

    /// Returns `true` if the keepalive controller is still active (not stopped or cancelled).
    pub fn is_running(&self) -> bool {
        if *self.stop_tx.borrow() || self.ctx.cancel.is_cancelled() {
            return false;
        }
        self.ctx
            .state
            .lock()
            .is_ok_and(|guard| guard.stop_reason.is_none())
    }

    /// Returns `true` when keepalive has not been refused (`400`/`403`) and is not in cooldown.
    pub fn is_available(&self) -> bool {
        let now = self.ctx.clock.now_unix_ms();
        self.ctx
            .state
            .lock()
            .is_ok_and(|guard| guard.refused_until_unix_ms.is_none_or(|until| now >= until))
    }

    /// Capture a consistent read-only [`KeepaliveSnapshot`].
    pub fn snapshot(&self) -> KeepaliveSnapshot {
        let lifetime_ms = duration_to_ms_saturating(self.ctx.config.record_lifetime);
        let cancelled = *self.stop_tx.borrow() || self.ctx.cancel.is_cancelled();
        match self.ctx.state.lock() {
            Ok(guard) => {
                let stop_reason = guard
                    .stop_reason
                    .or_else(|| cancelled.then_some(KeepaliveStopReason::Cancelled));
                let running = stop_reason.is_none();
                KeepaliveSnapshot {
                    request_id: self.ctx.request_id.clone(),
                    running,
                    stream_open: guard.stream_open,
                    ticks_sent: guard.ticks_sent,
                    max_ticks: self.ctx.config.max_ticks,
                    consecutive_failures: guard.consecutive_failures,
                    not_found_count: guard.not_found_count,
                    renewed_at_unix_ms: guard.renewed_at_unix_ms,
                    held_until_unix_ms: running
                        .then_some(guard.renewed_at_unix_ms.saturating_add(lifetime_ms)),
                    stop_reason,
                }
            }
            Err(_) => KeepaliveSnapshot {
                request_id: self.ctx.request_id.clone(),
                running: false,
                stream_open: false,
                ticks_sent: 0,
                max_ticks: self.ctx.config.max_ticks,
                consecutive_failures: 0,
                not_found_count: 0,
                renewed_at_unix_ms: 0,
                held_until_unix_ms: None,
                stop_reason: Some(KeepaliveStopReason::Cancelled),
            },
        }
    }

    /// Request immediate cancellation of the keepalive loop (idempotent).
    pub fn stop(&self) {
        self.stop_internal();
    }

    /// Cancel the keepalive loop, wait for any spawned background task to terminate, and return
    /// the final [`KeepaliveSnapshot`].
    pub async fn stop_and_join(mut self) -> KeepaliveSnapshot {
        self.stop_internal();
        if let Some(handle) = self.task.take() {
            let _join_result = handle.await;
        }
        self.snapshot()
    }

    /// Target `cache_touch` endpoint URL resolved for this controller.
    pub fn touch_url(&self) -> &str {
        &self.ctx.touch_url
    }

    fn stop_internal(&self) {
        let _prev = self.stop_tx.send_replace(true);
        self.ctx.mark_stopped(KeepaliveStopReason::Cancelled);
    }
}

impl KeepaliveContext {
    fn is_stopped(&self) -> bool {
        self.state
            .lock()
            .map_or(true, |guard| guard.stop_reason.is_some())
    }

    fn mark_stopped(&self, reason: KeepaliveStopReason) {
        if let Ok(mut guard) = self.state.lock() {
            if guard.stop_reason.is_none() {
                guard.stop_reason = Some(reason);
            }
        }
    }

    fn build_touch_request(&self) -> Result<HttpBrokerRequest, AnthropicError> {
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert("accept".to_owned(), "application/json".to_owned());
        headers.insert(
            "anthropic-version".to_owned(),
            self.provider_config.anthropic_version.clone(),
        );
        let beta_header = match self.provider_config.auth_mode {
            AnthropicAuthMode::OAuthBearer => format!("{OAUTH_AUTH_BETA},{CACHE_KEEPALIVE_BETA}"),
            AnthropicAuthMode::ApiKey => CACHE_KEEPALIVE_BETA.to_owned(),
        };
        headers.insert("anthropic-beta".to_owned(), beta_header);

        let body = serde_json::to_vec(&json!({ "request_id": self.request_id }))
            .map_err(|error| AnthropicError::Json(error.to_string()))?;
        let epochs = self.epoch_provider.current_epochs();

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: self.touch_url.clone(),
            headers,
            body,
            secret_handle: Some(self.provider_config.secret_handle.clone()),
            credential_header: Some(
                self.provider_config
                    .auth_mode
                    .credential_header()
                    .to_owned(),
            ),
            credential_prefix: self
                .provider_config
                .auth_mode
                .credential_prefix()
                .map(ToOwned::to_owned),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.provider_config.account_affinity.clone(),
            }),
            redirect_policy: self.provider_config.redirect_policy.clone(),
            timeout_ms: self.config.touch_timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    async fn tick_once(&self) -> KeepaliveTickOutcome {
        let _tick_guard = self.tick_gate.lock().await;

        let now = self.clock.now_unix_ms();
        let activity_window_ms = duration_to_ms_saturating(self.config.activity_window);
        let record_lifetime_ms = duration_to_ms_saturating(self.config.record_lifetime);
        let cutoff_ms = lapse_cutoff_ms(record_lifetime_ms, self.config.touch_timeout_ms);

        // Evaluate preconditions under lock without holding the mutex across `.await`.
        {
            let Ok(mut guard) = self.state.lock() else {
                return KeepaliveTickOutcome::Stopped(KeepaliveStopReason::Cancelled);
            };
            if let Some(reason) = guard.stop_reason {
                return KeepaliveTickOutcome::Stopped(reason);
            }
            if guard.refused_until_unix_ms.is_some_and(|until| now < until) {
                let reason = KeepaliveStopReason::RefusedByServer;
                guard.stop_reason = Some(reason);
                return KeepaliveTickOutcome::Stopped(reason);
            }
            if guard.ticks_sent >= self.config.max_ticks {
                let reason = KeepaliveStopReason::BudgetExhausted;
                guard.stop_reason = Some(reason);
                return KeepaliveTickOutcome::Stopped(reason);
            }
            if !guard.stream_open && now.saturating_sub(guard.renewed_at_unix_ms) >= cutoff_ms {
                let reason = KeepaliveStopReason::RecordLapsed;
                guard.stop_reason = Some(reason);
                return KeepaliveTickOutcome::Stopped(reason);
            }
            if now < guard.skip_until_unix_ms {
                return KeepaliveTickOutcome::SkippedBackoff;
            }
            if now.saturating_sub(guard.last_activity_unix_ms) > activity_window_ms {
                return KeepaliveTickOutcome::SkippedIdle;
            }
        }

        let Ok(http_req) = self.build_touch_request() else {
            self.mark_stopped(KeepaliveStopReason::Cancelled);
            return KeepaliveTickOutcome::Stopped(KeepaliveStopReason::Cancelled);
        };

        // Reserve one tick against `max_ticks` BEFORE issuing the HTTP call so every issued
        // `cache_touch` request (2xx, 404, 5xx, error, or mid-flight cancel) counts toward the
        // hard budget cap and concurrent ticks can never race past `max_ticks` (`CS-37`).
        let reserved_ticks_sent = {
            let Ok(mut guard) = self.state.lock() else {
                return KeepaliveTickOutcome::Stopped(KeepaliveStopReason::Cancelled);
            };
            if let Some(reason) = guard.stop_reason {
                return KeepaliveTickOutcome::Stopped(reason);
            }
            if guard.ticks_sent >= self.config.max_ticks {
                let reason = KeepaliveStopReason::BudgetExhausted;
                guard.stop_reason = Some(reason);
                return KeepaliveTickOutcome::Stopped(reason);
            }
            guard.ticks_sent = guard.ticks_sent.saturating_add(1);
            guard.ticks_sent
        };

        let result = self.http_broker.execute_http(http_req).await;
        let finished_now = self.clock.now_unix_ms();

        let Ok(mut guard) = self.state.lock() else {
            return KeepaliveTickOutcome::Stopped(KeepaliveStopReason::Cancelled);
        };
        if let Some(reason) = guard.stop_reason {
            return KeepaliveTickOutcome::Stopped(reason);
        }

        match result {
            Ok(resp) if (200..300).contains(&resp.status) => {
                guard.renewed_at_unix_ms = finished_now;
                guard.not_found_count = 0;
                guard.consecutive_failures = 0;
                guard.skip_until_unix_ms = 0;
                let held_until_unix_ms = finished_now.saturating_add(record_lifetime_ms);
                if reserved_ticks_sent >= self.config.max_ticks {
                    guard.stop_reason = Some(KeepaliveStopReason::BudgetExhausted);
                }
                KeepaliveTickOutcome::Renewed {
                    ticks_sent: reserved_ticks_sent,
                    held_until_unix_ms,
                }
            }
            Ok(resp) if resp.status == 400 || resp.status == 403 => {
                guard.refused_until_unix_ms = Some(u64::MAX);
                guard.stop_reason = Some(KeepaliveStopReason::RefusedByServer);
                KeepaliveTickOutcome::Stopped(KeepaliveStopReason::RefusedByServer)
            }
            Ok(resp) if resp.status == 404 => {
                if !guard.stream_open {
                    guard.not_found_count = guard.not_found_count.saturating_add(1);
                    if guard.not_found_count >= self.config.max_not_found {
                        guard.stop_reason = Some(KeepaliveStopReason::RecordNotFound);
                        return KeepaliveTickOutcome::Stopped(KeepaliveStopReason::RecordNotFound);
                    }
                }
                if reserved_ticks_sent >= self.config.max_ticks {
                    guard.stop_reason = Some(KeepaliveStopReason::BudgetExhausted);
                    return KeepaliveTickOutcome::Stopped(KeepaliveStopReason::BudgetExhausted);
                }
                KeepaliveTickOutcome::NotFoundDeferred {
                    count: guard.not_found_count,
                }
            }
            Ok(resp) => self.record_transient_failure(
                &mut guard,
                Some(resp.status),
                finished_now,
                reserved_ticks_sent,
            ),
            Err(_) => {
                self.record_transient_failure(&mut guard, None, finished_now, reserved_ticks_sent)
            }
        }
    }

    fn record_transient_failure(
        &self,
        guard: &mut KeepaliveState,
        status: Option<u16>,
        now: u64,
        reserved_ticks_sent: u32,
    ) -> KeepaliveTickOutcome {
        let interval_ms = duration_to_ms_saturating(self.config.interval);
        let backoff_ms = interval_ms.saturating_add(interval_ms / 2);
        guard.skip_until_unix_ms = now.saturating_add(backoff_ms);
        guard.consecutive_failures = guard.consecutive_failures.saturating_add(1);
        if guard.consecutive_failures >= self.config.max_consecutive_failures {
            let cooldown_ms = duration_to_ms_saturating(self.config.failure_cooldown);
            guard.refused_until_unix_ms = Some(now.saturating_add(cooldown_ms));
            guard.stop_reason = Some(KeepaliveStopReason::FailureLimitReached);
            return KeepaliveTickOutcome::Stopped(KeepaliveStopReason::FailureLimitReached);
        }
        if reserved_ticks_sent >= self.config.max_ticks {
            guard.stop_reason = Some(KeepaliveStopReason::BudgetExhausted);
            return KeepaliveTickOutcome::Stopped(KeepaliveStopReason::BudgetExhausted);
        }
        KeepaliveTickOutcome::TransientFailure {
            status,
            consecutive_failures: guard.consecutive_failures,
        }
    }
}

/// Derive Anthropic's `/v1/messages/cache_touch` URL from a configured Messages endpoint URL.
pub fn cache_touch_endpoint_url(messages_endpoint: &str) -> Result<String, AnthropicError> {
    let trimmed = messages_endpoint.trim();
    if trimmed.is_empty() || !(trimmed.starts_with("https://") || trimmed.starts_with("http://")) {
        return Err(AnthropicError::InvalidConfig(
            "endpoint_url must start with https:// or http://".to_owned(),
        ));
    }
    let without_query = trimmed.split(['?', '#']).next().unwrap_or(trimmed);
    let without_trailing = without_query.trim_end_matches('/');
    let lower = without_trailing.to_ascii_lowercase();
    if lower.ends_with("/cache_touch") {
        return Ok(without_trailing.to_owned());
    }
    if lower.ends_with("/messages") {
        return Ok(format!("{without_trailing}/cache_touch"));
    }
    if lower.ends_with("/v1") {
        return Ok(format!("{without_trailing}/messages/cache_touch"));
    }
    Ok(format!("{without_trailing}{CACHE_TOUCH_PATH}"))
}

/// Returns `true` when response headers report `anthropic-cache-keepalive: active`.
pub fn response_has_active_cache_keepalive(headers: &BTreeMap<String, String>) -> bool {
    find_header_case_insensitive(headers, CACHE_KEEPALIVE_HEADER).is_some_and(|value| {
        value
            .trim()
            .eq_ignore_ascii_case(CACHE_KEEPALIVE_ACTIVE_VALUE)
    })
}

/// Extract a validated Anthropic `request-id` (or `x-request-id`) from response headers.
pub fn extract_anthropic_request_id(headers: &BTreeMap<String, String>) -> Option<String> {
    let raw = find_header_case_insensitive(headers, "request-id")
        .or_else(|| find_header_case_insensitive(headers, "x-request-id"))?;
    validate_request_id(raw).ok()
}

fn validate_request_id(raw: &str) -> Result<String, AnthropicError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AnthropicError::InvalidConfig(
            "keepalive request_id must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > MAX_KEEPALIVE_REQUEST_ID_LEN {
        return Err(AnthropicError::InvalidConfig(format!(
            "keepalive request_id exceeds maximum length {MAX_KEEPALIVE_REQUEST_ID_LEN}"
        )));
    }
    if trimmed.bytes().any(|byte| byte < 0x21 || byte == 0x7F) {
        return Err(AnthropicError::InvalidConfig(
            "keepalive request_id contains control or whitespace characters".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

async fn run_or_cancelled<F, T>(
    fut: F,
    stop_rx: &mut watch::Receiver<bool>,
    ext_cancel: &mut CancelSignal,
) -> Option<T>
where
    F: Future<Output = T>,
{
    if *stop_rx.borrow() || ext_cancel.is_cancelled() {
        return None;
    }
    let mut work_fut = pin!(fut);
    let mut stop_fut = pin!(stop_rx.wait_for(|stopped| *stopped));
    let mut ext_fut = pin!(ext_cancel.cancelled());

    poll_fn(|cx| {
        if stop_fut.as_mut().poll(cx).is_ready() || ext_fut.as_mut().poll(cx).is_ready() {
            Poll::Ready(None)
        } else if let Poll::Ready(output) = work_fut.as_mut().poll(cx) {
            Poll::Ready(Some(output))
        } else {
            Poll::Pending
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::{cache_touch_endpoint_url, lapse_cutoff_ms};

    #[test]
    fn cache_touch_endpoint_url_derives_from_standard_and_proxy_routes() {
        assert_eq!(
            cache_touch_endpoint_url("https://api.anthropic.com/v1/messages").unwrap(),
            "https://api.anthropic.com/v1/messages/cache_touch"
        );
        assert_eq!(
            cache_touch_endpoint_url("https://proxy.example/anthropic/v1/messages/").unwrap(),
            "https://proxy.example/anthropic/v1/messages/cache_touch"
        );
        assert_eq!(
            cache_touch_endpoint_url("https://api.anthropic.com/v1/messages/cache_touch").unwrap(),
            "https://api.anthropic.com/v1/messages/cache_touch"
        );
        assert!(cache_touch_endpoint_url("not-a-url").is_err());
    }

    #[test]
    fn lapse_cutoff_remains_positive_and_monotonic_for_short_record_lifetimes() {
        assert_eq!(lapse_cutoff_ms(60_000, 10_000), 50_000);
        assert_eq!(lapse_cutoff_ms(20_000, 10_000), 10_000);
        assert_eq!(lapse_cutoff_ms(10_000, 10_000), 5_000);
        assert_eq!(lapse_cutoff_ms(5_000, 10_000), 2_500);
        assert_eq!(lapse_cutoff_ms(1_000, 60_000), 500);
        assert!(lapse_cutoff_ms(10_000, 10_000) <= lapse_cutoff_ms(10_001, 10_000));
    }
}
