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
    time::Duration,
};

use oms_contracts::{CredentialScope, HttpBrokerRequest};
use oms_sdk::{CancelSignal, HttpCredentialBroker};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::{sync::watch, task::JoinHandle};

use crate::{
    config::{
        AnthropicAuthMode, AnthropicMessagesConfig, Clock, EpochProvider, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock,
    },
    error::AnthropicError,
    slow_mode::find_header_case_insensitive,
};

/// Anthropic beta header token advertising prompt-cache keepalive support.
pub const CACHE_KEEPALIVE_BETA: &str = "cache-keepalive-2026-09-03";

/// Anthropic OAuth beta header token required alongside keepalive & usage routes.
pub const OAUTH_AUTH_BETA: &str = "oauth-2025-04-20";

/// Response header indicating Anthropic opened a live cache-keepalive record.
pub const CACHE_KEEPALIVE_HEADER: &str = "anthropic-cache-keepalive";

/// Header value for [`CACHE_KEEPALIVE_HEADER`] signaling an active keepalive record.
pub const CACHE_KEEPALIVE_ACTIVE_VALUE: &str = "active";

/// Canonical route suffix that renews a server-held cache-keepalive record.
pub const CACHE_TOUCH_PATH: &str = "/v1/messages/cache_touch";

/// Default cadence between keepalive `cache_touch` renewals (30 seconds).
pub const DEFAULT_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);

/// Hard lower bound on keepalive tick interval (`CS-37`).
pub const MIN_KEEPALIVE_INTERVAL: Duration = Duration::from_millis(1);

/// Hard upper bound on keepalive tick interval (5 minutes, `CS-37`).
pub const HARD_MAX_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(300);

/// Default per-touch HTTP request timeout in milliseconds (10 seconds).
pub const DEFAULT_KEEPALIVE_TOUCH_TIMEOUT_MS: u64 = 10_000;

/// Hard upper bound on per-touch HTTP request timeout in milliseconds (60 seconds, `CS-37`).
pub const HARD_MAX_KEEPALIVE_TOUCH_TIMEOUT_MS: u64 = 60_000;

/// Default session activity window during which idle keepalive touches continue (1 hour).
pub const DEFAULT_KEEPALIVE_ACTIVITY_WINDOW: Duration = Duration::from_hours(1);

/// Default server-side lifetime of a keepalive record after its last renewal (5 minutes).
pub const DEFAULT_KEEPALIVE_RECORD_LIFETIME: Duration = Duration::from_mins(5);

/// Default hard budget cap on total keepalive touches per controller instance (120 ticks = 1h at 30s).
pub const DEFAULT_KEEPALIVE_MAX_TICKS: u32 = 120;

/// Compile-time hard cap on `max_ticks` (`CS-37`).
pub const HARD_MAX_KEEPALIVE_TICKS: u32 = 1_000;

/// Default consecutive transient failures before tripping the cooldown circuit breaker.
pub const DEFAULT_KEEPALIVE_MAX_CONSECUTIVE_FAILURES: u32 = 3;

/// Compile-time hard cap on consecutive failure threshold (`CS-37`).
pub const HARD_MAX_KEEPALIVE_CONSECUTIVE_FAILURES: u32 = 16;

/// Default consecutive HTTP 404 responses tolerated after stream settlement before stopping.
pub const DEFAULT_KEEPALIVE_MAX_NOT_FOUND: u32 = 3;

/// Default failure-streak cooldown duration (1 hour).
pub const DEFAULT_KEEPALIVE_FAILURE_COOLDOWN: Duration = Duration::from_hours(1);

/// Maximum accepted byte length of an Anthropic `request_id` (`CS-37`).
pub const MAX_KEEPALIVE_REQUEST_ID_LEN: usize = 256;

/// Explicit prompt-cache keepalive advertisement mode on [`AnthropicMessagesConfig`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnthropicCacheKeepaliveMode {
    /// Do not advertise `cache-keepalive-2026-09-03` on outbound Messages requests.
    #[default]
    Disabled,
    /// Advertise `cache-keepalive-2026-09-03` when prompt caching is active.
    Enabled,
}

impl AnthropicCacheKeepaliveMode {
    /// Returns `true` when cache-keepalive beta advertisement is enabled.
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }

    /// Construct from a boolean opt-in flag.
    pub const fn from_bool(enabled: bool) -> Self {
        if enabled {
            Self::Enabled
        } else {
            Self::Disabled
        }
    }
}

/// Bounded configuration for [`AnthropicCacheKeepalive`].
///
/// Every parameter is clamped against compile-time hard caps (`CS-37`) so a controller can
/// never busy-spin, hang indefinitely, or send unbounded refresh traffic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheKeepaliveConfig {
    interval: Duration,
    touch_timeout_ms: u64,
    activity_window: Duration,
    record_lifetime: Duration,
    max_ticks: u32,
    max_consecutive_failures: u32,
    max_not_found: u32,
    failure_cooldown: Duration,
}

impl Default for CacheKeepaliveConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl CacheKeepaliveConfig {
    /// Construct production defaults (30s interval, 10s touch timeout, 1h activity window,
    /// 5m record lifetime, 120-tick hard budget cap, 3-failure circuit breaker).
    pub const fn new() -> Self {
        Self {
            interval: DEFAULT_KEEPALIVE_INTERVAL,
            touch_timeout_ms: DEFAULT_KEEPALIVE_TOUCH_TIMEOUT_MS,
            activity_window: DEFAULT_KEEPALIVE_ACTIVITY_WINDOW,
            record_lifetime: DEFAULT_KEEPALIVE_RECORD_LIFETIME,
            max_ticks: DEFAULT_KEEPALIVE_MAX_TICKS,
            max_consecutive_failures: DEFAULT_KEEPALIVE_MAX_CONSECUTIVE_FAILURES,
            max_not_found: DEFAULT_KEEPALIVE_MAX_NOT_FOUND,
            failure_cooldown: DEFAULT_KEEPALIVE_FAILURE_COOLDOWN,
        }
    }

    /// Set the interval between renewal ticks (clamped to `1ms..=300s`).
    pub const fn with_interval(mut self, interval: Duration) -> Self {
        self.interval = clamp_duration(
            interval,
            MIN_KEEPALIVE_INTERVAL,
            HARD_MAX_KEEPALIVE_INTERVAL,
        );
        self
    }

    /// Set the per-touch HTTP timeout in milliseconds (clamped to `100..=60_000`).
    pub const fn with_touch_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.touch_timeout_ms = clamp_u64(timeout_ms, 100, HARD_MAX_KEEPALIVE_TOUCH_TIMEOUT_MS);
        self
    }

    /// Set the recent-activity window during which idle touches continue.
    pub const fn with_activity_window(mut self, window: Duration) -> Self {
        self.activity_window =
            clamp_duration(window, Duration::from_secs(1), Duration::from_hours(24));
        self
    }

    /// Set the server-side keepalive record lifetime after last renewal.
    pub const fn with_record_lifetime(mut self, lifetime: Duration) -> Self {
        self.record_lifetime =
            clamp_duration(lifetime, Duration::from_secs(1), Duration::from_hours(1));
        self
    }

    /// Set the hard budget cap on total `cache_touch` requests (clamped to `1..=1_000`).
    pub const fn with_max_ticks(mut self, max_ticks: u32) -> Self {
        self.max_ticks = clamp_u32(max_ticks, 1, HARD_MAX_KEEPALIVE_TICKS);
        self
    }

    /// Set consecutive transient failures before stopping and entering cooldown (`1..=16`).
    pub const fn with_max_consecutive_failures(mut self, limit: u32) -> Self {
        self.max_consecutive_failures =
            clamp_u32(limit, 1, HARD_MAX_KEEPALIVE_CONSECUTIVE_FAILURES);
        self
    }

    /// Set consecutive 404 responses tolerated after stream settlement before stopping (`1..=16`).
    pub const fn with_max_not_found(mut self, limit: u32) -> Self {
        self.max_not_found = clamp_u32(limit, 1, 16);
        self
    }

    /// Set cooldown duration after hitting `max_consecutive_failures`.
    pub const fn with_failure_cooldown(mut self, cooldown: Duration) -> Self {
        self.failure_cooldown =
            clamp_duration(cooldown, Duration::from_secs(1), Duration::from_hours(24));
        self
    }

    /// Configured renewal interval.
    pub const fn interval(&self) -> Duration {
        self.interval
    }

    /// Configured per-touch HTTP timeout in milliseconds.
    pub const fn touch_timeout_ms(&self) -> u64 {
        self.touch_timeout_ms
    }

    /// Configured maximum keepalive tick budget.
    pub const fn max_ticks(&self) -> u32 {
        self.max_ticks
    }
}

/// Terminal reason an [`AnthropicCacheKeepalive`] controller stopped renewing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeepaliveStopReason {
    /// Explicitly stopped via `stop()`, `Drop`, or external [`CancelSignal`].
    Cancelled,
    /// Reached the configured `max_ticks` budget cap.
    BudgetExhausted,
    /// Upstream refused the touch (`400` or `403`); keepalive disabled for this controller.
    RefusedByServer,
    /// Server reported `404` past the post-settlement threshold.
    RecordNotFound,
    /// Record lifetime elapsed after stream settlement without renewal.
    RecordLapsed,
    /// Consecutive transient failures tripped the failure cooldown circuit breaker.
    FailureLimitReached,
}

/// Result of a single [`AnthropicCacheKeepalive::tick_once`] evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeepaliveTickOutcome {
    /// Keepalive renewal succeeded and extended `held_until_unix_ms`.
    Renewed {
        ticks_sent: u32,
        held_until_unix_ms: u64,
    },
    /// Session had no recent activity within `activity_window`; touch skipped.
    SkippedIdle,
    /// Controller is backing off after a recent transient failure; touch skipped.
    SkippedBackoff,
    /// Server returned `404` while stream was open or below `max_not_found`.
    NotFoundDeferred { count: u32 },
    /// Transient HTTP or transport failure below `max_consecutive_failures`.
    TransientFailure {
        status: Option<u16>,
        consecutive_failures: u32,
    },
    /// Controller has stopped for the reported terminal reason.
    Stopped(KeepaliveStopReason),
}

/// Read-only status snapshot of an [`AnthropicCacheKeepalive`] controller.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeepaliveSnapshot {
    pub request_id: String,
    pub running: bool,
    pub stream_open: bool,
    pub ticks_sent: u32,
    pub max_ticks: u32,
    pub consecutive_failures: u32,
    pub not_found_count: u32,
    pub renewed_at_unix_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_until_unix_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<KeepaliveStopReason>,
}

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
                    let cancelled = sleep_until_deadline_or_cancelled(
                        next_deadline,
                        &mut stop_rx,
                        &mut ext_cancel,
                    )
                    .await;
                    if cancelled {
                        ctx.mark_stopped(KeepaliveStopReason::Cancelled);
                        break;
                    }
                    let outcome = ctx.tick_once().await;
                    if matches!(outcome, KeepaliveTickOutcome::Stopped(_)) {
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
        if *self.stop_tx.borrow() || self.ctx.cancel.is_cancelled() {
            self.ctx.mark_stopped(KeepaliveStopReason::Cancelled);
            return KeepaliveTickOutcome::Stopped(KeepaliveStopReason::Cancelled);
        }
        self.ctx.tick_once().await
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
        let now = self.clock.now_unix_ms();
        let activity_window_ms = duration_to_ms_saturating(self.config.activity_window);
        let record_lifetime_ms = duration_to_ms_saturating(self.config.record_lifetime);
        let lapse_cutoff_ms = record_lifetime_ms.saturating_sub(self.config.touch_timeout_ms);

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
            if !guard.stream_open && now.saturating_sub(guard.renewed_at_unix_ms) >= lapse_cutoff_ms
            {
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
                guard.ticks_sent = guard.ticks_sent.saturating_add(1);
                guard.renewed_at_unix_ms = finished_now;
                guard.not_found_count = 0;
                guard.consecutive_failures = 0;
                guard.skip_until_unix_ms = 0;
                let ticks_sent = guard.ticks_sent;
                let held_until_unix_ms = finished_now.saturating_add(record_lifetime_ms);
                if ticks_sent >= self.config.max_ticks {
                    guard.stop_reason = Some(KeepaliveStopReason::BudgetExhausted);
                }
                KeepaliveTickOutcome::Renewed {
                    ticks_sent,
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
                KeepaliveTickOutcome::NotFoundDeferred {
                    count: guard.not_found_count,
                }
            }
            Ok(resp) => self.record_transient_failure(&mut guard, Some(resp.status), finished_now),
            Err(_) => self.record_transient_failure(&mut guard, None, finished_now),
        }
    }

    fn record_transient_failure(
        &self,
        guard: &mut KeepaliveState,
        status: Option<u16>,
        now: u64,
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

async fn sleep_until_deadline_or_cancelled(
    deadline: tokio::time::Instant,
    stop_rx: &mut watch::Receiver<bool>,
    ext_cancel: &mut CancelSignal,
) -> bool {
    if *stop_rx.borrow() || ext_cancel.is_cancelled() {
        return true;
    }
    let mut sleep_fut = pin!(tokio::time::sleep_until(deadline));
    let mut stop_fut = pin!(stop_rx.wait_for(|stopped| *stopped));
    let mut ext_fut = pin!(ext_cancel.cancelled());

    poll_fn(|cx| {
        if stop_fut.as_mut().poll(cx).is_ready() || ext_fut.as_mut().poll(cx).is_ready() {
            Poll::Ready(true)
        } else if sleep_fut.as_mut().poll(cx).is_ready() {
            Poll::Ready(false)
        } else {
            Poll::Pending
        }
    })
    .await
}

fn duration_to_ms_saturating(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

const fn clamp_u32(value: u32, low: u32, high: u32) -> u32 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

const fn clamp_u64(value: u64, low: u64, high: u64) -> u64 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

const fn clamp_duration(value: Duration, low: Duration, high: Duration) -> Duration {
    if value.as_nanos() < low.as_nanos() {
        low
    } else if value.as_nanos() > high.as_nanos() {
        high
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::cache_touch_endpoint_url;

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
}
