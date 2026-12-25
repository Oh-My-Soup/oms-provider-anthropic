//! Configuration, hard compile-time bounds (`CS-37`), and status/outcome types
//! for [`super::AnthropicCacheKeepalive`].

use std::time::Duration;

use serde::{Deserialize, Serialize};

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

/// Explicit prompt-cache keepalive advertisement mode on [`crate::AnthropicMessagesConfig`].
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

/// Bounded configuration for [`super::AnthropicCacheKeepalive`].
///
/// Every parameter is clamped against compile-time hard caps (`CS-37`) so a controller can
/// never busy-spin, hang indefinitely, or send unbounded refresh traffic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheKeepaliveConfig {
    pub(super) interval: Duration,
    pub(super) touch_timeout_ms: u64,
    pub(super) activity_window: Duration,
    pub(super) record_lifetime: Duration,
    pub(super) max_ticks: u32,
    pub(super) max_consecutive_failures: u32,
    pub(super) max_not_found: u32,
    pub(super) failure_cooldown: Duration,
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

/// Terminal reason an [`super::AnthropicCacheKeepalive`] controller stopped renewing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeepaliveStopReason {
    /// Explicitly stopped via `stop()`, `Drop`, or external [`oms_sdk::CancelSignal`].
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

/// Result of a single [`super::AnthropicCacheKeepalive::tick_once`] evaluation.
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

/// Read-only status snapshot of an [`super::AnthropicCacheKeepalive`] controller.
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

/// Compute the post-settlement lapse cutoff in milliseconds.
///
/// Caps the safety margin at half of `record_lifetime_ms` so small record lifetimes
/// (`record_lifetime <= touch_timeout_ms`) remain strictly positive and monotonic instead of
/// saturating to `0` and immediately lapsing right after `mark_stream_settled()`.
pub(super) const fn lapse_cutoff_ms(record_lifetime_ms: u64, touch_timeout_ms: u64) -> u64 {
    let max_margin = record_lifetime_ms / 2;
    let safety_margin = if touch_timeout_ms < max_margin {
        touch_timeout_ms
    } else {
        max_margin
    };
    record_lifetime_ms.saturating_sub(safety_margin)
}

pub(super) fn duration_to_ms_saturating(duration: Duration) -> u64 {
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
