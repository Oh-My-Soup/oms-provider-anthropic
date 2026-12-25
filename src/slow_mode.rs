//! Anthropic `/slow` service tier (slow-mode wire contract) and `/extended-context`
//! 1M context window opt-in types and header parsing.
//!
//! Reference: Anthropic subscription slow mode (`anthropic-usage-limit: slow` and
//! `anthropic-ratelimit-unified-slow-*` response headers) and explicit 1M context beta opt-in
//! (`context-1m-2025-08-07`).

use std::collections::BTreeMap;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// Request header opting an Anthropic request into the low-priority / slow serving lane.
pub const ANTHROPIC_USAGE_LIMIT_HEADER: &str = "anthropic-usage-limit";

/// Header value for [`ANTHROPIC_USAGE_LIMIT_HEADER`] selecting the slow serving lane.
pub const ANTHROPIC_SLOW_USAGE_LIMIT: &str = "slow";

/// Anthropic beta header token opting a request into the 1M-token extended context window
/// (`/extended-context`). Strictly opt-in and never advertised by default.
pub const EXTENDED_CONTEXT_1M_BETA: &str = "context-1m-2025-08-07";

/// Anthropic beta header token for priority fast mode.
pub const FAST_MODE_BETA: &str = "fast-mode-2026-02-01";

/// Hard upper bound on cumulative slow-mode capacity wait time per turn (10 minutes, `CS-37`).
pub const MAX_SLOW_MODE_WAIT_MS: u64 = 10 * 60 * 1_000;

/// Hard upper bound on slow-mode pre-content retry attempts per turn (`CS-37`).
pub const MAX_SLOW_MODE_CAPACITY_ATTEMPTS: u32 = 32;

const SLOW_HEADER_PREFIX: &str = "anthropic-ratelimit-unified-slow-";

/// Explicit `/slow` mode configuration on [`crate::AnthropicMessagesConfig`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnthropicSlowMode {
    /// Do not opt into the slow serving lane unless requested per-turn.
    #[default]
    Disabled,
    /// Opt requests into the slow serving lane (`service_tier: "standard_only"` and
    /// `anthropic-usage-limit: slow`).
    Enabled,
}

impl AnthropicSlowMode {
    /// Returns `true` when slow mode is explicitly enabled.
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

/// Explicit `/extended-context` (1M context window) opt-in on [`crate::AnthropicMessagesConfig`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnthropicContextWindow {
    /// Standard model context window (never advertises `context-1m-2025-08-07`).
    #[default]
    Standard,
    /// Opt in to the 1M-token extended context window by advertising [`EXTENDED_CONTEXT_1M_BETA`].
    Extended1M,
}

impl AnthropicContextWindow {
    /// Returns `true` when 1M extended context opt-in is enabled.
    pub const fn is_extended_1m(self) -> bool {
        matches!(self, Self::Extended1M)
    }

    /// Construct from a boolean opt-in flag.
    pub const fn from_bool(enabled: bool) -> Self {
        if enabled {
            Self::Extended1M
        } else {
            Self::Standard
        }
    }
}

/// Server-side experiment arm reported in `anthropic-ratelimit-unified-slow-offer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnthropicSlowOffer {
    /// Account is eligible to enter the slow lane.
    Treatment,
    /// Control arm (ineligible for slow-lane opt-in).
    Control,
}

/// Parsed status from `anthropic-ratelimit-unified-slow-status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnthropicSlowStatus {
    /// Request was served in the slow lane.
    Active,
    /// Account had normal capacity available; slow lane was unnecessary.
    NotNeeded,
    /// No spare slow-lane capacity right now; caller may wait and retry.
    SlotBusy,
    /// Account hit its weekly limit; slow lane cannot bypass it.
    WeeklyLimit,
    /// Slow-lane weekly allowance is exhausted.
    BudgetExhausted,
    /// Account or plan is ineligible for slow mode.
    Ineligible,
    /// Slow lane is administratively turned off.
    Off,
    /// Forward-compatible bucket for unknown status strings.
    Unrecognized,
}

/// Wrap-up grace allowance utilization (`0.0..=1.0`) reported on `anthropic-ratelimit-unified-status`
/// responses.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AnthropicGraceUtilization {
    /// 5-hour wrap-up grace utilization clamped to `0.0..=1.0`.
    pub five_hour: f64,
    /// 7-day wrap-up grace utilization clamped to `0.0..=1.0`.
    pub seven_day: f64,
}

/// Slow-lane and unified rate-limit facts carried by an Anthropic HTTP response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnthropicSlowModeSignal {
    /// Experiment arm (`treatment` vs `control`), if advertised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offer: Option<AnthropicSlowOffer>,
    /// Slow-lane status, if advertised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<AnthropicSlowStatus>,
    /// Server-stated interval between capacity retries in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    /// Server-stated ceiling on total time spent waiting for capacity in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wait_ms: Option<u64>,
    /// Fraction (`0.0..=1.0`) of the weekly slow-lane allowance already consumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_utilization: Option<f64>,
    /// Unix epoch seconds when the slow-lane allowance resets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_reset_at_sec: Option<u64>,
    /// Unix epoch seconds from `anthropic-ratelimit-unified-reset`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unified_reset_at_sec: Option<u64>,
    /// Unix epoch seconds when the 5-hour window resets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub five_hour_reset_at_sec: Option<u64>,
    /// Unix epoch seconds when the 7-day window resets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weekly_reset_at_sec: Option<u64>,
    /// True when the response carries unified usage-limit claim headers.
    pub unified_limit_claim: bool,
    /// True when extra usage (overage) served this request.
    pub overage_in_use: bool,
    /// True when `anthropic-ratelimit-unified-overage-status` allows extra usage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overage_allowed: Option<bool>,
    /// Wrap-up grace utilization when `anthropic-ratelimit-unified-status` was present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_utilization: Option<AnthropicGraceUtilization>,
}

/// Pre-content failure context handed to [`AnthropicSlowModeHooks::on_failure`].
#[derive(Debug, Clone, PartialEq)]
pub struct AnthropicSlowModeFailure {
    /// Logical account lane identifier (derived from `account_affinity`, never raw credentials).
    pub lane: String,
    /// HTTP status code if the failure came from an HTTP error response.
    pub http_status: Option<u16>,
    /// True for HTTP 529 or an Anthropic `overloaded_error` response.
    pub overloaded: bool,
    /// Parsed slow-mode response headers, if present.
    pub signal: Option<AnthropicSlowModeSignal>,
    /// Whether the failed attempt carried `anthropic-usage-limit: slow`.
    pub sent_slow: bool,
    /// Cumulative milliseconds already spent waiting for slow-lane capacity on this turn.
    pub waited_ms: u64,
    /// Number of capacity waits already taken on this turn.
    pub attempts: u32,
}

/// Retry decision returned by [`AnthropicSlowModeHooks::on_failure`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnthropicSlowModeRetry {
    /// Delay before resending in milliseconds (`0` resends immediately).
    pub delay_ms: u64,
    /// True when the delay counts toward the slow-lane capacity wait budget.
    pub capacity_wait: bool,
}

/// Caller-owned slow-mode state machine consulted by [`crate::AnthropicMessagesProvider`].
///
/// The provider supplies a non-secret `lane` key (derived from `ProviderAccountAffinity`),
/// never raw API keys or bearer tokens (`R19`).
#[async_trait]
pub trait AnthropicSlowModeHooks: Send + Sync {
    /// Whether the next attempt on `lane` should stamp `anthropic-usage-limit: slow`.
    fn is_active(&self, lane: &str) -> bool;

    /// Observe slow-mode headers from a successful (2xx) response on `lane`.
    fn observe(&self, signal: &AnthropicSlowModeSignal, lane: &str);

    /// Decide whether to wait and resend after a pre-content 429/529 failure, or return `None`
    /// to fall back to ordinary error handling.
    async fn on_failure(
        &self,
        failure: &AnthropicSlowModeFailure,
    ) -> Option<AnthropicSlowModeRetry>;
}

/// Case-insensitive header lookup over a `BTreeMap<String, String>`.
pub(crate) fn find_header_case_insensitive<'a>(
    headers: &'a BTreeMap<String, String>,
    lowercase_name: &str,
) -> Option<&'a str> {
    if let Some(direct) = headers.get(lowercase_name) {
        return Some(direct.as_str());
    }
    headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(lowercase_name))
        .map(|(_, value)| value.as_str())
}

fn read_non_negative_f64(headers: &BTreeMap<String, String>, name: &str) -> Option<f64> {
    let raw = find_header_case_insensitive(headers, name)?.trim();
    if raw.is_empty() {
        return None;
    }
    let parsed: f64 = raw.parse().ok()?;
    (parsed.is_finite() && parsed >= 0.0).then_some(parsed)
}

fn read_utilization(headers: &BTreeMap<String, String>, name: &str) -> f64 {
    read_non_negative_f64(headers, name).map_or(0.0, |value| value.min(1.0))
}

fn seconds_to_millis_saturating(seconds: f64) -> Option<u64> {
    if !seconds.is_finite() || seconds < 0.0 {
        return None;
    }
    let millis = (seconds * 1_000.0).round();
    if !millis.is_finite() || millis < 0.0 {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "bounded to [0.0, u64::MAX as f64] before clamping to u64"
    )]
    let converted = if millis >= (u64::MAX as f64) {
        u64::MAX
    } else {
        millis as u64
    };
    Some(converted)
}

fn seconds_to_u64_saturating(seconds: f64) -> Option<u64> {
    if !seconds.is_finite() || seconds < 0.0 {
        return None;
    }
    let truncated = seconds.trunc();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "bounded to [0.0, u64::MAX as f64] before clamping to u64"
    )]
    let converted = if truncated >= (u64::MAX as f64) {
        u64::MAX
    } else {
        truncated as u64
    };
    Some(converted)
}

fn parse_slow_status(raw: Option<&str>) -> Option<AnthropicSlowStatus> {
    let value = raw?.trim();
    Some(match value {
        "active" => AnthropicSlowStatus::Active,
        "not_needed" => AnthropicSlowStatus::NotNeeded,
        "slot_busy" => AnthropicSlowStatus::SlotBusy,
        "weekly_limit" => AnthropicSlowStatus::WeeklyLimit,
        "budget_exhausted" => AnthropicSlowStatus::BudgetExhausted,
        "ineligible" => AnthropicSlowStatus::Ineligible,
        "off" => AnthropicSlowStatus::Off,
        _ => AnthropicSlowStatus::Unrecognized,
    })
}

/// Parse Anthropic slow-lane and unified rate-limit headers from an HTTP response.
///
/// Returns `None` when the response carries no slow-mode or unified-limit facts.
pub fn parse_anthropic_slow_mode_headers(
    headers: &BTreeMap<String, String>,
) -> Option<AnthropicSlowModeSignal> {
    if headers.is_empty() {
        return None;
    }

    let offer = find_header_case_insensitive(headers, &format!("{SLOW_HEADER_PREFIX}offer"))
        .map(str::trim)
        .and_then(|value| match value {
            "treatment" => Some(AnthropicSlowOffer::Treatment),
            "control" => Some(AnthropicSlowOffer::Control),
            _ => None,
        });
    let status = parse_slow_status(find_header_case_insensitive(
        headers,
        &format!("{SLOW_HEADER_PREFIX}status"),
    ));
    let retry_after_ms =
        read_non_negative_f64(headers, &format!("{SLOW_HEADER_PREFIX}retry-after"))
            .and_then(seconds_to_millis_saturating);
    let max_wait_ms = read_non_negative_f64(headers, &format!("{SLOW_HEADER_PREFIX}max-wait"))
        .and_then(seconds_to_millis_saturating);
    let budget_utilization =
        read_non_negative_f64(headers, &format!("{SLOW_HEADER_PREFIX}budget-utilization"))
            .map(|value| value.min(1.0));
    let budget_reset_at_sec =
        read_non_negative_f64(headers, &format!("{SLOW_HEADER_PREFIX}budget-reset"))
            .and_then(seconds_to_u64_saturating);

    let unified_reset_at_sec = read_non_negative_f64(headers, "anthropic-ratelimit-unified-reset")
        .and_then(seconds_to_u64_saturating);
    let five_hour_reset_at_sec =
        read_non_negative_f64(headers, "anthropic-ratelimit-unified-5h-reset")
            .and_then(seconds_to_u64_saturating);
    let weekly_reset_at_sec =
        read_non_negative_f64(headers, "anthropic-ratelimit-unified-7d-reset")
            .and_then(seconds_to_u64_saturating);

    let representative_claim =
        find_header_case_insensitive(headers, "anthropic-ratelimit-unified-representative-claim")
            .map(str::trim)
            .filter(|value| !value.is_empty());
    let overage_status =
        find_header_case_insensitive(headers, "anthropic-ratelimit-unified-overage-status")
            .map(str::trim)
            .filter(|value| !value.is_empty());
    let unified_limit_claim = representative_claim.is_some() || overage_status.is_some();

    let overage_in_use =
        find_header_case_insensitive(headers, "anthropic-ratelimit-unified-overage-in-use")
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("true"));
    let overage_allowed =
        matches!(overage_status, Some("allowed" | "allowed_warning")).then_some(true);

    let grace_utilization =
        find_header_case_insensitive(headers, "anthropic-ratelimit-unified-status").map(|_| {
            AnthropicGraceUtilization {
                five_hour: read_utilization(
                    headers,
                    "anthropic-ratelimit-unified-grace-5h-utilization",
                ),
                seven_day: read_utilization(
                    headers,
                    "anthropic-ratelimit-unified-grace-7d-utilization",
                ),
            }
        });

    let has_slow_facts = offer.is_some()
        || status.is_some()
        || retry_after_ms.is_some()
        || max_wait_ms.is_some()
        || budget_utilization.is_some()
        || budget_reset_at_sec.is_some();

    if !has_slow_facts
        && grace_utilization.is_none()
        && !unified_limit_claim
        && !overage_in_use
        && five_hour_reset_at_sec.is_none()
        && weekly_reset_at_sec.is_none()
        && unified_reset_at_sec.is_none()
    {
        return None;
    }

    Some(AnthropicSlowModeSignal {
        offer,
        status,
        retry_after_ms,
        max_wait_ms,
        budget_utilization,
        budget_reset_at_sec,
        unified_reset_at_sec,
        five_hour_reset_at_sec,
        weekly_reset_at_sec,
        unified_limit_claim,
        overage_in_use,
        overage_allowed,
        grace_utilization,
    })
}
