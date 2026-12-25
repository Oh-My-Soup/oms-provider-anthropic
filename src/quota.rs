//! Anthropic rate-limit header parser and optional usage-endpoint fetcher
//! producing typed [`ProviderQuotaSnapshot`] values for `oms usage` / `/usage`.
//!
//! # Security Boundaries (RFC-0001 R19, B5)
//! - Uses exclusively [`oms_sdk::HttpCredentialBroker`] + opaque [`oms_contracts::SecretHandleId`]
//!   with `RedirectPolicy::DenyAll` (or `SameOriginOnly`).
//! - Never holds, stores, or logs raw API keys or OAuth bearer tokens.
//! - Enforces explicit bounds on response body size and parsed limit counts (`CS-37`).

mod parsing;

use std::{collections::BTreeMap, sync::Arc};

use oms_contracts::{CredentialScope, HttpBrokerRequest, ProviderAccountAffinity};
use oms_sdk::HttpCredentialBroker;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use self::parsing::{
    build_percent_quota_limit, parse_api_limit_entries, parse_counter_header_bucket,
    parse_extra_usage_limit, parse_inactive_shared_gates, parse_json_bucket,
    parse_retry_after_header_ms, parse_unified_header_bucket, slugify_ascii,
};
use crate::{
    config::{
        AnthropicMessagesConfig, Clock, EpochProvider, PROVIDER_MODULE_ID, StaticEpochProvider,
        SystemClock,
    },
    error::{AnthropicError, ERROR_FORMAT},
    keepalive::OAUTH_AUTH_BETA,
    slow_mode::{
        AnthropicSlowModeSignal, find_header_case_insensitive, parse_anthropic_slow_mode_headers,
    },
};

/// Maximum response payload bytes accepted from the optional Anthropic usage endpoint (`CS-37`).
pub const MAX_QUOTA_RESPONSE_BYTES: usize = 256 * 1_024;

/// Maximum number of parsed [`QuotaLimit`] rows retained in one [`ProviderQuotaSnapshot`] (`CS-37`).
pub const MAX_QUOTA_LIMITS: usize = 64;

/// Default utilization fraction (`0.90`) at or above which [`QuotaStatus::Warning`] is reported.
pub const DEFAULT_QUOTA_WARNING_THRESHOLD: f64 = 0.90;

/// Canonical OAuth subscription usage route path appended to the API root.
pub const ANTHROPIC_USAGE_ENDPOINT_PATH: &str = "/api/oauth/usage";

const HOUR_MS: u64 = 60 * 60 * 1_000;
const FIVE_HOUR_MS: u64 = 5 * HOUR_MS;
const WEEK_MS: u64 = 7 * 24 * HOUR_MS;

/// Origin of a [`ProviderQuotaSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuotaSource {
    /// Parsed from `anthropic-ratelimit-*` HTTP response headers.
    RateLimitHeaders,
    /// Fetched from the Anthropic OAuth `/api/oauth/usage` endpoint.
    UsageEndpoint,
}

/// Unit of a [`QuotaLimit`] reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuotaUnit {
    Percent,
    Requests,
    Tokens,
    Usd,
}

/// Normalized health status of a [`QuotaLimit`] bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuotaStatus {
    Ok,
    Warning,
    Exhausted,
    Unknown,
}

impl QuotaStatus {
    /// Classify a used fraction (`0.0..=1.0`, `>= 1.0` exhausted) against `warning_threshold`.
    pub fn from_used_fraction(used_fraction: Option<f64>, warning_threshold: f64) -> Self {
        let Some(fraction) = used_fraction.filter(|value| value.is_finite() && *value >= 0.0)
        else {
            return Self::Unknown;
        };
        if fraction >= 1.0 {
            Self::Exhausted
        } else if fraction >= warning_threshold {
            Self::Warning
        } else {
            Self::Ok
        }
    }
}

/// Time window metadata for a [`QuotaLimit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuotaWindow {
    /// Stable window identifier (e.g. `"5h"`, `"7d"`, `"requests"`, `"tokens"`).
    pub id: String,
    /// Human-readable display label (e.g. `"5 Hour"`, `"7 Day"`).
    pub label: String,
    /// Known window duration in milliseconds, if applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// Absolute reset timestamp in Unix milliseconds, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resets_at_unix_ms: Option<u64>,
}

/// Normalized quota/rate-limit bucket for one Anthropic limit window or spend cap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuotaLimit {
    /// Stable identifier (e.g. `"anthropic:5h"`, `"anthropic:7d"`, `"anthropic:tokens"`).
    pub id: String,
    /// Human-readable display label.
    pub label: String,
    /// Measurement unit.
    pub unit: QuotaUnit,
    /// Consumed amount in `unit`, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used: Option<f64>,
    /// Configured ceiling in `unit`, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<f64>,
    /// Remaining capacity in `unit`, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining: Option<f64>,
    /// Used fraction (`0.0..=1.0`, or `> 1.0` in overage), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_fraction: Option<f64>,
    /// Remaining fraction (`0.0..=1.0`), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_fraction: Option<f64>,
    /// Normalized bucket health status.
    pub status: QuotaStatus,
    /// True for account-wide shared gates (e.g. 5-hour / 7-day umbrella windows).
    pub shared: bool,
    /// Optional model-family or tier scope (e.g. `"opus"`, `"sonnet"`, `"fable"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    /// Optional window metadata and reset timestamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<QuotaWindow>,
}

/// Typed snapshot of Anthropic provider rate-limit / quota utilization for `oms usage` / `/usage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderQuotaSnapshot {
    /// Canonical OMS provider identifier (`"oms/provider-anthropic"`).
    pub provider_id: String,
    /// Account affinity tag associated with this snapshot, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account_affinity: Option<ProviderAccountAffinity>,
    /// Observation timestamp in Unix milliseconds.
    pub fetched_at_unix_ms: u64,
    /// Source of the quota observation (HTTP headers vs usage endpoint).
    pub source: QuotaSource,
    /// Ordered, bounded list of parsed quota buckets.
    pub limits: Vec<QuotaLimit>,
    /// Raw `anthropic-ratelimit-unified-status` header when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unified_status: Option<String>,
    /// Raw `anthropic-ratelimit-unified-representative-claim` header when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub representative_claim: Option<String>,
    /// Parsed slow-mode signal carried alongside rate-limit headers, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slow_mode: Option<AnthropicSlowModeSignal>,
    /// Optional `retry-after` hint parsed in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    /// Shared windows explicitly declared inactive by a live `/api/oauth/usage` payload.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inactive_shared_gates: Vec<String>,
}

impl ProviderQuotaSnapshot {
    /// Returns `true` if any reported shared or primary limit bucket is exhausted.
    pub fn is_exhausted(&self) -> bool {
        self.limits
            .iter()
            .any(|limit| limit.status == QuotaStatus::Exhausted)
    }

    /// Look up a specific [`QuotaLimit`] by its stable ID (e.g. `"anthropic:5h"`).
    pub fn limit_by_id(&self, id: &str) -> Option<&QuotaLimit> {
        self.limits.iter().find(|limit| limit.id == id)
    }

    /// Return the limit bucket with the highest known `used_fraction`.
    pub fn most_pressured_limit(&self) -> Option<&QuotaLimit> {
        self.limits
            .iter()
            .filter_map(|limit| {
                let frac = limit
                    .used_fraction
                    .filter(|value| value.is_finite() && *value >= 0.0)?;
                Some((frac, limit))
            })
            .max_by(|(left, _), (right, _)| left.total_cmp(right))
            .map(|(_, limit)| limit)
    }
}

/// Brokered Anthropic quota fetcher and `anthropic-ratelimit-*` response header parser.
pub struct AnthropicQuotaFetcher {
    config: AnthropicMessagesConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    usage_endpoint: String,
}

impl std::fmt::Debug for AnthropicQuotaFetcher {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AnthropicQuotaFetcher")
            .field("account_affinity", &self.config.account_affinity)
            .field("auth_mode", &self.config.auth_mode)
            .field("redirect_policy", &self.config.redirect_policy)
            .finish_non_exhaustive()
    }
}

impl AnthropicQuotaFetcher {
    /// Construct a validated [`AnthropicQuotaFetcher`] sharing brokered auth & redirect policy
    /// with `config`.
    pub fn new(
        config: AnthropicMessagesConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, AnthropicError> {
        config.validate()?;
        let usage_endpoint = usage_endpoint_url(&config.endpoint_url)?;
        Ok(Self {
            config,
            http_broker,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            usage_endpoint,
        })
    }

    /// Supply a live runtime [`EpochProvider`] stamped on usage-endpoint broker requests.
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    /// Supply a deterministic [`Clock`] for timestamping snapshots.
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Override the derived `/api/oauth/usage` endpoint URL (validated fail-closed).
    pub fn with_usage_endpoint(mut self, url: impl Into<String>) -> Result<Self, AnthropicError> {
        let candidate = url.into();
        let trimmed = candidate.trim();
        if trimmed.is_empty()
            || !(trimmed.starts_with("https://") || trimmed.starts_with("http://"))
        {
            return Err(AnthropicError::InvalidConfig(
                "usage endpoint URL must start with https:// or http://".to_owned(),
            ));
        }
        trimmed.clone_into(&mut self.usage_endpoint);
        Ok(self)
    }

    /// Derived or overridden usage endpoint URL.
    pub fn usage_endpoint(&self) -> &str {
        &self.usage_endpoint
    }

    /// Parse `anthropic-ratelimit-*` headers using this fetcher's clock and account affinity.
    pub fn parse_headers(
        &self,
        headers: &BTreeMap<String, String>,
    ) -> Option<ProviderQuotaSnapshot> {
        let mut snapshot = Self::parse_rate_limit_headers(headers, self.clock.now_unix_ms())?;
        snapshot.account_affinity = Some(self.config.account_affinity.clone());
        Some(snapshot)
    }

    /// Parse standard API-key (`anthropic-ratelimit-{requests,tokens,input-tokens,output-tokens}-*`)
    /// and subscription unified (`anthropic-ratelimit-unified-{5h,7d,7d_oi}-*`) rate-limit headers
    /// into a typed [`ProviderQuotaSnapshot`].
    ///
    /// Returns `None` when the headers contain no recognizable Anthropic rate-limit facts.
    pub fn parse_rate_limit_headers(
        headers: &BTreeMap<String, String>,
        now_unix_ms: u64,
    ) -> Option<ProviderQuotaSnapshot> {
        if headers.is_empty() {
            return None;
        }

        let mut limits: Vec<QuotaLimit> = Vec::new();

        // 1. Standard Anthropic Messages API rate-limit headers (API key accounts).
        for (prefix, id, window_id, label, unit) in [
            (
                "anthropic-ratelimit-requests",
                "anthropic:requests",
                "requests",
                "Anthropic Requests",
                QuotaUnit::Requests,
            ),
            (
                "anthropic-ratelimit-tokens",
                "anthropic:tokens",
                "tokens",
                "Anthropic Tokens",
                QuotaUnit::Tokens,
            ),
            (
                "anthropic-ratelimit-input-tokens",
                "anthropic:input_tokens",
                "input_tokens",
                "Anthropic Input Tokens",
                QuotaUnit::Tokens,
            ),
            (
                "anthropic-ratelimit-output-tokens",
                "anthropic:output_tokens",
                "output_tokens",
                "Anthropic Output Tokens",
                QuotaUnit::Tokens,
            ),
        ] {
            if let Some(bucket) =
                parse_counter_header_bucket(headers, prefix, id, window_id, label, unit)
            {
                if limits.len() < MAX_QUOTA_LIMITS {
                    limits.push(bucket);
                }
            }
        }

        // 2. Unified subscription rate-limit headers (`5h`, `7d`, `7d_oi`).
        if let Some(bucket) = parse_unified_header_bucket(
            headers,
            "5h",
            "anthropic:5h",
            "Claude 5 Hour",
            "5 Hour",
            FIVE_HOUR_MS,
            true,
            None,
        ) {
            if limits.len() < MAX_QUOTA_LIMITS {
                limits.push(bucket);
            }
        }
        if let Some(bucket) = parse_unified_header_bucket(
            headers,
            "7d",
            "anthropic:7d",
            "Claude 7 Day",
            "7 Day",
            WEEK_MS,
            true,
            None,
        ) {
            if limits.len() < MAX_QUOTA_LIMITS {
                limits.push(bucket);
            }
        }
        if let Some(bucket) = parse_unified_header_bucket(
            headers,
            "7d_oi",
            "anthropic:7d:fable",
            "Claude 7 Day (Fable)",
            "7 Day",
            WEEK_MS,
            false,
            Some("fable"),
        ) {
            if limits.len() < MAX_QUOTA_LIMITS {
                limits.push(bucket);
            }
        }

        let unified_status =
            find_header_case_insensitive(headers, "anthropic-ratelimit-unified-status")
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(ToOwned::to_owned);
        let representative_claim = find_header_case_insensitive(
            headers,
            "anthropic-ratelimit-unified-representative-claim",
        )
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);
        let slow_mode = parse_anthropic_slow_mode_headers(headers);
        let retry_after_ms = parse_retry_after_header_ms(headers);

        if limits.is_empty()
            && unified_status.is_none()
            && representative_claim.is_none()
            && slow_mode.is_none()
        {
            return None;
        }

        Some(ProviderQuotaSnapshot {
            provider_id: PROVIDER_MODULE_ID.to_owned(),
            account_affinity: None,
            fetched_at_unix_ms: now_unix_ms,
            source: QuotaSource::RateLimitHeaders,
            limits,
            unified_status,
            representative_claim,
            slow_mode,
            retry_after_ms,
            inactive_shared_gates: Vec::new(),
        })
    }

    /// Parse a JSON response body from Anthropic's `/api/oauth/usage` endpoint into a typed
    /// [`ProviderQuotaSnapshot`].
    pub fn parse_usage_payload(
        json_bytes: &[u8],
        now_unix_ms: u64,
        account_affinity: Option<ProviderAccountAffinity>,
    ) -> Result<Option<ProviderQuotaSnapshot>, AnthropicError> {
        if json_bytes.len() > MAX_QUOTA_RESPONSE_BYTES {
            return Err(AnthropicError::MalformedResponse(format!(
                "Anthropic usage payload length {} exceeds maximum allowed {} bytes",
                json_bytes.len(),
                MAX_QUOTA_RESPONSE_BYTES
            )));
        }
        let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
            AnthropicError::MalformedResponse(format!("invalid Anthropic usage JSON: {error}"))
        })?;
        let Some(obj) = payload.as_object() else {
            return Err(AnthropicError::MalformedResponse(
                "Anthropic usage payload must be a JSON object".to_owned(),
            ));
        };

        let api_limit_entries = parse_api_limit_entries(obj.get("limits"));

        let five_hour = parse_json_bucket(obj.get("five_hour")).or_else(|| {
            api_limit_entries
                .iter()
                .find(|entry| entry.kind == "session")
                .map(|entry| entry.bucket)
        });
        let seven_day = parse_json_bucket(obj.get("seven_day")).or_else(|| {
            api_limit_entries
                .iter()
                .find(|entry| entry.kind == "weekly_all")
                .map(|entry| entry.bucket)
        });
        let seven_day_opus = parse_json_bucket(obj.get("seven_day_opus"));
        let seven_day_sonnet = parse_json_bucket(obj.get("seven_day_sonnet"));

        let mut limits: Vec<QuotaLimit> = Vec::new();
        let mut push_limit = |candidate: Option<QuotaLimit>| {
            if let Some(limit) = candidate {
                if limits.len() < MAX_QUOTA_LIMITS {
                    limits.push(limit);
                }
            }
        };

        push_limit(build_percent_quota_limit(
            "anthropic:5h",
            "Claude 5 Hour",
            "5h",
            "5 Hour",
            FIVE_HOUR_MS,
            five_hour,
            true,
            None,
        ));
        push_limit(build_percent_quota_limit(
            "anthropic:7d",
            "Claude 7 Day",
            "7d",
            "7 Day",
            WEEK_MS,
            seven_day,
            true,
            None,
        ));
        push_limit(build_percent_quota_limit(
            "anthropic:7d:opus",
            "Claude 7 Day (Opus)",
            "7d",
            "7 Day",
            WEEK_MS,
            seven_day_opus,
            false,
            Some("opus"),
        ));
        push_limit(build_percent_quota_limit(
            "anthropic:7d:sonnet",
            "Claude 7 Day (Sonnet)",
            "7d",
            "7 Day",
            WEEK_MS,
            seven_day_sonnet,
            false,
            Some("sonnet"),
        ));

        let mut seen_slugs: Vec<String> = Vec::new();
        for entry in &api_limit_entries {
            if entry.kind != "weekly_scoped" {
                continue;
            }
            let Some(ref display_name) = entry.display_name else {
                continue;
            };
            let slug = slugify_ascii(display_name);
            if slug.is_empty() || seen_slugs.contains(&slug) {
                continue;
            }
            seen_slugs.push(slug.clone());
            push_limit(build_percent_quota_limit(
                &format!("anthropic:7d:{slug}"),
                &format!("Claude 7 Day ({display_name})"),
                "7d",
                "7 Day",
                WEEK_MS,
                Some(entry.bucket),
                false,
                Some(&slug),
            ));
        }

        push_limit(parse_extra_usage_limit(obj));

        let inactive_shared_gates = parse_inactive_shared_gates(obj);
        if limits.is_empty() && inactive_shared_gates.is_empty() {
            return Ok(None);
        }

        Ok(Some(ProviderQuotaSnapshot {
            provider_id: PROVIDER_MODULE_ID.to_owned(),
            account_affinity,
            fetched_at_unix_ms: now_unix_ms,
            source: QuotaSource::UsageEndpoint,
            limits,
            unified_status: None,
            representative_claim: None,
            slow_mode: None,
            retry_after_ms: None,
            inactive_shared_gates,
        }))
    }

    /// Build the brokered HTTP `GET` request for Anthropic's optional `/api/oauth/usage` endpoint.
    pub fn build_usage_http_request(&self) -> HttpBrokerRequest {
        let mut headers = BTreeMap::new();
        headers.insert("accept".to_owned(), "application/json".to_owned());
        headers.insert(
            "anthropic-version".to_owned(),
            self.config.anthropic_version.clone(),
        );
        headers.insert("anthropic-beta".to_owned(), OAUTH_AUTH_BETA.to_owned());

        let epochs = self.epoch_provider.current_epochs();

        HttpBrokerRequest {
            method: "GET".to_owned(),
            url: self.usage_endpoint.clone(),
            headers,
            body: Vec::new(),
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some(self.config.auth_mode.credential_header().to_owned()),
            credential_prefix: self
                .config
                .auth_mode
                .credential_prefix()
                .map(ToOwned::to_owned),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.config.account_affinity.clone(),
            }),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        }
    }

    /// Query the optional Anthropic usage endpoint through the host [`HttpCredentialBroker`].
    ///
    /// - Returns `Ok(None)` when the target host indicates the endpoint does not exist
    ///   (`404`, `405`, `410`, `501`) or returns an empty 2xx body.
    /// - Returns `Err(AnthropicError::HttpStatus { .. })` on auth/rate-limit/server errors
    ///   (e.g. `401`, `403`, `429`, `500`).
    /// - Merges any `anthropic-ratelimit-*` headers returned on the response into the parsed
    ///   [`ProviderQuotaSnapshot`].
    pub async fn fetch_usage(&self) -> Result<Option<ProviderQuotaSnapshot>, AnthropicError> {
        let req = self.build_usage_http_request();
        let response = self
            .http_broker
            .execute_http(req)
            .await
            .map_err(AnthropicError::Broker)?;

        let now_unix_ms = self.clock.now_unix_ms();

        if matches!(response.status, 404 | 405 | 410 | 501) {
            return Ok(None);
        }

        if !(200..300).contains(&response.status) {
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&response.body);
            return Err(AnthropicError::HttpStatus {
                status: response.status,
                provider_code,
                body_excerpt,
            });
        }

        if response.body.iter().all(u8::is_ascii_whitespace) {
            return Ok(self.parse_headers(&response.headers));
        }

        let Some(mut snapshot) = Self::parse_usage_payload(
            &response.body,
            now_unix_ms,
            Some(self.config.account_affinity.clone()),
        )?
        else {
            return Ok(self.parse_headers(&response.headers));
        };

        if let Some(header_snapshot) =
            Self::parse_rate_limit_headers(&response.headers, now_unix_ms)
        {
            if snapshot.unified_status.is_none() {
                snapshot.unified_status = header_snapshot.unified_status;
            }
            if snapshot.representative_claim.is_none() {
                snapshot.representative_claim = header_snapshot.representative_claim;
            }
            if snapshot.slow_mode.is_none() {
                snapshot.slow_mode = header_snapshot.slow_mode;
            }
            if snapshot.retry_after_ms.is_none() {
                snapshot.retry_after_ms = header_snapshot.retry_after_ms;
            }
            for header_limit in header_snapshot.limits {
                if snapshot.limits.len() >= MAX_QUOTA_LIMITS {
                    break;
                }
                if !snapshot
                    .limits
                    .iter()
                    .any(|existing| existing.id == header_limit.id)
                {
                    snapshot.limits.push(header_limit);
                }
            }
        }

        Ok(Some(snapshot))
    }
}

/// Derive Anthropic's `/api/oauth/usage` URL from a configured Messages API endpoint URL
/// while preserving any custom host or proxy path prefix.
pub fn usage_endpoint_url(messages_endpoint: &str) -> Result<String, AnthropicError> {
    let trimmed = messages_endpoint.trim();
    if trimmed.is_empty() || !(trimmed.starts_with("https://") || trimmed.starts_with("http://")) {
        return Err(AnthropicError::InvalidConfig(
            "endpoint_url must start with https:// or http://".to_owned(),
        ));
    }
    let without_query = trimmed.split(['?', '#']).next().unwrap_or(trimmed);
    let without_trailing = without_query.trim_end_matches('/');
    let lower = without_trailing.to_ascii_lowercase();

    if lower.ends_with(ANTHROPIC_USAGE_ENDPOINT_PATH) {
        return Ok(without_trailing.to_owned());
    }

    let base_len = if lower.ends_with("/v1/messages") {
        without_trailing.len().saturating_sub("/v1/messages".len())
    } else if lower.ends_with("/api/oauth") {
        without_trailing.len().saturating_sub("/api/oauth".len())
    } else if lower.ends_with("/v1") {
        without_trailing.len().saturating_sub("/v1".len())
    } else {
        without_trailing.len()
    };

    let root = without_trailing.get(..base_len).unwrap_or(without_trailing);
    Ok(format!("{root}{ANTHROPIC_USAGE_ENDPOINT_PATH}"))
}

#[cfg(test)]
mod tests {
    use super::usage_endpoint_url;

    #[test]
    fn usage_endpoint_url_normalizes_messages_and_proxy_prefixes() {
        assert_eq!(
            usage_endpoint_url("https://api.anthropic.com/v1/messages").unwrap(),
            "https://api.anthropic.com/api/oauth/usage"
        );
        assert_eq!(
            usage_endpoint_url("https://proxy.example/anthropic/v1/messages/").unwrap(),
            "https://proxy.example/anthropic/api/oauth/usage"
        );
        assert_eq!(
            usage_endpoint_url("https://api.anthropic.com/api/oauth").unwrap(),
            "https://api.anthropic.com/api/oauth/usage"
        );
        assert!(usage_endpoint_url("ftp://api.anthropic.com/v1/messages").is_err());
    }
}
