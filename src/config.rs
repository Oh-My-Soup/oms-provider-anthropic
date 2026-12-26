//! Configuration and auth mode for `oms-provider-anthropic`, and the shared epoch, clock and
//! `LogicalCallId` sources it uses (RFC-0001 §2.2, §4.3, §4.4 Slot 1, R19).

use oms_contracts::{
    ProviderAccountAffinity, RedirectPolicy, ReplayCompatibilityKey, SecretHandleId, ServiceTier,
};
pub use oms_provider_support::{LogicalCallIdAllocator, RetryPolicy};
pub use oms_sdk::{
    AtomicEpochProvider, Clock, EpochProvider, EpochSnapshot, FixedClock, StaticEpochProvider,
    SystemClock,
};
use serde::{Deserialize, Serialize};
use url::Url;

use crate::{
    endpoint_url::{sanitize_endpoint_for_compatibility_key, validate_endpoint_url},
    error::AnthropicError,
    keepalive::AnthropicCacheKeepaliveMode,
    slow_mode::{AnthropicContextWindow, AnthropicSlowMode},
    stream_filter::{AnthropicStreamFilterConfig, StreamHealConfig, ThinkingLoopConfig},
    thinking::AnthropicEffort,
};
pub use crate::{
    keepalive::{CACHE_KEEPALIVE_BETA, OAUTH_AUTH_BETA},
    slow_mode::{EXTENDED_CONTEXT_1M_BETA, FAST_MODE_BETA},
};

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const PROVIDER_MODULE_ID: &str = "oms/provider-anthropic";

/// Package version of `oms-provider-anthropic`.
pub const PROVIDER_VERSION: &str = "0.1.0";

/// API family tag embedded in [`ReplayCompatibilityKey`].
pub const ANTHROPIC_MESSAGES_API_FAMILY: &str = "anthropic_messages";

/// Default Anthropic Messages API endpoint URL.
pub const DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT: &str = "https://api.anthropic.com/v1/messages";

/// Default `anthropic-version` wire header value.
pub const DEFAULT_ANTHROPIC_VERSION: &str = "2023-06-01";

/// Default model compatibility class for [`ReplayCompatibilityKey`].
pub const DEFAULT_COMPAT_CLASS: &str = "anthropic-messages-v1";

/// Default request/response encoding revision for [`ReplayCompatibilityKey`].
pub const DEFAULT_ENCODING_REV: &str = "messages-v1";

/// Default `max_tokens` ceiling required by Anthropic Messages API.
pub const DEFAULT_MAX_TOKENS: u32 = 8_192;

/// Default for [`AnthropicMessagesConfig::timeout_ms`].
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Anthropic beta token for interleaved extended thinking.
pub const INTERLEAVED_THINKING_BETA: &str = "interleaved-thinking-2025-05-14";

/// Anthropic beta token for signed native compaction blocks.
pub const COMPACTION_BETA: &str = "compact-2026-09-04";

/// Anthropic beta token for legacy encrypted threshold compaction replay.
pub const LEGACY_COMPACTION_BETA: &str = "compact-2026-01-12";

/// Anthropic beta token for 1-hour extended prompt cache TTL.
pub const EXTENDED_CACHE_TTL_BETA: &str = "extended-cache-ttl-2025-04-11";

/// Hard upper bound of `cache_control` breakpoints Anthropic counts per request
/// (system blocks, tool definitions, and message content blocks combined).
pub const MAX_CACHE_BREAKPOINTS: usize = 4;

/// Approximate provider-visible content-block lookback window Anthropic evaluates
/// backwards from each cache breakpoint.
pub const CACHE_LOOKBACK_BLOCKS: usize = 20;

/// Brokered authentication header convention for Anthropic endpoints.
///
/// The provider NEVER holds raw secrets; it only tells [`oms_sdk::HttpCredentialBroker`]
/// which header name and optional prefix to populate from [`SecretHandleId`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnthropicAuthMode {
    /// Standard Anthropic API key injected by the broker into `x-api-key`.
    #[default]
    ApiKey,
    /// OAuth bearer token injected by the broker into `authorization` with `"Bearer "` prefix.
    OAuthBearer,
}

impl AnthropicAuthMode {
    /// Header name passed to [`oms_contracts::HttpBrokerRequest::credential_header`].
    pub const fn credential_header(self) -> &'static str {
        match self {
            Self::ApiKey => "x-api-key",
            Self::OAuthBearer => "authorization",
        }
    }

    /// Optional prefix passed to [`oms_contracts::HttpBrokerRequest::credential_prefix`].
    pub const fn credential_prefix(self) -> Option<&'static str> {
        match self {
            Self::ApiKey => None,
            Self::OAuthBearer => Some("Bearer "),
        }
    }
}

/// Ephemeral prompt-cache TTL attached to Anthropic `cache_control` breakpoints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnthropicCacheTtl {
    /// Standard 5-minute ephemeral cache (`{"type":"ephemeral"}`).
    #[default]
    Default5m,
    /// Extended 1-hour ephemeral cache (`{"type":"ephemeral","ttl":"1h"}`),
    /// which requires the `extended-cache-ttl-2025-04-11` beta header.
    Extended1h,
}

/// Extended thinking configuration sent on Anthropic Messages requests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicThinkingConfig {
    /// Whether extended thinking is enabled.
    pub enabled: bool,
    /// Optional thinking token budget (`thinking.budget_tokens`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u32>,
    /// Whether to advertise the interleaved-thinking beta header.
    #[serde(default = "default_true")]
    pub interleaved: bool,
    /// Effort level sent with thinking (`output_config.effort`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<AnthropicEffort>,
}

impl AnthropicThinkingConfig {
    /// Construct an enabled extended-thinking configuration with an explicit token budget.
    pub const fn enabled_with_budget(budget_tokens: u32) -> Self {
        Self {
            enabled: true,
            budget_tokens: Some(budget_tokens),
            interleaved: true,
            effort: None,
        }
    }

    /// Construct adaptive thinking. Claude decides how much to think, and thinks between tool
    /// calls without a beta header.
    pub const fn adaptive(effort: AnthropicEffort) -> Self {
        Self {
            enabled: true,
            budget_tokens: None,
            interleaved: false,
            effort: Some(effort),
        }
    }
}

/// Configuration for [`crate::AnthropicMessagesProvider`].
///
/// Strictly holds an opaque [`SecretHandleId`] rather than raw API keys or OAuth
/// bearer tokens (RFC-0001 §4.3, R19, B5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicMessagesConfig {
    /// Target Anthropic Messages API endpoint URL.
    pub endpoint_url: String,
    /// Default model identifier (used when `ProviderRequestPlan::model` is empty).
    pub model: String,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque host-brokered secret handle (NEVER raw API key bytes!).
    pub secret_handle: SecretHandleId,
    /// Brokered credential header mode (`x-api-key` vs `authorization: Bearer `).
    #[serde(default)]
    pub auth_mode: AnthropicAuthMode,
    /// `anthropic-version` header value (defaults to `"2023-06-01"`).
    #[serde(default = "default_anthropic_version")]
    pub anthropic_version: String,
    /// Compatibility class scoped into [`ReplayCompatibilityKey`] together with the model family.
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    pub encoding_rev: String,
    /// Required Anthropic `max_tokens` output ceiling.
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    /// Optional system prompt prepended into top-level `system` text blocks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_override: Option<String>,
    /// Optional extended thinking configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<AnthropicThinkingConfig>,
    /// Enable the 4-breakpoint, 20-block lookback ephemeral prompt cache planner.
    #[serde(default = "default_true")]
    pub enable_prompt_caching: bool,
    /// TTL mode for emitted `cache_control` breakpoints.
    #[serde(default)]
    pub cache_ttl: AnthropicCacheTtl,
    /// Advertise the Anthropic compaction beta header proactively even before compaction replay.
    #[serde(default)]
    pub enable_compaction_beta: bool,
    /// Additional explicit `anthropic-beta` tokens requested by the caller.
    #[serde(default)]
    pub extra_betas: Vec<String>,
    /// Redirect reauthorization policy passed to [`oms_sdk::HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Longest wait for the response headers and for each next part of the body, in milliseconds.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Whether to request SSE streaming (`"stream": true`).
    #[serde(default = "default_true")]
    pub stream: bool,
    /// Bounded pre-delta retry policy for transient HTTP failures and benign empty completions.
    #[serde(default)]
    pub retry_policy: RetryPolicy,
    /// Default serving tier hint (`Default`, `Fast`, `UltraFast`, `Slow`) when a request does not
    /// supply a per-turn [`oms_contracts::ModelRequestOptions::service_tier`].
    #[serde(default)]
    pub service_tier: ServiceTier,
    /// Explicit `/slow` slow-mode opt-in stamping `service_tier: "standard_only"` and
    /// `anthropic-usage-limit: slow`.
    #[serde(default)]
    pub slow_mode: AnthropicSlowMode,
    /// Explicit `/extended-context` 1M context window opt-in advertising
    /// [`EXTENDED_CONTEXT_1M_BETA`] (`context-1m-2025-08-07`).
    #[serde(default)]
    pub extended_context: AnthropicContextWindow,
    /// Opt-in advertisement of [`CACHE_KEEPALIVE_BETA`] (`cache-keepalive-2026-09-03`) on
    /// prompt-cached requests.
    #[serde(default)]
    pub cache_keepalive: AnthropicCacheKeepaliveMode,
    /// Configurable streaming filters (`ThinkingLoopDetector` and `StreamMarkupHealer`).
    /// Skipped during serde serialization/deserialization and defaults to disabled.
    #[serde(skip)]
    pub stream_filters: AnthropicStreamFilterConfig,
}

fn default_anthropic_version() -> String {
    DEFAULT_ANTHROPIC_VERSION.to_owned()
}

const fn default_max_tokens() -> u32 {
    DEFAULT_MAX_TOKENS
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

const fn default_true() -> bool {
    true
}

impl AnthropicMessagesConfig {
    /// Create a new configuration with secure defaults (`RedirectPolicy::DenyAll`,
    /// `anthropic-version: 2023-06-01`, `x-api-key` brokered auth, prompt caching enabled,
    /// SSE streaming enabled).
    pub fn new(
        endpoint_url: impl Into<String>,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
            model: model.into(),
            account_affinity,
            secret_handle,
            auth_mode: AnthropicAuthMode::ApiKey,
            anthropic_version: DEFAULT_ANTHROPIC_VERSION.to_owned(),
            compat_class: DEFAULT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_ENCODING_REV.to_owned(),
            max_tokens: DEFAULT_MAX_TOKENS,
            system_override: None,
            thinking: None,
            enable_prompt_caching: true,
            cache_ttl: AnthropicCacheTtl::Default5m,
            enable_compaction_beta: false,
            extra_betas: Vec::new(),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            stream: true,
            retry_policy: RetryPolicy::default(),
            service_tier: ServiceTier::Default,
            slow_mode: AnthropicSlowMode::Disabled,
            extended_context: AnthropicContextWindow::Standard,
            cache_keepalive: AnthropicCacheKeepaliveMode::Disabled,
            stream_filters: AnthropicStreamFilterConfig::disabled(),
        }
    }

    pub fn with_auth_mode(mut self, auth_mode: AnthropicAuthMode) -> Self {
        self.auth_mode = auth_mode;
        self
    }

    pub fn with_anthropic_version(mut self, version: impl Into<String>) -> Self {
        self.anthropic_version = version.into();
        self
    }

    pub fn with_compat_class(mut self, compat_class: impl Into<String>) -> Self {
        self.compat_class = compat_class.into();
        self
    }

    pub fn with_encoding_rev(mut self, encoding_rev: impl Into<String>) -> Self {
        self.encoding_rev = encoding_rev.into();
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    pub fn with_system_override(mut self, system: impl Into<String>) -> Self {
        self.system_override = Some(system.into());
        self
    }

    pub fn with_thinking(mut self, thinking: AnthropicThinkingConfig) -> Self {
        self.thinking = Some(thinking);
        self
    }

    pub fn with_prompt_caching(mut self, enabled: bool) -> Self {
        self.enable_prompt_caching = enabled;
        self
    }

    pub fn with_cache_ttl(mut self, ttl: AnthropicCacheTtl) -> Self {
        self.cache_ttl = ttl;
        self
    }

    pub fn with_compaction_beta(mut self, enabled: bool) -> Self {
        self.enable_compaction_beta = enabled;
        self
    }

    pub fn with_extra_beta(mut self, beta: impl Into<String>) -> Self {
        self.extra_betas.push(beta.into());
        self
    }

    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    /// Configure the bounded pre-delta [`RetryPolicy`] for transient HTTP and empty-completion
    /// retries.
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Configure the default [`ServiceTier`] hint for turns without a per-request override.
    pub const fn with_service_tier(mut self, service_tier: ServiceTier) -> Self {
        self.service_tier = service_tier;
        self
    }

    /// Opt requests in or out of `/slow` mode (`service_tier: "standard_only"` and
    /// `anthropic-usage-limit: slow`).
    pub const fn with_slow_mode(mut self, enabled: bool) -> Self {
        self.slow_mode = AnthropicSlowMode::from_bool(enabled);
        self
    }

    /// Opt requests in or out of `/extended-context` (advertises `context-1m-2025-08-07` beta).
    pub const fn with_extended_context(mut self, enabled: bool) -> Self {
        self.extended_context = AnthropicContextWindow::from_bool(enabled);
        self
    }

    /// Opt requests in or out of advertising `cache-keepalive-2026-09-03`.
    pub const fn with_cache_keepalive(mut self, enabled: bool) -> Self {
        self.cache_keepalive = AnthropicCacheKeepaliveMode::from_bool(enabled);
        self
    }

    /// Configure streaming filters (`ThinkingLoopDetector` and `StreamMarkupHealer`).
    pub const fn with_stream_filters(
        mut self,
        stream_filters: AnthropicStreamFilterConfig,
    ) -> Self {
        self.stream_filters = stream_filters;
        self
    }

    /// Enable degenerate thinking-loop detection with `config`.
    pub const fn with_thinking_loop_detection(mut self, config: ThinkingLoopConfig) -> Self {
        self.stream_filters = self.stream_filters.with_thinking_loop(config);
        self
    }

    /// Enable visible-text stream markup healing with `config` (never modifies signed thinking).
    pub const fn with_stream_markup_healing(mut self, config: StreamHealConfig) -> Self {
        self.stream_filters = self.stream_filters.with_markup_healer(config);
        self
    }

    /// Validate structural and security invariants of this configuration.
    pub fn validate(&self) -> Result<(), AnthropicError> {
        validate_credential_free_endpoint(&self.endpoint_url, "endpoint_url")?;
        if self.model.is_empty()
            || self.model != self.model.trim()
            || self.model.chars().any(char::is_whitespace)
            || self.model.chars().any(char::is_control)
        {
            return Err(AnthropicError::InvalidConfig(
                "model must be non-empty and contain no whitespace or control characters"
                    .to_owned(),
            ));
        }
        validate_http_header_value("anthropic_version", &self.anthropic_version)?;
        for beta in &self.extra_betas {
            validate_beta_token(beta)?;
        }
        if self.compat_class.trim().is_empty() {
            return Err(AnthropicError::InvalidConfig(
                "compat_class must not be empty".to_owned(),
            ));
        }
        if self.encoding_rev.trim().is_empty() {
            return Err(AnthropicError::InvalidConfig(
                "encoding_rev must not be empty".to_owned(),
            ));
        }
        if self.max_tokens == 0 {
            return Err(AnthropicError::InvalidConfig(
                "max_tokens must be greater than zero".to_owned(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(AnthropicError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        if let Some(ref thinking) = self.thinking {
            if thinking.enabled {
                if let Some(budget) = thinking.budget_tokens {
                    if budget == 0 {
                        return Err(AnthropicError::InvalidConfig(
                            "thinking.budget_tokens must be greater than zero when set".to_owned(),
                        ));
                    }
                }
            }
        }
        // RFC-0001 R19 / B5: Provider enforces strict redirect policies (DenyAll or SameOriginOnly).
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(AnthropicError::InvalidConfig(
                    "Anthropic Messages provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Derive the full [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s
    /// (signed thinking, redacted thinking, native compaction, and call correlations) of the
    /// configured model.
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        self.compatibility_key_for_model(&self.model)
    }

    /// Derive the [`ReplayCompatibilityKey`] for `model`, which a request plan can choose.
    pub fn compatibility_key_for_model(&self, model: &str) -> ReplayCompatibilityKey {
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: ANTHROPIC_MESSAGES_API_FAMILY.to_owned(),
            endpoint: sanitize_endpoint_for_compatibility_key(&self.endpoint_url),
            account_scope: self.account_affinity.clone(),
            model_compat_class: format!("{}:{}", self.compat_class, model_family(model)),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

fn validate_http_header_value(field: &str, value: &str) -> Result<(), AnthropicError> {
    if value.is_empty()
        || value != value.trim()
        || value.bytes().any(|byte| byte < 0x21 || byte == 0x7f)
    {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field} must contain only visible non-whitespace header characters"
        )));
    }
    Ok(())
}

fn validate_beta_token(value: &str) -> Result<(), AnthropicError> {
    if value.is_empty()
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(AnthropicError::InvalidConfig(
            "extra_betas entries must be non-empty HTTP tokens without separators or control characters"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Validate an endpoint before it can cross the credential broker boundary, rejecting URL-carried
/// credentials without ever echoing the URL or query value in diagnostics.
pub(crate) fn validate_credential_free_endpoint(
    url: &str,
    field_name: &str,
) -> Result<(), AnthropicError> {
    validate_endpoint_url(url, field_name)?;
    let parsed = Url::parse(url)
        .map_err(|_| AnthropicError::InvalidConfig(format!("invalid {field_name}")))?;

    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} must not contain embedded userinfo"
        )));
    }
    if parsed
        .query_pairs()
        .any(|(name, _)| is_credential_query_param(&name))
    {
        return Err(AnthropicError::InvalidConfig(format!(
            "{field_name} must not contain credentials in the query; use a secret handle"
        )));
    }
    Ok(())
}

/// Whether a query parameter with this name can hold a credential.
///
/// The end of the name decides, because gateways choose their own prefix, as in `x-api-key`.
fn is_credential_query_param(name: &str) -> bool {
    let name = name.trim().to_ascii_lowercase();
    [
        "key",
        "token",
        "signature",
        "credential",
        "secret",
        "password",
        "authorization",
    ]
    .iter()
    .any(|suffix| name.ends_with(suffix))
}

/// Model family of `model`: its name without a release date or `-latest`.
///
/// Signed blocks are only replayed to the family that produced them.
pub fn model_family(model: &str) -> String {
    let name = model.trim().to_ascii_lowercase();
    let is_date =
        |suffix: &str| suffix.len() == 8 && suffix.bytes().all(|byte| byte.is_ascii_digit());
    match name.rsplit_once('-') {
        Some((family, suffix)) if suffix == "latest" || is_date(suffix) => family.to_owned(),
        _ => name,
    }
}
