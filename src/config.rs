//! Configuration, auth mode, epoch fencing, clock abstraction, and checked `LogicalCallId`
//! allocation for `oms-provider-anthropic` (RFC-0001 §2.2, §4.3, §4.4 Slot 1, R19).

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, LogicalCallId, PolicyEpoch, ProviderAccountAffinity,
    RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
};
use serde::{Deserialize, Serialize};

use crate::error::AnthropicError;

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

/// Default per-request HTTP timeout in milliseconds.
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
}

impl AnthropicThinkingConfig {
    /// Construct an enabled extended-thinking configuration with an explicit token budget.
    pub const fn enabled_with_budget(budget_tokens: u32) -> Self {
        Self {
            enabled: true,
            budget_tokens: Some(budget_tokens),
            interleaved: true,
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
    /// Model compatibility class scoped into [`ReplayCompatibilityKey`].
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
    /// Request timeout in milliseconds passed to the HTTP broker.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Whether to request SSE streaming (`"stream": true`).
    #[serde(default = "default_true")]
    pub stream: bool,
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

    /// Validate structural and security invariants of this configuration.
    pub fn validate(&self) -> Result<(), AnthropicError> {
        let url = self.endpoint_url.trim();
        if url.is_empty() {
            return Err(AnthropicError::InvalidConfig(
                "endpoint_url must not be empty".to_owned(),
            ));
        }
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            return Err(AnthropicError::InvalidConfig(format!(
                "endpoint_url `{url}` must start with https:// or http://"
            )));
        }
        if self.model.trim().is_empty() {
            return Err(AnthropicError::InvalidConfig(
                "model must not be empty".to_owned(),
            ));
        }
        if self.anthropic_version.trim().is_empty() {
            return Err(AnthropicError::InvalidConfig(
                "anthropic_version must not be empty".to_owned(),
            ));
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
    /// (signed thinking, redacted thinking, native compaction, and call correlations).
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: ANTHROPIC_MESSAGES_API_FAMILY.to_owned(),
            endpoint: self.endpoint_url.clone(),
            account_scope: self.account_affinity.clone(),
            model_compat_class: self.compat_class.clone(),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

/// Snapshot of runtime fencing epochs stamped onto every [`oms_contracts::HttpBrokerRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochSnapshot {
    pub lease_epoch: LeaseEpoch,
    pub policy_epoch: PolicyEpoch,
    pub capability_epoch: CapabilityEpoch,
}

impl Default for EpochSnapshot {
    fn default() -> Self {
        Self {
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }
    }
}

/// Live source of runtime fencing epochs (`lease_epoch`, `policy_epoch`, `capability_epoch`)
/// forwarded to [`oms_sdk::HttpCredentialBroker`] for dispatch-time revalidation.
pub trait EpochProvider: Send + Sync {
    fn current_epochs(&self) -> EpochSnapshot;
}

/// Fixed epoch provider returning a constant [`EpochSnapshot`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StaticEpochProvider {
    snapshot: EpochSnapshot,
}

impl StaticEpochProvider {
    pub const fn new(snapshot: EpochSnapshot) -> Self {
        Self { snapshot }
    }
}

impl EpochProvider for StaticEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        self.snapshot
    }
}

/// Thread-safe mutable epoch provider suitable for live `oms-runtime` integration.
#[derive(Debug)]
#[expect(
    clippy::struct_field_names,
    reason = "field names mirror the `EpochSnapshot` fields they store"
)]
pub struct AtomicEpochProvider {
    lease_epoch: AtomicU64,
    policy_epoch: AtomicU64,
    capability_epoch: AtomicU64,
}

impl AtomicEpochProvider {
    pub const fn new(initial: EpochSnapshot) -> Self {
        Self {
            lease_epoch: AtomicU64::new(initial.lease_epoch.as_u64()),
            policy_epoch: AtomicU64::new(initial.policy_epoch.as_u64()),
            capability_epoch: AtomicU64::new(initial.capability_epoch.as_u64()),
        }
    }

    pub fn set(&self, snapshot: EpochSnapshot) {
        self.lease_epoch
            .store(snapshot.lease_epoch.as_u64(), Ordering::Release);
        self.policy_epoch
            .store(snapshot.policy_epoch.as_u64(), Ordering::Release);
        self.capability_epoch
            .store(snapshot.capability_epoch.as_u64(), Ordering::Release);
    }
}

impl Default for AtomicEpochProvider {
    fn default() -> Self {
        Self::new(EpochSnapshot::default())
    }
}

impl EpochProvider for AtomicEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        EpochSnapshot {
            lease_epoch: LeaseEpoch::new(self.lease_epoch.load(Ordering::Acquire)),
            policy_epoch: PolicyEpoch::new(self.policy_epoch.load(Ordering::Acquire)),
            capability_epoch: CapabilityEpoch::new(self.capability_epoch.load(Ordering::Acquire)),
        }
    }
}

/// Time source abstraction used for acknowledgment timestamps.
pub trait Clock: Send + Sync {
    fn now_unix_ms(&self) -> u64;
}

/// Wall-clock [`Clock`] backed by [`SystemTime::now`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_unix_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
            })
    }
}

/// Deterministic controllable [`Clock`] for tests.
#[derive(Debug)]
pub struct FixedClock {
    now_ms: AtomicU64,
}

impl FixedClock {
    pub const fn new(initial_unix_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_unix_ms),
        }
    }

    pub fn set_unix_ms(&self, unix_ms: u64) {
        self.now_ms.store(unix_ms, Ordering::Release);
    }

    pub fn advance_ms(&self, delta_ms: u64) {
        let mut current = self.now_ms.load(Ordering::Acquire);
        loop {
            let next = current.saturating_add(delta_ms);
            match self.now_ms.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }
}

impl Clock for FixedClock {
    fn now_unix_ms(&self) -> u64 {
        self.now_ms.load(Ordering::Acquire)
    }
}

/// Checked, monotonic, non-wrapping allocator for internal [`LogicalCallId`]s (RFC-0001 §2.2, B4).
#[derive(Debug)]
pub struct LogicalCallIdAllocator {
    next_id: AtomicU64,
}

impl LogicalCallIdAllocator {
    /// Create an allocator starting from `first_id` (must be non-zero).
    pub const fn new(first_id: LogicalCallId) -> Self {
        Self {
            next_id: AtomicU64::new(first_id.as_u64()),
        }
    }

    /// Allocate the next unique [`LogicalCallId`] using checked non-wrapping arithmetic.
    ///
    /// Never wraps or reuses an identifier.
    pub fn allocate(&self) -> Result<LogicalCallId, AnthropicError> {
        let mut current = self.next_id.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return Err(AnthropicError::IdOverflow(
                    "logical_call_id counter exhausted (u64::MAX reached)".to_owned(),
                ));
            }
            let next = current.checked_add(1).unwrap_or(0);
            match self.next_id.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(LogicalCallId::new(current)),
                Err(observed) => current = observed,
            }
        }
    }
}

impl Default for LogicalCallIdAllocator {
    fn default() -> Self {
        Self::new(LogicalCallId::initial())
    }
}
