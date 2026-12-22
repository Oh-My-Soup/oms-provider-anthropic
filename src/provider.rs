//! [`AnthropicMessagesProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    HttpBrokerRequest, LogicalCallId, ProjectionConstraints, ProviderEvent, ProviderRequestPlan,
    ProviderTurnResult,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use serde_json::Value;
use tokio::sync::mpsc;

use crate::{
    cache::compute_projection_constraints,
    config::{
        AnthropicMessagesConfig, Clock, EpochProvider, LogicalCallIdAllocator, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedMessagesRequest,
        encode_messages_request_with_options,
    },
    error::AnthropicError,
    parse::{ParseContext, is_sse_response, parse_messages_body, parse_messages_stream},
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
};

/// Anthropic Messages API provider (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an opaque [`oms_contracts::SecretHandleId`].
/// - NEVER holds, stores, inspects, or logs raw API keys or OAuth tokens.
/// - Delegates credential header injection (`x-api-key` or `authorization: Bearer `) to the
///   host broker with explicit [`oms_contracts::RedirectPolicy`] enforcement (default `DenyAll`).
pub struct AnthropicMessagesProvider {
    config: AnthropicMessagesConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    replay_store: Arc<dyn ReplayPayloadStore>,
    logical_call_ids: LogicalCallIdAllocator,
}

impl AnthropicMessagesProvider {
    /// Construct a validated [`AnthropicMessagesProvider`] bound to the host
    /// [`HttpCredentialBroker`].
    pub fn new(
        config: AnthropicMessagesConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, AnthropicError> {
        config.validate()?;
        Ok(Self {
            config,
            http_broker,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            replay_store: Arc::new(InMemoryReplayPayloadStore::new()),
            logical_call_ids: LogicalCallIdAllocator::default(),
        })
    }

    /// Supply a live runtime [`EpochProvider`] stamped on every [`HttpBrokerRequest`].
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    /// Supply a deterministic [`Clock`] (e.g., [`crate::FixedClock`] for tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Supply an optional [`ContributionResolver`] for frozen [`oms_contracts::InjectionReceipt`]s.
    pub fn with_contribution_resolver(mut self, resolver: Arc<dyn ContributionResolver>) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    /// Supply an explicit [`ReplayPayloadStore`] for verbatim signed thinking / compaction blobs.
    pub fn with_replay_store(mut self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        self.replay_store = store;
        self
    }

    /// Start internal [`LogicalCallId`] allocation from a specific checked ID (e.g., on resume).
    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    /// Borrow the provider's immutable configuration.
    pub fn config(&self) -> &AnthropicMessagesConfig {
        &self.config
    }

    /// Access the provider's [`ReplayPayloadStore`] backing immutable `ReplayAttachment`s.
    pub fn replay_store(&self) -> &Arc<dyn ReplayPayloadStore> {
        &self.replay_store
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded Anthropic Messages request.
    ///
    /// Strictly passes [`AnthropicMessagesConfig::secret_handle`] to the host broker using
    /// `x-api-key` (or `authorization` + `"Bearer "` for OAuth) and NEVER embeds raw
    /// credentials in `headers` or `body`.
    pub fn build_http_request(
        &self,
        encoded: &EncodedMessagesRequest,
    ) -> Result<HttpBrokerRequest, AnthropicError> {
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert(
            "accept".to_owned(),
            if self.config.stream {
                "text/event-stream, application/json".to_owned()
            } else {
                "application/json".to_owned()
            },
        );
        headers.insert(
            "anthropic-version".to_owned(),
            self.config.anthropic_version.clone(),
        );
        if !encoded.required_betas.is_empty() {
            headers.insert(
                "anthropic-beta".to_owned(),
                encoded.required_betas.join(","),
            );
        }

        let epochs = self.epoch_provider.current_epochs();

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: self.config.endpoint_url.clone(),
            headers,
            // Send exact verbatim wire bytes directly without re-serializing through `Value`!
            body: encoded.body_bytes.clone(),
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some(self.config.auth_mode.credential_header().to_owned()),
            credential_prefix: self
                .config
                .auth_mode
                .credential_prefix()
                .map(ToOwned::to_owned),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Compute provider-specific [`ProjectionConstraints`] reporting exact flat
    /// provider-visible `cacheable_block_positions`, `warm_prefix_boundaries`, atomic
    /// `(tool_use, tool_result)` exchange groups, and protected signed-block/compaction spans.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, AnthropicError> {
        let mut encode_opts = EncodeOptions::new().with_replay_store(self.replay_store.as_ref());
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        let encoded = encode_messages_request_with_options(&self.config, plan, &encode_opts)?;
        Ok(compute_projection_constraints(
            &self.config,
            plan,
            &encoded.cache_plan,
        ))
    }

    /// Execute a streaming provider turn returning the strongly typed [`AnthropicError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AnthropicError> {
        let mut encode_opts = EncodeOptions::new().with_replay_store(self.replay_store.as_ref());
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }

        let encoded = encode_messages_request_with_options(&self.config, &plan, &encode_opts)?;
        let http_req = self.build_http_request(&encoded)?;

        let http_resp = self
            .http_broker
            .execute_http(http_req)
            .await
            .map_err(AnthropicError::Broker)?;

        if !(200..300).contains(&http_resp.status) {
            let (provider_code, body_excerpt) = parse_http_error_excerpt(&http_resp.body);
            return Err(AnthropicError::HttpStatus {
                status: http_resp.status,
                provider_code,
                body_excerpt,
            });
        }

        let parse_ctx = ParseContext {
            turn_id: plan.turn_id,
            covered_entries: encoded.covered_entries,
            base_projection_digest: encoded.next_projection_digest,
            compatibility_key: encoded.compatibility_key,
            now_unix_ms: self.clock.now_unix_ms(),
        };

        if is_sse_response(&http_resp.headers, &http_resp.body) {
            parse_messages_stream(
                &http_resp.body,
                &parse_ctx,
                &self.logical_call_ids,
                Some(self.replay_store.as_ref()),
                &event_tx,
            )
            .await
        } else {
            parse_messages_body(
                &http_resp.body,
                &parse_ctx,
                &self.logical_call_ids,
                Some(self.replay_store.as_ref()),
                &event_tx,
            )
            .await
        }
    }
}

#[async_trait]
impl Provider for AnthropicMessagesProvider {
    fn provider_id(&self) -> &str {
        PROVIDER_MODULE_ID
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        self.compute_projection_constraints(plan)
            .map_err(SdkError::from)
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed(plan, event_tx)
            .await
            .map_err(SdkError::from)
    }
}

fn parse_http_error_excerpt(body: &[u8]) -> (Option<String>, String) {
    const MAX_JSON_ERROR_BYTES: usize = 256 * 1024;
    if body.len() <= MAX_JSON_ERROR_BYTES {
        if let Ok(val) = serde_json::from_slice::<Value>(body) {
            if let Some(err) = val.get("error") {
                let code = err
                    .get("type")
                    .or_else(|| err.get("code"))
                    .and_then(Value::as_str)
                    .map(|raw_code| crate::error::scrub_and_truncate_excerpt(raw_code, 128));
                if let Some(msg) = err.get("message").and_then(Value::as_str) {
                    return (code, crate::error::scrub_and_truncate_excerpt(msg, 512));
                }
            }
        }
    }
    let slice = body.chunks(8 * 1024).next().unwrap_or_default();
    let text = String::from_utf8_lossy(slice);
    (
        None,
        crate::error::scrub_and_truncate_excerpt(text.trim(), 512),
    )
}
