//! [`AnthropicMessagesProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions, ProjectionConstraints,
    ProviderEvent, ProviderRequestEnvelope, ProviderRequestPlan, ProviderTurnResult, ServiceTier,
};
use oms_provider_support::{
    EventGate, ImagePayloadResolver, PendingTurnCommit, PreDeltaAttemptOutcome, PreDeltaRetryError,
    ResponseBody, RetryPolicy, RetryableHttpOutcome, TokioRetrySleeper, TurnAckTracker,
    classify_http_response, execute_pre_delta_with_retry, run_pre_delta_turn,
    sleep_or_receiver_closed,
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

mod retry;

use self::retry::{
    SlowModeTurnBudget, classify_anthropic_turn_completion, classify_broker_error_generic,
    classify_compaction_parse_error, classify_parse_error, classify_pre_response_broker_error,
};
use crate::{
    compaction::{
        AnthropicCompactionOptions, AnthropicCompactionResult, EncodedCompactionRequest,
        encode_compaction_request, parse_compaction_response,
    },
    config::{
        AnthropicAuthMode, AnthropicMessagesConfig, Clock, EpochProvider, EpochSnapshot,
        LogicalCallIdAllocator, PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedMessagesRequest,
        encode_messages_request_with_options,
    },
    error::{AnthropicError, ERROR_FORMAT, is_anthropic_context_overflow},
    keepalive::{
        AnthropicCacheKeepalive, CacheKeepaliveConfig, extract_anthropic_request_id,
        response_has_active_cache_keepalive,
    },
    parse::{MessagesStreamParser, ParseContext, parse_messages_body_into_gate},
    projection_constraints::compute_projection_constraints,
    quota::{AnthropicQuotaFetcher, ProviderQuotaSnapshot},
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
    slow_mode::{
        ANTHROPIC_SLOW_USAGE_LIMIT, ANTHROPIC_USAGE_LIMIT_HEADER, AnthropicSlowModeFailure,
        AnthropicSlowModeHooks, AnthropicSlowModeSignal, parse_anthropic_slow_mode_headers,
    },
    stream_filter::{AnthropicStreamFilterConfig, StreamFilterReport},
};

#[derive(Debug, Default)]
struct ProviderTelemetry {
    latest_quota_snapshot: Option<ProviderQuotaSnapshot>,
    latest_slow_mode_signal: Option<AnthropicSlowModeSignal>,
    last_keepalive_request_id: Option<String>,
    last_stream_filter_report: Option<StreamFilterReport>,
}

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
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    replay_store: Arc<dyn ReplayPayloadStore>,
    logical_call_ids: LogicalCallIdAllocator,
    slow_mode_hooks: Option<Arc<dyn AnthropicSlowModeHooks>>,
    telemetry: Mutex<ProviderTelemetry>,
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
            image_resolver: None,
            replay_store: Arc::new(InMemoryReplayPayloadStore::new()),
            logical_call_ids: LogicalCallIdAllocator::default(),
            slow_mode_hooks: None,
            telemetry: Mutex::new(ProviderTelemetry::default()),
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

    /// Supply an optional [`ImagePayloadResolver`] for native multimodal
    /// [`oms_contracts::ContentBlock::ImageRef`] wire encoding.
    pub fn with_image_resolver(mut self, resolver: Arc<dyn ImagePayloadResolver>) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Override the bounded pre-delta [`RetryPolicy`] configured on this provider.
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.config.retry_policy = retry_policy;
        self
    }

    /// Override the configurable streaming filters (`ThinkingLoopDetector`, `StreamMarkupHealer`).
    pub const fn with_stream_filters(
        mut self,
        stream_filters: AnthropicStreamFilterConfig,
    ) -> Self {
        self.config.stream_filters = stream_filters;
        self
    }

    /// Supply caller-owned [`AnthropicSlowModeHooks`] for dynamic `/slow` lane negotiation.
    pub fn with_slow_mode_hooks(mut self, hooks: Arc<dyn AnthropicSlowModeHooks>) -> Self {
        self.slow_mode_hooks = Some(hooks);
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

    /// Latest [`ProviderQuotaSnapshot`] captured from Anthropic response rate-limit headers.
    pub fn latest_quota_snapshot(&self) -> Option<ProviderQuotaSnapshot> {
        self.telemetry
            .lock()
            .ok()
            .and_then(|guard| guard.latest_quota_snapshot.clone())
    }

    /// Latest [`AnthropicSlowModeSignal`] parsed from Anthropic response headers.
    pub fn latest_slow_mode_signal(&self) -> Option<AnthropicSlowModeSignal> {
        self.telemetry
            .lock()
            .ok()
            .and_then(|guard| guard.latest_slow_mode_signal.clone())
    }

    /// Last Anthropic `request_id` advertised with `anthropic-cache-keepalive: active`.
    pub fn last_keepalive_request_id(&self) -> Option<String> {
        self.telemetry
            .lock()
            .ok()
            .and_then(|guard| guard.last_keepalive_request_id.clone())
    }

    /// Stream filter summary recorded from the most recently finalized turn.
    pub fn last_stream_filter_report(&self) -> Option<StreamFilterReport> {
        self.telemetry
            .lock()
            .ok()
            .and_then(|guard| guard.last_stream_filter_report)
    }

    /// Construct an [`AnthropicQuotaFetcher`] sharing this provider's configuration, broker,
    /// clock, and epoch provider.
    pub fn quota_fetcher(&self) -> Result<AnthropicQuotaFetcher, AnthropicError> {
        Ok(
            AnthropicQuotaFetcher::new(self.config.clone(), Arc::clone(&self.http_broker))?
                .with_clock(Arc::clone(&self.clock))
                .with_epoch_provider(Arc::clone(&self.epoch_provider)),
        )
    }

    /// Construct a manual/tickable [`AnthropicCacheKeepalive`] controller bound to this provider's
    /// brokered credentials, clock, and epoch provider (not spawned until `.start()` is called).
    pub fn new_cache_keepalive(
        &self,
        request_id: impl Into<String>,
        keepalive_config: CacheKeepaliveConfig,
    ) -> Result<AnthropicCacheKeepalive, AnthropicError> {
        Ok(AnthropicCacheKeepalive::new(
            self.config.clone(),
            Arc::clone(&self.http_broker),
            request_id,
            keepalive_config,
        )?
        .with_clock(Arc::clone(&self.clock))
        .with_epoch_provider(Arc::clone(&self.epoch_provider)))
    }

    /// Construct and immediately start a background [`AnthropicCacheKeepalive`] controller with
    /// strict stop-on-drop cancellation and budget capping.
    pub fn start_cache_keepalive(
        &self,
        request_id: impl Into<String>,
        keepalive_config: CacheKeepaliveConfig,
        cancel: CancelSignal,
    ) -> Result<AnthropicCacheKeepalive, AnthropicError> {
        AnthropicCacheKeepalive::spawn(
            self.config.clone(),
            Arc::clone(&self.http_broker),
            Arc::clone(&self.epoch_provider),
            Arc::clone(&self.clock),
            cancel,
            request_id,
            keepalive_config,
        )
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
        Ok(self.build_http_request_with_options(
            encoded,
            self.epoch_provider.current_epochs(),
            None,
        ))
    }

    fn build_http_request_with_options(
        &self,
        encoded: &EncodedMessagesRequest,
        epochs: EpochSnapshot,
        slow_header_override: Option<bool>,
    ) -> HttpBrokerRequest {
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
        merge_safe_extra_headers(&mut headers, &encoded.extra_headers);
        if let Some(send_slow) = slow_header_override {
            if send_slow {
                headers.insert(
                    ANTHROPIC_USAGE_LIMIT_HEADER.to_owned(),
                    ANTHROPIC_SLOW_USAGE_LIMIT.to_owned(),
                );
            } else {
                headers.remove(ANTHROPIC_USAGE_LIMIT_HEADER);
            }
        }

        self.wrap_broker_post(
            self.config.endpoint_url.clone(),
            headers,
            // Send exact verbatim wire bytes directly without re-serializing through `Value`!
            encoded.body_bytes.clone(),
            epochs,
        )
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded Anthropic Beta remote compaction
    /// request.
    pub fn build_compaction_http_request(
        &self,
        encoded: &EncodedCompactionRequest,
    ) -> HttpBrokerRequest {
        self.build_compaction_http_request_with_epochs(
            encoded,
            self.epoch_provider.current_epochs(),
        )
    }

    fn build_compaction_http_request_with_epochs(
        &self,
        encoded: &EncodedCompactionRequest,
        epochs: EpochSnapshot,
    ) -> HttpBrokerRequest {
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert(
            "accept".to_owned(),
            "application/json, text/event-stream".to_owned(),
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
        merge_safe_extra_headers(&mut headers, &encoded.extra_headers);

        self.wrap_broker_post(
            encoded.endpoint_url.clone(),
            headers,
            encoded.body_bytes.clone(),
            epochs,
        )
    }

    fn wrap_broker_post(
        &self,
        url: String,
        headers: BTreeMap<String, String>,
        body: Vec<u8>,
        epochs: EpochSnapshot,
    ) -> HttpBrokerRequest {
        HttpBrokerRequest {
            method: "POST".to_owned(),
            url,
            headers,
            body,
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

    fn build_encode_options<'a>(
        &'a self,
        request_options: Option<&'a ModelRequestOptions>,
        include_images: bool,
    ) -> EncodeOptions<'a> {
        let mut encode_opts = EncodeOptions::new().with_replay_store(self.replay_store.as_ref());
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        if include_images {
            if let Some(ref resolver) = self.image_resolver {
                encode_opts = encode_opts.with_image_resolver(resolver.as_ref());
            }
        }
        if let Some(req_opts) = request_options {
            encode_opts = encode_opts.with_request_options(req_opts);
        }
        encode_opts
    }

    fn observe_response_headers(&self, headers: &BTreeMap<String, String>, is_success: bool) {
        let now_unix_ms = self.clock.now_unix_ms();
        let quota_snapshot = AnthropicQuotaFetcher::parse_rate_limit_headers(headers, now_unix_ms)
            .map(|mut snap| {
                snap.account_affinity = Some(self.config.account_affinity.clone());
                snap
            });
        let slow_signal = parse_anthropic_slow_mode_headers(headers);
        let keepalive_req_id = if is_success && response_has_active_cache_keepalive(headers) {
            extract_anthropic_request_id(headers)
        } else {
            None
        };

        if is_success {
            if let (Some(hooks), Some(signal)) = (&self.slow_mode_hooks, &slow_signal) {
                hooks.observe(signal, self.config.account_affinity.as_str());
            }
        }

        if let Ok(mut guard) = self.telemetry.lock() {
            if let Some(snap) = quota_snapshot {
                guard.latest_quota_snapshot = Some(snap);
            }
            if let Some(signal) = slow_signal {
                guard.latest_slow_mode_signal = Some(signal);
            }
            if is_success {
                guard.last_keepalive_request_id = keepalive_req_id;
            }
        }
    }

    fn record_filter_report(&self, report: StreamFilterReport) {
        if let Ok(mut guard) = self.telemetry.lock() {
            guard.last_stream_filter_report = Some(report);
        }
    }

    /// Compute provider-specific [`ProjectionConstraints`] reporting exact flat
    /// provider-visible `cacheable_block_positions`, `warm_prefix_boundaries`, atomic
    /// `(tool_use, tool_result)` exchange groups, and protected signed-block/compaction spans.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, AnthropicError> {
        // Projection constraints only need flat block positions; skip image payload reads/base64.
        let encode_opts = self.build_encode_options(None, false);
        let encoded = encode_messages_request_with_options(&self.config, plan, &encode_opts)?;
        Ok(compute_projection_constraints(
            &self.config,
            plan,
            &encoded.cache_plan,
        ))
    }

    /// Execute an Anthropic Beta on-demand remote compaction (`compact-2026-09-04`) through the
    /// brokered HTTP boundary with bounded pre-delta transient retries, persisting the signed
    /// `compaction` block as a durable [`oms_contracts::ReplayMode::NativeCompaction`]
    /// attachment in [`Self::replay_store`].
    pub async fn compact_remote(
        &self,
        plan: &ProviderRequestPlan,
        options: &AnthropicCompactionOptions,
    ) -> Result<AnthropicCompactionResult, AnthropicError> {
        let encode_opts = self.build_encode_options(options.request_options.as_ref(), true);
        let encoded = encode_compaction_request(&self.config, plan, &encode_opts, options)?;
        let epochs = self.epoch_provider.current_epochs();
        let policy = self.config.retry_policy;
        let cancel = CancelSignal::never();

        execute_pre_delta_with_retry(
            &policy,
            &cancel,
            self.clock.as_ref(),
            |delay| async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
            },
            |_attempt_number| self.execute_compaction_attempt(plan, &encoded, epochs),
        )
        .await
        .map_err(|retry_err| match retry_err {
            PreDeltaRetryError::Cancelled => {
                AnthropicError::Cancelled("compaction retry cancelled".to_owned())
            }
            PreDeltaRetryError::Attempt(err) => err,
        })
    }

    async fn execute_compaction_attempt(
        &self,
        plan: &ProviderRequestPlan,
        encoded: &EncodedCompactionRequest,
        epochs: EpochSnapshot,
    ) -> PreDeltaAttemptOutcome<AnthropicCompactionResult, AnthropicError> {
        let http_req = self.build_compaction_http_request_with_epochs(encoded, epochs);
        let response = match self.http_broker.execute_http_stream(http_req).await {
            Ok(resp) => resp,
            Err(sdk_err) => return classify_broker_error_generic(sdk_err),
        };

        let status = response.status;
        let is_success = (200..300).contains(&status);
        self.observe_response_headers(&response.headers, is_success);

        let http_outcome =
            classify_http_response(status, &response.headers, self.clock.now_unix_ms());
        let mut body = ResponseBody::new(response);

        match http_outcome {
            RetryableHttpOutcome::Success => {}
            RetryableHttpOutcome::Retryable {
                status,
                retry_after,
            } => {
                let (provider_code, body_excerpt) =
                    ERROR_FORMAT.read_http_error(&body.read_error_body().await);
                // `x-should-retry` can mark any status as retryable, but the same prompt is too
                // long again.
                let context_overflow =
                    is_anthropic_context_overflow(status, provider_code.as_deref(), &body_excerpt);
                let error = AnthropicError::HttpStatus {
                    status,
                    provider_code,
                    body_excerpt,
                    retryable: !context_overflow,
                    retry_after,
                };
                if context_overflow {
                    return PreDeltaAttemptOutcome::FatalError(error);
                }
                return PreDeltaAttemptOutcome::RetryableError {
                    error,
                    emitted_any_delta: false,
                    retry_after,
                };
            }
            RetryableHttpOutcome::NonRetryable { status } => {
                let (provider_code, body_excerpt) =
                    ERROR_FORMAT.read_http_error(&body.read_error_body().await);
                return PreDeltaAttemptOutcome::FatalError(AnthropicError::HttpStatus {
                    status,
                    provider_code,
                    body_excerpt,
                    retryable: false,
                    retry_after: None,
                });
            }
        }

        // Once HTTP 200 has arrived, transport errors must not automatically replay compaction.
        let is_sse = match body.is_sse().await {
            Ok(flag) => flag,
            Err(sdk_err) => {
                return PreDeltaAttemptOutcome::FatalError(AnthropicError::Broker(sdk_err));
            }
        };
        let raw_bytes = match body.read_to_end().await {
            Ok(bytes) => bytes,
            Err(sdk_err) => {
                return PreDeltaAttemptOutcome::FatalError(AnthropicError::Broker(sdk_err));
            }
        };

        match parse_compaction_response(
            &raw_bytes,
            is_sse,
            plan.turn_id,
            encoded,
            Some(self.replay_store.as_ref()),
        ) {
            Ok(result) => PreDeltaAttemptOutcome::Completed(result),
            Err(err) => classify_compaction_parse_error(err),
        }
    }

    /// Execute a streaming provider turn returning the strongly typed [`AnthropicError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AnthropicError> {
        self.stream_turn_with_options_typed(plan, ModelRequestOptions::new(), event_tx)
            .await
    }

    /// Execute a streaming provider turn with per-request [`ModelRequestOptions`] (service tier,
    /// cache retention, and sampling parameters) and bounded pre-delta transient HTTP and
    /// empty-completion retries (`R9`, `R13`, `R19`).
    pub async fn stream_turn_with_options_typed(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AnthropicError> {
        options.validate()?;
        let encode_opts = self.build_encode_options(Some(&options), true);
        let encoded = encode_messages_request_with_options(&self.config, &plan, &encode_opts)?;

        let epochs = self.epoch_provider.current_epochs();
        let policy = self.config.retry_policy;
        let cancel = CancelSignal::never();
        let sleeper = TokioRetrySleeper;
        let slow_budget = SlowModeTurnBudget::default();
        let latest_report: Mutex<Option<StreamFilterReport>> = Mutex::new(None);
        let slow_hooks_eligible = self.slow_mode_hooks.is_some()
            && match encoded.effective_service_tier {
                ServiceTier::Slow => true,
                ServiceTier::Default => self.config.auth_mode == AnthropicAuthMode::OAuthBearer,
                ServiceTier::Fast | ServiceTier::UltraFast => false,
            };

        let result = run_pre_delta_turn(
            &policy,
            &cancel,
            self.clock.as_ref(),
            &sleeper,
            &event_tx,
            |retry_err| match retry_err {
                PreDeltaRetryError::Cancelled => {
                    AnthropicError::Cancelled("pre-delta retry cancelled".to_owned())
                }
                PreDeltaRetryError::Attempt(err) => err,
            },
            AnthropicError::from,
            |_attempt_number, ack_tracker| {
                self.execute_single_attempt(
                    &plan,
                    &encoded,
                    epochs,
                    slow_hooks_eligible,
                    &slow_budget,
                    &latest_report,
                    &event_tx,
                    ack_tracker,
                )
            },
        )
        .await?;

        if let Ok(mut guard) = latest_report.lock() {
            if let Some(report) = guard.take() {
                self.record_filter_report(report);
            }
        }
        Ok(result)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "single attempt forwards frozen plan, epochs, slow-mode budget, report slot, event sink, and ack tracker"
    )]
    async fn execute_single_attempt(
        &self,
        plan: &ProviderRequestPlan,
        encoded: &EncodedMessagesRequest,
        epochs: EpochSnapshot,
        slow_hooks_eligible: bool,
        slow_budget: &SlowModeTurnBudget,
        latest_report: &Mutex<Option<StreamFilterReport>>,
        event_tx: &mpsc::Sender<ProviderEvent>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, AnthropicError> {
        let slow_lane = self.config.account_affinity.as_str();

        loop {
            if event_tx.is_closed() {
                return PreDeltaAttemptOutcome::FatalError(AnthropicError::StreamReceiverClosed);
            }

            let slow_header_override = if slow_hooks_eligible {
                self.slow_mode_hooks
                    .as_ref()
                    .map(|hooks| hooks.is_active(slow_lane))
            } else {
                None
            };

            let http_req =
                self.build_http_request_with_options(encoded, epochs, slow_header_override);
            let sent_slow = http_req
                .headers
                .get(ANTHROPIC_USAGE_LIMIT_HEADER)
                .is_some_and(|val| val.eq_ignore_ascii_case(ANTHROPIC_SLOW_USAGE_LIMIT));

            let response = match self.http_broker.execute_http_stream(http_req).await {
                Ok(resp) => resp,
                Err(sdk_err) => return classify_pre_response_broker_error(sdk_err),
            };

            let status = response.status;
            let is_success = (200..300).contains(&status);
            let slow_signal = parse_anthropic_slow_mode_headers(&response.headers);
            self.observe_response_headers(&response.headers, is_success);

            let http_outcome =
                classify_http_response(status, &response.headers, self.clock.now_unix_ms());
            let mut body = ResponseBody::new(response);

            match http_outcome {
                RetryableHttpOutcome::Success => {}
                RetryableHttpOutcome::Retryable {
                    status,
                    retry_after,
                } => {
                    let (provider_code, body_excerpt) =
                        ERROR_FORMAT.read_http_error(&body.read_error_body().await);
                    // `x-should-retry` can mark any status as retryable, but the same prompt is
                    // too long again.
                    let context_overflow = is_anthropic_context_overflow(
                        status,
                        provider_code.as_deref(),
                        &body_excerpt,
                    );
                    if context_overflow {
                        return PreDeltaAttemptOutcome::FatalError(AnthropicError::HttpStatus {
                            status,
                            provider_code,
                            body_excerpt,
                            retryable: false,
                            retry_after,
                        });
                    }

                    if slow_hooks_eligible && (status == 429 || status == 529) {
                        if let Some(ref hooks) = self.slow_mode_hooks {
                            let (waited_ms, attempts) = slow_budget.capacity_snapshot();
                            let failure = AnthropicSlowModeFailure {
                                lane: slow_lane.to_owned(),
                                http_status: Some(status),
                                overloaded: status == 529
                                    || provider_code.as_deref() == Some("overloaded_error"),
                                signal: slow_signal,
                                sent_slow,
                                waited_ms,
                                attempts,
                            };
                            if let Some(decision) = hooks.on_failure(&failure).await {
                                if let Some(delay) = slow_budget.try_consume(decision) {
                                    sleep_or_receiver_closed(delay, event_tx.clone()).await;
                                    continue;
                                }
                            }
                        }
                    }

                    return PreDeltaAttemptOutcome::RetryableError {
                        error: AnthropicError::HttpStatus {
                            status,
                            provider_code,
                            body_excerpt,
                            retryable: true,
                            retry_after,
                        },
                        emitted_any_delta: false,
                        retry_after,
                    };
                }
                RetryableHttpOutcome::NonRetryable { status } => {
                    let (provider_code, body_excerpt) =
                        ERROR_FORMAT.read_http_error(&body.read_error_body().await);
                    return PreDeltaAttemptOutcome::FatalError(AnthropicError::HttpStatus {
                        status,
                        provider_code,
                        body_excerpt,
                        retryable: false,
                        retry_after: None,
                    });
                }
            }

            let parse_ctx = ParseContext {
                turn_id: plan.turn_id,
                covered_entries: encoded.covered_entries.clone(),
                base_projection_digest: encoded.prefix_digest.clone(),
                compatibility_key: encoded.compatibility_key.clone(),
                now_unix_ms: self.clock.now_unix_ms(),
            };

            let replay_store = Some(self.replay_store.as_ref());
            let mut sink = EventGate::pre_delta_with_ack(event_tx, ack_tracker.clone());

            // Once HTTP 200 has arrived, transport errors must not automatically replay the turn.
            let is_sse = match body.is_sse().await {
                Ok(flag) => flag,
                Err(sdk_err) => {
                    return PreDeltaAttemptOutcome::FatalError(AnthropicError::Broker(sdk_err));
                }
            };

            let parse_result = if is_sse {
                let mut parser = MessagesStreamParser::with_filters(self.config.stream_filters);
                let mut stream_err: Option<AnthropicError> = None;
                loop {
                    match body.next_chunk().await {
                        Ok(Some(chunk)) => {
                            match parser
                                .push_chunk(&chunk, &parse_ctx, &self.logical_call_ids, &mut sink)
                                .await
                            {
                                Ok(true) => break,
                                Ok(false) => {}
                                Err(err) => {
                                    stream_err = Some(err);
                                    break;
                                }
                            }
                        }
                        Ok(None) => break,
                        Err(sdk_err) => {
                            return PreDeltaAttemptOutcome::FatalError(AnthropicError::Broker(
                                sdk_err,
                            ));
                        }
                    }
                }
                match stream_err {
                    Some(err) => Err(err),
                    None => {
                        parser
                            .finish(&parse_ctx, &self.logical_call_ids, replay_store, &mut sink)
                            .await
                    }
                }
            } else {
                match body.read_to_end().await {
                    Ok(json) => {
                        parse_messages_body_into_gate(
                            &json,
                            &parse_ctx,
                            &self.logical_call_ids,
                            replay_store,
                            self.config.stream_filters,
                            &mut sink,
                        )
                        .await
                    }
                    Err(sdk_err) => {
                        return PreDeltaAttemptOutcome::FatalError(AnthropicError::Broker(sdk_err));
                    }
                }
            };

            return match parse_result {
                Ok((result, filter_report)) => {
                    if let Ok(mut guard) = latest_report.lock() {
                        *guard = Some(filter_report);
                    }
                    classify_anthropic_turn_completion(result, sink)
                }
                Err(err) => classify_parse_error(err, sink.emitted_any_delta()),
            };
        }
    }
}

fn merge_safe_extra_headers(
    target: &mut BTreeMap<String, String>,
    extra: &BTreeMap<String, String>,
) {
    for (key, value) in extra {
        // Defensive guard (R19): credential headers are injected exclusively by the host broker.
        if key.eq_ignore_ascii_case("x-api-key") || key.eq_ignore_ascii_case("authorization") {
            continue;
        }
        target.insert(key.clone(), value.clone());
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

    async fn stream_turn_with_options(
        &self,
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_with_options_typed(envelope.plan, envelope.options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}
