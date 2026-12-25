//! [`AnthropicMessagesProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::{
    collections::BTreeMap,
    future::{Future, poll_fn},
    pin::pin,
    sync::{Arc, Mutex},
    task::Poll,
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions, ProjectionConstraints,
    ProviderEvent, ProviderRequestPlan, ProviderTurnResult,
};
use oms_provider_support::{
    ImagePayloadResolver, PreDeltaAttemptOutcome, PreDeltaRetryError, ResponseBody, RetryPolicy,
    RetryableHttpOutcome, classify_http_response, evaluate_empty_completion_retry,
    execute_pre_delta_with_retry,
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    compaction::{
        AnthropicCompactionOptions, AnthropicCompactionResult, EncodedCompactionRequest,
        encode_compaction_request, parse_compaction_response,
    },
    config::{
        AnthropicAuthMode, AnthropicMessagesConfig, Clock, EpochProvider, LogicalCallIdAllocator,
        PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedMessagesRequest,
        encode_messages_request_with_options,
    },
    error::{AnthropicError, ERROR_FORMAT},
    keepalive::{
        AnthropicCacheKeepalive, CacheKeepaliveConfig, extract_anthropic_request_id,
        response_has_active_cache_keepalive,
    },
    parse::{
        AttemptEventSink, MessagesStreamParser, ParseContext, PreparedTurn,
        parse_messages_body_into_prepared,
    },
    projection_constraints::compute_projection_constraints,
    quota::{AnthropicQuotaFetcher, ProviderQuotaSnapshot},
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
    slow_mode::{
        ANTHROPIC_SLOW_USAGE_LIMIT, ANTHROPIC_USAGE_LIMIT_HEADER, AnthropicSlowModeFailure,
        AnthropicSlowModeHooks, AnthropicSlowModeSignal, MAX_SLOW_MODE_CAPACITY_ATTEMPTS,
        MAX_SLOW_MODE_WAIT_MS, parse_anthropic_slow_mode_headers,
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
        Ok(self.build_http_request_with_slow_override(encoded, None))
    }

    fn build_http_request_with_slow_override(
        &self,
        encoded: &EncodedMessagesRequest,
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
            } else if !encoded
                .extra_headers
                .contains_key(ANTHROPIC_USAGE_LIMIT_HEADER)
            {
                headers.remove(ANTHROPIC_USAGE_LIMIT_HEADER);
            }
        }

        self.wrap_broker_post(
            self.config.endpoint_url.clone(),
            headers,
            // Send exact verbatim wire bytes directly without re-serializing through `Value`!
            encoded.body_bytes.clone(),
        )
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded Anthropic Beta remote compaction
    /// request.
    pub fn build_compaction_http_request(
        &self,
        encoded: &EncodedCompactionRequest,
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
        )
    }

    fn wrap_broker_post(
        &self,
        url: String,
        headers: BTreeMap<String, String>,
        body: Vec<u8>,
    ) -> HttpBrokerRequest {
        let epochs = self.epoch_provider.current_epochs();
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
    ) -> EncodeOptions<'a> {
        let mut encode_opts = EncodeOptions::new().with_replay_store(self.replay_store.as_ref());
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(ref resolver) = self.image_resolver {
            encode_opts = encode_opts.with_image_resolver(resolver.as_ref());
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
        let encode_opts = self.build_encode_options(None);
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
        let encode_opts = self.build_encode_options(options.request_options.as_ref());
        let encoded = encode_compaction_request(&self.config, plan, &encode_opts, options)?;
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
            |_attempt_number| self.execute_compaction_attempt(plan, &encoded, &policy),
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
        policy: &RetryPolicy,
    ) -> PreDeltaAttemptOutcome<AnthropicCompactionResult, AnthropicError> {
        let http_req = self.build_compaction_http_request(encoded);
        let response = match self.http_broker.execute_http_stream(http_req).await {
            Ok(resp) => resp,
            Err(sdk_err) => return classify_broker_error_generic(sdk_err),
        };

        let status = response.status;
        let is_success = (200..300).contains(&status);
        self.observe_response_headers(&response.headers, is_success);

        let http_outcome =
            classify_http_response(status, &response.headers, self.clock.now_unix_ms(), policy);
        let mut body = ResponseBody::new(response);

        match http_outcome {
            RetryableHttpOutcome::Success => {}
            RetryableHttpOutcome::Retryable {
                status,
                retry_after,
            } => {
                let (provider_code, body_excerpt) =
                    ERROR_FORMAT.read_http_error(&body.read_error_body().await);
                return PreDeltaAttemptOutcome::RetryableError {
                    error: AnthropicError::HttpStatus {
                        status,
                        provider_code,
                        body_excerpt,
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
                });
            }
        }

        let is_sse = match body.is_sse().await {
            Ok(flag) => flag,
            Err(sdk_err) => return classify_broker_error_generic(sdk_err),
        };
        let raw_bytes = match body.read_to_end().await {
            Ok(bytes) => bytes,
            Err(sdk_err) => return classify_broker_error_generic(sdk_err),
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

    /// Execute a streaming provider turn with Wave 0 [`ModelRequestOptions`] (service tier,
    /// cache retention, and sampling parameters) and bounded pre-delta transient HTTP and
    /// empty-completion retries (`R9`, `R13`, `R19`).
    pub async fn stream_turn_with_options_typed(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AnthropicError> {
        options.validate()?;
        let encode_opts = self.build_encode_options(Some(&options));
        let encoded = encode_messages_request_with_options(&self.config, &plan, &encode_opts)?;

        let policy = self.config.retry_policy;
        let cancel = CancelSignal::never();
        let sleep_tx = event_tx.clone();

        let prepared = execute_pre_delta_with_retry(
            &policy,
            &cancel,
            self.clock.as_ref(),
            |delay| sleep_or_receiver_closed(delay, sleep_tx.clone()),
            |_attempt_number| self.execute_single_attempt(&plan, &encoded, &policy, &event_tx),
        )
        .await
        .map_err(|retry_err| match retry_err {
            PreDeltaRetryError::Cancelled => {
                AnthropicError::Cancelled("pre-delta retry cancelled".to_owned())
            }
            PreDeltaRetryError::Attempt(err) => err,
        })?;

        self.record_filter_report(prepared.filter_report);
        prepared.commit(&event_tx).await
    }

    async fn execute_single_attempt(
        &self,
        plan: &ProviderRequestPlan,
        encoded: &EncodedMessagesRequest,
        policy: &RetryPolicy,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> PreDeltaAttemptOutcome<PreparedTurn, AnthropicError> {
        let mut slow_waited_ms: u64 = 0;
        let mut slow_attempts: u32 = 0;
        let slow_lane = self.config.account_affinity.as_str();
        let slow_hooks_eligible = self.slow_mode_hooks.is_some()
            && (self.config.auth_mode == AnthropicAuthMode::OAuthBearer
                || self.config.slow_mode.is_enabled());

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
            let sent_slow = slow_header_override.unwrap_or_else(|| {
                encoded
                    .extra_headers
                    .contains_key(ANTHROPIC_USAGE_LIMIT_HEADER)
            });

            let http_req =
                self.build_http_request_with_slow_override(encoded, slow_header_override);

            let response = match self.http_broker.execute_http_stream(http_req).await {
                Ok(resp) => resp,
                Err(sdk_err) => return classify_broker_error(sdk_err, false),
            };

            let status = response.status;
            let is_success = (200..300).contains(&status);
            let slow_signal = parse_anthropic_slow_mode_headers(&response.headers);
            self.observe_response_headers(&response.headers, is_success);

            let http_outcome =
                classify_http_response(status, &response.headers, self.clock.now_unix_ms(), policy);
            let mut body = ResponseBody::new(response);

            match http_outcome {
                RetryableHttpOutcome::Success => {}
                RetryableHttpOutcome::Retryable {
                    status,
                    retry_after,
                } => {
                    let (provider_code, body_excerpt) =
                        ERROR_FORMAT.read_http_error(&body.read_error_body().await);

                    if slow_hooks_eligible && (status == 429 || status == 529) {
                        if let Some(ref hooks) = self.slow_mode_hooks {
                            let failure = AnthropicSlowModeFailure {
                                lane: slow_lane.to_owned(),
                                http_status: Some(status),
                                overloaded: status == 529
                                    || provider_code.as_deref() == Some("overloaded_error"),
                                signal: slow_signal,
                                sent_slow,
                                waited_ms: slow_waited_ms,
                                attempts: slow_attempts,
                            };
                            if let Some(decision) = hooks.on_failure(&failure).await {
                                let next_waited = if decision.capacity_wait {
                                    slow_waited_ms.saturating_add(decision.delay_ms)
                                } else {
                                    slow_waited_ms
                                };
                                let next_attempts = if decision.capacity_wait {
                                    slow_attempts.saturating_add(1)
                                } else {
                                    slow_attempts
                                };
                                if next_waited <= MAX_SLOW_MODE_WAIT_MS
                                    && next_attempts <= MAX_SLOW_MODE_CAPACITY_ATTEMPTS
                                {
                                    sleep_or_receiver_closed(
                                        Duration::from_millis(decision.delay_ms),
                                        event_tx.clone(),
                                    )
                                    .await;
                                    slow_waited_ms = next_waited;
                                    slow_attempts = next_attempts;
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
            let mut sink = AttemptEventSink::new(event_tx);

            let is_sse = match body.is_sse().await {
                Ok(flag) => flag,
                Err(sdk_err) => return classify_broker_error(sdk_err, sink.emitted_any_delta()),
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
                            return classify_broker_error(sdk_err, sink.emitted_any_delta());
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
                        parse_messages_body_into_prepared(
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
                        return classify_broker_error(sdk_err, sink.emitted_any_delta());
                    }
                }
            };

            return match parse_result {
                Ok(prepared) => {
                    let emitted_any_delta = prepared.emitted_any_delta();
                    let empty_decision = evaluate_empty_completion_retry(
                        &prepared.result,
                        emitted_any_delta,
                        0,
                        Duration::ZERO,
                        policy,
                        0.0,
                    );
                    if empty_decision.should_retry() {
                        PreDeltaAttemptOutcome::EmptyCompletion {
                            result: prepared,
                            emitted_any_delta,
                        }
                    } else {
                        PreDeltaAttemptOutcome::Completed(prepared)
                    }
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

fn classify_broker_error(
    sdk_err: SdkError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<PreparedTurn, AnthropicError> {
    let retryable = matches!(sdk_err, SdkError::TimedOut(_) | SdkError::ConnectionLost(_));
    let error = AnthropicError::Broker(sdk_err);
    if retryable {
        PreDeltaAttemptOutcome::RetryableError {
            error,
            emitted_any_delta,
            retry_after: None,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(error)
    }
}

fn classify_broker_error_generic<T>(
    sdk_err: SdkError,
) -> PreDeltaAttemptOutcome<T, AnthropicError> {
    let retryable = matches!(sdk_err, SdkError::TimedOut(_) | SdkError::ConnectionLost(_));
    let error = AnthropicError::Broker(sdk_err);
    if retryable {
        PreDeltaAttemptOutcome::RetryableError {
            error,
            emitted_any_delta: false,
            retry_after: None,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(error)
    }
}

fn classify_parse_error(
    err: AnthropicError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<PreparedTurn, AnthropicError> {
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

fn classify_compaction_parse_error(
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

async fn sleep_or_receiver_closed(delay: Duration, event_tx: mpsc::Sender<ProviderEvent>) {
    if delay.is_zero() || event_tx.is_closed() {
        return;
    }
    let mut sleep_fut = pin!(tokio::time::sleep(delay));
    let mut closed_fut = pin!(event_tx.closed());
    poll_fn(|cx| {
        if closed_fut.as_mut().poll(cx).is_ready() || sleep_fut.as_mut().poll(cx).is_ready() {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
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
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_with_options_typed(plan, options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}
