//! [`AnthropicMessagesProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::{
    collections::BTreeMap,
    future::{Future, poll_fn},
    pin::pin,
    sync::Arc,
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
    config::{
        AnthropicMessagesConfig, Clock, EpochProvider, LogicalCallIdAllocator, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedMessagesRequest,
        encode_messages_request_with_options,
    },
    error::{AnthropicError, ERROR_FORMAT},
    parse::{
        AttemptEventSink, MessagesStreamParser, ParseContext, PreparedTurn,
        parse_messages_body_into_prepared,
    },
    projection_constraints::compute_projection_constraints,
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
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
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
            image_resolver: None,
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
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.config.account_affinity.clone(),
            }),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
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

        prepared.commit(&event_tx).await
    }

    async fn execute_single_attempt(
        &self,
        plan: &ProviderRequestPlan,
        encoded: &EncodedMessagesRequest,
        policy: &RetryPolicy,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> PreDeltaAttemptOutcome<PreparedTurn, AnthropicError> {
        if event_tx.is_closed() {
            return PreDeltaAttemptOutcome::FatalError(AnthropicError::StreamReceiverClosed);
        }

        let http_req = match self.build_http_request(encoded) {
            Ok(req) => req,
            Err(err) => return PreDeltaAttemptOutcome::FatalError(err),
        };

        let response = match self.http_broker.execute_http_stream(http_req).await {
            Ok(resp) => resp,
            Err(sdk_err) => return classify_broker_error(sdk_err, false),
        };

        let status = response.status;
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
            let mut parser = MessagesStreamParser::default();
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
                        &mut sink,
                    )
                    .await
                }
                Err(sdk_err) => return classify_broker_error(sdk_err, sink.emitted_any_delta()),
            }
        };

        match parse_result {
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
        }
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
