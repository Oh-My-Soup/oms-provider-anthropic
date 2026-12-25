//! [`AnthropicMessagesProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions, ProjectionConstraints,
    ProviderEvent, ProviderRequestEnvelope, ProviderRequestPlan, ProviderTurnResult,
};
use oms_provider_support::{
    EventGate, ImagePayloadResolver, PendingTurnCommit, PreDeltaAttemptOutcome, PreDeltaRetryError,
    ResponseBody, RetryPolicy, RetryableHttpOutcome, TokioRetrySleeper, TurnAckTracker,
    classify_http_response, classify_turn_completion, is_retryable_sdk_error, run_pre_delta_turn,
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    config::{
        AnthropicMessagesConfig, Clock, EpochProvider, EpochSnapshot, LogicalCallIdAllocator,
        PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedMessagesRequest,
        encode_messages_request_with_options,
    },
    error::{AnthropicError, ERROR_FORMAT, is_anthropic_context_overflow},
    parse::{MessagesStreamParser, ParseContext, parse_messages_body_into_gate},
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
        Ok(self.build_http_request_with_epochs(encoded, self.epoch_provider.current_epochs()))
    }

    fn build_http_request_with_epochs(
        &self,
        encoded: &EncodedMessagesRequest,
        epochs: EpochSnapshot,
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

        HttpBrokerRequest {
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

    /// Execute a streaming provider turn returning the strongly typed [`AnthropicError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, AnthropicError> {
        self.stream_turn_with_options_typed(plan, ModelRequestOptions::new(), event_tx)
            .await
    }

    /// Execute a streaming provider turn with [`ModelRequestOptions`] (service tier, cache
    /// retention, and sampling parameters) and bounded pre-delta transient HTTP and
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

        run_pre_delta_turn(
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
                self.execute_single_attempt(&plan, &encoded, epochs, &event_tx, ack_tracker)
            },
        )
        .await
    }

    async fn execute_single_attempt(
        &self,
        plan: &ProviderRequestPlan,
        encoded: &EncodedMessagesRequest,
        epochs: EpochSnapshot,
        event_tx: &mpsc::Sender<ProviderEvent>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, AnthropicError> {
        if event_tx.is_closed() {
            return PreDeltaAttemptOutcome::FatalError(AnthropicError::StreamReceiverClosed);
        }

        let http_req = self.build_http_request_with_epochs(encoded, epochs);

        let response = match self.http_broker.execute_http_stream(http_req).await {
            Ok(resp) => resp,
            Err(sdk_err) => return classify_pre_response_broker_error(sdk_err),
        };

        let status = response.status;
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

        let parse_ctx = ParseContext {
            turn_id: plan.turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.prefix_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            now_unix_ms: self.clock.now_unix_ms(),
        };

        let replay_store = Some(self.replay_store.as_ref());
        let mut sink = EventGate::pre_delta_with_ack(event_tx, ack_tracker);

        // Once HTTP 200 has arrived, transport errors must not automatically replay the turn.
        let is_sse = match body.is_sse().await {
            Ok(flag) => flag,
            Err(sdk_err) => {
                return PreDeltaAttemptOutcome::FatalError(AnthropicError::Broker(sdk_err));
            }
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
                        return PreDeltaAttemptOutcome::FatalError(AnthropicError::Broker(sdk_err));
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
                        &mut sink,
                    )
                    .await
                }
                Err(sdk_err) => {
                    return PreDeltaAttemptOutcome::FatalError(AnthropicError::Broker(sdk_err));
                }
            }
        };

        match parse_result {
            Ok(result) => classify_turn_completion(result, sink),
            Err(err) => classify_parse_error(err, sink.emitted_any_delta()),
        }
    }
}

fn classify_pre_response_broker_error(
    sdk_err: SdkError,
) -> PreDeltaAttemptOutcome<PendingTurnCommit, AnthropicError> {
    if !is_retryable_sdk_error(&sdk_err) {
        return PreDeltaAttemptOutcome::FatalError(AnthropicError::Broker(sdk_err));
    }

    let retry_after = match &sdk_err {
        SdkError::ProviderRejected { retry_after, .. } => *retry_after,
        _ => None,
    };
    PreDeltaAttemptOutcome::RetryableError {
        error: AnthropicError::Broker(sdk_err),
        emitted_any_delta: false,
        retry_after,
    }
}

fn classify_parse_error(
    err: AnthropicError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<PendingTurnCommit, AnthropicError> {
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
