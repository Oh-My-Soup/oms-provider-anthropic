//! Integration tests for `oms-provider-anthropic`:
//! - Shared pre-delta transient HTTP retry (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`)
//!   with `Retry-After` & `retry-after-ms`, brokered auth + `RedirectPolicy::DenyAll` preservation
//! - Immediate single `RequestAcknowledged` delivery even on pre-delta failures, and non-retry
//!   after any assistant output delta (`R9`, `R13`) or after HTTP 200 transport drops / timeouts
//! - Safe benign empty-completion retry via `evaluate_empty_completion_retry` without duplicate
//!   downstream events
//! - Multimodal `ImageRef` native Anthropic base64 wire encoding, placeholder fallback when
//!   unresolved/missing, text-only error `tool_result` blocks, and per-image/per-request byte caps
//! - `ModelRequestOptions` (`ServiceTier`, `CacheRetention`, `SamplingParams`) wire mapping and
//!   model/thinking compatibility validation via `Provider::stream_turn_with_options`

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    CapabilityEpoch, ContentBlock, ContentDigest, ExecutionOwner, HttpBrokerRequest,
    HttpBrokerResponse, LeaseEpoch, LogicalCallId, MessageRole, ModelRequestOptions, ModelRole,
    PolicyEpoch, ProviderAccountAffinity, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderRequestPlan, RedirectPolicy, RunId, SamplingParams, SecretHandleId, ServiceTier,
    SessionId, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock, TurnId,
};
use oms_provider_anthropic::{
    ANTHROPIC_MAX_IMAGE_RAW_BYTES, ANTHROPIC_MAX_REQUEST_BYTES,
    ANTHROPIC_MAX_REQUEST_IMAGE_BASE64_BYTES, ANTHROPIC_MAX_REQUEST_IMAGES,
    ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT, ANTHROPIC_REQUEST_NON_IMAGE_HEADROOM_BYTES,
    AnthropicCacheTtl, AnthropicError, AnthropicMessagesConfig, AnthropicMessagesProvider,
    AnthropicThinkingConfig, AtomicEpochProvider, DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT,
    EXTENDED_CACHE_TTL_BETA, EncodeOptions, EpochSnapshot, FixedClock, INTERLEAVED_THINKING_BETA,
    ImageEncodeError, ImagePayloadResolver, InMemoryImagePayloadResolver, PROVIDER_MODULE_ID,
    RetryPolicy, anthropic_max_request_images, anthropic_service_tier,
    encode_messages_request_with_options,
};
use oms_provider_support::{ImagePayloadLookup, encode_base64};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
use serde_json::{Value, json};
use tokio::{sync::mpsc, time::Instant};

type StreamChunk = Result<Vec<u8>, SdkError>;

enum QueuedBrokerReply {
    Buffered(Result<HttpBrokerResponse, SdkError>),
    Stream {
        status: u16,
        headers: BTreeMap<String, String>,
        chunks: Vec<StreamChunk>,
    },
}

struct SequenceMockBroker {
    captured_requests: Mutex<Vec<HttpBrokerRequest>>,
    queued_replies: Mutex<VecDeque<QueuedBrokerReply>>,
}

impl SequenceMockBroker {
    fn new(replies: Vec<QueuedBrokerReply>) -> Self {
        Self {
            captured_requests: Mutex::new(Vec::new()),
            queued_replies: Mutex::new(replies.into()),
        }
    }

    fn captured(&self) -> Vec<HttpBrokerRequest> {
        self.captured_requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl HttpCredentialBroker for SequenceMockBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal(
            "AnthropicMessagesProvider must use execute_http_stream".to_owned(),
        ))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.captured_requests.lock().unwrap().push(req);
        let reply = self
            .queued_replies
            .lock()
            .unwrap()
            .pop_front()
            .expect("SequenceMockBroker ran out of queued replies");
        match reply {
            QueuedBrokerReply::Buffered(result) => {
                let resp = result?;
                let (sender, receiver) = mpsc::channel(1);
                if !resp.body.is_empty() {
                    sender.send(Ok(resp.body)).await.unwrap();
                }
                Ok(HttpBrokerStreamResponse {
                    status: resp.status,
                    headers: resp.headers,
                    final_url: resp.final_url,
                    redirect_count: resp.redirect_count,
                    chunks: receiver,
                })
            }
            QueuedBrokerReply::Stream {
                status,
                headers,
                chunks,
            } => {
                let (sender, receiver) = mpsc::channel(chunks.len().max(1));
                for chunk in chunks {
                    sender.send(chunk).await.unwrap();
                }
                Ok(HttpBrokerStreamResponse {
                    status,
                    headers,
                    final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
                    redirect_count: 0,
                    chunks: receiver,
                })
            }
        }
    }
}

fn base_config() -> AnthropicMessagesConfig {
    AnthropicMessagesConfig::new(
        DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT,
        "claude-sonnet-4-5",
        ProviderAccountAffinity::new("acct-anthropic-test").unwrap(),
        SecretHandleId::new("anthropic-api-key").unwrap(),
    )
    .with_system_override("Be concise.")
    .with_max_tokens(4096)
}

fn user_message(entry_id: u64, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(1),
        role: MessageRole::User,
        content,
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn simple_plan(messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(1),
        attempt_id: AttemptId::initial(),
        model: "claude-sonnet-4-5".to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-anthropic-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan-anthropic-test"),
    }
}

fn text_plan(text: &str) -> ProviderRequestPlan {
    simple_plan(vec![user_message(
        1,
        vec![ContentBlock::Text {
            text: text.to_owned(),
        }],
    )])
}

fn sse_reply(frames: &[Value]) -> QueuedBrokerReply {
    let mut body = String::new();
    for frame in frames {
        body.push_str("data: ");
        body.push_str(&frame.to_string());
        body.push_str("\n\n");
    }
    let headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);
    QueuedBrokerReply::Buffered(Ok(HttpBrokerResponse {
        status: 200,
        headers,
        body: body.into_bytes(),
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    }))
}

fn sse_text_ok(response_id: &str, text: &str) -> QueuedBrokerReply {
    sse_reply(&[
        json!({
            "type": "message_start",
            "message": {
                "id": response_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": { "input_tokens": 12, "output_tokens": 1 }
            }
        }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": { "type": "text", "text": "" }
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "text_delta", "text": text }
        }),
        json!({ "type": "content_block_stop", "index": 0 }),
        json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn" },
            "usage": { "output_tokens": 6 }
        }),
        json!({ "type": "message_stop" }),
    ])
}

fn sse_empty_ok(response_id: &str, stop_reason: &str, output_tokens: u64) -> QueuedBrokerReply {
    sse_reply(&[
        json!({
            "type": "message_start",
            "message": {
                "id": response_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": { "input_tokens": 12, "output_tokens": 0 }
            }
        }),
        json!({
            "type": "message_delta",
            "delta": { "stop_reason": stop_reason },
            "usage": { "output_tokens": output_tokens }
        }),
        json!({ "type": "message_stop" }),
    ])
}

fn http_status_reply(
    status: u16,
    headers: BTreeMap<String, String>,
    error_type: &str,
    message: &str,
) -> QueuedBrokerReply {
    let body = json!({
        "type": "error",
        "error": { "type": error_type, "message": message }
    })
    .to_string()
    .into_bytes();
    QueuedBrokerReply::Buffered(Ok(HttpBrokerResponse {
        status,
        headers,
        body,
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    }))
}

async fn drain_events(mut receiver: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(event) = receiver.recv().await {
        events.push(event);
    }
    events
}

// ============================================================================
// 1. Pre-Delta Transient HTTP Retry with Retry-After & Brokered Auth Security
// ============================================================================

#[tokio::test(start_paused = true)]
async fn pre_delta_transient_http_429_529_503_retries_honor_retry_after_and_broker_invariants() {
    // 2015-10-21T07:27:57Z in Unix ms -> 3 seconds before "Wed, 21 Oct 2015 07:28:00 GMT".
    let fixed_now_ms: u64 = 1_445_412_477_000;
    let clock = Arc::new(FixedClock::new(fixed_now_ms));
    let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot {
        lease_epoch: LeaseEpoch::new(3),
        policy_epoch: PolicyEpoch::new(7),
        capability_epoch: CapabilityEpoch::new(11),
    }));

    let broker = Arc::new(SequenceMockBroker::new(vec![
        // Attempt 1: HTTP 429 with delta-seconds Retry-After: 2
        http_status_reply(
            429,
            BTreeMap::from([("Retry-After".to_owned(), "2".to_owned())]),
            "rate_limit_error",
            "Rate limited",
        ),
        // Attempt 2: HTTP 529 with Anthropic retry-after-ms: 1500
        http_status_reply(
            529,
            BTreeMap::from([("retry-after-ms".to_owned(), "1500".to_owned())]),
            "overloaded_error",
            "Anthropic overloaded",
        ),
        // Attempt 3: HTTP 503 with RFC 9110 IMF-fixdate 3s ahead of FixedClock
        http_status_reply(
            503,
            BTreeMap::from([(
                "Retry-After".to_owned(),
                "Wed, 21 Oct 2015 07:28:00 GMT".to_owned(),
            )]),
            "service_unavailable",
            "Temporary upstream unavailability",
        ),
        // Attempt 4: HTTP 200 SSE success
        sse_text_ok("msg_retry_ok", "Recovered cleanly"),
    ]));

    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(100))
        .with_max_delay(Duration::from_secs(10))
        .with_max_total_wait(Duration::from_secs(30));

    let provider =
        AnthropicMessagesProvider::new(base_config().with_retry_policy(policy), broker.clone())
            .unwrap()
            .with_clock(clock)
            .with_epoch_provider(epochs);

    let started = Instant::now();
    let (event_tx, event_rx) = mpsc::channel(32);
    let result = provider
        .stream_turn(text_plan("Retry test"), event_tx)
        .await
        .expect("pre-delta transient HTTP 429/529/503 should recover on attempt 4");
    let elapsed = started.elapsed();
    let events = drain_events(event_rx).await;

    assert_eq!(result.response_id.as_deref(), Some("msg_retry_ok"));
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Recovered cleanly".to_owned(),
        }]
    );

    // Exact Retry-After delays honored: 2_000ms + 1_500ms + 3_000ms = 6_500ms.
    assert_eq!(elapsed, Duration::from_millis(6_500));

    // Every single retry attempt preserved brokered auth, scope, RedirectPolicy::DenyAll, and epochs.
    let captured = broker.captured();
    assert_eq!(captured.len(), 4);
    for request in &captured {
        assert_eq!(request.method, "POST");
        assert_eq!(request.redirect_policy, RedirectPolicy::DenyAll);
        assert_eq!(
            request.secret_handle.as_ref().map(SecretHandleId::as_str),
            Some("anthropic-api-key")
        );
        assert_eq!(request.credential_header.as_deref(), Some("x-api-key"));
        assert_eq!(
            request
                .credential_scope
                .as_ref()
                .map(|scope| scope.provider_instance.as_str()),
            Some(PROVIDER_MODULE_ID)
        );
        assert_eq!(request.lease_epoch, LeaseEpoch::new(3));
        assert_eq!(request.policy_epoch, PolicyEpoch::new(7));
        assert_eq!(request.capability_epoch, CapabilityEpoch::new(11));
        assert!(!request.headers.contains_key("x-api-key"));
    }

    // Downstream saw exactly one acknowledgement, one text delta, and one Completed event.
    let ack_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
        .count();
    let completed_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::Completed(_)))
        .count();
    assert_eq!(ack_count, 1);
    assert_eq!(completed_count, 1);
}

#[tokio::test(start_paused = true)]
async fn pre_delta_transient_http_408_424_500_502_504_and_non_retryable_headers_are_classified() {
    let fast_policy = RetryPolicy::default()
        .with_max_attempts(6)
        .with_base_delay(Duration::from_millis(10))
        .with_max_delay(Duration::from_millis(50))
        .with_max_total_wait(Duration::from_secs(5));

    // All remaining transient codes (408, 424, 500, 502, 504) retry pre-delta and recover.
    let broker_retry = Arc::new(SequenceMockBroker::new(vec![
        http_status_reply(408, BTreeMap::new(), "timeout_error", "Request timeout"),
        http_status_reply(
            424,
            BTreeMap::new(),
            "failed_dependency",
            "Dependency failed",
        ),
        http_status_reply(500, BTreeMap::new(), "api_error", "Internal error"),
        http_status_reply(502, BTreeMap::new(), "bad_gateway", "Bad gateway"),
        http_status_reply(504, BTreeMap::new(), "gateway_timeout", "Gateway timeout"),
        sse_text_ok("msg_all_transient_ok", "All five transient codes retried"),
    ]));
    let provider_retry = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(fast_policy),
        broker_retry.clone(),
    )
    .unwrap()
    .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)));
    let (event_tx, _event_rx) = mpsc::channel(16);
    let reply = provider_retry
        .stream_turn_typed(text_plan("transient sweep"), event_tx)
        .await
        .expect("408/424/500/502/504 should retry cleanly before any delta");
    assert_eq!(reply.response_id.as_deref(), Some("msg_all_transient_ok"));
    assert_eq!(broker_retry.captured().len(), 6);

    // Non-retryable controls: x-should-retry: false on 503, zero-quota 429, and 400.
    for (status, headers, code) in [
        (
            503,
            BTreeMap::from([("X-Should-Retry".to_owned(), "false".to_owned())]),
            "overloaded_error",
        ),
        (
            429,
            BTreeMap::from([
                ("x-ratelimit-limit-requests".to_owned(), "0".to_owned()),
                ("retry-after".to_owned(), "1".to_owned()),
            ]),
            "rate_limit_error",
        ),
        (400, BTreeMap::new(), "invalid_request_error"),
    ] {
        let broker = Arc::new(SequenceMockBroker::new(vec![
            http_status_reply(status, headers, code, "Do not retry"),
            sse_text_ok("msg_should_never_run", "unreachable"),
        ]));
        let provider = AnthropicMessagesProvider::new(
            base_config().with_retry_policy(fast_policy),
            broker.clone(),
        )
        .unwrap();
        let (tx, _rx) = mpsc::channel(8);
        let error = provider
            .stream_turn_typed(text_plan("no retry"), tx)
            .await
            .expect_err("non-retryable HTTP response must fail on first attempt");
        assert!(
            matches!(error, AnthropicError::HttpStatus { status: observed, .. } if observed == status),
            "unexpected error for status {status}: {error:?}"
        );
        assert_eq!(
            broker.captured().len(),
            1,
            "status {status} must not be retried"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_too_long_prompt_is_not_retried_even_when_a_header_asks_for_it() {
    let headers = BTreeMap::from([("x-should-retry".to_owned(), "true".to_owned())]);
    let broker = Arc::new(SequenceMockBroker::new(vec![
        http_status_reply(
            400,
            headers,
            "invalid_request_error",
            "prompt is too long: 210000 tokens > 200000 maximum",
        ),
        sse_text_ok("msg_should_never_run", "unreachable"),
    ]));
    let provider = AnthropicMessagesProvider::new(base_config(), broker.clone()).unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let error = provider
        .stream_turn(text_plan("too long"), tx)
        .await
        .unwrap_err();

    assert!(
        matches!(
            error,
            SdkError::ProviderRejected {
                status: 400,
                retryable: false,
                context_overflow: true,
                ..
            }
        ),
        "{error:?}"
    );
    assert_eq!(broker.captured().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn the_retry_delay_of_a_broker_rejection_is_honored() {
    let broker = Arc::new(SequenceMockBroker::new(vec![
        QueuedBrokerReply::Buffered(Err(SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(Duration::from_secs(20)),
            context_overflow: false,
            message: "slow down".to_owned(),
        })),
        sse_text_ok("msg_after_delay", "ok"),
    ]));
    let provider = AnthropicMessagesProvider::new(base_config(), broker).unwrap();
    let (tx, _rx) = mpsc::channel(8);

    let started = Instant::now();
    provider.stream_turn(text_plan("wait"), tx).await.unwrap();
    assert!(started.elapsed() >= Duration::from_secs(20));
}

#[tokio::test(start_paused = true)]
async fn pre_delta_overloaded_sse_error_retries_cleanly_before_any_delta() {
    let policy = RetryPolicy::default()
        .with_max_attempts(3)
        .with_base_delay(Duration::from_millis(20))
        .with_max_delay(Duration::from_millis(100))
        .with_max_total_wait(Duration::from_secs(2));

    let pre_delta_overloaded = sse_reply(&[
        json!({
            "type": "message_start",
            "message": { "id": "msg_overloaded_attempt_1", "type": "message", "role": "assistant", "content": [] }
        }),
        json!({
            "type": "error",
            "error": { "type": "overloaded_error", "message": "Overloaded before any delta" }
        }),
    ]);

    let broker = Arc::new(SequenceMockBroker::new(vec![
        pre_delta_overloaded,
        sse_text_ok("msg_overloaded_recovered", "Recovered after SSE overload"),
    ]));
    let provider = AnthropicMessagesProvider::new(base_config(), broker.clone())
        .unwrap()
        .with_retry_policy(policy)
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)));

    let (event_tx, event_rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_typed(text_plan("retry sse overload"), event_tx)
        .await
        .expect("pre-delta overloaded_error SSE frame should retry");
    let events = drain_events(event_rx).await;

    assert_eq!(broker.captured().len(), 2);
    assert_eq!(
        result.response_id.as_deref(),
        Some("msg_overloaded_recovered")
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::RequestAcknowledged {
            response_id: Some(resp_id),
            ..
        } if resp_id == "msg_overloaded_attempt_1"
    )));
}

#[tokio::test(start_paused = true)]
async fn stream_error_types_share_http_status_and_retry_classification() {
    let policy = RetryPolicy::default()
        .with_max_attempts(2)
        .with_base_delay(Duration::from_millis(1))
        .with_max_delay(Duration::from_millis(10))
        .with_max_total_wait(Duration::from_secs(1));

    let timeout_error = sse_reply(&[
        json!({ "type": "message_start", "message": { "id": "msg_timeout_1" } }),
        json!({
            "type": "error",
            "error": { "type": "timeout_error", "message": "upstream timed out" }
        }),
    ]);
    let timeout_broker = Arc::new(SequenceMockBroker::new(vec![
        timeout_error,
        sse_text_ok("msg_timeout_recovered", "Recovered"),
    ]));
    let timeout_provider = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(policy),
        timeout_broker.clone(),
    )
    .unwrap();
    let (timeout_tx, _timeout_rx) = mpsc::channel(16);
    let recovered = timeout_provider
        .stream_turn(text_plan("retry timeout error"), timeout_tx)
        .await
        .expect("timeout_error must map to retryable HTTP 504");
    assert_eq!(
        recovered.response_id.as_deref(),
        Some("msg_timeout_recovered")
    );
    assert_eq!(timeout_broker.captured().len(), 2);

    let billing_error = sse_reply(&[
        json!({ "type": "message_start", "message": { "id": "msg_billing_1" } }),
        json!({
            "type": "error",
            "error": { "type": "billing_error", "message": "payment required" }
        }),
    ]);
    let billing_broker = Arc::new(SequenceMockBroker::new(vec![
        billing_error,
        sse_text_ok("msg_billing_must_not_retry", "unreachable"),
    ]));
    let billing_provider = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(policy),
        billing_broker.clone(),
    )
    .unwrap();
    let (billing_tx, _billing_rx) = mpsc::channel(16);
    let error = billing_provider
        .stream_turn(text_plan("billing error"), billing_tx)
        .await
        .expect_err("billing_error must not retry");
    assert!(matches!(
        error,
        SdkError::ProviderRejected {
            status: 402,
            retryable: false,
            ..
        }
    ));
    assert_eq!(billing_broker.captured().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn pre_delta_failure_still_delivers_request_acknowledged_and_does_not_retry_timeout_or_post_200_drop()
 {
    let policy = RetryPolicy::default()
        .with_max_attempts(3)
        .with_base_delay(Duration::from_millis(10))
        .with_max_delay(Duration::from_millis(50))
        .with_max_total_wait(Duration::from_secs(1));

    // 1. Stream fails after `message_start` before any delta -> RequestAcknowledged MUST be sent,
    //    and a post-200 ConnectionLost MUST NOT trigger a retry.
    let sse_headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);
    let start_only =
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_ack_before_drop\"}}\n\n";
    let drop_broker = Arc::new(SequenceMockBroker::new(vec![
        QueuedBrokerReply::Stream {
            status: 200,
            headers: sse_headers,
            chunks: vec![
                Ok(start_only.as_bytes().to_vec()),
                Err(SdkError::connection_lost("dropped before first delta")),
            ],
        },
        sse_text_ok("msg_never_called", "Should not run"),
    ]));
    let drop_provider = AnthropicMessagesProvider::new(base_config(), drop_broker.clone())
        .unwrap()
        .with_retry_policy(policy)
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)));
    let (tx, rx) = mpsc::channel(16);
    let err = drop_provider
        .stream_turn_typed(text_plan("drop before delta"), tx)
        .await
        .expect_err("post-200 connection drop must fail without retrying");
    let events = drain_events(rx).await;
    assert!(matches!(
        err,
        AnthropicError::Broker(SdkError::ConnectionLost(_))
    ));
    assert_eq!(drop_broker.captured().len(), 1);
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::RequestAcknowledged {
            response_id: Some(resp_id),
            ..
        } if resp_id == "msg_ack_before_drop"
    )));

    // 2. Pre-response TimedOut must fail immediately without retrying.
    let timeout_broker = Arc::new(SequenceMockBroker::new(vec![
        QueuedBrokerReply::Buffered(Err(SdkError::TimedOut("request timed out".to_owned()))),
        sse_text_ok("msg_never_called_2", "Should not run"),
    ]));
    let timeout_provider = AnthropicMessagesProvider::new(base_config(), timeout_broker.clone())
        .unwrap()
        .with_retry_policy(policy);
    let (tx_to, _rx_to) = mpsc::channel(16);
    let to_err = timeout_provider
        .stream_turn_typed(text_plan("timeout must not retry"), tx_to)
        .await
        .expect_err("TimedOut must not retry");
    assert!(matches!(
        to_err,
        AnthropicError::Broker(SdkError::TimedOut(_))
    ));
    assert_eq!(timeout_broker.captured().len(), 1);
}

// ============================================================================
// 2. Strict Non-Retry Once Any Assistant Delta Has Been Emitted (R9, R13)
// ============================================================================

#[tokio::test(start_paused = true)]
async fn post_delta_stream_failure_never_retries_after_text_reasoning_or_tool_delta() {
    let generous_policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(10))
        .with_max_delay(Duration::from_millis(50))
        .with_max_total_wait(Duration::from_secs(5));

    let sse_headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);

    // Case A: TextDelta emitted, then retryable ConnectionLost mid-stream -> MUST NOT retry.
    let text_prefix = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_partial_text\"}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Partial\"}}\n\n",
    );
    let broker_text = Arc::new(SequenceMockBroker::new(vec![
        QueuedBrokerReply::Stream {
            status: 200,
            headers: sse_headers.clone(),
            chunks: vec![
                Ok(text_prefix.as_bytes().to_vec()),
                Err(SdkError::connection_lost("tcp reset after text delta")),
            ],
        },
        sse_text_ok("msg_forbidden_retry", "must never execute"),
    ]));
    let provider_text = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(generous_policy),
        broker_text.clone(),
    )
    .unwrap();
    let (tx_text, rx_text) = mpsc::channel(16);
    let err_text = provider_text
        .stream_turn_typed(text_plan("partial text"), tx_text)
        .await
        .expect_err("mid-stream failure after TextDelta must fail without retrying");
    let events_text = drain_events(rx_text).await;
    assert!(matches!(
        err_text,
        AnthropicError::Broker(SdkError::ConnectionLost(_))
    ));
    assert_eq!(broker_text.captured().len(), 1);
    assert!(events_text.contains(&ProviderEvent::TextDelta {
        delta: "Partial".to_owned(),
    }));

    // Case B: ReasoningDelta emitted, then retryable TimedOut mid-stream -> MUST NOT retry.
    let reasoning_prefix = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_partial_think\"}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Thinking...\"}}\n\n",
    );
    let broker_think = Arc::new(SequenceMockBroker::new(vec![
        QueuedBrokerReply::Stream {
            status: 200,
            headers: sse_headers.clone(),
            chunks: vec![
                Ok(reasoning_prefix.as_bytes().to_vec()),
                Err(SdkError::TimedOut(
                    "read timed out after thinking delta".to_owned(),
                )),
            ],
        },
        sse_text_ok("msg_forbidden_retry", "must never execute"),
    ]));
    let provider_think = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(generous_policy),
        broker_think.clone(),
    )
    .unwrap();
    let (tx_think, rx_think) = mpsc::channel(16);
    let err_think = provider_think
        .stream_turn_typed(text_plan("partial thinking"), tx_think)
        .await
        .expect_err("mid-stream failure after ReasoningDelta must fail without retrying");
    let events_think = drain_events(rx_think).await;
    assert!(matches!(
        err_think,
        AnthropicError::Broker(SdkError::TimedOut(_))
    ));
    assert_eq!(broker_think.captured().len(), 1);
    assert!(events_think.contains(&ProviderEvent::ReasoningDelta {
        delta: "Thinking...".to_owned(),
    }));

    // Case C: ToolCallArgumentsDelta emitted, then SSE overloaded_error -> MUST NOT retry.
    let tool_then_overload = sse_reply(&[
        json!({ "type": "message_start", "message": { "id": "msg_partial_tool" } }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": { "type": "tool_use", "id": "toolu_01", "name": "read_file", "input": {} }
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "input_json_delta", "partial_json": "{\"path\":" }
        }),
        json!({
            "type": "error",
            "error": { "type": "overloaded_error", "message": "Overloaded mid-tool-args" }
        }),
    ]);
    let broker_tool = Arc::new(SequenceMockBroker::new(vec![
        tool_then_overload,
        sse_text_ok("msg_forbidden_retry", "must never execute"),
    ]));
    let provider_tool = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(generous_policy),
        broker_tool.clone(),
    )
    .unwrap();
    let (tx_tool, rx_tool) = mpsc::channel(16);
    let err_tool = provider_tool
        .stream_turn_typed(text_plan("partial tool"), tx_tool)
        .await
        .expect_err("SSE overloaded_error after ToolCallArgumentsDelta must fail without retrying");
    let events_tool = drain_events(rx_tool).await;
    assert!(matches!(
        err_tool,
        AnthropicError::ProviderResponseFailed {
            code: Some(ref code),
            ..
        } if code == "overloaded_error"
    ));
    assert_eq!(broker_tool.captured().len(), 1);
    assert!(events_tool.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallArgumentsDelta { delta_json, .. } if delta_json == "{\"path\":"
    )));
}

// ============================================================================
// 3. Safe Empty-Completion Retry & Receiver-Drop Cancellation
// ============================================================================

#[tokio::test(start_paused = true)]
async fn benign_empty_completion_retries_without_duplicate_events_and_respects_budget() {
    let policy = RetryPolicy::default()
        .with_max_attempts(1)
        .with_base_delay(Duration::from_millis(25))
        .with_max_delay(Duration::from_millis(100))
        .with_max_total_wait(Duration::from_secs(5))
        .with_empty_completion_retries(2);

    // Case A: SSE benign empty completion recovers cleanly on attempt 2 with zero duplicate events.
    let broker_recover = Arc::new(SequenceMockBroker::new(vec![
        sse_empty_ok("msg_empty_1", "end_turn", 0),
        sse_text_ok("msg_recovered_2", "Non-empty answer"),
    ]));
    let provider_recover = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(policy),
        broker_recover.clone(),
    )
    .unwrap()
    .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)));
    let (tx_a, rx_a) = mpsc::channel(32);
    let result_a = provider_recover
        .stream_turn_typed(text_plan("recover empty"), tx_a)
        .await
        .expect("benign empty completion should retry and recover");
    let events_a = drain_events(rx_a).await;

    assert_eq!(broker_recover.captured().len(), 2);
    assert_eq!(result_a.response_id.as_deref(), Some("msg_recovered_2"));
    assert_eq!(
        result_a.assistant_content,
        vec![ContentBlock::Text {
            text: "Non-empty answer".to_owned(),
        }]
    );
    assert_eq!(
        events_a
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
    assert_eq!(
        events_a
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // Anthropic documents empty end_turn replies using two or three output tokens as benign.
    for output_tokens in [2u64, 3] {
        let broker = Arc::new(SequenceMockBroker::new(vec![
            sse_empty_ok("msg_small_empty", "end_turn", output_tokens),
            sse_text_ok("msg_small_empty_recovered", "Recovered"),
        ]));
        let provider =
            AnthropicMessagesProvider::new(base_config().with_retry_policy(policy), broker.clone())
                .unwrap();
        let (tx, _rx) = mpsc::channel(16);
        let recovered = provider
            .stream_turn_typed(text_plan("small empty"), tx)
            .await
            .expect("two- and three-token empty completions must retry");
        assert_eq!(
            recovered.response_id.as_deref(),
            Some("msg_small_empty_recovered")
        );
        assert_eq!(broker.captured().len(), 2);
    }

    // Case B: Budget exhaustion returns final empty turn cleanly with exactly one Completed event.
    let broker_exhausted = Arc::new(SequenceMockBroker::new(vec![
        sse_empty_ok("msg_empty_a", "end_turn", 0),
        sse_empty_ok("msg_empty_b", "end_turn", 0),
        sse_empty_ok("msg_empty_c", "end_turn", 0),
    ]));
    let provider_exhausted = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(policy),
        broker_exhausted.clone(),
    )
    .unwrap();
    let (tx_b, rx_b) = mpsc::channel(32);
    let result_b = provider_exhausted
        .stream_turn_typed(text_plan("exhaust empty"), tx_b)
        .await
        .expect("exhausted empty retries must return final empty result cleanly");
    let events_b = drain_events(rx_b).await;

    assert_eq!(broker_exhausted.captured().len(), 3);
    assert_eq!(result_b.response_id.as_deref(), Some("msg_empty_c"));
    assert_eq!(
        events_b
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // Case C: Non-stop finish reason (refusal) and high output_tokens never trigger empty retry.
    for (stop_reason, output_tokens) in [("refusal", 0u64), ("end_turn", 12u64)] {
        let broker_skip = Arc::new(SequenceMockBroker::new(vec![
            sse_empty_ok("msg_no_empty_retry", stop_reason, output_tokens),
            sse_text_ok("msg_must_not_run", "unreachable"),
        ]));
        let provider_skip = AnthropicMessagesProvider::new(
            base_config().with_retry_policy(policy),
            broker_skip.clone(),
        )
        .unwrap();
        let (tx_skip, _rx_skip) = mpsc::channel(16);
        let reply = provider_skip
            .stream_turn_typed(text_plan("skip empty retry"), tx_skip)
            .await
            .unwrap();
        assert_eq!(reply.response_id.as_deref(), Some("msg_no_empty_retry"));
        assert_eq!(
            broker_skip.captured().len(),
            1,
            "stop_reason={stop_reason} output_tokens={output_tokens} must not retry"
        );
    }

    // Case D: Non-streaming JSON benign empty completion retries and recovers cleanly.
    let json_headers = BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]);
    let json_empty = QueuedBrokerReply::Buffered(Ok(HttpBrokerResponse {
        status: 200,
        headers: json_headers.clone(),
        body: json!({
            "id": "msg_json_empty_1",
            "type": "message",
            "role": "assistant",
            "content": [],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": 10, "output_tokens": 0 }
        })
        .to_string()
        .into_bytes(),
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    }));
    let json_ok = QueuedBrokerReply::Buffered(Ok(HttpBrokerResponse {
        status: 200,
        headers: json_headers,
        body: json!({
            "id": "msg_json_recovered_2",
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "text", "text": "JSON recovered" }],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": 10, "output_tokens": 4 }
        })
        .to_string()
        .into_bytes(),
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    }));
    let broker_json = Arc::new(SequenceMockBroker::new(vec![json_empty, json_ok]));
    let provider_json = AnthropicMessagesProvider::new(
        base_config().with_stream(false).with_retry_policy(policy),
        broker_json.clone(),
    )
    .unwrap();
    let (tx_json, rx_json) = mpsc::channel(16);
    let result_json = provider_json
        .stream_turn_typed(text_plan("json empty"), tx_json)
        .await
        .expect("non-streaming JSON empty completion must retry and recover");
    let events_json = drain_events(rx_json).await;
    assert_eq!(broker_json.captured().len(), 2);
    assert_eq!(
        result_json.response_id.as_deref(),
        Some("msg_json_recovered_2")
    );
    assert_eq!(
        events_json
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );
}

#[tokio::test]
async fn pre_delta_retry_cancels_promptly_when_event_receiver_is_dropped() {
    let policy = RetryPolicy::default()
        .with_max_attempts(3)
        .with_base_delay(Duration::from_secs(10))
        .with_max_delay(Duration::from_secs(30))
        .with_max_total_wait(Duration::from_secs(60));

    let broker = Arc::new(SequenceMockBroker::new(vec![
        http_status_reply(
            429,
            BTreeMap::from([("Retry-After".to_owned(), "25".to_owned())]),
            "rate_limit_error",
            "Back off for 25s",
        ),
        sse_text_ok("msg_never_called", "unreachable"),
    ]));
    let provider =
        AnthropicMessagesProvider::new(base_config().with_retry_policy(policy), broker.clone())
            .unwrap();

    let (event_tx, event_rx) = mpsc::channel(8);
    let handle = tokio::spawn(async move {
        provider
            .stream_turn(text_plan("cancel during retry"), event_tx)
            .await
    });

    // Yield briefly so attempt 1 enters the 25s Retry-After sleep, then drop the receiver.
    tokio::time::sleep(Duration::from_millis(20)).await;
    drop(event_rx);

    let outcome = tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("dropping event_rx must interrupt Retry-After sleep promptly")
        .unwrap();
    assert!(
        matches!(outcome, Err(SdkError::Cancelled(_))),
        "expected Cancelled after dropping event_rx, got {outcome:?}"
    );
    assert_eq!(broker.captured().len(), 1);
}

// ============================================================================
// 4. Real Multimodal ImageRef Native Wire Encoding & Fail-Closed Validation
// ============================================================================

struct OversizedStubResolver {
    reported_len: usize,
}

impl ImagePayloadResolver for OversizedStubResolver {
    fn resolve_image_bytes(
        &self,
        _blob_ref: &BlobRef,
        _media_type: &str,
        _max_bytes: usize,
    ) -> ImagePayloadLookup {
        ImagePayloadLookup::TooLarge {
            byte_len: self.reported_len,
        }
    }
}

fn png_header(width: u32, height: u32, unique: u8) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(33);
    bytes.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    bytes.extend_from_slice(&13u32.to_be_bytes());
    bytes.extend_from_slice(b"IHDR");
    bytes.extend_from_slice(&width.to_be_bytes());
    bytes.extend_from_slice(&height.to_be_bytes());
    bytes.extend_from_slice(&[8, 2, 0, 0, 0]);
    bytes.extend_from_slice(&[0, 0, 0, unique]);
    bytes
}

fn webp_vp8(width: u16, height: u16) -> Vec<u8> {
    let mut bytes = b"RIFF\x16\0\0\0WEBPVP8 \x0a\0\0\0\0\0\0\x9d\x01\x2a".to_vec();
    bytes.extend_from_slice(&width.to_le_bytes());
    bytes.extend_from_slice(&height.to_le_bytes());
    bytes
}

#[test]
fn image_dimensions_and_request_headroom_degrade_before_base64_encoding() {
    assert_eq!(
        ANTHROPIC_MAX_REQUEST_IMAGE_BASE64_BYTES + ANTHROPIC_REQUEST_NON_IMAGE_HEADROOM_BYTES,
        ANTHROPIC_MAX_REQUEST_BYTES
    );

    let encode_pngs = |dimensions: &[(u32, u32)]| {
        let mut resolver = InMemoryImagePayloadResolver::new();
        let mut blocks = Vec::new();
        for (index, &(width, height)) in dimensions.iter().enumerate() {
            let bytes = png_header(width, height, u8::try_from(index).unwrap_or(u8::MAX));
            let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
            resolver.insert(blob_ref.clone(), bytes);
            blocks.push(ContentBlock::ImageRef {
                blob_ref,
                media_type: "image/png".to_owned(),
            });
        }
        let encoded = encode_messages_request_with_options(
            &base_config(),
            &simple_plan(vec![user_message(1, blocks)]),
            &EncodeOptions::new().with_image_resolver(&resolver),
        )
        .unwrap();
        encoded.body().unwrap()
    };

    let normal_request = encode_pngs(&[(3_001, 1), (8_001, 1)]);
    assert_eq!(normal_request["messages"][0]["content"][0]["type"], "image");
    assert_eq!(normal_request["messages"][0]["content"][1]["type"], "text");

    let many_dimensions = vec![(3_001, 1); 21];
    let many_request = encode_pngs(&many_dimensions);
    assert!(
        many_request["messages"][0]["content"]
            .as_array()
            .unwrap()
            .iter()
            .all(|block| block["type"] == "text"),
        "requests with more than 20 images must enforce the 3000px side limit"
    );
}

#[test]
fn malformed_mismatched_and_zero_dimension_images_degrade_to_placeholders() {
    let cases = [
        (b"not-an-image".to_vec(), "image/png"),
        (png_header(9_000, 1, 7), "image/jpeg"),
        (png_header(0, 480, 8), "image/png"),
        (webp_vp8(0, 480), "image/webp"),
    ];
    for (bytes, media_type) in cases {
        let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
        let mut resolver = InMemoryImagePayloadResolver::new();
        resolver.insert(blob_ref.clone(), bytes);
        let plan = simple_plan(vec![user_message(
            1,
            vec![ContentBlock::ImageRef {
                blob_ref: blob_ref.clone(),
                media_type: media_type.to_owned(),
            }],
        )]);
        let encoded = encode_messages_request_with_options(
            &base_config(),
            &plan,
            &EncodeOptions::new().with_image_resolver(&resolver),
        )
        .expect("invalid image dimensions must degrade instead of encoding");
        let body = encoded.body().unwrap();
        assert_eq!(body["messages"][0]["content"][0]["type"], "text");
        assert_eq!(
            body["messages"][0]["content"][0]["text"],
            format!("[image_ref: {media_type} {blob_ref}]")
        );
    }
}

#[tokio::test]
async fn multimodal_image_ref_encodes_native_anthropic_base64_blocks_and_tool_results() {
    let png_bytes = png_header(640, 480, 1);
    let webp_bytes = webp_vp8(640, 480);
    let png_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&png_bytes));
    let webp_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&webp_bytes));

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(png_ref.clone(), png_bytes.clone());
    resolver.insert(webp_ref.clone(), webp_bytes.clone());
    let resolver = Arc::new(resolver);

    let call_id = LogicalCallId::initial();
    let native_call_id = ProviderCallId::new("toolu_screenshot_01").unwrap();

    let plan = simple_plan(vec![
        user_message(
            1,
            vec![
                ContentBlock::Text {
                    text: "Inspect this UI screenshot.".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: png_ref,
                    media_type: "image/png".to_owned(),
                },
            ],
        ),
        CanonicalMessage {
            entry_id: 2,
            parent_entry_id: Some(1),
            turn_id: TurnId::new(1),
            role: MessageRole::Assistant,
            content: vec![ContentBlock::ToolCall(ToolCallSpec {
                logical_call_id: call_id,
                provider_call_id: Some(native_call_id.clone()),
                provider_item_id: None,
                execution_owner: ExecutionOwner::Host,
                tool_name: "capture_viewport".to_owned(),
                arguments_json: json!({ "selector": "#app" }),
            })],
            created_at_unix_ms: 1_700_000_000_002,
            injection_receipts: Vec::new(),
        },
        CanonicalMessage {
            entry_id: 3,
            parent_entry_id: Some(2),
            turn_id: TurnId::new(1),
            role: MessageRole::Tool,
            content: vec![ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: call_id,
                provider_call_id: Some(native_call_id),
                provider_item_id: None,
                tool_name: "capture_viewport".to_owned(),
                outcome: ToolOutcome::Completed {
                    output: ToolOutput {
                        content_blocks: vec![
                            ContentBlock::Text {
                                text: "Captured #app viewport".to_owned(),
                            },
                            ContentBlock::ImageRef {
                                blob_ref: webp_ref,
                                media_type: "IMAGE/WEBP; charset=binary".to_owned(),
                            },
                        ],
                        details_json: Value::Null,
                        artifacts: Vec::new(),
                        is_error: false,
                    },
                },
            })],
            created_at_unix_ms: 1_700_000_000_003,
            injection_receipts: Vec::new(),
        },
    ]);

    let broker = Arc::new(SequenceMockBroker::new(vec![sse_text_ok(
        "msg_vision_ok",
        "Both images look good.",
    )]));
    let provider = AnthropicMessagesProvider::new(base_config(), broker.clone())
        .unwrap()
        .with_image_resolver(resolver);

    let (event_tx, _event_rx) = mpsc::channel(16);
    let turn_result = provider
        .stream_turn_with_options(
            plan.with_options(
                ModelRequestOptions::new().with_cache_retention(CacheRetention::Persistent),
            ),
            event_tx,
        )
        .await
        .expect("multimodal image turn must encode and succeed");
    assert_eq!(turn_result.response_id.as_deref(), Some("msg_vision_ok"));

    let captured = broker.captured();
    assert_eq!(captured.len(), 1);
    let body: Value = serde_json::from_slice(&captured[0].body).unwrap();

    // User turn content[1] must be native Anthropic base64 image block (NOT stringified placeholder!)
    // and receives Persistent 1h cache_control because Anthropic allows caching on image blocks.
    let user_image = &body["messages"][0]["content"][1];
    assert_eq!(user_image["type"], "image");
    assert_eq!(user_image["source"]["type"], "base64");
    assert_eq!(user_image["source"]["media_type"], "image/png");
    assert_eq!(user_image["source"]["data"], encode_base64(&png_bytes));
    assert_eq!(
        user_image["cache_control"],
        json!({ "type": "ephemeral", "ttl": "1h" })
    );
    assert!(!captured[0].body.windows(10).any(|win| win == b"[image_ref"));
    assert!(
        captured[0]
            .headers
            .get("anthropic-beta")
            .is_some_and(|beta| beta.split(',').any(|tok| tok == EXTENDED_CACHE_TTL_BETA))
    );

    // Multimodal tool_result emits native array content with text + base64 image block.
    let tool_result = &body["messages"][2]["content"][0];
    assert_eq!(tool_result["type"], "tool_result");
    assert_eq!(tool_result["tool_use_id"], "toolu_screenshot_01");
    let tool_content = tool_result["content"].as_array().unwrap();
    assert_eq!(tool_content.len(), 2);
    assert_eq!(
        tool_content[0],
        json!({ "type": "text", "text": "Captured #app viewport" })
    );
    assert_eq!(
        tool_content[1],
        json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/webp",
                "data": encode_base64(&webp_bytes),
            }
        })
    );
}

#[tokio::test]
async fn unresolvable_and_over_budget_images_degrade_to_text_placeholders_keeping_newest() {
    assert_eq!(
        anthropic_max_request_images("claude-sonnet-4-5-20250929"),
        ANTHROPIC_MAX_REQUEST_IMAGES
    );
    assert_eq!(
        anthropic_max_request_images("claude-haiku-4-5-20251001"),
        ANTHROPIC_MAX_REQUEST_IMAGES
    );
    assert_eq!(
        anthropic_max_request_images("claude-opus-4-6"),
        ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT
    );
    assert_eq!(
        anthropic_max_request_images("claude-opus-4-7"),
        ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT
    );
    assert_eq!(
        anthropic_max_request_images("claude-mythos-preview"),
        ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT
    );

    let sample_bytes = png_header(1, 1, 2);
    let valid_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&sample_bytes));
    let empty_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b""));
    let missing_ref = BlobRef::new("blob:missing-img").unwrap();

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(valid_ref.clone(), sample_bytes);
    resolver.insert(empty_ref.clone(), Vec::new());
    let resolver = Arc::new(resolver);

    // 1. Unsupported MIME types (e.g. from v3 imports) degrade to text placeholders both with
    //    and without a resolver so historical images never wedge a session.
    for bad_mime in [
        "image/svg+xml",
        "image/bmp",
        "text/html",
        "image/png\r\nX-Injected: 1",
    ] {
        let plan = simple_plan(vec![user_message(
            1,
            vec![ContentBlock::ImageRef {
                blob_ref: valid_ref.clone(),
                media_type: bad_mime.to_owned(),
            }],
        )]);
        for opts in [
            EncodeOptions::new().with_image_resolver(resolver.as_ref()),
            EncodeOptions::new(),
        ] {
            let encoded = encode_messages_request_with_options(&base_config(), &plan, &opts)
                .expect("unsupported MIME must degrade to placeholder text");
            let body = encoded.body().unwrap();
            let block = &body["messages"][0]["content"][0];
            assert_eq!(block["type"], "text");
            assert_eq!(
                block["text"],
                format!("[image_ref: {bad_mime} {valid_ref}]")
            );
        }
    }

    // 2. Oversized image payload (> 7.5 MB raw / > 10 MB base64) degrades to text placeholder.
    let huge_ref = BlobRef::new("blob:huge-img").unwrap();
    let oversized_plan = simple_plan(vec![user_message(
        1,
        vec![ContentBlock::ImageRef {
            blob_ref: huge_ref.clone(),
            media_type: "image/jpeg".to_owned(),
        }],
    )]);
    let oversized_resolver = OversizedStubResolver {
        reported_len: ANTHROPIC_MAX_IMAGE_RAW_BYTES + 1,
    };
    let oversized_encoded = encode_messages_request_with_options(
        &base_config(),
        &oversized_plan,
        &EncodeOptions::new().with_image_resolver(&oversized_resolver),
    )
    .expect("oversized image must degrade to text placeholder");
    let oversized_body = oversized_encoded.body().unwrap();
    assert_eq!(oversized_body["messages"][0]["content"][0]["type"], "text");
    assert_eq!(
        oversized_body["messages"][0]["content"][0]["text"],
        format!("[image_ref: image/jpeg {huge_ref}]")
    );

    // 3. Empty, missing, and unconfigured-resolver images all degrade to text placeholders.
    for (blob_ref, media_type, use_resolver) in [
        (empty_ref, "image/gif", true),
        (missing_ref, "image/png", true),
        (valid_ref.clone(), "image/png", false),
    ] {
        let plan = simple_plan(vec![user_message(
            1,
            vec![ContentBlock::ImageRef {
                blob_ref: blob_ref.clone(),
                media_type: media_type.to_owned(),
            }],
        )]);
        let opts = if use_resolver {
            EncodeOptions::new().with_image_resolver(resolver.as_ref())
        } else {
            EncodeOptions::new()
        };
        let encoded = encode_messages_request_with_options(&base_config(), &plan, &opts)
            .expect("unresolvable image must degrade to placeholder text");
        let body = encoded.body().unwrap();
        assert_eq!(body["messages"][0]["content"][0]["type"], "text");
        assert_eq!(
            body["messages"][0]["content"][0]["text"],
            format!("[image_ref: {media_type} {blob_ref}]")
        );
    }

    // 4. Exceeding 100 images on a 200k-context model evicts the oldest images in a batch of ten
    //    so the placeholder/native boundary remains stable across consecutive tool-loop turns.
    let mut oldest_to_newest = Vec::with_capacity(ANTHROPIC_MAX_REQUEST_IMAGES + 3);
    let mut many_resolver = InMemoryImagePayloadResolver::new();
    for idx in 0..(ANTHROPIC_MAX_REQUEST_IMAGES + 3) {
        let bytes = png_header(1, 1, u8::try_from(idx.saturating_add(3)).unwrap_or(u8::MAX));
        let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
        many_resolver.insert(blob_ref.clone(), bytes);
        oldest_to_newest.push(blob_ref);
    }
    let many_blocks: Vec<ContentBlock> = oldest_to_newest
        .iter()
        .map(|blob_ref| ContentBlock::ImageRef {
            blob_ref: blob_ref.clone(),
            media_type: "image/png".to_owned(),
        })
        .collect();
    let many_plan = simple_plan(vec![user_message(1, many_blocks)]);
    let capped_200k = encode_messages_request_with_options(
        &base_config(),
        &many_plan,
        &EncodeOptions::new().with_image_resolver(&many_resolver),
    )
    .expect("over-cap image history must degrade oldest images to placeholders");
    let capped_200k_body = capped_200k.body().unwrap();
    let content_200k = capped_200k_body["messages"][0]["content"]
        .as_array()
        .unwrap();
    assert_eq!(content_200k.len(), ANTHROPIC_MAX_REQUEST_IMAGES + 3);
    for (idx, block) in content_200k.iter().enumerate() {
        if idx < 10 {
            assert_eq!(block["type"], "text", "oldest image {idx} should degrade");
            assert_eq!(
                block["text"],
                format!("[image_ref: image/png {}]", oldest_to_newest[idx])
            );
        } else {
            assert_eq!(
                block["type"], "image",
                "newest image {idx} should remain native"
            );
        }
    }

    let next_bytes = png_header(1, 1, 254);
    let next_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&next_bytes));
    many_resolver.insert(next_ref.clone(), next_bytes);
    let mut next_blocks = many_plan.messages[0].content.clone();
    next_blocks.push(ContentBlock::ImageRef {
        blob_ref: next_ref,
        media_type: "image/png".to_owned(),
    });
    let next_plan = simple_plan(vec![user_message(1, next_blocks)]);
    let next_encoded = encode_messages_request_with_options(
        &base_config(),
        &next_plan,
        &EncodeOptions::new().with_image_resolver(&many_resolver),
    )
    .unwrap();
    let next_body = next_encoded.body().unwrap();
    let next_content = next_body["messages"][0]["content"].as_array().unwrap();
    assert!(
        next_content[..10]
            .iter()
            .all(|block| block["type"] == "text")
    );
    assert_eq!(next_content[10]["type"], "image");

    // 5. A 1M-context model (e.g. claude-opus-4-6) accepts > 100 images natively (up to 600).
    let mut long_ctx_plan = many_plan;
    long_ctx_plan.model = "claude-opus-4-6".to_owned();
    let long_ctx_cfg = AnthropicMessagesConfig::new(
        DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT,
        "claude-opus-4-6",
        ProviderAccountAffinity::new("acct-anthropic-test").unwrap(),
        SecretHandleId::new("anthropic-api-key").unwrap(),
    );
    let long_ctx_encoded = encode_messages_request_with_options(
        &long_ctx_cfg,
        &long_ctx_plan,
        &EncodeOptions::new().with_image_resolver(&many_resolver),
    )
    .expect("1M-context model must accept > 100 images");
    let long_ctx_body = long_ctx_encoded.body().unwrap();
    let content_1m = long_ctx_body["messages"][0]["content"].as_array().unwrap();
    assert!(
        content_1m.iter().all(|block| block["type"] == "image"),
        "all 103 images must stay native on a 1M-context model"
    );
}

#[test]
fn tampered_image_digest_fails_closed_before_sending() {
    let tampered_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"expected-bytes"));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(tampered_ref.clone(), b"tampered-bytes".to_vec());

    let tampered_plan = simple_plan(vec![user_message(
        1,
        vec![ContentBlock::ImageRef {
            blob_ref: tampered_ref,
            media_type: "image/png".to_owned(),
        }],
    )]);
    let tampered_err = encode_messages_request_with_options(
        &base_config(),
        &tampered_plan,
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .expect_err("tampered SHA-256 image must fail closed");
    assert!(matches!(
        tampered_err,
        AnthropicError::ImageEncode(ImageEncodeError::DigestMismatch(_))
    ));
    assert!(matches!(
        SdkError::from(tampered_err),
        SdkError::InvalidArgument(_)
    ));
}

#[test]
fn failed_tool_result_with_image_emits_text_only_content_without_image_blocks() {
    let png_bytes = b"\x89PNG\r\n\x1a\nerror-screenshot";
    let png_digest = ContentDigest::sha256_of(png_bytes);
    let png_ref = BlobRef::new(format!("blob:sha256:{}", png_digest.as_hex())).unwrap();
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(png_ref.clone(), png_bytes.to_vec());

    let call_spec = ToolCallSpec {
        logical_call_id: LogicalCallId::new(1),
        provider_call_id: Some(ProviderCallId::new("toolu_err_img").unwrap()),
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: "mcp_screenshot".to_owned(),
        arguments_json: json!({}),
    };
    let failed_result = ToolResultBlock {
        logical_call_id: LogicalCallId::new(1),
        provider_call_id: Some(ProviderCallId::new("toolu_err_img").unwrap()),
        provider_item_id: None,
        tool_name: "mcp_screenshot".to_owned(),
        outcome: ToolOutcome::Completed {
            output: ToolOutput {
                content_blocks: vec![
                    ContentBlock::Text {
                        text: "Capture failed on target window".to_owned(),
                    },
                    ContentBlock::ImageRef {
                        blob_ref: png_ref.clone(),
                        media_type: "image/png".to_owned(),
                    },
                ],
                details_json: Value::Null,
                is_error: true,
                artifacts: Vec::new(),
            },
        },
    };
    let plan = simple_plan(vec![
        user_message(
            1,
            vec![ContentBlock::Text {
                text: "Take a screenshot".to_owned(),
            }],
        ),
        CanonicalMessage {
            entry_id: 2,
            parent_entry_id: Some(1),
            turn_id: TurnId::new(1),
            role: MessageRole::Assistant,
            content: vec![ContentBlock::ToolCall(call_spec)],
            created_at_unix_ms: 1_700_000_000_002,
            injection_receipts: Vec::new(),
        },
        CanonicalMessage {
            entry_id: 3,
            parent_entry_id: Some(2),
            turn_id: TurnId::new(1),
            role: MessageRole::Tool,
            content: vec![ContentBlock::ToolResult(failed_result)],
            created_at_unix_ms: 1_700_000_000_003,
            injection_receipts: Vec::new(),
        },
    ]);

    let encoded = encode_messages_request_with_options(
        &base_config(),
        &plan,
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .expect("failed tool result with image must encode cleanly");
    let encoded_body = encoded.body().unwrap();
    let tool_result_block = &encoded_body["messages"][2]["content"][0];
    assert_eq!(tool_result_block["type"], "tool_result");
    assert_eq!(tool_result_block["is_error"], true);
    let content_text = tool_result_block["content"]
        .as_str()
        .expect("is_error tool_result must encode as text-only content");
    assert!(content_text.contains("Capture failed on target window"));
    assert!(content_text.contains(&format!("[image_ref: image/png {png_ref}]")));
}

// ============================================================================
// 5. ModelRequestOptions Support (ServiceTier, CacheRetention, Sampling)
// ============================================================================

#[tokio::test]
async fn model_request_options_encode_sampling_service_tier_and_cache_retention_on_wire() {
    assert_eq!(anthropic_service_tier(ServiceTier::Default), None);
    assert_eq!(anthropic_service_tier(ServiceTier::Fast), Some("auto"));
    assert_eq!(anthropic_service_tier(ServiceTier::UltraFast), Some("auto"));
    assert_eq!(
        anthropic_service_tier(ServiceTier::Slow),
        Some("standard_only")
    );

    let broker = Arc::new(SequenceMockBroker::new(vec![
        sse_text_ok("msg_opts_persistent_fast", "Fast persistent reply"),
        sse_text_ok("msg_opts_ephemeral_slow", "Slow ephemeral reply"),
        sse_text_ok("msg_opts_default_compat", "Backwards compatible reply"),
    ]));

    // Start with prompt caching disabled and 5m default TTL to prove ModelRequestOptions overrides work.
    let config = base_config()
        .with_prompt_caching(false)
        .with_cache_ttl(AnthropicCacheTtl::Default5m)
        .with_max_tokens(4096);
    let provider = AnthropicMessagesProvider::new(config, broker.clone()).unwrap();

    // 1. Valid ModelRequestOptions: Persistent cache + Fast tier + compatible SamplingParams
    //    (temperature without top_p, since Anthropic forbids sending both together).
    let sampling = SamplingParams::new()
        .with_temperature(0.25)
        .unwrap()
        .with_top_k(32)
        .unwrap()
        .with_max_output_tokens(1024)
        .unwrap()
        .with_stop_sequences(vec!["STOP_HERE".to_owned(), "\n---".to_owned()])
        .unwrap();
    let envelope = text_plan("Use request options").with_options(
        ModelRequestOptions::new()
            .with_service_tier(ServiceTier::Fast)
            .with_cache_retention(CacheRetention::Persistent)
            .with_model_role(ModelRole::Plan)
            .with_sampling(sampling)
            .unwrap(),
    );

    let (tx_one, _rx_one) = mpsc::channel(16);
    let res_one = provider
        .stream_turn_with_options(envelope, tx_one)
        .await
        .expect("stream_turn_with_options must succeed");
    assert_eq!(
        res_one.response_id.as_deref(),
        Some("msg_opts_persistent_fast")
    );

    // 2. Slow service tier + Ephemeral cache retention (5m ephemeral, no 1h beta header).
    let slow_options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Slow)
        .with_cache_retention(CacheRetention::Ephemeral);
    let (tx_two, _rx_two) = mpsc::channel(16);
    let res_two = provider
        .stream_turn_with_options(
            text_plan("Slow ephemeral").with_options(slow_options),
            tx_two,
        )
        .await
        .expect("slow ephemeral options must succeed");
    assert_eq!(
        res_two.response_id.as_deref(),
        Some("msg_opts_ephemeral_slow")
    );

    // 3. Backwards-compatible stream_turn omits service_tier and sampling fields and respects config.
    let (tx_three, _rx_three) = mpsc::channel(16);
    let res_three = provider
        .stream_turn(text_plan("Legacy stream_turn"), tx_three)
        .await
        .expect("stream_turn must stay 100% backwards-compatible");
    assert_eq!(
        res_three.response_id.as_deref(),
        Some("msg_opts_default_compat")
    );

    let captured = broker.captured();
    assert_eq!(captured.len(), 3);

    // Inspect request 1: Fast + Persistent + SamplingParams.
    let body_one: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(body_one["service_tier"], "auto");
    assert_eq!(body_one["temperature"], 0.25);
    assert!(body_one.get("top_p").is_none());
    assert_eq!(body_one["top_k"], 32);
    assert_eq!(body_one["max_tokens"], 1024);
    assert_eq!(body_one["stop_sequences"], json!(["STOP_HERE", "\n---"]));
    assert_eq!(
        body_one["system"][0]["cache_control"],
        json!({ "type": "ephemeral", "ttl": "1h" })
    );
    assert_eq!(
        body_one["messages"][0]["content"][0]["cache_control"],
        json!({ "type": "ephemeral", "ttl": "1h" })
    );
    let beta_one = captured[0]
        .headers
        .get("anthropic-beta")
        .expect("Persistent cache retention must advertise extended-cache-ttl beta");
    assert!(
        beta_one
            .split(',')
            .any(|tok| tok == EXTENDED_CACHE_TTL_BETA)
    );

    // Inspect request 2: Slow + Ephemeral.
    let body_two: Value = serde_json::from_slice(&captured[1].body).unwrap();
    assert_eq!(body_two["service_tier"], "standard_only");
    assert_eq!(body_two["max_tokens"], 4096);
    assert!(body_two.get("temperature").is_none());
    assert!(body_two.get("top_p").is_none());
    assert!(body_two.get("top_k").is_none());
    assert!(body_two.get("stop_sequences").is_none());
    assert_eq!(
        body_two["system"][0]["cache_control"],
        json!({ "type": "ephemeral" })
    );
    assert!(
        captured[1]
            .headers
            .get("anthropic-beta")
            .is_none_or(|beta| !beta.contains(EXTENDED_CACHE_TTL_BETA))
    );

    // Inspect request 3: Legacy stream_turn (config had prompt_caching = false).
    let body_three: Value = serde_json::from_slice(&captured[2].body).unwrap();
    assert_eq!(body_three["max_tokens"], 4096);
    assert!(body_three.get("service_tier").is_none());
    assert!(body_three.get("temperature").is_none());
    assert!(body_three.get("top_p").is_none());
    assert!(body_three.get("top_k").is_none());
    assert!(body_three.get("stop_sequences").is_none());
    assert!(body_three["system"][0].get("cache_control").is_none());
    assert!(
        body_three["messages"][0]["content"][0]
            .get("cache_control")
            .is_none()
    );

    // 4. CacheRetention::Ephemeral overrides a config that had Extended1h TTL (no 1h ttl/beta).
    let extended_cfg = base_config()
        .with_prompt_caching(true)
        .with_cache_ttl(AnthropicCacheTtl::Extended1h);
    let ephemeral_override = encode_messages_request_with_options(
        &extended_cfg,
        &text_plan("override 1h down to 5m"),
        &EncodeOptions::new().with_request_options(
            &ModelRequestOptions::new().with_cache_retention(CacheRetention::Ephemeral),
        ),
    )
    .unwrap();
    let ephemeral_body = ephemeral_override.body().unwrap();
    assert_eq!(
        ephemeral_body["system"][0]["cache_control"],
        json!({ "type": "ephemeral" })
    );
    assert!(
        !ephemeral_override
            .required_betas
            .iter()
            .any(|beta| beta == EXTENDED_CACHE_TTL_BETA)
    );
}

#[test]
fn config_retry_policy_has_sensible_defaults_and_clamps_on_deserialize() {
    let default_cfg = base_config();
    assert_eq!(default_cfg.retry_policy, RetryPolicy::default());

    let serialized = serde_json::to_string(&default_cfg).unwrap();
    let roundtripped: AnthropicMessagesConfig = serde_json::from_str(&serialized).unwrap();
    assert_eq!(roundtripped, default_cfg);

    // Backwards-compatible deserialization when older config JSON omits `retry_policy`.
    let mut legacy_json: Value = serde_json::to_value(&default_cfg).unwrap();
    legacy_json.as_object_mut().unwrap().remove("retry_policy");
    let decoded_legacy: AnthropicMessagesConfig = serde_json::from_value(legacy_json).unwrap();
    assert_eq!(decoded_legacy.retry_policy, RetryPolicy::default());
}

#[test]
fn sampling_options_reject_incompatible_model_and_thinking_combinations_before_send() {
    let plan_45 = text_plan("Check sampling rules");

    // 1. Setting both temperature and top_p fails closed on all models.
    let both_temp_and_top_p = ModelRequestOptions::new()
        .with_sampling(
            SamplingParams::new()
                .with_temperature(0.5)
                .unwrap()
                .with_top_p(0.9)
                .unwrap(),
        )
        .unwrap();
    assert!(matches!(
        encode_messages_request_with_options(
            &base_config(),
            &plan_45,
            &EncodeOptions::new().with_request_options(&both_temp_and_top_p),
        ),
        Err(AnthropicError::UnsupportedSampling { ref parameter, .. })
            if parameter == "temperature+top_p"
    ));

    // 2. temperature > 1.0 fails closed (Anthropic accepts 0.0..=1.0).
    let high_temp = ModelRequestOptions::new()
        .with_sampling(SamplingParams::new().with_temperature(1.5).unwrap())
        .unwrap();
    assert!(matches!(
        encode_messages_request_with_options(
            &base_config(),
            &plan_45,
            &EncodeOptions::new().with_request_options(&high_temp),
        ),
        Err(AnthropicError::UnsupportedSampling { ref parameter, .. })
            if parameter == "temperature"
    ));

    // 3. With extended thinking enabled: temperature != 1, top_p < 0.95, top_k, or
    //    max_output_tokens <= budget_tokens (without interleaved) all fail closed.
    let mut thinking_cfg = base_config().with_thinking(AnthropicThinkingConfig {
        enabled: true,
        budget_tokens: Some(4_096),
        interleaved: false,
        effort: None,
    });
    thinking_cfg.max_tokens = 8_192;
    for (expected_param, bad_sampling) in [
        (
            "temperature",
            SamplingParams::new().with_temperature(0.7).unwrap(),
        ),
        ("top_p", SamplingParams::new().with_top_p(0.9).unwrap()),
        ("top_k", SamplingParams::new().with_top_k(20).unwrap()),
        (
            "max_output_tokens",
            SamplingParams::new().with_max_output_tokens(4_096).unwrap(),
        ),
    ] {
        let opts = ModelRequestOptions::new()
            .with_sampling(bad_sampling)
            .unwrap();
        assert!(matches!(
            encode_messages_request_with_options(
                &thinking_cfg,
                &plan_45,
                &EncodeOptions::new().with_request_options(&opts),
            ),
            Err(AnthropicError::UnsupportedSampling { ref parameter, .. })
                if parameter == expected_param
        ));
    }
    // Valid thinking sampling: temperature=1.0 or top_p=0.98 with max_output_tokens > budget.
    let ok_thinking_opts = ModelRequestOptions::new()
        .with_sampling(
            SamplingParams::new()
                .with_top_p(0.98)
                .unwrap()
                .with_max_output_tokens(6_000)
                .unwrap(),
        )
        .unwrap();
    encode_messages_request_with_options(
        &thinking_cfg,
        &plan_45,
        &EncodeOptions::new().with_request_options(&ok_thinking_opts),
    )
    .expect("valid thinking sampling must succeed");

    // Interleaved thinking from an extra beta header also lifts the `max_tokens` limit.
    let small_max_tokens = ModelRequestOptions::new()
        .with_sampling(SamplingParams::new().with_max_output_tokens(4_096).unwrap())
        .unwrap();
    let mut interleaved_cfg = thinking_cfg.clone();
    interleaved_cfg
        .extra_betas
        .push(INTERLEAVED_THINKING_BETA.to_owned());
    encode_messages_request_with_options(
        &interleaved_cfg,
        &plan_45,
        &EncodeOptions::new().with_request_options(&small_max_tokens),
    )
    .expect("the budget may exceed `max_tokens` with interleaved thinking");

    // 4. Claude 4.7+ AND Claude Mythos Preview require FixedOnly sampling (temperature=1.0 or
    //    top_p=0.99, no top_k) even without thinking.
    for fixed_model in ["claude-opus-4-7", "claude-mythos-preview"] {
        let mut plan_fixed = text_plan("Fixed-only sampling");
        plan_fixed.model = fixed_model.to_owned();
        let cfg_fixed = AnthropicMessagesConfig::new(
            DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT,
            fixed_model,
            ProviderAccountAffinity::new("acct-anthropic-test").unwrap(),
            SecretHandleId::new("anthropic-api-key").unwrap(),
        );
        for (expected_param, bad_sampling) in [
            (
                "temperature",
                SamplingParams::new().with_temperature(0.5).unwrap(),
            ),
            ("top_p", SamplingParams::new().with_top_p(0.95).unwrap()),
            ("top_k", SamplingParams::new().with_top_k(16).unwrap()),
        ] {
            let opts = ModelRequestOptions::new()
                .with_sampling(bad_sampling)
                .unwrap();
            assert!(matches!(
                encode_messages_request_with_options(
                    &cfg_fixed,
                    &plan_fixed,
                    &EncodeOptions::new().with_request_options(&opts),
                ),
                Err(AnthropicError::UnsupportedSampling { ref parameter, ref model, .. })
                    if parameter == expected_param && model == fixed_model
            ));
        }
        let ok_temp = ModelRequestOptions::new()
            .with_sampling(SamplingParams::new().with_temperature(1.0).unwrap())
            .unwrap();
        let ok_top_p = ModelRequestOptions::new()
            .with_sampling(SamplingParams::new().with_top_p(0.99).unwrap())
            .unwrap();
        encode_messages_request_with_options(
            &cfg_fixed,
            &plan_fixed,
            &EncodeOptions::new().with_request_options(&ok_temp),
        )
        .expect("fixed-only model must accept temperature=1.0");
        encode_messages_request_with_options(
            &cfg_fixed,
            &plan_fixed,
            &EncodeOptions::new().with_request_options(&ok_top_p),
        )
        .expect("fixed-only model must accept top_p=0.99");
    }

    // 5. API version 2026-10-21 rejects all three sampling parameters regardless of model.
    let v2026_cfg = base_config().with_anthropic_version("2026-10-21");
    for (expected_param, sampling) in [
        (
            "temperature",
            SamplingParams::new().with_temperature(1.0).unwrap(),
        ),
        ("top_p", SamplingParams::new().with_top_p(0.99).unwrap()),
        ("top_k", SamplingParams::new().with_top_k(10).unwrap()),
    ] {
        let opts = ModelRequestOptions::new().with_sampling(sampling).unwrap();
        let err = encode_messages_request_with_options(
            &v2026_cfg,
            &plan_45,
            &EncodeOptions::new().with_request_options(&opts),
        )
        .expect_err("API version 2026-10-21 must reject all sampling params");
        assert!(matches!(
            err,
            AnthropicError::UnsupportedSampling { ref parameter, .. }
                if parameter == expected_param
        ));
        assert!(matches!(SdkError::from(err), SdkError::InvalidArgument(_)));
    }
}

#[tokio::test]
async fn provider_rejections_convert_to_structured_sdk_provider_rejected() {
    let http_error = |status: u16, extra_headers: &[(&str, &str)], body: &str| {
        let mut headers =
            BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]);
        for (name, val) in extra_headers {
            headers.insert((*name).to_owned(), (*val).to_owned());
        }
        QueuedBrokerReply::Buffered(Ok(HttpBrokerResponse {
            status,
            headers,
            body: body.as_bytes().to_vec(),
            final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
            redirect_count: 0,
        }))
    };
    let no_retry_cfg = base_config().with_retry_policy(RetryPolicy::no_retry());

    // 1. HTTP 429 with Retry-After -> ProviderRejected { status: 429, retryable: true, retry_after: Some(4s) }
    let broker_429 = Arc::new(SequenceMockBroker::new(vec![http_error(
        429,
        &[("retry-after", "4")],
        r#"{"type":"error","error":{"type":"rate_limit_error","message":"Too many requests"}}"#,
    )]));
    let provider_429 = AnthropicMessagesProvider::new(no_retry_cfg.clone(), broker_429).unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let err_429 = provider_429
        .stream_turn(text_plan("429"), tx)
        .await
        .expect_err("429 must fail");
    assert!(matches!(
        err_429,
        SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(delay),
            context_overflow: false,
            ..
        } if delay == Duration::from_secs(4)
    ));

    // 2. HTTP 529 overloaded -> ProviderRejected { status: 529, retryable: true }
    let broker_529 = Arc::new(SequenceMockBroker::new(vec![http_error(
        529,
        &[],
        r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
    )]));
    let provider_529 = AnthropicMessagesProvider::new(no_retry_cfg.clone(), broker_529).unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let err_529 = provider_529
        .stream_turn(text_plan("529"), tx)
        .await
        .expect_err("529 must fail");
    assert!(matches!(
        err_529,
        SdkError::ProviderRejected {
            status: 529,
            retryable: true,
            retry_after: None,
            context_overflow: false,
            ..
        }
    ));

    // 3. HTTP 429 with zero quota header -> ProviderRejected { status: 429, retryable: false }
    let broker_zero = Arc::new(SequenceMockBroker::new(vec![http_error(
        429,
        &[("x-ratelimit-limit-requests", "0")],
        r#"{"type":"error","error":{"type":"rate_limit_error","message":"Zero quota"}}"#,
    )]));
    let provider_zero = AnthropicMessagesProvider::new(no_retry_cfg.clone(), broker_zero).unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let err_zero = provider_zero
        .stream_turn(text_plan("429 zero"), tx)
        .await
        .expect_err("zero quota 429 must fail");
    assert!(matches!(
        err_zero,
        SdkError::ProviderRejected {
            status: 429,
            retryable: false,
            context_overflow: false,
            ..
        }
    ));

    // 4. HTTP 400 "prompt is too long" -> ProviderRejected { status: 400, retryable: false, context_overflow: true }
    let broker_overflow = Arc::new(SequenceMockBroker::new(vec![http_error(
        400,
        &[],
        r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}"#,
    )]));
    let provider_overflow =
        AnthropicMessagesProvider::new(no_retry_cfg.clone(), broker_overflow).unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let err_overflow = provider_overflow
        .stream_turn(text_plan("overflow"), tx)
        .await
        .expect_err("prompt overflow must fail");
    assert!(matches!(
        err_overflow,
        SdkError::ProviderRejected {
            status: 400,
            retryable: false,
            retry_after: None,
            context_overflow: true,
            ..
        }
    ));

    // 5. In-stream SSE overloaded_error / rate_limit_error / api_error / prompt-too-long
    for (sse_code, sse_msg, exp_status, exp_retryable, exp_overflow) in [
        (
            "overloaded_error",
            "Temporarily overloaded",
            529u16,
            true,
            false,
        ),
        (
            "rate_limit_error",
            "Rate limited mid-stream",
            429,
            true,
            false,
        ),
        ("api_error", "Internal upstream error", 500, true, false),
        (
            "invalid_request_error",
            "prompt is too long: 205000 tokens > 200000 maximum",
            400,
            false,
            true,
        ),
    ] {
        let sse = format!(
            "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"{sse_code}\",\"message\":\"{sse_msg}\"}}}}\n\n"
        );
        let broker_sse = Arc::new(SequenceMockBroker::new(vec![QueuedBrokerReply::Stream {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            chunks: vec![Ok(sse.into_bytes())],
        }]));
        let provider_sse =
            AnthropicMessagesProvider::new(no_retry_cfg.clone(), broker_sse).unwrap();
        let (tx, _rx) = mpsc::channel(8);
        let err_sse = provider_sse
            .stream_turn(text_plan("sse error"), tx)
            .await
            .expect_err("SSE error must fail");
        assert!(
            matches!(
                err_sse,
                SdkError::ProviderRejected {
                    status,
                    retryable,
                    context_overflow,
                    ..
                } if status == exp_status
                    && retryable == exp_retryable
                    && context_overflow == exp_overflow
            ),
            "unexpected SdkError for SSE `{sse_code}`: {err_sse:?}"
        );
    }
}
