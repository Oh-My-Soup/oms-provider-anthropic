//! Behavior-named integration tests for `oms-provider-anthropic` extensions:
//! - Prompt-cache keepalive controller (scheduled ticks, stop-on-drop, budget cap, idle & failure states)
//! - `/slow` service tier & slow-mode header parsing/hooks + `/extended-context` 1M beta opt-in
//! - Anthropic Beta on-demand remote compaction (`compact_remote`) mock HTTP round-trip & verbatim replay
//! - Configurable `ThinkingLoopDetector` + `StreamMarkupHealer` preserving signed Anthropic thinking blocks
//! - `AnthropicQuotaFetcher` parsing `anthropic-ratelimit-*` headers & `/api/oauth/usage` endpoint

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, CapabilityEpoch, ContentBlock,
    ContentDigest, HttpBrokerRequest, HttpBrokerResponse, LeaseEpoch, MessageRole,
    ModelRequestOptions, PolicyEpoch, ProviderAccountAffinity, ProviderEvent, ProviderFinishReason,
    ProviderRequestPlan, RedirectPolicy, ReplayMode, RunId, SamplingParams, SecretHandleId,
    ServiceTier, SessionId, TurnId,
};
use oms_provider_anthropic::{
    ANTHROPIC_SLOW_USAGE_LIMIT, ANTHROPIC_USAGE_LIMIT_HEADER, AnthropicAuthMode,
    AnthropicCacheKeepalive, AnthropicCacheKeepaliveMode, AnthropicCompactionOptions,
    AnthropicContextWindow, AnthropicError, AnthropicGraceUtilization, AnthropicMessagesConfig,
    AnthropicMessagesProvider, AnthropicQuotaFetcher, AnthropicSlowMode, AnthropicSlowModeFailure,
    AnthropicSlowModeHooks, AnthropicSlowModeRetry, AnthropicSlowModeSignal, AnthropicSlowOffer,
    AnthropicSlowStatus, AnthropicStreamFilterConfig, AtomicEpochProvider, CACHE_KEEPALIVE_BETA,
    CACHE_KEEPALIVE_HEADER, COMPACTION_BETA, CacheKeepaliveConfig,
    DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT, EXTENDED_CONTEXT_1M_BETA, EncodeOptions, EpochSnapshot,
    FixedClock, InMemoryReplayPayloadStore, KeepaliveStopReason, KeepaliveTickOutcome,
    LEGACY_COMPACTION_BETA, LogicalCallIdAllocator, MAX_COMPACTION_INSTRUCTIONS_BYTES,
    MAX_SLOW_MODE_CAPACITY_ATTEMPTS, MAX_SLOW_MODE_WAIT_MS, OAUTH_AUTH_BETA, PROVIDER_MODULE_ID,
    ParseContext, QuotaSource, QuotaStatus, QuotaUnit, RetryPolicy, StreamHealConfig,
    ThinkingLoopAction, ThinkingLoopConfig, ThinkingLoopKind, cache_touch_endpoint_url,
    encode_messages_request_with_options, parse_anthropic_slow_mode_headers,
    parse_messages_body_with_filters, parse_messages_stream_with_filters, usage_endpoint_url,
};
use oms_sdk::{
    CancelSignal, Clock, HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError,
};
use serde_json::{Value, json};
use tokio::{sync::mpsc, time::Instant};

struct MockBroker {
    captured_requests: Mutex<Vec<HttpBrokerRequest>>,
    queued_replies: Mutex<VecDeque<Result<HttpBrokerResponse, SdkError>>>,
    default_reply: Option<HttpBrokerResponse>,
}

impl MockBroker {
    fn queued(replies: Vec<Result<HttpBrokerResponse, SdkError>>) -> Self {
        Self {
            captured_requests: Mutex::new(Vec::new()),
            queued_replies: Mutex::new(replies.into()),
            default_reply: None,
        }
    }

    fn repeating(reply: HttpBrokerResponse) -> Self {
        Self {
            captured_requests: Mutex::new(Vec::new()),
            queued_replies: Mutex::new(VecDeque::new()),
            default_reply: Some(reply),
        }
    }

    fn captured(&self) -> Vec<HttpBrokerRequest> {
        self.captured_requests.lock().unwrap().clone()
    }

    fn request_count(&self) -> usize {
        self.captured_requests.lock().unwrap().len()
    }
}

#[async_trait]
impl HttpCredentialBroker for MockBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.captured_requests.lock().unwrap().push(req);
        if let Some(next) = self.queued_replies.lock().unwrap().pop_front() {
            return next;
        }
        if let Some(ref fallback) = self.default_reply {
            return Ok(fallback.clone());
        }
        panic!("MockBroker ran out of queued responses");
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let resp = self.execute_http(req).await?;
        let (tx, rx) = mpsc::channel(4);
        if !resp.body.is_empty() {
            tx.send(Ok(resp.body)).await.unwrap();
        }
        Ok(HttpBrokerStreamResponse {
            status: resp.status,
            headers: resp.headers,
            final_url: resp.final_url,
            redirect_count: resp.redirect_count,
            chunks: rx,
        })
    }
}

struct ChunkedStreamBroker {
    captured_requests: Mutex<Vec<HttpBrokerRequest>>,
    status: u16,
    headers: BTreeMap<String, String>,
    chunks: Mutex<Option<Vec<Vec<u8>>>>,
}

impl ChunkedStreamBroker {
    fn new(status: u16, headers: BTreeMap<String, String>, chunks: Vec<Vec<u8>>) -> Self {
        Self {
            captured_requests: Mutex::new(Vec::new()),
            status,
            headers,
            chunks: Mutex::new(Some(chunks)),
        }
    }
}

#[async_trait]
impl HttpCredentialBroker for ChunkedStreamBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("expected streaming call".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.captured_requests.lock().unwrap().push(req);
        let chunks = self
            .chunks
            .lock()
            .unwrap()
            .take()
            .expect("ChunkedStreamBroker only serves one stream");
        let (tx, rx) = mpsc::channel(chunks.len().max(1));
        for chunk in chunks {
            tx.send(Ok(chunk)).await.unwrap();
        }
        Ok(HttpBrokerStreamResponse {
            status: self.status,
            headers: self.headers.clone(),
            final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
            redirect_count: 0,
            chunks: rx,
        })
    }
}

struct MutableClock {
    now_ms: std::sync::atomic::AtomicU64,
}

impl MutableClock {
    fn new(initial_ms: u64) -> Self {
        Self {
            now_ms: std::sync::atomic::AtomicU64::new(initial_ms),
        }
    }

    fn advance_ms(&self, delta_ms: u64) {
        self.now_ms.fetch_add(delta_ms, Ordering::SeqCst);
    }
}

impl Clock for MutableClock {
    fn now_unix_ms(&self) -> u64 {
        self.now_ms.load(Ordering::SeqCst)
    }
}

fn base_config() -> AnthropicMessagesConfig {
    AnthropicMessagesConfig::new(
        DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT,
        "claude-sonnet-4-5",
        ProviderAccountAffinity::new("acct-anthropic-main").unwrap(),
        SecretHandleId::new("anthropic-api-key").unwrap(),
    )
    .with_system_override("Be accurate and concise.")
    .with_max_tokens(4096)
}

fn oauth_config() -> AnthropicMessagesConfig {
    AnthropicMessagesConfig::new(
        DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT,
        "claude-sonnet-4-5",
        ProviderAccountAffinity::new("acct-anthropic-oauth").unwrap(),
        SecretHandleId::new("anthropic-oauth-token").unwrap(),
    )
    .with_auth_mode(AnthropicAuthMode::OAuthBearer)
    .with_system_override("Be accurate and concise.")
    .with_max_tokens(4096)
}

fn text_plan(prompt: &str) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(1),
        attempt_id: AttemptId::initial(),
        model: "claude-sonnet-4-5".to_owned(),
        messages: vec![CanonicalMessage {
            entry_id: 1,
            parent_entry_id: None,
            turn_id: TurnId::new(1),
            role: MessageRole::User,
            content: vec![ContentBlock::Text {
                text: prompt.to_owned(),
            }],
            created_at_unix_ms: 1_750_000_000_001,
            injection_receipts: Vec::new(),
        }],
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-ext-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan-ext"),
    }
}

fn ok_json_response(body: &Value, headers: BTreeMap<String, String>) -> HttpBrokerResponse {
    let mut merged = BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]);
    merged.extend(headers);
    HttpBrokerResponse {
        status: 200,
        headers: merged,
        body: body.to_string().into_bytes(),
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    }
}

fn sse_response(frames: &[Value], extra_headers: BTreeMap<String, String>) -> HttpBrokerResponse {
    let mut body = String::new();
    for frame in frames {
        body.push_str("data: ");
        body.push_str(&frame.to_string());
        body.push_str("\n\n");
    }
    let mut headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);
    headers.extend(extra_headers);
    HttpBrokerResponse {
        status: 200,
        headers,
        body: body.into_bytes(),
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    }
}

fn sse_simple_text(
    response_id: &str,
    text: &str,
    headers: BTreeMap<String, String>,
) -> HttpBrokerResponse {
    sse_response(
        &[
            json!({
                "type": "message_start",
                "message": {
                    "id": response_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "usage": { "input_tokens": 18, "output_tokens": 1 }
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
                "usage": { "output_tokens": 5 }
            }),
            json!({ "type": "message_stop" }),
        ],
        headers,
    )
}

fn error_response(
    status: u16,
    headers: BTreeMap<String, String>,
    code: &str,
    message: &str,
) -> HttpBrokerResponse {
    HttpBrokerResponse {
        status,
        headers,
        body: json!({
            "type": "error",
            "error": { "type": code, "message": message }
        })
        .to_string()
        .into_bytes(),
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    }
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut out = Vec::new();
    while let Some(ev) = rx.recv().await {
        out.push(ev);
    }
    out
}

// ============================================================================
// 1. Prompt-Cache Keepalive: Scheduled Ticks, Stop-on-Drop, Budget & Guards
// ============================================================================

#[tokio::test(start_paused = true)]
async fn cache_keepalive_ticks_on_schedule_and_stops_on_drop() {
    let broker = Arc::new(MockBroker::repeating(ok_json_response(
        &json!({ "ok": true }),
        BTreeMap::new(),
    )));
    let clock = Arc::new(FixedClock::new(1_750_000_000_000));
    let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot {
        lease_epoch: LeaseEpoch::new(4),
        policy_epoch: PolicyEpoch::new(9),
        capability_epoch: CapabilityEpoch::new(15),
    }));

    let keepalive_cfg = CacheKeepaliveConfig::new()
        .with_interval(Duration::from_secs(30))
        .with_max_ticks(10);

    let keepalive = AnthropicCacheKeepalive::spawn(
        oauth_config(),
        broker.clone(),
        epochs,
        clock,
        CancelSignal::never(),
        "req_warm_prefix_alpha",
        keepalive_cfg,
    )
    .expect("keepalive controller must validate and spawn");

    assert!(keepalive.is_running());
    assert!(keepalive.is_available());
    assert_eq!(
        keepalive.touch_url(),
        "https://api.anthropic.com/v1/messages/cache_touch"
    );

    // Advance across two 30-second intervals -> exactly 2 cache_touch requests.
    tokio::time::advance(Duration::from_secs(30)).await;
    tokio::task::yield_now().await;
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_secs(30)).await;
    tokio::task::yield_now().await;
    tokio::task::yield_now().await;

    let snap_before_drop = keepalive.snapshot();
    assert!(snap_before_drop.running);
    assert_eq!(snap_before_drop.ticks_sent, 2);
    assert!(snap_before_drop.held_until_unix_ms.is_some());

    let captured = broker.captured();
    assert_eq!(captured.len(), 2);
    for req in &captured {
        assert_eq!(req.method, "POST");
        assert_eq!(req.url, "https://api.anthropic.com/v1/messages/cache_touch");
        assert_eq!(req.redirect_policy, RedirectPolicy::DenyAll);
        assert_eq!(
            req.secret_handle.as_ref().map(SecretHandleId::as_str),
            Some("anthropic-oauth-token")
        );
        assert_eq!(req.credential_header.as_deref(), Some("authorization"));
        assert_eq!(req.credential_prefix.as_deref(), Some("Bearer "));
        assert!(!req.headers.contains_key("authorization"));
        assert!(!req.headers.contains_key("x-api-key"));
        assert_eq!(
            req.headers.get("anthropic-beta").map(String::as_str),
            Some("oauth-2025-04-20,cache-keepalive-2026-09-03")
        );
        assert_eq!(req.lease_epoch, LeaseEpoch::new(4));
        assert_eq!(req.policy_epoch, PolicyEpoch::new(9));
        assert_eq!(req.capability_epoch, CapabilityEpoch::new(15));
        let body: Value = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(body, json!({ "request_id": "req_warm_prefix_alpha" }));
    }

    // Dropping the handle MUST immediately abort the background task and send zero more touches.
    drop(keepalive);
    tokio::time::advance(Duration::from_mins(5)).await;
    tokio::task::yield_now().await;
    assert_eq!(
        broker.request_count(),
        2,
        "dropping AnthropicCacheKeepalive must stop all further touches"
    );
}

#[tokio::test]
async fn cache_keepalive_enforces_tick_budget_cap_and_idle_activity_window() {
    let broker = Arc::new(MockBroker::repeating(ok_json_response(
        &json!({ "ok": true }),
        BTreeMap::new(),
    )));
    let clock = Arc::new(MutableClock::new(1_750_000_000_000));

    let keepalive = AnthropicCacheKeepalive::new(
        base_config(),
        broker.clone(),
        "req_budget_and_idle",
        CacheKeepaliveConfig::new()
            .with_max_ticks(2)
            .with_activity_window(Duration::from_secs(60))
            .with_record_lifetime(Duration::from_secs(120)),
    )
    .unwrap()
    .with_clock(clock.clone());

    // Tick 1 succeeds within activity window.
    let first = keepalive.tick_once().await;
    assert!(matches!(
        first,
        KeepaliveTickOutcome::Renewed { ticks_sent: 1, .. }
    ));
    assert_eq!(broker.request_count(), 1);

    // Advance past activity_window (61s > 60s) -> skipped without HTTP call.
    clock.advance_ms(61_000);
    assert_eq!(
        keepalive.tick_once().await,
        KeepaliveTickOutcome::SkippedIdle
    );
    assert_eq!(broker.request_count(), 1);

    // Recording new activity resumes renewal, and tick 2 exhausts the max_ticks=2 budget.
    keepalive.note_activity();
    let second = keepalive.tick_once().await;
    assert!(matches!(
        second,
        KeepaliveTickOutcome::Renewed { ticks_sent: 2, .. }
    ));
    assert_eq!(broker.request_count(), 2);
    assert!(!keepalive.is_running());
    assert_eq!(
        keepalive.snapshot().stop_reason,
        Some(KeepaliveStopReason::BudgetExhausted)
    );
    assert_eq!(keepalive.held_until_unix_ms(), None);

    // Further ticks never issue HTTP once budget is exhausted.
    assert_eq!(
        keepalive.tick_once().await,
        KeepaliveTickOutcome::Stopped(KeepaliveStopReason::BudgetExhausted)
    );
    assert_eq!(broker.request_count(), 2);
}

#[tokio::test]
async fn cache_keepalive_handles_refusal_not_found_lapse_and_failure_cooldown() {
    // 1. HTTP 403 disables keepalive permanently (RefusedByServer).
    let refused_broker = Arc::new(MockBroker::queued(vec![Ok(error_response(
        403,
        BTreeMap::new(),
        "permission_error",
        "Keepalive not enabled for account",
    ))]));
    let refused = AnthropicCacheKeepalive::new(
        oauth_config(),
        refused_broker.clone(),
        "req_refused",
        CacheKeepaliveConfig::new(),
    )
    .unwrap();
    assert_eq!(
        refused.tick_once().await,
        KeepaliveTickOutcome::Stopped(KeepaliveStopReason::RefusedByServer)
    );
    assert!(!refused.is_running());
    assert!(!refused.is_available());

    // 2. HTTP 404 is tolerated while stream is open, then stops after max_not_found post-settle.
    let not_found_broker = Arc::new(MockBroker::repeating(error_response(
        404,
        BTreeMap::new(),
        "not_found_error",
        "Record not settled yet",
    )));
    let nf_keepalive = AnthropicCacheKeepalive::new(
        oauth_config(),
        not_found_broker.clone(),
        "req_not_found",
        CacheKeepaliveConfig::new().with_max_not_found(2),
    )
    .unwrap();
    assert_eq!(
        nf_keepalive.tick_once().await,
        KeepaliveTickOutcome::NotFoundDeferred { count: 0 }
    );
    nf_keepalive.mark_stream_settled();
    assert_eq!(
        nf_keepalive.tick_once().await,
        KeepaliveTickOutcome::NotFoundDeferred { count: 1 }
    );
    assert_eq!(
        nf_keepalive.tick_once().await,
        KeepaliveTickOutcome::Stopped(KeepaliveStopReason::RecordNotFound)
    );

    // 3. Transient 500s trigger backoff and trip FailureLimitReached cooldown.
    let clock_fail = Arc::new(MutableClock::new(1_750_000_000_000));
    let fail_broker = Arc::new(MockBroker::repeating(error_response(
        500,
        BTreeMap::new(),
        "api_error",
        "Upstream error",
    )));
    let fail_keepalive = AnthropicCacheKeepalive::new(
        oauth_config(),
        fail_broker.clone(),
        "req_transient_fail",
        CacheKeepaliveConfig::new()
            .with_interval(Duration::from_secs(10))
            .with_max_consecutive_failures(2)
            .with_failure_cooldown(Duration::from_secs(600)),
    )
    .unwrap()
    .with_clock(clock_fail.clone());

    assert_eq!(
        fail_keepalive.tick_once().await,
        KeepaliveTickOutcome::TransientFailure {
            status: Some(500),
            consecutive_failures: 1,
        }
    );
    // Immediate retry is suppressed by 1.5x interval backoff (15s).
    assert_eq!(
        fail_keepalive.tick_once().await,
        KeepaliveTickOutcome::SkippedBackoff
    );
    clock_fail.advance_ms(16_000);
    assert_eq!(
        fail_keepalive.tick_once().await,
        KeepaliveTickOutcome::Stopped(KeepaliveStopReason::FailureLimitReached)
    );
    assert!(!fail_keepalive.is_available());
    // Cooldown expires after 600s.
    clock_fail.advance_ms(600_001);
    assert!(fail_keepalive.is_available());

    // 4. Record lapse after stream settlement stops cleanly without HTTP.
    let clock_lapse = Arc::new(MutableClock::new(1_750_000_000_000));
    let lapse_broker = Arc::new(MockBroker::queued(Vec::new()));
    let lapse_keepalive = AnthropicCacheKeepalive::new(
        oauth_config(),
        lapse_broker.clone(),
        "req_lapsed",
        CacheKeepaliveConfig::new()
            .with_record_lifetime(Duration::from_secs(60))
            .with_touch_timeout_ms(10_000),
    )
    .unwrap()
    .with_clock(clock_lapse.clone());
    lapse_keepalive.mark_stream_settled();
    clock_lapse.advance_ms(50_000);
    assert_eq!(
        lapse_keepalive.tick_once().await,
        KeepaliveTickOutcome::Stopped(KeepaliveStopReason::RecordLapsed)
    );
    assert_eq!(lapse_broker.request_count(), 0);
}

#[tokio::test]
async fn provider_advertises_keepalive_beta_and_records_active_request_id() {
    let headers = BTreeMap::from([
        (CACHE_KEEPALIVE_HEADER.to_owned(), "active".to_owned()),
        (
            "request-id".to_owned(),
            "req_server_keepalive_77".to_owned(),
        ),
    ]);
    let broker = Arc::new(MockBroker::queued(vec![Ok(sse_simple_text(
        "msg_ka_turn",
        "Prefix warmed.",
        headers,
    ))]));

    let config = oauth_config().with_cache_keepalive(true);
    let provider = AnthropicMessagesProvider::new(config, broker.clone()).unwrap();
    let (tx, _rx) = mpsc::channel(16);
    provider
        .stream_turn(text_plan("Warm my prefix"), tx)
        .await
        .expect("keepalive turn must succeed");

    let captured = broker.captured();
    assert_eq!(captured.len(), 1);
    let beta_header = captured[0]
        .headers
        .get("anthropic-beta")
        .expect("keepalive beta must be advertised");
    let betas: Vec<&str> = beta_header.split(',').collect();
    assert!(betas.contains(&OAUTH_AUTH_BETA));
    assert!(betas.contains(&CACHE_KEEPALIVE_BETA));
    assert_eq!(
        provider.last_keepalive_request_id().as_deref(),
        Some("req_server_keepalive_77")
    );
}

// ============================================================================
// 2. /slow Service Tier, Slow-Mode Headers & Hooks, and /extended-context
// ============================================================================

#[tokio::test]
async fn slow_mode_and_extended_context_headers_are_opt_in_and_wire_encoded() {
    let plan = text_plan("Inspect large repository");

    // 1. Default config: no service_tier, no anthropic-usage-limit, no context-1m beta.
    let default_encoded =
        encode_messages_request_with_options(&base_config(), &plan, &EncodeOptions::new()).unwrap();
    assert!(
        default_encoded
            .body()
            .unwrap()
            .get("service_tier")
            .is_none()
    );
    assert!(
        !default_encoded
            .extra_headers
            .contains_key(ANTHROPIC_USAGE_LIMIT_HEADER)
    );
    assert!(
        !default_encoded
            .required_betas
            .iter()
            .any(|beta| beta == EXTENDED_CONTEXT_1M_BETA)
    );

    // 2. Explicit config opt-in for `/slow` and `/extended-context` (1M context window).
    let opted_in_cfg = base_config()
        .with_slow_mode(true)
        .with_extended_context(true);
    assert_eq!(opted_in_cfg.slow_mode, AnthropicSlowMode::Enabled);
    assert_eq!(
        opted_in_cfg.extended_context,
        AnthropicContextWindow::Extended1M
    );

    let broker = Arc::new(MockBroker::queued(vec![
        Ok(sse_simple_text(
            "msg_slow_1m",
            "Served slow 1M",
            BTreeMap::new(),
        )),
        Ok(sse_simple_text(
            "msg_req_slow",
            "Served per-turn slow",
            BTreeMap::new(),
        )),
    ]));
    let provider = AnthropicMessagesProvider::new(opted_in_cfg, broker.clone()).unwrap();
    let (tx_one, _rx_one) = mpsc::channel(16);
    provider
        .stream_turn(plan.clone(), tx_one)
        .await
        .expect("slow + extended-context turn must succeed");

    // 3. Per-request ServiceTier::Slow on default config also stamps slow headers & tier.
    let default_provider = AnthropicMessagesProvider::new(base_config(), broker.clone()).unwrap();
    let (tx_two, _rx_two) = mpsc::channel(16);
    default_provider
        .stream_turn_with_options(
            plan.clone()
                .with_options(ModelRequestOptions::new().with_service_tier(ServiceTier::Slow)),
            tx_two,
        )
        .await
        .expect("per-request ServiceTier::Slow must succeed");

    let captured = broker.captured();
    assert_eq!(captured.len(), 2);

    let body_one: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(body_one["service_tier"], "standard_only");
    assert_eq!(
        captured[0]
            .headers
            .get(ANTHROPIC_USAGE_LIMIT_HEADER)
            .map(String::as_str),
        Some(ANTHROPIC_SLOW_USAGE_LIMIT)
    );
    assert!(
        captured[0]
            .headers
            .get("anthropic-beta")
            .is_some_and(|beta| beta.split(',').any(|tok| tok == EXTENDED_CONTEXT_1M_BETA))
    );

    let body_two: Value = serde_json::from_slice(&captured[1].body).unwrap();
    assert_eq!(body_two["service_tier"], "standard_only");
    assert_eq!(
        captured[1]
            .headers
            .get(ANTHROPIC_USAGE_LIMIT_HEADER)
            .map(String::as_str),
        Some(ANTHROPIC_SLOW_USAGE_LIMIT)
    );
    assert!(
        captured[1]
            .headers
            .get("anthropic-beta")
            .is_none_or(|beta| !beta.contains(EXTENDED_CONTEXT_1M_BETA))
    );

    // 4. Per-request EncodeOptions override works without mutating config.
    let per_req_1m = encode_messages_request_with_options(
        &base_config(),
        &plan,
        &EncodeOptions::new().with_extended_context(true),
    )
    .unwrap();
    assert!(
        per_req_1m
            .required_betas
            .iter()
            .any(|beta| beta == EXTENDED_CONTEXT_1M_BETA)
    );

    // 5. Legacy config JSON without optional extension fields deserializes cleanly to safe defaults.
    let mut legacy_json = serde_json::to_value(base_config()).unwrap();
    let obj = legacy_json.as_object_mut().unwrap();
    for field in [
        "service_tier",
        "slow_mode",
        "extended_context",
        "cache_keepalive",
    ] {
        obj.remove(field);
    }
    let decoded: AnthropicMessagesConfig = serde_json::from_value(legacy_json).unwrap();
    assert_eq!(decoded.service_tier, ServiceTier::Default);
    assert_eq!(decoded.slow_mode, AnthropicSlowMode::Disabled);
    assert_eq!(decoded.extended_context, AnthropicContextWindow::Standard);
    assert_eq!(
        decoded.cache_keepalive,
        AnthropicCacheKeepaliveMode::Disabled
    );
}

#[test]
fn slow_mode_header_parser_decodes_offers_statuses_timings_and_grace_utilization() {
    let headers = BTreeMap::from([
        (
            "Anthropic-Ratelimit-Unified-Slow-Offer".to_owned(),
            "treatment".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-slow-status".to_owned(),
            "slot_busy".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-slow-retry-after".to_owned(),
            "15".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-slow-max-wait".to_owned(),
            "600".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-slow-budget-utilization".to_owned(),
            "0.25".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-slow-budget-reset".to_owned(),
            "1780500000".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-reset".to_owned(),
            "1780405800".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-representative-claim".to_owned(),
            "five_hour".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-status".to_owned(),
            "allowed".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-grace-5h-utilization".to_owned(),
            "0.4".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-grace-7d-utilization".to_owned(),
            "not-a-number".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-overage-status".to_owned(),
            "allowed_warning".to_owned(),
        ),
    ]);

    let signal = parse_anthropic_slow_mode_headers(&headers)
        .expect("slow-mode headers must parse into signal");
    assert_eq!(signal.offer, Some(AnthropicSlowOffer::Treatment));
    assert_eq!(signal.status, Some(AnthropicSlowStatus::SlotBusy));
    assert_eq!(signal.retry_after_ms, Some(15_000));
    assert_eq!(signal.max_wait_ms, Some(600_000));
    assert_eq!(signal.budget_utilization, Some(0.25));
    assert_eq!(signal.budget_reset_at_sec, Some(1_780_500_000));
    assert_eq!(signal.unified_reset_at_sec, Some(1_780_405_800));
    assert!(signal.unified_limit_claim);
    assert!(!signal.overage_in_use);
    assert_eq!(signal.overage_allowed, Some(true));
    assert_eq!(
        signal.grace_utilization,
        Some(AnthropicGraceUtilization {
            five_hour: 0.4,
            seven_day: 0.0,
        })
    );

    // Unknown status maps to Unrecognized; unknown offer is ignored.
    let unknown = parse_anthropic_slow_mode_headers(&BTreeMap::from([
        (
            "anthropic-ratelimit-unified-slow-offer".to_owned(),
            "holdout".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-slow-status".to_owned(),
            "maintenance_pause".to_owned(),
        ),
    ]))
    .unwrap();
    assert_eq!(unknown.offer, None);
    assert_eq!(unknown.status, Some(AnthropicSlowStatus::Unrecognized));

    // Unrelated headers return None.
    assert_eq!(
        parse_anthropic_slow_mode_headers(&BTreeMap::from([(
            "content-type".to_owned(),
            "text/event-stream".to_owned(),
        )])),
        None
    );
}

struct RecordingSlowModeHooks {
    active: AtomicBool,
    observed: Mutex<Vec<AnthropicSlowModeSignal>>,
    failures: Mutex<Vec<AnthropicSlowModeFailure>>,
    decline_all: bool,
}

impl RecordingSlowModeHooks {
    fn new(initially_active: bool, decline_all: bool) -> Self {
        Self {
            active: AtomicBool::new(initially_active),
            observed: Mutex::new(Vec::new()),
            failures: Mutex::new(Vec::new()),
            decline_all,
        }
    }
}

#[async_trait]
impl AnthropicSlowModeHooks for RecordingSlowModeHooks {
    fn is_active(&self, _lane: &str) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    fn observe(&self, signal: &AnthropicSlowModeSignal, _lane: &str) {
        self.observed.lock().unwrap().push(signal.clone());
    }

    async fn on_failure(
        &self,
        failure: &AnthropicSlowModeFailure,
    ) -> Option<AnthropicSlowModeRetry> {
        self.failures.lock().unwrap().push(failure.clone());
        if self.decline_all {
            return None;
        }
        let signal = failure.signal.as_ref()?;
        if !failure.sent_slow && signal.offer == Some(AnthropicSlowOffer::Treatment) {
            self.active.store(true, Ordering::SeqCst);
            return Some(AnthropicSlowModeRetry {
                delay_ms: 0,
                capacity_wait: false,
            });
        }
        if signal.status == Some(AnthropicSlowStatus::SlotBusy) {
            return Some(AnthropicSlowModeRetry {
                delay_ms: 12_345,
                capacity_wait: true,
            });
        }
        None
    }
}

#[tokio::test(start_paused = true)]
async fn slow_mode_hooks_negotiate_offer_acceptance_slot_busy_wait_and_observe_success() {
    let hooks = Arc::new(RecordingSlowModeHooks::new(false, false));

    let offer_429 = error_response(
        429,
        BTreeMap::from([
            (
                "anthropic-ratelimit-unified-slow-offer".to_owned(),
                "treatment".to_owned(),
            ),
            (
                "anthropic-ratelimit-unified-representative-claim".to_owned(),
                "five_hour".to_owned(),
            ),
        ]),
        "rate_limit_error",
        "5h limit reached",
    );
    let slot_busy_429 = error_response(
        429,
        BTreeMap::from([
            (
                "anthropic-ratelimit-unified-slow-status".to_owned(),
                "slot_busy".to_owned(),
            ),
            (
                "anthropic-ratelimit-unified-slow-retry-after".to_owned(),
                "12".to_owned(),
            ),
        ]),
        "rate_limit_error",
        "Slow slot busy",
    );
    let served_200 = sse_simple_text(
        "msg_slow_served",
        "Served on spare capacity",
        BTreeMap::from([(
            "anthropic-ratelimit-unified-slow-status".to_owned(),
            "active".to_owned(),
        )]),
    );

    let broker = Arc::new(MockBroker::queued(vec![
        Ok(offer_429),
        Ok(slot_busy_429),
        Ok(served_200),
    ]));
    let provider = AnthropicMessagesProvider::new(
        oauth_config().with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
        broker.clone(),
    )
    .unwrap()
    .with_slow_mode_hooks(hooks.clone());

    let started = Instant::now();
    let (tx, _rx) = mpsc::channel(16);
    let result = provider
        .stream_turn(text_plan("Use slow lane when offered"), tx)
        .await
        .expect("slow-mode hook negotiation must recover");
    let elapsed = started.elapsed();

    assert_eq!(result.response_id.as_deref(), Some("msg_slow_served"));
    assert_eq!(elapsed, Duration::from_millis(12_345));

    // Attempt 1 sent no slow header; attempts 2 & 3 stamped `anthropic-usage-limit: slow`.
    let captured = broker.captured();
    assert_eq!(captured.len(), 3);
    assert!(
        !captured[0]
            .headers
            .contains_key(ANTHROPIC_USAGE_LIMIT_HEADER)
    );
    assert_eq!(
        captured[1]
            .headers
            .get(ANTHROPIC_USAGE_LIMIT_HEADER)
            .map(String::as_str),
        Some(ANTHROPIC_SLOW_USAGE_LIMIT)
    );
    assert_eq!(
        captured[2]
            .headers
            .get(ANTHROPIC_USAGE_LIMIT_HEADER)
            .map(String::as_str),
        Some(ANTHROPIC_SLOW_USAGE_LIMIT)
    );

    {
        let observed = hooks.observed.lock().unwrap();
        assert_eq!(observed.len(), 1);
        assert_eq!(observed[0].status, Some(AnthropicSlowStatus::Active));
    }
    assert_eq!(
        provider
            .latest_slow_mode_signal()
            .and_then(|sig| sig.status),
        Some(AnthropicSlowStatus::Active)
    );

    // When hook declines on weekly_limit, the HTTP 429 surfaces immediately without extra retries.
    let declining_hooks = Arc::new(RecordingSlowModeHooks::new(true, true));
    let weekly_broker = Arc::new(MockBroker::queued(vec![Ok(error_response(
        429,
        BTreeMap::from([(
            "anthropic-ratelimit-unified-slow-status".to_owned(),
            "weekly_limit".to_owned(),
        )]),
        "rate_limit_error",
        "Weekly limit reached",
    ))]));
    let declining_provider = AnthropicMessagesProvider::new(
        oauth_config().with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
        weekly_broker.clone(),
    )
    .unwrap()
    .with_slow_mode_hooks(declining_hooks);
    let (tx_decline, _rx_decline) = mpsc::channel(8);
    let err = declining_provider
        .stream_turn_typed(text_plan("Declined slow retry"), tx_decline)
        .await
        .expect_err("declined slow-mode failure must surface HttpStatus");
    assert!(matches!(
        err,
        AnthropicError::HttpStatus { status: 429, .. }
    ));
    assert_eq!(weekly_broker.request_count(), 1);
}

// ============================================================================
// 3. Anthropic Beta Remote Compaction (`compact_remote`) Round-Trip & Replay
// ============================================================================

#[tokio::test]
async fn remote_compaction_round_trip_persists_signed_block_and_replays_verbatim() {
    let raw_compaction_block = r#"{"type":"compaction","content":"Compacted session summary: inspected src/provider.rs and verified broker invariants.","tool_changes":[{"type":"tool_addition","tool":{"type":"tool_reference","name":"read_file"}}],"signature":"sig_compaction_verbatim_987654"}"#;
    let raw_response_body = format!(
        concat!(
            "{{\"id\":\"msg_remote_compact_01\",\"type\":\"message\",\"role\":\"assistant\",",
            "\"content\":[{}],\"stop_reason\":\"compaction\",",
            "\"usage\":{{\"input_tokens\":100,\"output_tokens\":10,",
            "\"iterations\":[{{\"type\":\"compaction\",\"input_tokens\":5000,\"output_tokens\":420,",
            "\"cache_read_input_tokens\":3800,\"cache_creation_input_tokens\":200}}]}}}}"
        ),
        raw_compaction_block
    );

    let broker = Arc::new(MockBroker::queued(vec![Ok(HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]),
        body: raw_response_body.into_bytes(),
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    })]));
    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot {
        lease_epoch: LeaseEpoch::new(5),
        policy_epoch: PolicyEpoch::new(8),
        capability_epoch: CapabilityEpoch::new(13),
    }));

    let provider = AnthropicMessagesProvider::new(base_config(), broker.clone())
        .unwrap()
        .with_replay_store(replay_store.clone())
        .with_epoch_provider(epochs);

    let plan = text_plan("Long conversation to compact remotely.");
    let compact_opts = AnthropicCompactionOptions::new()
        .with_instructions("Preserve modified file paths and exact error diagnostics.")
        .with_max_tokens(2048)
        .with_request_options(
            ModelRequestOptions::new()
                .with_service_tier(ServiceTier::Slow)
                .with_sampling(
                    SamplingParams::new()
                        .with_stop_sequences(vec!["SHOULD_BE_STRIPPED".to_owned()])
                        .unwrap(),
                )
                .unwrap(),
        );

    let compacted = provider
        .compact_remote(&plan, &compact_opts)
        .await
        .expect("remote compaction mock HTTP round-trip must succeed");

    // Verify outbound HTTP compaction request contract.
    let captured = broker.captured();
    assert_eq!(captured.len(), 1);
    let req = &captured[0];
    assert_eq!(req.method, "POST");
    assert_eq!(req.url, DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT);
    assert_eq!(req.redirect_policy, RedirectPolicy::DenyAll);
    assert_eq!(req.lease_epoch, LeaseEpoch::new(5));
    assert_eq!(req.policy_epoch, PolicyEpoch::new(8));
    assert_eq!(req.capability_epoch, CapabilityEpoch::new(13));
    assert!(
        req.headers
            .get("anthropic-beta")
            .is_some_and(|beta| beta.split(',').any(|tok| tok == COMPACTION_BETA))
    );
    assert_eq!(
        req.headers
            .get(ANTHROPIC_USAGE_LIMIT_HEADER)
            .map(String::as_str),
        Some(ANTHROPIC_SLOW_USAGE_LIMIT)
    );

    let req_body: Value = serde_json::from_slice(&req.body).unwrap();
    assert_eq!(req_body["stream"], false);
    assert_eq!(req_body["max_tokens"], 2048);
    assert_eq!(req_body["service_tier"], "standard_only");
    assert!(
        req_body.get("stop_sequences").is_none(),
        "stop_sequences must be stripped from on-demand compaction requests"
    );
    assert_eq!(
        req_body["compaction"],
        json!({
            "type": "summarize",
            "instructions": "Preserve modified file paths and exact error diagnostics."
        })
    );

    // Verify parsed compaction result & summed iteration token usage.
    assert_eq!(
        compacted.response_id.as_deref(),
        Some("msg_remote_compact_01")
    );
    assert_eq!(
        compacted.summary,
        "Compacted session summary: inspected src/provider.rs and verified broker invariants."
    );
    assert_eq!(
        compacted.signature.as_deref(),
        Some("sig_compaction_verbatim_987654")
    );
    assert!(compacted.is_signed);
    assert!(!compacted.is_legacy_encrypted);
    assert_eq!(compacted.stop_reason.as_deref(), Some("compaction"));
    assert_eq!(
        compacted.raw_compaction_block.as_raw_str(),
        raw_compaction_block
    );
    // Input tokens = uncached (5000) + cache_creation (200) + cache_read (3800) = 9000.
    assert_eq!(compacted.usage.input_tokens, 9_000);
    assert_eq!(compacted.usage.output_tokens, 420);
    assert_eq!(compacted.usage.cached_input_tokens, 3_800);
    assert_eq!(
        compacted.replay_attachment.replay_mode,
        ReplayMode::NativeCompaction
    );

    // Verify follow-up turn carrying the persisted ReplayAttachment replays the compaction block
    // byte-for-byte verbatim (preserving signature and tool_changes!).
    let mut next_plan = text_plan("Continue after compaction.");
    next_plan.messages[0].entry_id = 2;
    next_plan.turn_id = TurnId::new(2);
    next_plan.replay_attachments = vec![compacted.replay_attachment];

    let next_encoded = encode_messages_request_with_options(
        &base_config(),
        &next_plan,
        &EncodeOptions::new().with_replay_store(replay_store.as_ref()),
    )
    .expect("follow-up encoding with persisted remote compaction attachment must succeed");

    let wire_str = std::str::from_utf8(&next_encoded.body_bytes).unwrap();
    assert!(
        wire_str.contains(raw_compaction_block),
        "verbatim signed compaction block + tool_changes must appear byte-for-byte in follow-up request"
    );
    assert!(
        next_encoded
            .required_betas
            .iter()
            .any(|beta| beta == COMPACTION_BETA)
    );
}

#[tokio::test(start_paused = true)]
async fn remote_compaction_supports_sse_retry_and_fails_closed_on_invalid_inputs_or_bodies() {
    // 1. Pre-delta 429 retries and succeeds on an SSE compaction response.
    let sse_compact = sse_response(
        &[
            json!({
                "type": "message_start",
                "message": { "id": "msg_sse_compact_02", "usage": { "input_tokens": 1000 } }
            }),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "compaction",
                    "content": "SSE compacted checkpoint.",
                    "signature": "sig_sse_compact_xyz"
                }
            }),
            json!({ "type": "content_block_stop", "index": 0 }),
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": "compaction" },
                "usage": { "output_tokens": 95 }
            }),
            json!({ "type": "message_stop" }),
        ],
        BTreeMap::new(),
    );

    let broker = Arc::new(MockBroker::queued(vec![
        Ok(error_response(
            429,
            BTreeMap::from([("retry-after".to_owned(), "1".to_owned())]),
            "rate_limit_error",
            "Slow down",
        )),
        Ok(sse_compact),
    ]));
    let provider = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(RetryPolicy::default().with_max_attempts(2)),
        broker.clone(),
    )
    .unwrap();
    let res = provider
        .compact_remote(
            &text_plan("Compact via SSE"),
            &AnthropicCompactionOptions::new(),
        )
        .await
        .expect("SSE remote compaction should recover after 429");
    assert_eq!(broker.request_count(), 2);
    assert_eq!(res.summary, "SSE compacted checkpoint.");
    assert_eq!(res.signature.as_deref(), Some("sig_sse_compact_xyz"));

    // 2. Missing compaction block fails closed.
    let missing_block_broker = Arc::new(MockBroker::queued(vec![Ok(ok_json_response(
        &json!({
            "id": "msg_no_compaction",
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "text", "text": "Plain text only" }],
            "stop_reason": "end_turn"
        }),
        BTreeMap::new(),
    ))]));
    let missing_provider =
        AnthropicMessagesProvider::new(base_config(), missing_block_broker).unwrap();
    let err_missing = missing_provider
        .compact_remote(
            &text_plan("Missing block"),
            &AnthropicCompactionOptions::new(),
        )
        .await
        .expect_err("response without compaction block must fail closed");
    assert!(matches!(err_missing, AnthropicError::MalformedResponse(_)));

    // 3. Invalid compaction options fail closed before touching HTTP broker.
    let noop_broker = Arc::new(MockBroker::queued(Vec::new()));
    let noop_provider = AnthropicMessagesProvider::new(base_config(), noop_broker.clone()).unwrap();
    let oversized_opts = AnthropicCompactionOptions::new()
        .with_instructions("x".repeat(MAX_COMPACTION_INSTRUCTIONS_BYTES + 1));
    assert!(matches!(
        noop_provider
            .compact_remote(&text_plan("Oversized"), &oversized_opts)
            .await,
        Err(AnthropicError::InvalidConfig(_))
    ));
    let bad_endpoint_opts =
        AnthropicCompactionOptions::new().with_endpoint_override("ftp://evil.example/compact");
    assert!(matches!(
        noop_provider
            .compact_remote(&text_plan("Bad URL"), &bad_endpoint_opts)
            .await,
        Err(AnthropicError::InvalidConfig(_))
    ));
    let bad_model_opts =
        AnthropicCompactionOptions::new().with_model_override(" claude-sonnet-4-5");
    assert!(matches!(
        noop_provider
            .compact_remote(&text_plan("Bad model"), &bad_model_opts)
            .await,
        Err(AnthropicError::InvalidConfig(_))
    ));
    assert_eq!(noop_broker.request_count(), 0);
}

// ============================================================================
// 4. ThinkingLoopDetector + StreamMarkupHealer Preserving Signed Thinking
// ============================================================================

#[tokio::test]
async fn stream_markup_healer_cleans_leaked_markup_while_preserving_signed_thinking_verbatim() {
    let signed_thinking_text = "Analyzing <think>tag literal</think>, <|end|>, and <｜DSML｜invoke name=\"demo\"/> safely.";
    let exact_signature = "EqQBCgIYAhIM_valid_anthropic_signature_preserve_me_999";
    let raw_redacted_block = r#"{"data":"opaque_redacted_blob_xyz","type":"redacted_thinking"}"#;

    let frames = [
        json!({
            "type": "message_start",
            "message": { "id": "msg_heal_signed_01", "usage": { "input_tokens": 50 } }
        })
        .to_string(),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": { "type": "thinking", "thinking": "" }
        })
        .to_string(),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "thinking_delta", "thinking": signed_thinking_text }
        })
        .to_string(),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "signature_delta", "signature": exact_signature }
        })
        .to_string(),
        json!({ "type": "content_block_stop", "index": 0 }).to_string(),
        format!(
            "{{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{raw_redacted_block}}}"
        ),
        json!({ "type": "content_block_stop", "index": 1 }).to_string(),
        json!({
            "type": "content_block_start",
            "index": 2,
            "content_block": { "type": "text", "text": "" }
        })
        .to_string(),
        // Leaked markup split mid-tag across multiple text_delta frames!
        json!({
            "type": "content_block_delta",
            "index": 2,
            "delta": { "type": "text_delta", "text": "<thi" }
        })
        .to_string(),
        json!({
            "type": "content_block_delta",
            "index": 2,
            "delta": { "type": "text_delta", "text": "nk>leaked scratchpad</think><｜DSML｜function_calls><｜DSML｜invoke name=\"ghost\"></｜DSML｜invoke></｜DSML｜function_calls>" }
        })
        .to_string(),
        json!({
            "type": "content_block_delta",
            "index": 2,
            "delta": { "type": "text_delta", "text": "<|start|>assistant<|channel|>final<|message|>Clean user answer." }
        })
        .to_string(),
        json!({ "type": "content_block_stop", "index": 2 }).to_string(),
        json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn" },
            "usage": { "output_tokens": 42 }
        })
        .to_string(),
        json!({ "type": "message_stop" }).to_string(),
    ];

    let mut full_sse = String::new();
    for frame in &frames {
        full_sse.push_str("data: ");
        full_sse.push_str(frame);
        full_sse.push_str("\n\n");
    }
    // Split raw SSE bytes at arbitrary small chunks to verify streaming holdback safety.
    let chunks: Vec<Vec<u8>> = full_sse.as_bytes().chunks(37).map(<[u8]>::to_vec).collect();

    let broker = Arc::new(ChunkedStreamBroker::new(
        200,
        BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
        chunks,
    ));
    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());

    let cfg = base_config().with_stream_filters(
        AnthropicStreamFilterConfig::enabled()
            .with_markup_healer(StreamHealConfig::new())
            .with_thinking_loop(ThinkingLoopConfig::new()),
    );
    let provider = AnthropicMessagesProvider::new(cfg.clone(), broker)
        .unwrap()
        .with_replay_store(replay_store.clone());

    let turn1_plan = text_plan("Explain the patch.");
    let (tx, rx) = mpsc::channel(64);
    let result = provider
        .stream_turn(turn1_plan.clone(), tx)
        .await
        .expect("filtered stream preserving signed thinking must succeed");
    let events = drain_events(rx).await;

    // 1. Signed Anthropic thinking block and its signature are 100% UNCHANGED byte-for-byte!
    assert!(result.assistant_content.contains(&ContentBlock::Reasoning {
        text: signed_thinking_text.to_owned(),
        signature: Some(exact_signature.to_owned()),
    }));

    // 2. Leaked markup in text block was healed: visible text is completely clean,
    //    leaked <think> content was routed into unsigned reasoning.
    let streamed_text: String = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(streamed_text, "Clean user answer.");
    assert!(result.assistant_content.contains(&ContentBlock::Text {
        text: "Clean user answer.".to_owned(),
    }));
    assert!(result.assistant_content.contains(&ContentBlock::Reasoning {
        text: "leaked scratchpad".to_owned(),
        signature: None,
    }));

    // 3. StreamFilterReport recorded stripped tokens and healed thinking bytes, with no loop.
    let report = provider
        .last_stream_filter_report()
        .expect("filter report must be recorded");
    assert!(report.stripped_markup_tokens > 0);
    assert_eq!(report.healed_thinking_bytes, "leaked scratchpad".len());
    assert_eq!(report.thinking_loop, None);

    // 4. Persisted SignedBlock ReplayAttachment replays BOTH the signed thinking block
    //    (with its literal `<think>`/`<|end|>`/`DSML` inside!) AND redacted_thinking verbatim!
    let signed_att = result
        .replay_attachments
        .iter()
        .find(|att| att.replay_mode == ReplayMode::SignedBlock)
        .expect("SignedBlock ReplayAttachment must be emitted");

    let mut turn2_plan = turn1_plan;
    turn2_plan.turn_id = TurnId::new(2);
    turn2_plan.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: result.assistant_content.clone(),
        created_at_unix_ms: 1_750_000_000_002,
        injection_receipts: Vec::new(),
    });
    turn2_plan.messages.push(CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::new(2),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "Follow-up question.".to_owned(),
        }],
        created_at_unix_ms: 1_750_000_000_003,
        injection_receipts: Vec::new(),
    });
    turn2_plan.replay_attachments = vec![signed_att.clone()];

    let encoded_turn2 = encode_messages_request_with_options(
        &cfg,
        &turn2_plan,
        &EncodeOptions::new().with_replay_store(replay_store.as_ref()),
    )
    .expect("turn 2 replay with preserved signed thinking must succeed");
    let encoded_turn2_body = encoded_turn2.body().unwrap();

    let wire_turn2 = std::str::from_utf8(&encoded_turn2.body_bytes).unwrap();
    assert!(
        wire_turn2.contains(exact_signature),
        "exact Anthropic thinking signature must survive healing and replay verbatim"
    );
    assert!(
        wire_turn2.contains(raw_redacted_block),
        "exact redacted_thinking raw JSON must replay byte-for-byte"
    );
    let assistant_blocks = encoded_turn2_body["messages"][1]["content"]
        .as_array()
        .unwrap();
    assert_eq!(assistant_blocks[0]["type"], "thinking");
    assert_eq!(assistant_blocks[0]["thinking"], signed_thinking_text);
    assert_eq!(assistant_blocks[0]["signature"], exact_signature);
    assert_eq!(assistant_blocks[1]["type"], "redacted_thinking");
    assert_eq!(assistant_blocks[2]["type"], "text");
    assert_eq!(assistant_blocks[2]["text"], "Clean user answer.");
}

#[tokio::test]
async fn thinking_loop_detector_aborts_runaway_reasoning_and_observe_only_preserves_signed_blocks()
{
    let repeating_phrase = "Let me reconsider the exact same step again. ";
    let mut frames = vec![
        json!({
            "type": "message_start",
            "message": { "id": "msg_loop_01", "usage": { "input_tokens": 20 } }
        }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": { "type": "thinking", "thinking": "" }
        }),
    ];
    for _ in 0..8 {
        frames.push(json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "thinking_delta", "thinking": repeating_phrase }
        }));
    }
    frames.push(json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": { "type": "signature_delta", "signature": "sig_loop_preserved_abc" }
    }));
    frames.push(json!({ "type": "content_block_stop", "index": 0 }));
    frames.push(json!({
        "type": "content_block_start",
        "index": 1,
        "content_block": { "type": "text", "text": "Done." }
    }));
    frames.push(json!({ "type": "content_block_stop", "index": 1 }));
    frames.push(json!({
        "type": "message_delta",
        "delta": { "stop_reason": "end_turn" },
        "usage": { "output_tokens": 120 }
    }));
    frames.push(json!({ "type": "message_stop" }));

    let sse_reply = sse_response(&frames, BTreeMap::new());
    let loop_cfg = ThinkingLoopConfig::new()
        .with_exact_check_stride_bytes(32)
        .with_short_cycle_thresholds(60, 4, 160);

    // Case A: ThinkingLoopAction::Abort fails closed immediately and never retries.
    let abort_broker = Arc::new(MockBroker::queued(vec![
        Ok(sse_reply.clone()),
        Ok(sse_simple_text(
            "msg_never_retried",
            "unreachable",
            BTreeMap::new(),
        )),
    ]));
    let abort_provider = AnthropicMessagesProvider::new(
        base_config()
            .with_retry_policy(RetryPolicy::default().with_max_attempts(3))
            .with_thinking_loop_detection(loop_cfg),
        abort_broker.clone(),
    )
    .unwrap();

    let (tx_abort, _rx_abort) = mpsc::channel(64);
    let err = abort_provider
        .stream_turn_typed(text_plan("Trigger loop abort"), tx_abort)
        .await
        .expect_err("runaway repeating thinking deltas must abort with ThinkingLoopDetected");
    assert!(err.is_thinking_loop_detected());
    assert!(matches!(
        err,
        AnthropicError::ThinkingLoopDetected {
            kind: ThinkingLoopKind::ExactCycle,
            ..
        }
    ));
    assert_eq!(
        abort_broker.request_count(),
        1,
        "thinking loop abort must not retry"
    );

    // Case B: ThinkingLoopAction::ObserveOnly records loop detection while keeping signed thinking intact!
    let observe_broker = Arc::new(MockBroker::queued(vec![Ok(sse_reply)]));
    let observe_provider = AnthropicMessagesProvider::new(
        base_config().with_stream_filters(
            AnthropicStreamFilterConfig::disabled()
                .with_thinking_loop(loop_cfg)
                .with_thinking_loop_action(ThinkingLoopAction::ObserveOnly),
        ),
        observe_broker,
    )
    .unwrap();

    let (tx_obs, _rx_obs) = mpsc::channel(64);
    let obs_result = observe_provider
        .stream_turn_typed(text_plan("Observe loop without altering signature"), tx_obs)
        .await
        .expect("ObserveOnly mode must complete turn cleanly");
    assert_eq!(obs_result.finish_reason, ProviderFinishReason::Stop);
    assert!(
        obs_result
            .assistant_content
            .contains(&ContentBlock::Reasoning {
                text: repeating_phrase.repeat(8),
                signature: Some("sig_loop_preserved_abc".to_owned()),
            })
    );
    let obs_report = observe_provider
        .last_stream_filter_report()
        .expect("ObserveOnly must record filter report");
    let obs_loop = obs_report
        .thinking_loop
        .expect("ObserveOnly must record ThinkingLoopObservation");
    assert_eq!(obs_loop.kind, ThinkingLoopKind::ExactCycle);
    assert!(obs_loop.detection.repeat_count >= 4);
}

#[tokio::test]
async fn stream_markup_healer_preserves_clean_interleaved_signed_thinking_blocks() {
    let frames = vec![
        json!({
            "type": "message_start",
            "message": { "id": "msg_interleaved_clean", "usage": { "input_tokens": 30 } }
        }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "thinking",
                "thinking": "First thought.",
                "signature": "sig_first_01"
            }
        }),
        json!({ "type": "content_block_stop", "index": 0 }),
        json!({
            "type": "content_block_start",
            "index": 1,
            "content_block": { "type": "text", "text": "First clean paragraph." }
        }),
        json!({ "type": "content_block_stop", "index": 1 }),
        json!({
            "type": "content_block_start",
            "index": 2,
            "content_block": {
                "type": "thinking",
                "thinking": "Second thought.",
                "signature": "sig_second_02"
            }
        }),
        json!({ "type": "content_block_stop", "index": 2 }),
        json!({
            "type": "content_block_start",
            "index": 3,
            "content_block": { "type": "text", "text": "Second clean paragraph." }
        }),
        json!({ "type": "content_block_stop", "index": 3 }),
        json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn" },
            "usage": { "output_tokens": 20 }
        }),
        json!({ "type": "message_stop" }),
    ];

    let broker = Arc::new(MockBroker::queued(vec![Ok(sse_response(
        &frames,
        BTreeMap::new(),
    ))]));
    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let cfg = base_config().with_stream_markup_healing(StreamHealConfig::new());
    let provider = AnthropicMessagesProvider::new(cfg.clone(), broker)
        .unwrap()
        .with_replay_store(replay_store.clone());

    let plan1 = text_plan("Clean interleaved stream");
    let (tx, _rx) = mpsc::channel(32);
    let turn1 = provider.stream_turn(plan1.clone(), tx).await.unwrap();
    let report = provider.last_stream_filter_report().unwrap();
    assert_eq!(report.stripped_markup_tokens, 0);
    assert_eq!(report.healed_thinking_bytes, 0);

    let signed_att = turn1
        .replay_attachments
        .iter()
        .find(|att| att.replay_mode == ReplayMode::SignedBlock)
        .unwrap()
        .clone();

    let mut plan2 = plan1;
    plan2.turn_id = TurnId::new(2);
    plan2.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: turn1.assistant_content,
        created_at_unix_ms: 1_750_000_000_002,
        injection_receipts: Vec::new(),
    });
    plan2.messages.push(CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::new(2),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "Next turn".to_owned(),
        }],
        created_at_unix_ms: 1_750_000_000_003,
        injection_receipts: Vec::new(),
    });
    plan2.replay_attachments = vec![signed_att];

    let encoded = encode_messages_request_with_options(
        &cfg,
        &plan2,
        &EncodeOptions::new().with_replay_store(replay_store.as_ref()),
    )
    .unwrap();
    let encoded_body = encoded.body().unwrap();
    let blocks = encoded_body["messages"][1]["content"].as_array().unwrap();
    assert_eq!(blocks.len(), 4);
    assert_eq!(blocks[0]["signature"], "sig_first_01");
    assert_eq!(blocks[1]["text"], "First clean paragraph.");
    assert_eq!(blocks[2]["signature"], "sig_second_02");
    assert_eq!(blocks[3]["text"], "Second clean paragraph.");
}

// ============================================================================
// 5. AnthropicQuotaFetcher & ProviderQuotaSnapshot (Headers + Usage Endpoint)
// ============================================================================

#[tokio::test]
async fn quota_header_parser_decodes_standard_api_and_unified_subscription_headers() {
    let now_ms = 1_750_000_000_000u64;

    // 1. Standard Anthropic API-key rate-limit headers (mixed casing + RFC 3339 timestamps).
    let api_headers = BTreeMap::from([
        (
            "Anthropic-Ratelimit-Requests-Limit".to_owned(),
            "1000".to_owned(),
        ),
        (
            "anthropic-ratelimit-requests-remaining".to_owned(),
            "50".to_owned(),
        ),
        (
            "anthropic-ratelimit-requests-reset".to_owned(),
            "2026-12-25T03:00:00Z".to_owned(),
        ),
        (
            "anthropic-ratelimit-tokens-limit".to_owned(),
            "400000".to_owned(),
        ),
        (
            "anthropic-ratelimit-tokens-remaining".to_owned(),
            "0".to_owned(),
        ),
        (
            "anthropic-ratelimit-input-tokens-limit".to_owned(),
            "300000".to_owned(),
        ),
        (
            "anthropic-ratelimit-input-tokens-remaining".to_owned(),
            "210000".to_owned(),
        ),
        (
            "anthropic-ratelimit-output-tokens-limit".to_owned(),
            "100000".to_owned(),
        ),
        (
            "anthropic-ratelimit-output-tokens-remaining".to_owned(),
            "80000".to_owned(),
        ),
        ("Retry-After".to_owned(), "12".to_owned()),
    ]);

    let api_snap = AnthropicQuotaFetcher::parse_rate_limit_headers(&api_headers, now_ms)
        .expect("API rate-limit headers must produce ProviderQuotaSnapshot");
    assert_eq!(api_snap.provider_id, PROVIDER_MODULE_ID);
    assert_eq!(api_snap.source, QuotaSource::RateLimitHeaders);
    assert_eq!(api_snap.fetched_at_unix_ms, now_ms);
    assert_eq!(api_snap.retry_after_ms, Some(12_000));
    assert!(api_snap.is_exhausted());

    let req_limit = api_snap.limit_by_id("anthropic:requests").unwrap();
    assert_eq!(req_limit.unit, QuotaUnit::Requests);
    assert_eq!(req_limit.used, Some(950.0));
    assert_eq!(req_limit.limit, Some(1000.0));
    assert_eq!(req_limit.remaining, Some(50.0));
    assert_eq!(req_limit.status, QuotaStatus::Warning);
    assert!(
        req_limit
            .window
            .as_ref()
            .and_then(|win| win.resets_at_unix_ms)
            .is_some()
    );

    let tok_limit = api_snap.limit_by_id("anthropic:tokens").unwrap();
    assert_eq!(tok_limit.unit, QuotaUnit::Tokens);
    assert_eq!(tok_limit.status, QuotaStatus::Exhausted);
    assert_eq!(
        api_snap.most_pressured_limit().map(|lim| lim.id.as_str()),
        Some("anthropic:tokens")
    );

    let in_tok = api_snap.limit_by_id("anthropic:input_tokens").unwrap();
    assert_eq!(in_tok.status, QuotaStatus::Ok);
    let out_tok = api_snap.limit_by_id("anthropic:output_tokens").unwrap();
    assert_eq!(out_tok.status, QuotaStatus::Ok);

    // 2. Unified subscription headers captured automatically during an ordinary provider turn.
    let unified_headers = BTreeMap::from([
        (
            "anthropic-ratelimit-unified-status".to_owned(),
            "allowed_warning".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-representative-claim".to_owned(),
            "five_hour".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-5h-utilization".to_owned(),
            "0.92".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-5h-reset".to_owned(),
            "1780405800".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-7d-utilization".to_owned(),
            "0.35".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-7d-reset".to_owned(),
            "1780900000".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-7d_oi-utilization".to_owned(),
            "0.50".to_owned(),
        ),
        (
            "anthropic-ratelimit-unified-slow-offer".to_owned(),
            "treatment".to_owned(),
        ),
    ]);

    let broker = Arc::new(MockBroker::queued(vec![Ok(sse_simple_text(
        "msg_quota_hdrs",
        "Answered with quota headers",
        unified_headers,
    ))]));
    let provider = AnthropicMessagesProvider::new(oauth_config(), broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(now_ms)));

    let (tx, _rx) = mpsc::channel(16);
    provider
        .stream_turn(text_plan("Check quota capture"), tx)
        .await
        .unwrap();

    let captured_snap = provider
        .latest_quota_snapshot()
        .expect("provider must automatically capture rate-limit headers into quota snapshot");
    assert_eq!(
        captured_snap
            .account_affinity
            .as_ref()
            .map(ProviderAccountAffinity::as_str),
        Some("acct-anthropic-oauth")
    );
    assert_eq!(
        captured_snap.unified_status.as_deref(),
        Some("allowed_warning")
    );
    assert_eq!(
        captured_snap.representative_claim.as_deref(),
        Some("five_hour")
    );
    let five_h = captured_snap.limit_by_id("anthropic:5h").unwrap();
    assert_eq!(five_h.unit, QuotaUnit::Percent);
    assert_eq!(five_h.status, QuotaStatus::Warning);
    assert!(five_h.shared);
    assert_eq!(
        five_h.window.as_ref().and_then(|win| win.resets_at_unix_ms),
        Some(1_780_405_800_000)
    );
    let fable_7d = captured_snap.limit_by_id("anthropic:7d:fable").unwrap();
    assert!(!fable_7d.shared);
    assert_eq!(fable_7d.tier.as_deref(), Some("fable"));
    assert_eq!(
        captured_snap.slow_mode.as_ref().and_then(|sig| sig.offer),
        Some(AnthropicSlowOffer::Treatment)
    );

    // 3. Unrelated headers return None.
    assert!(
        AnthropicQuotaFetcher::parse_rate_limit_headers(
            &BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]),
            now_ms,
        )
        .is_none()
    );
}

#[tokio::test]
async fn quota_fetcher_parses_usage_endpoint_merges_headers_and_handles_absent_routes() {
    let usage_body = json!({
        "five_hour": null,
        "seven_day": { "utilization": 42.5, "resets_at": "2026-12-31T00:00:00Z" },
        "limits": [
            {
                "kind": "weekly_all",
                "percent": 42.5,
                "resets_at": "2026-12-31T00:00:00Z"
            },
            {
                "kind": "weekly_scoped",
                "percent": 85.0,
                "resets_at": "2026-12-31T00:00:00Z",
                "scope": { "model": { "display_name": "Opus 4.7" } }
            }
        ],
        "spend": {
            "enabled": true,
            "used": { "amount_minor": 1250, "exponent": 2, "currency": "USD" },
            "limit": { "amount_minor": 5000, "exponent": 2, "currency": "USD" }
        }
    });

    let broker = Arc::new(MockBroker::queued(vec![
        Ok(ok_json_response(
            &usage_body,
            BTreeMap::from([
                (
                    "anthropic-ratelimit-requests-limit".to_owned(),
                    "500".to_owned(),
                ),
                (
                    "anthropic-ratelimit-requests-remaining".to_owned(),
                    "499".to_owned(),
                ),
            ]),
        )),
        Ok(error_response(
            404,
            BTreeMap::new(),
            "not_found",
            "No usage route",
        )),
        Ok(error_response(
            501,
            BTreeMap::new(),
            "not_implemented",
            "Unsupported",
        )),
        Ok(error_response(
            401,
            BTreeMap::new(),
            "authentication_error",
            "Invalid token",
        )),
    ]));

    let clock = Arc::new(FixedClock::new(1_760_000_000_000));
    let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot {
        lease_epoch: LeaseEpoch::new(2),
        policy_epoch: PolicyEpoch::new(6),
        capability_epoch: CapabilityEpoch::new(10),
    }));

    let provider = AnthropicMessagesProvider::new(oauth_config(), broker.clone())
        .unwrap()
        .with_clock(clock)
        .with_epoch_provider(epochs);
    let fetcher = provider.quota_fetcher().unwrap();
    assert_eq!(
        fetcher.usage_endpoint(),
        "https://api.anthropic.com/api/oauth/usage"
    );

    // 1. Live 200 JSON payload parses limits, inactive shared gates, spend, and merges header buckets.
    let snap = fetcher
        .fetch_usage()
        .await
        .expect("usage fetch must succeed")
        .expect("usage payload must produce ProviderQuotaSnapshot");
    assert_eq!(snap.source, QuotaSource::UsageEndpoint);
    assert_eq!(snap.inactive_shared_gates, vec!["5h".to_owned()]);
    assert_eq!(
        snap.limit_by_id("anthropic:7d").and_then(|lim| lim.used),
        Some(42.5)
    );
    let opus = snap.limit_by_id("anthropic:7d:opus-4-7").unwrap();
    assert_eq!(opus.tier.as_deref(), Some("opus-4-7"));
    assert_eq!(opus.used, Some(85.0));
    assert!(!opus.shared);
    let extra = snap.limit_by_id("anthropic:extra").unwrap();
    assert_eq!(extra.unit, QuotaUnit::Usd);
    assert_eq!(extra.used, Some(12.5));
    assert_eq!(extra.limit, Some(50.0));
    assert_eq!(extra.remaining, Some(37.5));
    assert_eq!(extra.status, QuotaStatus::Ok);
    assert!(snap.limit_by_id("anthropic:requests").is_some());

    // Verify brokered GET request invariants (no raw bearer in headers!).
    let captured = broker.captured();
    assert_eq!(captured[0].method, "GET");
    assert_eq!(captured[0].url, "https://api.anthropic.com/api/oauth/usage");
    assert_eq!(captured[0].redirect_policy, RedirectPolicy::DenyAll);
    assert_eq!(
        captured[0]
            .headers
            .get("anthropic-beta")
            .map(String::as_str),
        Some(OAUTH_AUTH_BETA)
    );
    assert_eq!(
        captured[0].credential_header.as_deref(),
        Some("authorization")
    );
    assert_eq!(captured[0].credential_prefix.as_deref(), Some("Bearer "));
    assert!(!captured[0].headers.contains_key("authorization"));
    assert_eq!(captured[0].lease_epoch, LeaseEpoch::new(2));

    // 2. 404 and 501 return Ok(None) cleanly (gateway does not serve subscription usage).
    assert_eq!(fetcher.fetch_usage().await.unwrap(), None);
    assert_eq!(fetcher.fetch_usage().await.unwrap(), None);

    // 3. 401 fails closed as HttpStatus.
    let auth_err = fetcher
        .fetch_usage()
        .await
        .expect_err("401 from usage endpoint must fail closed");
    assert!(matches!(
        auth_err,
        AnthropicError::HttpStatus { status: 401, .. }
    ));

    // 4. Legacy extra_usage JSON also parses cleanly, while malformed JSON fails closed.
    let legacy_usage = json!({
        "extra_usage": {
            "is_enabled": true,
            "used_credits": 5000,
            "monthly_limit": 5000,
            "decimal_places": 2,
            "currency": "USD"
        }
    })
    .to_string();
    let legacy_snap = AnthropicQuotaFetcher::parse_usage_payload(
        legacy_usage.as_bytes(),
        1_760_000_000_000,
        None,
    )
    .unwrap()
    .unwrap();
    let legacy_extra = legacy_snap.limit_by_id("anthropic:extra").unwrap();
    assert_eq!(legacy_extra.status, QuotaStatus::Exhausted);
    assert!(legacy_snap.is_exhausted());

    assert!(matches!(
        AnthropicQuotaFetcher::parse_usage_payload(b"not-json", 1_760_000_000_000, None),
        Err(AnthropicError::MalformedResponse(_))
    ));
}

// ============================================================================
// 6. Verifier Remediation Regressions (Bounds, Cancellation, Fail-Closed Parsing)
// ============================================================================

struct ConstantDecisionSlowHooks {
    active: AtomicBool,
    decision: AnthropicSlowModeRetry,
    failures: Mutex<Vec<AnthropicSlowModeFailure>>,
}

impl ConstantDecisionSlowHooks {
    fn new(initially_active: bool, decision: AnthropicSlowModeRetry) -> Self {
        Self {
            active: AtomicBool::new(initially_active),
            decision,
            failures: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl AnthropicSlowModeHooks for ConstantDecisionSlowHooks {
    fn is_active(&self, _lane: &str) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    fn observe(&self, _signal: &AnthropicSlowModeSignal, _lane: &str) {}

    async fn on_failure(
        &self,
        failure: &AnthropicSlowModeFailure,
    ) -> Option<AnthropicSlowModeRetry> {
        self.failures.lock().unwrap().push(failure.clone());
        Some(self.decision)
    }
}

#[tokio::test(start_paused = true)]
async fn slow_mode_hooks_cap_non_capacity_retry_loops_and_reject_oversized_delays() {
    let rate_limited = error_response(
        429,
        BTreeMap::from([(
            "anthropic-ratelimit-unified-slow-offer".to_owned(),
            "treatment".to_owned(),
        )]),
        "rate_limit_error",
        "Rate limited",
    );

    // 1. Unconditional `capacity_wait: false` with 0ms delay must terminate at the hard attempt cap.
    let loop_broker = Arc::new(MockBroker::repeating(rate_limited.clone()));
    let loop_hooks = Arc::new(ConstantDecisionSlowHooks::new(
        false,
        AnthropicSlowModeRetry {
            delay_ms: 0,
            capacity_wait: false,
        },
    ));
    let loop_provider = AnthropicMessagesProvider::new(
        oauth_config().with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
        loop_broker.clone(),
    )
    .unwrap()
    .with_slow_mode_hooks(loop_hooks);

    let (tx_loop, _rx_loop) = mpsc::channel(8);
    let loop_err = loop_provider
        .stream_turn_typed(text_plan("Bound non-capacity retry loop"), tx_loop)
        .await
        .expect_err("unconditional non-capacity retry hook must hit hard attempt cap");
    assert!(matches!(
        loop_err,
        AnthropicError::HttpStatus { status: 429, .. }
    ));
    assert_eq!(
        loop_broker.request_count(),
        usize::try_from(MAX_SLOW_MODE_CAPACITY_ATTEMPTS).unwrap() + 1,
        "non-capacity slow-mode retries must be capped at MAX_SLOW_MODE_CAPACITY_ATTEMPTS"
    );

    // 2. Unbounded delay (`u64::MAX` ms) with `capacity_wait: false` must be rejected with zero sleep.
    let sleep_broker = Arc::new(MockBroker::repeating(rate_limited));
    let sleep_hooks = Arc::new(ConstantDecisionSlowHooks::new(
        false,
        AnthropicSlowModeRetry {
            delay_ms: u64::MAX,
            capacity_wait: false,
        },
    ));
    let sleep_provider = AnthropicMessagesProvider::new(
        oauth_config().with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
        sleep_broker.clone(),
    )
    .unwrap()
    .with_slow_mode_hooks(sleep_hooks);

    let started = Instant::now();
    let (tx_sleep, _rx_sleep) = mpsc::channel(8);
    let sleep_err = sleep_provider
        .stream_turn_typed(text_plan("Reject u64::MAX slow delay"), tx_sleep)
        .await
        .expect_err("oversized slow-mode delay must fail closed without sleeping");
    assert!(matches!(
        sleep_err,
        AnthropicError::HttpStatus { status: 429, .. }
    ));
    assert_eq!(started.elapsed(), Duration::ZERO);
    assert_eq!(sleep_broker.request_count(), 1);
}

#[tokio::test(start_paused = true)]
async fn slow_mode_hook_ceilings_persist_across_outer_pre_delta_retries() {
    let rate_limited_zero_retry = error_response(
        429,
        BTreeMap::from([
            ("retry-after".to_owned(), "0".to_owned()),
            (
                "anthropic-ratelimit-unified-slow-status".to_owned(),
                "slot_busy".to_owned(),
            ),
        ]),
        "rate_limit_error",
        "Slow slot busy",
    );

    // 1. Cumulative wait ceiling must NOT reset across outer `execute_pre_delta_with_retry` attempts.
    let wait_broker = Arc::new(MockBroker::repeating(rate_limited_zero_retry.clone()));
    let wait_hooks = Arc::new(ConstantDecisionSlowHooks::new(
        true,
        AnthropicSlowModeRetry {
            delay_ms: 300_000,
            capacity_wait: true,
        },
    ));
    let wait_policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(1))
        .with_max_delay(Duration::from_millis(10))
        .with_max_total_wait(Duration::from_secs(5));
    let wait_provider = AnthropicMessagesProvider::new(
        oauth_config().with_retry_policy(wait_policy),
        wait_broker.clone(),
    )
    .unwrap()
    .with_slow_mode_hooks(wait_hooks);

    let started = Instant::now();
    let (tx_wait, _rx_wait) = mpsc::channel(8);
    let wait_err = wait_provider
        .stream_turn_typed(
            text_plan("Persist wait budget across outer retries"),
            tx_wait,
        )
        .await
        .expect_err("persistent 429s must surface HttpStatus");
    assert!(matches!(
        wait_err,
        AnthropicError::HttpStatus { status: 429, .. }
    ));
    // Outer attempt 1 takes 2 x 300s = 600s (`MAX_SLOW_MODE_WAIT_MS`) slow waits + 3 outer retries
    // with 0s Retry-After (no additional 300s slow waits on outer attempts 2..4).
    assert!(
        started.elapsed() <= Duration::from_millis(MAX_SLOW_MODE_WAIT_MS + 100),
        "slow-mode wait budget multiplied across outer retries: elapsed={:?}",
        started.elapsed()
    );
    // 1 initial + 2 slow waits on outer attempt 1 + 3 outer retry attempts (each taking 0 slow waits) = 6.
    assert_eq!(wait_broker.request_count(), 6);

    // 2. Attempt ceiling must NOT reset across outer attempts (32 total slow retries + 4 outer attempts = 36).
    let attempt_broker = Arc::new(MockBroker::repeating(rate_limited_zero_retry));
    let attempt_hooks = Arc::new(ConstantDecisionSlowHooks::new(
        true,
        AnthropicSlowModeRetry {
            delay_ms: 0,
            capacity_wait: true,
        },
    ));
    let attempt_provider = AnthropicMessagesProvider::new(
        oauth_config().with_retry_policy(wait_policy),
        attempt_broker.clone(),
    )
    .unwrap()
    .with_slow_mode_hooks(attempt_hooks);

    let (tx_attempt, _rx_attempt) = mpsc::channel(8);
    let attempt_err = attempt_provider
        .stream_turn_typed(
            text_plan("Persist attempt budget across outer retries"),
            tx_attempt,
        )
        .await
        .expect_err("persistent 429s must surface HttpStatus");
    assert!(matches!(
        attempt_err,
        AnthropicError::HttpStatus { status: 429, .. }
    ));
    assert_eq!(
        attempt_broker.request_count(),
        usize::try_from(MAX_SLOW_MODE_CAPACITY_ATTEMPTS).unwrap() + 4
    );
}

#[tokio::test]
async fn slow_mode_hooks_align_wire_header_with_sent_slow_and_activate_on_per_turn_slow_tier() {
    // 1. When `config.slow_mode == Enabled` and `hooks.is_active(lane) == false`, the wire
    //    request must NOT keep `anthropic-usage-limit: slow` while `sent_slow` reports `false`.
    let offer_429 = error_response(
        429,
        BTreeMap::from([(
            "anthropic-ratelimit-unified-slow-offer".to_owned(),
            "treatment".to_owned(),
        )]),
        "rate_limit_error",
        "Offer slow lane",
    );
    let ok_reply = sse_simple_text("msg_slow_aligned", "Aligned slow mode.", BTreeMap::new());

    let align_broker = Arc::new(MockBroker::queued(vec![
        Ok(offer_429.clone()),
        Ok(ok_reply.clone()),
    ]));
    let align_hooks = Arc::new(RecordingSlowModeHooks::new(false, false));
    let align_provider = AnthropicMessagesProvider::new(
        base_config()
            .with_slow_mode(true)
            .with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
        align_broker.clone(),
    )
    .unwrap()
    .with_slow_mode_hooks(align_hooks.clone());

    let (tx_align, _rx_align) = mpsc::channel(16);
    align_provider
        .stream_turn_typed(text_plan("Align slow hook and wire header"), tx_align)
        .await
        .expect("hook negotiation should succeed");

    let align_captured = align_broker.captured();
    assert_eq!(align_captured.len(), 2);
    assert!(
        !align_captured[0]
            .headers
            .contains_key(ANTHROPIC_USAGE_LIMIT_HEADER),
        "attempt 1 must omit anthropic-usage-limit when slow hook is inactive"
    );
    assert_eq!(
        align_captured[1]
            .headers
            .get(ANTHROPIC_USAGE_LIMIT_HEADER)
            .map(String::as_str),
        Some(ANTHROPIC_SLOW_USAGE_LIMIT)
    );
    {
        let recorded_failures = align_hooks.failures.lock().unwrap();
        assert_eq!(recorded_failures.len(), 1);
        assert!(!recorded_failures[0].sent_slow);
    }

    // 2. When `auth_mode == ApiKey` and `config.slow_mode == Disabled`, per-turn
    //    `ModelRequestOptions::service_tier(ServiceTier::Slow)` must still activate slow hooks.
    let per_turn_broker = Arc::new(MockBroker::queued(vec![Ok(offer_429), Ok(ok_reply)]));
    let per_turn_hooks = Arc::new(RecordingSlowModeHooks::new(false, false));
    let per_turn_provider = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
        per_turn_broker.clone(),
    )
    .unwrap()
    .with_slow_mode_hooks(per_turn_hooks.clone());

    let (tx_turn, _rx_turn) = mpsc::channel(16);
    let turn_res = per_turn_provider
        .stream_turn_with_options_typed(
            text_plan("Per-turn ServiceTier::Slow activates slow hooks on ApiKey"),
            ModelRequestOptions::new().with_service_tier(ServiceTier::Slow),
            tx_turn,
        )
        .await
        .expect("per-turn ServiceTier::Slow must engage slow-mode hooks on ApiKey");
    assert_eq!(turn_res.response_id.as_deref(), Some("msg_slow_aligned"));
    assert_eq!(per_turn_broker.request_count(), 2);
    assert_eq!(per_turn_hooks.failures.lock().unwrap().len(), 1);
}

#[test]
fn service_tier_and_slow_mode_overrides_never_emit_contradictory_body_and_header() {
    let plan = text_plan("Check service tier precedence");

    // 1. `config.slow_mode == Enabled` + per-turn `ServiceTier::Fast` / `UltraFast`:
    //    must emit `"service_tier": "auto"` WITHOUT `anthropic-usage-limit: slow`.
    let slow_cfg = base_config().with_slow_mode(true);
    for fast_tier in [ServiceTier::Fast, ServiceTier::UltraFast] {
        let req_opts = ModelRequestOptions::new().with_service_tier(fast_tier);
        let encoded = encode_messages_request_with_options(
            &slow_cfg,
            &plan,
            &EncodeOptions::new().with_request_options(&req_opts),
        )
        .unwrap();
        let body = encoded.body().unwrap();
        assert_eq!(body["service_tier"], "auto");
        assert!(
            !encoded
                .extra_headers
                .contains_key(ANTHROPIC_USAGE_LIMIT_HEADER),
            "fast per-turn override must suppress anthropic-usage-limit: slow"
        );
    }

    // 2. `config.service_tier == ServiceTier::Slow` + `EncodeOptions::with_slow_mode(false)`:
    //    must suppress both `"service_tier": "standard_only"` and `anthropic-usage-limit: slow`.
    let slow_tier_cfg = base_config().with_service_tier(ServiceTier::Slow);
    let suppressed = encode_messages_request_with_options(
        &slow_tier_cfg,
        &plan,
        &EncodeOptions::new().with_slow_mode(false),
    )
    .unwrap();
    let suppressed_body = suppressed.body().unwrap();
    assert!(suppressed_body.get("service_tier").is_none());
    assert!(
        !suppressed
            .extra_headers
            .contains_key(ANTHROPIC_USAGE_LIMIT_HEADER)
    );

    // 3. `config.service_tier == ServiceTier::Fast` + `EncodeOptions::with_slow_mode(true)`:
    //    explicit per-request slow override emits both `"standard_only"` and `slow` header.
    let fast_cfg = base_config().with_service_tier(ServiceTier::Fast);
    let forced_slow = encode_messages_request_with_options(
        &fast_cfg,
        &plan,
        &EncodeOptions::new().with_slow_mode(true),
    )
    .unwrap();
    let forced_slow_body = forced_slow.body().unwrap();
    assert_eq!(forced_slow_body["service_tier"], "standard_only");
    assert_eq!(
        forced_slow
            .extra_headers
            .get(ANTHROPIC_USAGE_LIMIT_HEADER)
            .map(String::as_str),
        Some(ANTHROPIC_SLOW_USAGE_LIMIT)
    );
}

struct BlockingBroker {
    entered: Arc<tokio::sync::Notify>,
    release: Option<Arc<tokio::sync::Notify>>,
    request_count: std::sync::atomic::AtomicUsize,
}

impl BlockingBroker {
    fn hanging(entered: Arc<tokio::sync::Notify>) -> Self {
        Self {
            entered,
            release: None,
            request_count: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn gated(entered: Arc<tokio::sync::Notify>, release: Arc<tokio::sync::Notify>) -> Self {
        Self {
            entered,
            release: Some(release),
            request_count: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn request_count(&self) -> usize {
        self.request_count.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl HttpCredentialBroker for BlockingBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.request_count.fetch_add(1, Ordering::SeqCst);
        self.entered.notify_waiters();
        if let Some(ref gate) = self.release {
            gate.notified().await;
            Ok(ok_json_response(&json!({ "ok": true }), BTreeMap::new()))
        } else {
            std::future::pending::<Result<HttpBrokerResponse, SdkError>>().await
        }
    }

    async fn execute_http_stream(
        &self,
        _req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        Err(SdkError::Internal("unexpected streaming call".to_owned()))
    }
}

#[tokio::test]
async fn cache_keepalive_caps_open_stream_not_found_and_concurrent_ticks_at_max_ticks() {
    // 1. While `stream_open == true`, HTTP 404 still consumes `max_ticks` budget.
    let nf_broker = Arc::new(MockBroker::repeating(error_response(
        404,
        BTreeMap::new(),
        "not_found_error",
        "Record not ready",
    )));
    let nf_one = AnthropicCacheKeepalive::new(
        oauth_config(),
        nf_broker.clone(),
        "req_open_404_cap_one",
        CacheKeepaliveConfig::new().with_max_ticks(1),
    )
    .unwrap();
    assert_eq!(
        nf_one.tick_once().await,
        KeepaliveTickOutcome::Stopped(KeepaliveStopReason::BudgetExhausted)
    );
    assert_eq!(
        nf_one.tick_once().await,
        KeepaliveTickOutcome::Stopped(KeepaliveStopReason::BudgetExhausted)
    );
    assert_eq!(nf_broker.request_count(), 1);
    assert_eq!(nf_one.snapshot().ticks_sent, 1);

    // 2. Concurrent `tick_once()` calls with `max_ticks == 1` must never race past `max_ticks`.
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let gated_broker = Arc::new(BlockingBroker::gated(entered.clone(), release.clone()));
    let keepalive = Arc::new(
        AnthropicCacheKeepalive::new(
            oauth_config(),
            gated_broker.clone(),
            "req_concurrent_cap",
            CacheKeepaliveConfig::new().with_max_ticks(1),
        )
        .unwrap(),
    );

    let first_handle = {
        let ka_clone = Arc::clone(&keepalive);
        tokio::spawn(async move { ka_clone.tick_once().await })
    };
    entered.notified().await;

    let mut racing_handles = Vec::new();
    for _ in 0..3 {
        let ka_clone = Arc::clone(&keepalive);
        racing_handles.push(tokio::spawn(async move { ka_clone.tick_once().await }));
    }
    tokio::task::yield_now().await;
    release.notify_waiters();

    let first_outcome = first_handle.await.unwrap();
    assert!(matches!(
        first_outcome,
        KeepaliveTickOutcome::Renewed { ticks_sent: 1, .. }
    ));
    for handle in racing_handles {
        assert_eq!(
            handle.await.unwrap(),
            KeepaliveTickOutcome::Stopped(KeepaliveStopReason::BudgetExhausted)
        );
    }
    assert_eq!(gated_broker.request_count(), 1);
    assert_eq!(keepalive.snapshot().ticks_sent, 1);
}

#[tokio::test(start_paused = true)]
async fn cache_keepalive_cancels_in_flight_touch_promptly_on_stop_and_external_cancel() {
    let clock = Arc::new(FixedClock::new(1_750_000_000_000));
    let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot::default()));
    let cfg = CacheKeepaliveConfig::new()
        .with_interval(Duration::from_secs(5))
        .with_touch_timeout_ms(60_000);

    // 1. `stop_and_join()` cancels an in-flight `execute_http` immediately without waiting 60s.
    let entered_stop = Arc::new(tokio::sync::Notify::new());
    let broker_stop = Arc::new(BlockingBroker::hanging(entered_stop.clone()));
    let ka_stop = AnthropicCacheKeepalive::spawn(
        oauth_config(),
        broker_stop.clone(),
        epochs.clone(),
        clock.clone(),
        CancelSignal::never(),
        "req_cancel_stop_and_join",
        cfg,
    )
    .unwrap();

    tokio::time::advance(Duration::from_secs(5)).await;
    entered_stop.notified().await;
    assert_eq!(broker_stop.request_count(), 1);

    let stop_started = Instant::now();
    let snap = ka_stop.stop_and_join().await;
    assert_eq!(stop_started.elapsed(), Duration::ZERO);
    assert_eq!(snap.stop_reason, Some(KeepaliveStopReason::Cancelled));
    assert_eq!(snap.ticks_sent, 1);

    // 2. External `CancelSignal` also cancels an in-flight `execute_http` immediately.
    let (cancel_tx, cancel_signal) = CancelSignal::channel();
    let entered_ext = Arc::new(tokio::sync::Notify::new());
    let broker_ext = Arc::new(BlockingBroker::hanging(entered_ext.clone()));
    let ka_ext = AnthropicCacheKeepalive::spawn(
        oauth_config(),
        broker_ext.clone(),
        epochs,
        clock,
        cancel_signal,
        "req_cancel_external_signal",
        cfg,
    )
    .unwrap();

    tokio::time::advance(Duration::from_secs(5)).await;
    entered_ext.notified().await;
    assert_eq!(broker_ext.request_count(), 1);

    let ext_started = Instant::now();
    cancel_tx.send(true).unwrap();
    let ext_snap = ka_ext.stop_and_join().await;
    assert_eq!(ext_started.elapsed(), Duration::ZERO);
    assert_eq!(ext_snap.stop_reason, Some(KeepaliveStopReason::Cancelled));
    assert_eq!(ext_snap.ticks_sent, 1);
}

#[tokio::test]
async fn cache_keepalive_renews_after_settlement_when_record_lifetime_at_or_below_touch_timeout() {
    let clock = Arc::new(MutableClock::new(1_750_000_000_000));
    let broker = Arc::new(MockBroker::repeating(ok_json_response(
        &json!({ "ok": true }),
        BTreeMap::new(),
    )));

    // `record_lifetime` (5s) <= default `touch_timeout_ms` (10s) must NOT immediately lapse at t=0.
    let keepalive = AnthropicCacheKeepalive::new(
        oauth_config(),
        broker.clone(),
        "req_short_lifetime",
        CacheKeepaliveConfig::new()
            .with_record_lifetime(Duration::from_secs(5))
            .with_touch_timeout_ms(10_000),
    )
    .unwrap()
    .with_clock(clock.clone());

    keepalive.mark_stream_settled();
    let immediate = keepalive.tick_once().await;
    assert!(matches!(
        immediate,
        KeepaliveTickOutcome::Renewed { ticks_sent: 1, .. }
    ));
    assert_eq!(broker.request_count(), 1);

    // Advancing past the post-settlement cutoff stops cleanly with `RecordLapsed`.
    clock.advance_ms(5_000);
    assert_eq!(
        keepalive.tick_once().await,
        KeepaliveTickOutcome::Stopped(KeepaliveStopReason::RecordLapsed)
    );
    assert_eq!(broker.request_count(), 1);
}

#[tokio::test]
async fn remote_compaction_rejects_truncated_sse_and_abnormal_or_malformed_stop_reasons() {
    let plan = text_plan("Fail closed on incomplete or abnormal compaction");
    let compact_opts = AnthropicCompactionOptions::new();

    // 1. Truncated SSE stream after `content_block_start` without `message_stop`/`[DONE]` fails closed.
    let truncated_sse = sse_response(
        &[
            json!({
                "type": "message_start",
                "message": { "id": "msg_trunc_compact", "usage": { "input_tokens": 200 } }
            }),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "compaction",
                    "content": "Truncated summary.",
                    "signature": "sig_trunc"
                }
            }),
        ],
        BTreeMap::new(),
    );
    let trunc_store = Arc::new(InMemoryReplayPayloadStore::new());
    let trunc_provider = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
        Arc::new(MockBroker::queued(vec![Ok(truncated_sse)])),
    )
    .unwrap()
    .with_replay_store(trunc_store.clone());
    let trunc_err = trunc_provider
        .compact_remote(&plan, &compact_opts)
        .await
        .expect_err("truncated compaction SSE stream must fail closed");
    assert!(matches!(trunc_err, AnthropicError::MalformedResponse(_)));
    assert!(trunc_store.is_empty());

    // `[DONE]` is only a transport sentinel and cannot replace the required terminal delta/stop.
    let done_store = Arc::new(InMemoryReplayPayloadStore::new());
    let done_body = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_done_early\"}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"compaction\",\"content\":\"Incomplete.\",\"signature\":\"sig_done\"}}\n\n",
        "data: [DONE]\n\n"
    );
    let done_provider = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
        Arc::new(MockBroker::queued(vec![Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: done_body.as_bytes().to_vec(),
            final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
            redirect_count: 0,
        })])),
    )
    .unwrap()
    .with_replay_store(done_store.clone());
    assert!(matches!(
        done_provider.compact_remote(&plan, &compact_opts).await,
        Err(AnthropicError::MalformedResponse(message))
            if message.contains("required `message_stop`")
    ));
    assert!(done_store.is_empty());
    // 2. Trailing `message_stop` without final blank line (decoded by `decoder.finish()`) succeeds.
    let trailing_stop_body = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_tail_stop\",\"usage\":{\"input_tokens\":50}}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"compaction\",\"content\":\"Finished cleanly.\",\"signature\":\"sig_tail\"}}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"compaction\"},\"usage\":{\"output_tokens\":20}}\n\n",
        "data: {\"type\":\"message_stop\"}"
    );
    let tail_provider = AnthropicMessagesProvider::new(
        base_config(),
        Arc::new(MockBroker::queued(vec![Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: trailing_stop_body.as_bytes().to_vec(),
            final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
            redirect_count: 0,
        })])),
    )
    .unwrap();
    let tail_res = tail_provider
        .compact_remote(&plan, &compact_opts)
        .await
        .expect("compaction SSE with trailing message_stop must succeed");
    assert_eq!(tail_res.summary, "Finished cleanly.");

    // 3. Abnormal JSON and SSE `stop_reason` values fail closed and never persist to replay_store.
    for abnormal in [
        "refusal",
        "sensitive",
        "cancelled",
        "guardrail_intervened",
        "",
    ] {
        let json_store = Arc::new(InMemoryReplayPayloadStore::new());
        let json_provider = AnthropicMessagesProvider::new(
            base_config().with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
            Arc::new(MockBroker::queued(vec![Ok(ok_json_response(
                &json!({
                    "id": "msg_abnormal_json",
                    "type": "message",
                    "role": "assistant",
                    "content": [{
                        "type": "compaction",
                        "content": "Should not be persisted",
                        "signature": "sig_bad"
                    }],
                    "stop_reason": abnormal
                }),
                BTreeMap::new(),
            ))])),
        )
        .unwrap()
        .with_replay_store(json_store.clone());
        assert!(
            json_provider
                .compact_remote(&plan, &compact_opts)
                .await
                .is_err(),
            "JSON compaction with stop_reason={abnormal:?} must fail closed"
        );
        assert!(
            json_store.is_empty(),
            "JSON compaction with stop_reason={abnormal:?} must not persist replay attachment"
        );

        let sse_store = Arc::new(InMemoryReplayPayloadStore::new());
        let sse_provider = AnthropicMessagesProvider::new(
            base_config().with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
            Arc::new(MockBroker::queued(vec![Ok(sse_response(
                &[
                    json!({
                        "type": "message_start",
                        "message": { "id": "msg_abnormal_sse", "usage": { "input_tokens": 10 } }
                    }),
                    json!({
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {
                            "type": "compaction",
                            "content": "Should not be persisted",
                            "signature": "sig_bad_sse"
                        }
                    }),
                    json!({
                        "type": "message_delta",
                        "delta": { "stop_reason": abnormal },
                        "usage": { "output_tokens": 5 }
                    }),
                    json!({ "type": "message_stop" }),
                ],
                BTreeMap::new(),
            ))])),
        )
        .unwrap()
        .with_replay_store(sse_store.clone());
        assert!(
            sse_provider
                .compact_remote(&plan, &compact_opts)
                .await
                .is_err(),
            "SSE compaction with stop_reason={abnormal:?} must fail closed"
        );
        assert!(
            sse_store.is_empty(),
            "SSE compaction with stop_reason={abnormal:?} must not persist replay attachment"
        );
    }

    // 4. Non-string `stop_reason` in both JSON and SSE fails closed.
    let non_str_json_store = Arc::new(InMemoryReplayPayloadStore::new());
    let non_str_json_provider = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
        Arc::new(MockBroker::queued(vec![Ok(ok_json_response(
            &json!({
                "id": "msg_non_str_json",
                "type": "message",
                "content": [{
                    "type": "compaction",
                    "content": "Summary",
                    "signature": "sig_ns"
                }],
                "stop_reason": 123
            }),
            BTreeMap::new(),
        ))])),
    )
    .unwrap()
    .with_replay_store(non_str_json_store.clone());
    assert!(matches!(
        non_str_json_provider
            .compact_remote(&plan, &compact_opts)
            .await,
        Err(AnthropicError::MalformedResponse(_))
    ));
    assert!(non_str_json_store.is_empty());

    let non_str_sse_store = Arc::new(InMemoryReplayPayloadStore::new());
    let non_str_sse_provider = AnthropicMessagesProvider::new(
        base_config().with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
        Arc::new(MockBroker::queued(vec![Ok(sse_response(
            &[
                json!({
                    "type": "message_start",
                    "message": { "id": "msg_non_str_sse" }
                }),
                json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "compaction",
                        "content": "Summary",
                        "signature": "sig_ns_sse"
                    }
                }),
                json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": true }
                }),
                json!({ "type": "message_stop" }),
            ],
            BTreeMap::new(),
        ))])),
    )
    .unwrap()
    .with_replay_store(non_str_sse_store.clone());
    assert!(matches!(
        non_str_sse_provider
            .compact_remote(&plan, &compact_opts)
            .await,
        Err(AnthropicError::MalformedResponse(_))
    ));
    assert!(non_str_sse_store.is_empty());
}

#[tokio::test]
async fn remote_compaction_unsigned_and_legacy_blocks_advertise_matching_betas_on_replay() {
    // 1. Unsigned compaction block (neither `signature` nor `encrypted_content`) must advertise
    //    `compact-2026-09-04` when replayed.
    let raw_unsigned = r#"{"type":"compaction","content":"Unsigned remote compaction summary."}"#;
    let unsigned_body = format!(
        "{{\"id\":\"msg_unsigned_compact\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{raw_unsigned}],\"stop_reason\":\"compaction\",\"usage\":{{\"input_tokens\":100,\"output_tokens\":20}}}}"
    );
    let unsigned_store = Arc::new(InMemoryReplayPayloadStore::new());
    let unsigned_provider = AnthropicMessagesProvider::new(
        base_config(),
        Arc::new(MockBroker::queued(vec![Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]),
            body: unsigned_body.into_bytes(),
            final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
            redirect_count: 0,
        })])),
    )
    .unwrap()
    .with_replay_store(unsigned_store.clone());

    let compacted = unsigned_provider
        .compact_remote(
            &text_plan("Compact without signature"),
            &AnthropicCompactionOptions::new(),
        )
        .await
        .expect("unsigned compaction response should parse cleanly");
    assert!(!compacted.is_signed);
    assert!(!compacted.is_legacy_encrypted);

    let mut follow_up = text_plan("Continue after unsigned compaction");
    follow_up.messages[0].entry_id = 2;
    follow_up.turn_id = TurnId::new(2);
    follow_up.replay_attachments = vec![compacted.replay_attachment];

    let encoded_unsigned = encode_messages_request_with_options(
        &base_config(),
        &follow_up,
        &EncodeOptions::new().with_replay_store(unsigned_store.as_ref()),
    )
    .unwrap();
    assert!(
        encoded_unsigned
            .required_betas
            .iter()
            .any(|beta| beta == COMPACTION_BETA),
        "replaying unsigned compaction block must advertise {COMPACTION_BETA}"
    );
    assert!(
        std::str::from_utf8(&encoded_unsigned.body_bytes)
            .unwrap()
            .contains(raw_unsigned)
    );

    // 2. Legacy encrypted compaction block advertises `compact-2026-01-12`.
    let raw_legacy =
        r#"{"type":"compaction","content":"Legacy summary.","encrypted_content":"enc_blob_xyz"}"#;
    let legacy_body = format!(
        "{{\"id\":\"msg_legacy_compact\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{raw_legacy}],\"stop_reason\":\"compaction\",\"usage\":{{\"input_tokens\":100,\"output_tokens\":20}}}}"
    );
    let legacy_store = Arc::new(InMemoryReplayPayloadStore::new());
    let legacy_provider = AnthropicMessagesProvider::new(
        base_config(),
        Arc::new(MockBroker::queued(vec![Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]),
            body: legacy_body.into_bytes(),
            final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
            redirect_count: 0,
        })])),
    )
    .unwrap()
    .with_replay_store(legacy_store.clone());

    let legacy_res = legacy_provider
        .compact_remote(
            &text_plan("Compact legacy encrypted"),
            &AnthropicCompactionOptions::new(),
        )
        .await
        .expect("legacy encrypted compaction response should parse cleanly");
    assert!(!legacy_res.is_signed);
    assert!(legacy_res.is_legacy_encrypted);

    let mut legacy_follow_up = text_plan("Continue after legacy compaction");
    legacy_follow_up.messages[0].entry_id = 2;
    legacy_follow_up.turn_id = TurnId::new(2);
    legacy_follow_up.replay_attachments = vec![legacy_res.replay_attachment];

    let encoded_legacy = encode_messages_request_with_options(
        &base_config(),
        &legacy_follow_up,
        &EncodeOptions::new().with_replay_store(legacy_store.as_ref()),
    )
    .unwrap();
    assert!(
        encoded_legacy
            .required_betas
            .iter()
            .any(|beta| beta == LEGACY_COMPACTION_BETA)
    );
}

#[test]
fn slow_mode_header_parser_recognizes_standalone_weekly_reset_and_overage_in_use() {
    let weekly_only = parse_anthropic_slow_mode_headers(&BTreeMap::from([(
        "anthropic-ratelimit-unified-7d-reset".to_owned(),
        "1780900000".to_owned(),
    )]))
    .expect("standalone 7d reset header must produce AnthropicSlowModeSignal");
    assert_eq!(weekly_only.weekly_reset_at_sec, Some(1_780_900_000));
    assert!(!weekly_only.overage_in_use);

    let overage_only = parse_anthropic_slow_mode_headers(&BTreeMap::from([(
        "anthropic-ratelimit-unified-overage-in-use".to_owned(),
        "true".to_owned(),
    )]))
    .expect("standalone overage-in-use=true header must produce AnthropicSlowModeSignal");
    assert!(overage_only.overage_in_use);
    assert_eq!(overage_only.weekly_reset_at_sec, None);

    assert_eq!(
        parse_anthropic_slow_mode_headers(&BTreeMap::from([(
            "anthropic-ratelimit-unified-overage-in-use".to_owned(),
            "false".to_owned(),
        )])),
        None
    );
}

#[test]
fn quota_usage_payload_deduplicates_weekly_scoped_against_top_level_opus_and_sonnet() {
    let payload = json!({
        "seven_day_opus": { "utilization": 40.0, "resets_at": "2026-12-31T00:00:00Z" },
        "seven_day_sonnet": { "utilization": 25.0, "resets_at": "2026-12-31T00:00:00Z" },
        "limits": [
            {
                "kind": "weekly_scoped",
                "percent": 99.0,
                "resets_at": "2026-12-31T00:00:00Z",
                "scope": { "model": { "display_name": "Opus" } }
            },
            {
                "kind": "weekly_scoped",
                "percent": 88.0,
                "resets_at": "2026-12-31T00:00:00Z",
                "scope": { "model": { "display_name": "Sonnet" } }
            },
            {
                "kind": "weekly_scoped",
                "percent": 15.0,
                "resets_at": "2026-12-31T00:00:00Z",
                "scope": { "model": { "display_name": "Haiku" } }
            }
        ]
    })
    .to_string();

    let snap =
        AnthropicQuotaFetcher::parse_usage_payload(payload.as_bytes(), 1_760_000_000_000, None)
            .unwrap()
            .unwrap();

    let opus_rows: Vec<_> = snap
        .limits
        .iter()
        .filter(|lim| lim.id == "anthropic:7d:opus")
        .collect();
    let sonnet_rows: Vec<_> = snap
        .limits
        .iter()
        .filter(|lim| lim.id == "anthropic:7d:sonnet")
        .collect();
    let haiku_rows: Vec<_> = snap
        .limits
        .iter()
        .filter(|lim| lim.id == "anthropic:7d:haiku")
        .collect();

    assert_eq!(opus_rows.len(), 1, "must not duplicate anthropic:7d:opus");
    assert_eq!(opus_rows[0].used, Some(40.0));
    assert_eq!(
        sonnet_rows.len(),
        1,
        "must not duplicate anthropic:7d:sonnet"
    );
    assert_eq!(sonnet_rows[0].used, Some(25.0));
    assert_eq!(haiku_rows.len(), 1);
    assert_eq!(haiku_rows[0].used, Some(15.0));
}

#[tokio::test]
async fn configured_fast_and_ultrafast_tiers_prevent_oauth_slow_mode_hooks_from_hijacking_requests()
{
    let plan = text_plan("Keep fast service tier intact");

    for fast_tier in [ServiceTier::Fast, ServiceTier::UltraFast] {
        // Active slow hooks must NOT stamp `anthropic-usage-limit: slow` onto configured Fast/UltraFast OAuth turns.
        let active_hooks = Arc::new(RecordingSlowModeHooks::new(true, false));
        let active_broker = Arc::new(MockBroker::queued(vec![Ok(sse_simple_text(
            "msg_fast_active_hook",
            "Fast reply.",
            BTreeMap::new(),
        ))]));
        let active_provider = AnthropicMessagesProvider::new(
            oauth_config().with_service_tier(fast_tier),
            active_broker.clone(),
        )
        .unwrap()
        .with_slow_mode_hooks(active_hooks);

        let (tx_active, _rx_active) = mpsc::channel(16);
        active_provider
            .stream_turn_with_options_typed(plan.clone(), ModelRequestOptions::new(), tx_active)
            .await
            .expect("configured fast tier turn should succeed");

        let active_captured = active_broker.captured();
        assert_eq!(active_captured.len(), 1);
        let active_body: Value = serde_json::from_slice(&active_captured[0].body).unwrap();
        assert_eq!(active_body["service_tier"], "auto");
        assert!(
            !active_captured[0]
                .headers
                .contains_key(ANTHROPIC_USAGE_LIMIT_HEADER),
            "configured {fast_tier:?} must not emit anthropic-usage-limit: slow when hooks are active"
        );

        // A 429 carrying a slow-mode treatment offer must NOT invoke slow hooks or retry with slow header.
        let offer_hooks = Arc::new(RecordingSlowModeHooks::new(false, false));
        let offer_broker = Arc::new(MockBroker::queued(vec![
            Ok(error_response(
                429,
                BTreeMap::from([(
                    "anthropic-ratelimit-unified-slow-offer".to_owned(),
                    "treatment".to_owned(),
                )]),
                "rate_limit_error",
                "Rate limited on fast tier",
            )),
            Ok(sse_simple_text(
                "msg_should_not_be_reached",
                "Unexpected slow retry.",
                BTreeMap::new(),
            )),
        ]));
        let offer_provider = AnthropicMessagesProvider::new(
            oauth_config()
                .with_service_tier(fast_tier)
                .with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
            offer_broker.clone(),
        )
        .unwrap()
        .with_slow_mode_hooks(offer_hooks.clone());

        let (tx_offer, _rx_offer) = mpsc::channel(16);
        let err = offer_provider
            .stream_turn_with_options_typed(plan.clone(), ModelRequestOptions::new(), tx_offer)
            .await
            .expect_err("configured fast tier must not hijack 429 into slow-lane retry");
        assert!(matches!(
            err,
            AnthropicError::HttpStatus { status: 429, .. }
        ));
        assert_eq!(offer_broker.request_count(), 1);
        assert!(offer_hooks.failures.lock().unwrap().is_empty());
        assert!(!offer_hooks.is_active("acct-anthropic-oauth"));
    }

    // Explicit configured `ServiceTier::Fast` overrides `config.slow_mode == Enabled`, so active
    // slow hooks still must not stamp `anthropic-usage-limit: slow`.
    let mixed_hooks = Arc::new(RecordingSlowModeHooks::new(true, false));
    let mixed_broker = Arc::new(MockBroker::queued(vec![Ok(sse_simple_text(
        "msg_fast_beats_slow_flag",
        "Fast wins.",
        BTreeMap::new(),
    ))]));
    let mixed_provider = AnthropicMessagesProvider::new(
        oauth_config()
            .with_service_tier(ServiceTier::Fast)
            .with_slow_mode(true),
        mixed_broker.clone(),
    )
    .unwrap()
    .with_slow_mode_hooks(mixed_hooks);
    let (tx_mixed, _rx_mixed) = mpsc::channel(16);
    mixed_provider
        .stream_turn_typed(plan.clone(), tx_mixed)
        .await
        .expect("configured Fast with slow_mode flag should succeed");
    let mixed_captured = mixed_broker.captured();
    assert_eq!(mixed_captured.len(), 1);
    let mixed_body: Value = serde_json::from_slice(&mixed_captured[0].body).unwrap();
    assert_eq!(mixed_body["service_tier"], "auto");
    assert!(
        !mixed_captured[0]
            .headers
            .contains_key(ANTHROPIC_USAGE_LIMIT_HEADER)
    );

    // Explicit per-turn `ServiceTier::Slow` overrides configured `ServiceTier::Fast` and engages
    // slow-mode hooks cleanly with matching `"service_tier": "standard_only"`.
    let override_hooks = Arc::new(RecordingSlowModeHooks::new(false, false));
    let override_broker = Arc::new(MockBroker::queued(vec![
        Ok(error_response(
            429,
            BTreeMap::from([(
                "anthropic-ratelimit-unified-slow-offer".to_owned(),
                "treatment".to_owned(),
            )]),
            "rate_limit_error",
            "Offer slow lane",
        )),
        Ok(sse_simple_text(
            "msg_per_turn_slow_override",
            "Served slow.",
            BTreeMap::new(),
        )),
    ]));
    let override_provider = AnthropicMessagesProvider::new(
        oauth_config()
            .with_service_tier(ServiceTier::Fast)
            .with_retry_policy(RetryPolicy::default().with_max_attempts(1)),
        override_broker.clone(),
    )
    .unwrap()
    .with_slow_mode_hooks(override_hooks.clone());
    let (tx_override, _rx_override) = mpsc::channel(16);
    let override_res = override_provider
        .stream_turn_with_options_typed(
            plan,
            ModelRequestOptions::new().with_service_tier(ServiceTier::Slow),
            tx_override,
        )
        .await
        .expect("explicit per-turn Slow override must engage slow hooks");
    assert_eq!(
        override_res.response_id.as_deref(),
        Some("msg_per_turn_slow_override")
    );
    let override_captured = override_broker.captured();
    assert_eq!(override_captured.len(), 2);
    let body_retry: Value = serde_json::from_slice(&override_captured[1].body).unwrap();
    assert_eq!(body_retry["service_tier"], "standard_only");
    assert_eq!(
        override_captured[1]
            .headers
            .get(ANTHROPIC_USAGE_LIMIT_HEADER)
            .map(String::as_str),
        Some(ANTHROPIC_SLOW_USAGE_LIMIT)
    );
    assert_eq!(override_hooks.failures.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn stream_markup_healer_invalidates_later_signed_blocks_after_empty_leaked_thinking_tags() {
    let empty_tags = [
        "<think></think>",
        "<thinking></thinking>",
        "<scratchpad></scratchpad>",
        "<|channel>thought\n<channel|>",
        "```thinking\n```",
    ];

    for empty_tag in empty_tags {
        for (with_trailing_text, use_json_fallback) in
            [(true, false), (false, false), (true, true), (false, true)]
        {
            let raw_text = if with_trailing_text {
                format!("{empty_tag}Hello")
            } else {
                empty_tag.to_owned()
            };
            let raw_redacted_after =
                r#"{"type":"redacted_thinking","data":"redacted_after_empty_tag_blob"}"#;

            let response = if use_json_fallback {
                let raw_json = format!(
                    concat!(
                        "{{\"id\":\"msg_empty_tag_json\",\"type\":\"message\",\"role\":\"assistant\",",
                        "\"content\":[",
                        "{{\"type\":\"thinking\",\"thinking\":\"Earlier thought.\",\"signature\":\"sig_before_empty_tag\"}},",
                        "{{\"type\":\"text\",\"text\":{text_json}}},",
                        "{{\"type\":\"thinking\",\"thinking\":\"Later thought.\",\"signature\":\"sig_after_empty_tag\"}},",
                        "{redacted_after},",
                        "{{\"type\":\"text\",\"text\":\"Trailing visible.\"}}",
                        "],\"stop_reason\":\"end_turn\",\"usage\":{{\"input_tokens\":25,\"output_tokens\":15}}}}"
                    ),
                    text_json = serde_json::to_string(&raw_text).unwrap(),
                    redacted_after = raw_redacted_after,
                );
                HttpBrokerResponse {
                    status: 200,
                    headers: BTreeMap::from([(
                        "content-type".to_owned(),
                        "application/json".to_owned(),
                    )]),
                    body: raw_json.into_bytes(),
                    final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
                    redirect_count: 0,
                }
            } else {
                let split_at = raw_text.len() / 2;
                let (part_a, part_b) = raw_text.split_at(split_at);
                let frames = [
                    json!({
                        "type": "message_start",
                        "message": { "id": "msg_empty_tag_sse", "usage": { "input_tokens": 25 } }
                    })
                    .to_string(),
                    json!({
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {
                            "type": "thinking",
                            "thinking": "Earlier thought.",
                            "signature": "sig_before_empty_tag"
                        }
                    })
                    .to_string(),
                    json!({ "type": "content_block_stop", "index": 0 }).to_string(),
                    json!({
                        "type": "content_block_start",
                        "index": 1,
                        "content_block": { "type": "text", "text": "" }
                    })
                    .to_string(),
                    json!({
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": { "type": "text_delta", "text": part_a }
                    })
                    .to_string(),
                    json!({
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": { "type": "text_delta", "text": part_b }
                    })
                    .to_string(),
                    json!({ "type": "content_block_stop", "index": 1 }).to_string(),
                    json!({
                        "type": "content_block_start",
                        "index": 2,
                        "content_block": {
                            "type": "thinking",
                            "thinking": "Later thought.",
                            "signature": "sig_after_empty_tag"
                        }
                    })
                    .to_string(),
                    json!({ "type": "content_block_stop", "index": 2 }).to_string(),
                    format!(
                        "{{\"type\":\"content_block_start\",\"index\":3,\"content_block\":{raw_redacted_after}}}"
                    ),
                    json!({ "type": "content_block_stop", "index": 3 }).to_string(),
                    json!({
                        "type": "content_block_start",
                        "index": 4,
                        "content_block": { "type": "text", "text": "Trailing visible." }
                    })
                    .to_string(),
                    json!({ "type": "content_block_stop", "index": 4 }).to_string(),
                    json!({
                        "type": "message_delta",
                        "delta": { "stop_reason": "end_turn" },
                        "usage": { "output_tokens": 15 }
                    })
                    .to_string(),
                    json!({ "type": "message_stop" }).to_string(),
                ];
                let mut body = String::new();
                for frame in &frames {
                    body.push_str("data: ");
                    body.push_str(frame);
                    body.push_str("\n\n");
                }
                HttpBrokerResponse {
                    status: 200,
                    headers: BTreeMap::from([(
                        "content-type".to_owned(),
                        "text/event-stream".to_owned(),
                    )]),
                    body: body.into_bytes(),
                    final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
                    redirect_count: 0,
                }
            };

            let broker = Arc::new(MockBroker::queued(vec![Ok(response)]));
            let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
            let cfg = base_config().with_stream_markup_healing(StreamHealConfig::new());
            let provider = AnthropicMessagesProvider::new(cfg.clone(), broker)
                .unwrap()
                .with_replay_store(replay_store.clone());

            let plan_initial = text_plan("Handle empty leaked thinking tags");
            let (tx, _rx) = mpsc::channel(32);
            let turn_initial = provider
                .stream_turn(plan_initial.clone(), tx)
                .await
                .expect("healed turn with empty leaked tag must succeed");

            if with_trailing_text {
                assert!(
                    turn_initial
                        .assistant_content
                        .contains(&ContentBlock::Text {
                            text: "Hello".to_owned(),
                        }),
                    "expected visible Hello for tag={empty_tag:?} json={use_json_fallback}"
                );
            } else {
                assert!(
                    !turn_initial.assistant_content.iter().any(
                        |block| matches!(block, ContentBlock::Text { text } if text.is_empty())
                    ),
                    "empty drained tag must not emit empty text block for tag={empty_tag:?}"
                );
            }

            let signed_att = turn_initial
                .replay_attachments
                .iter()
                .find(|att| att.replay_mode == ReplayMode::SignedBlock)
                .expect("SignedBlock attachment must still preserve earlier signed thinking")
                .clone();

            let mut plan_followup = plan_initial;
            plan_followup.turn_id = TurnId::new(2);
            plan_followup.messages.push(CanonicalMessage {
                entry_id: 2,
                parent_entry_id: Some(1),
                turn_id: TurnId::new(1),
                role: MessageRole::Assistant,
                content: turn_initial.assistant_content,
                created_at_unix_ms: 1_750_000_000_002,
                injection_receipts: Vec::new(),
            });
            plan_followup.messages.push(CanonicalMessage {
                entry_id: 3,
                parent_entry_id: Some(2),
                turn_id: TurnId::new(2),
                role: MessageRole::User,
                content: vec![ContentBlock::Text {
                    text: "Continue".to_owned(),
                }],
                created_at_unix_ms: 1_750_000_000_003,
                injection_receipts: Vec::new(),
            });
            plan_followup.replay_attachments = vec![signed_att];

            let encoded_followup = encode_messages_request_with_options(
                &cfg,
                &plan_followup,
                &EncodeOptions::new().with_replay_store(replay_store.as_ref()),
            )
            .expect("follow-up replay must succeed");
            let encoded_followup_body = encoded_followup.body().unwrap();

            let wire_followup = std::str::from_utf8(&encoded_followup.body_bytes).unwrap();
            assert!(
                wire_followup.contains("sig_before_empty_tag"),
                "earlier signed block before empty leaked tag must stay intact (tag={empty_tag:?}, trailing={with_trailing_text}, json={use_json_fallback})"
            );
            assert!(
                !wire_followup.contains("sig_after_empty_tag"),
                "later signed thinking block after drained empty leaked tag must be omitted (tag={empty_tag:?}, trailing={with_trailing_text}, json={use_json_fallback})"
            );
            assert!(
                !wire_followup.contains("redacted_after_empty_tag_blob"),
                "later redacted_thinking block after drained empty leaked tag must be omitted (tag={empty_tag:?}, trailing={with_trailing_text}, json={use_json_fallback})"
            );

            let replayed_blocks = encoded_followup_body["messages"][1]["content"]
                .as_array()
                .unwrap();
            assert_eq!(replayed_blocks[0]["type"], "thinking");
            assert_eq!(replayed_blocks[0]["signature"], "sig_before_empty_tag");
            if with_trailing_text {
                assert_eq!(replayed_blocks.len(), 3);
                assert_eq!(replayed_blocks[1]["text"], "Hello");
                assert_eq!(replayed_blocks[2]["text"], "Trailing visible.");
            } else {
                assert_eq!(replayed_blocks.len(), 2);
                assert_eq!(replayed_blocks[1]["text"], "Trailing visible.");
            }
        }
    }
}

#[tokio::test]
async fn stream_parser_flushes_active_text_block_before_non_text_block_when_block_stop_is_omitted()
{
    let cfg = base_config().with_stream_markup_healing(StreamHealConfig::new());

    // Held-back trailing '<' in a text block must flush in order before a subsequent thinking block
    // starts even when the upstream omits `content_block_stop`, keeping later signed thinking valid.
    let held_back_frames = vec![
        json!({
            "type": "message_start",
            "message": { "id": "msg_missing_stop_clean", "usage": { "input_tokens": 15 } }
        }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": { "type": "text", "text": "" }
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "text_delta", "text": "Compare a <" }
        }),
        // Upstream omits content_block_stop for index 0 and immediately starts a thinking block.
        json!({
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "thinking",
                "thinking": "Verify inequality.",
                "signature": "sig_after_clean_unstopped"
            }
        }),
        json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn" },
            "usage": { "output_tokens": 12 }
        }),
        json!({ "type": "message_stop" }),
    ];

    let clean_store = Arc::new(InMemoryReplayPayloadStore::new());
    let clean_provider = AnthropicMessagesProvider::new(
        cfg.clone(),
        Arc::new(MockBroker::queued(vec![Ok(sse_response(
            &held_back_frames,
            BTreeMap::new(),
        ))])),
    )
    .unwrap()
    .with_replay_store(clean_store.clone());

    let plan_clean = text_plan("Handle missing block stop with held-back angle bracket");
    let (tx_clean, rx_clean) = mpsc::channel(32);
    let clean_turn = clean_provider
        .stream_turn(plan_clean.clone(), tx_clean)
        .await
        .expect("missing block stop with held-back '<' should parse cleanly");
    let clean_events = drain_events(rx_clean).await;

    let last_text_pos = clean_events
        .iter()
        .rposition(|ev| matches!(ev, ProviderEvent::TextDelta { .. }))
        .expect("expected TextDelta events");
    let first_reasoning_pos = clean_events
        .iter()
        .position(|ev| matches!(ev, ProviderEvent::ReasoningDelta { .. }))
        .expect("expected ReasoningDelta event");
    assert!(
        last_text_pos < first_reasoning_pos,
        "held-back text delta must flush before the subsequent thinking block emits reasoning"
    );
    assert!(clean_turn.assistant_content.contains(&ContentBlock::Text {
        text: "Compare a <".to_owned(),
    }));

    let clean_signed_att = clean_turn
        .replay_attachments
        .iter()
        .find(|att| att.replay_mode == ReplayMode::SignedBlock)
        .unwrap()
        .clone();
    let mut plan_clean_next = plan_clean;
    plan_clean_next.turn_id = TurnId::new(2);
    plan_clean_next.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: clean_turn.assistant_content,
        created_at_unix_ms: 1_750_000_000_002,
        injection_receipts: Vec::new(),
    });
    plan_clean_next.messages.push(CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::new(2),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "Next".to_owned(),
        }],
        created_at_unix_ms: 1_750_000_000_003,
        injection_receipts: Vec::new(),
    });
    plan_clean_next.replay_attachments = vec![clean_signed_att];
    let encoded_clean_next = encode_messages_request_with_options(
        &cfg,
        &plan_clean_next,
        &EncodeOptions::new().with_replay_store(clean_store.as_ref()),
    )
    .unwrap();
    assert!(
        std::str::from_utf8(&encoded_clean_next.body_bytes)
            .unwrap()
            .contains("sig_after_clean_unstopped"),
        "unmodified text block flushed across missing block stop must keep later signed block valid"
    );

    // An unclosed `<think>` tag in a text block without `content_block_stop` must flush and reset
    // the healer before the next non-text block starts so subsequent text blocks are not swallowed
    // and later signed blocks are omitted from replay.
    let unclosed_frames = vec![
        json!({
            "type": "message_start",
            "message": { "id": "msg_missing_stop_unclosed", "usage": { "input_tokens": 15 } }
        }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": { "type": "text", "text": "" }
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "text_delta", "text": "<think>" }
        }),
        json!({
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "thinking",
                "thinking": "Later signed reasoning.",
                "signature": "sig_after_unclosed_unstopped"
            }
        }),
        json!({
            "type": "content_block_start",
            "index": 2,
            "content_block": { "type": "text", "text": "Visible after reset." }
        }),
        json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn" },
            "usage": { "output_tokens": 12 }
        }),
        json!({ "type": "message_stop" }),
    ];

    let unclosed_store = Arc::new(InMemoryReplayPayloadStore::new());
    let unclosed_provider = AnthropicMessagesProvider::new(
        cfg.clone(),
        Arc::new(MockBroker::queued(vec![Ok(sse_response(
            &unclosed_frames,
            BTreeMap::new(),
        ))])),
    )
    .unwrap()
    .with_replay_store(unclosed_store.clone());

    let plan_unclosed = text_plan("Reset healer when non-text block follows unclosed tag");
    let (tx_unclosed, _rx_unclosed) = mpsc::channel(32);
    let unclosed_turn = unclosed_provider
        .stream_turn(plan_unclosed.clone(), tx_unclosed)
        .await
        .expect("unclosed tag followed by non-text block should parse cleanly");
    assert!(
        unclosed_turn
            .assistant_content
            .contains(&ContentBlock::Text {
                text: "Visible after reset.".to_owned(),
            }),
        "flushing healer on non-text block start must prevent swallowing later text blocks"
    );

    let unclosed_signed_att = unclosed_turn
        .replay_attachments
        .iter()
        .find(|att| att.replay_mode == ReplayMode::SignedBlock)
        .unwrap()
        .clone();
    let mut plan_unclosed_next = plan_unclosed;
    plan_unclosed_next.turn_id = TurnId::new(2);
    plan_unclosed_next.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: unclosed_turn.assistant_content,
        created_at_unix_ms: 1_750_000_000_002,
        injection_receipts: Vec::new(),
    });
    plan_unclosed_next.messages.push(CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::new(2),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "Next".to_owned(),
        }],
        created_at_unix_ms: 1_750_000_000_003,
        injection_receipts: Vec::new(),
    });
    plan_unclosed_next.replay_attachments = vec![unclosed_signed_att];
    let encoded_unclosed_next = encode_messages_request_with_options(
        &cfg,
        &plan_unclosed_next,
        &EncodeOptions::new().with_replay_store(unclosed_store.as_ref()),
    )
    .unwrap();
    assert!(
        !std::str::from_utf8(&encoded_unclosed_next.body_bytes)
            .unwrap()
            .contains("sig_after_unclosed_unstopped"),
        "later signed block after drained unclosed tag must be omitted from replay"
    );
}

#[test]
fn quota_parsers_fail_closed_on_malformed_signed_rfc3339_reset_timestamps() {
    let now_ms = 1_760_000_000_000u64;

    for malformed in [
        "2024-02-29T12:30:45+-1:-5",
        "2024-+2-+9T+1:+2:+3Z",
        "+202-02-29T12:30:45Z",
        "+1780405800",
    ] {
        let headers = BTreeMap::from([
            (
                "anthropic-ratelimit-requests-limit".to_owned(),
                "100".to_owned(),
            ),
            (
                "anthropic-ratelimit-requests-remaining".to_owned(),
                "80".to_owned(),
            ),
            (
                "anthropic-ratelimit-requests-reset".to_owned(),
                malformed.to_owned(),
            ),
        ]);
        let header_snap = AnthropicQuotaFetcher::parse_rate_limit_headers(&headers, now_ms)
            .expect("valid request counts must still produce snapshot");
        let req_limit = header_snap.limit_by_id("anthropic:requests").unwrap();
        assert_eq!(
            req_limit
                .window
                .as_ref()
                .and_then(|win| win.resets_at_unix_ms),
            None,
            "header reset timestamp must fail closed for {malformed}"
        );

        let usage_payload = json!({
            "seven_day": { "utilization": 30.0, "resets_at": malformed }
        })
        .to_string();
        let usage_snap =
            AnthropicQuotaFetcher::parse_usage_payload(usage_payload.as_bytes(), now_ms, None)
                .unwrap()
                .expect("valid utilization must still produce snapshot");
        let weekly = usage_snap.limit_by_id("anthropic:7d").unwrap();
        assert_eq!(
            weekly.window.as_ref().and_then(|win| win.resets_at_unix_ms),
            None,
            "usage payload resets_at must fail closed for {malformed}"
        );
    }

    let valid_payload = json!({
        "seven_day": { "utilization": 30.0, "resets_at": "2024-02-29T07:00:45-05:30" }
    })
    .to_string();
    let valid_snap =
        AnthropicQuotaFetcher::parse_usage_payload(valid_payload.as_bytes(), now_ms, None)
            .unwrap()
            .unwrap();
    assert_eq!(
        valid_snap
            .limit_by_id("anthropic:7d")
            .and_then(|lim| lim.window.as_ref())
            .and_then(|win| win.resets_at_unix_ms),
        Some(1_709_209_845_000)
    );
}

#[tokio::test]
async fn json_refusal_and_sensitive_responses_isolate_without_leaking_deltas_or_loop_aborts() {
    let repeating_phrase = "Let me reconsider the exact same step again. ";
    let loop_cfg = ThinkingLoopConfig::new()
        .with_exact_check_stride_bytes(32)
        .with_short_cycle_thresholds(60, 4, 160);
    let filter_cfg = AnthropicStreamFilterConfig::enabled()
        .with_thinking_loop(loop_cfg)
        .with_thinking_loop_action(ThinkingLoopAction::Abort);

    let parse_ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"refusal-json-ctx"),
        compatibility_key: base_config().compatibility_key(),
        now_unix_ms: 1_760_000_000_000,
    };

    // Control: the exact same cyclic thinking payload under `end_turn` triggers ThinkingLoopDetected.
    let control_body = json!({
        "id": "msg_control_loop",
        "type": "message",
        "role": "assistant",
        "stop_reason": "end_turn",
        "content": [
            { "type": "thinking", "thinking": repeating_phrase.repeat(8) },
            { "type": "text", "text": "Normal reply" }
        ],
        "usage": { "input_tokens": 20, "output_tokens": 40 }
    })
    .to_string();
    let (ctrl_tx, _ctrl_rx) = mpsc::channel(32);
    let ctrl_err = parse_messages_body_with_filters(
        control_body.as_bytes(),
        &parse_ctx,
        &LogicalCallIdAllocator::default(),
        None,
        filter_cfg,
        &ctrl_tx,
    )
    .await
    .expect_err("normal turn with cyclic thinking must still abort with ThinkingLoopDetected");
    assert!(matches!(
        ctrl_err,
        AnthropicError::ThinkingLoopDetected {
            kind: ThinkingLoopKind::ExactCycle,
            ..
        }
    ));

    for (stop_reason, expected_finish) in [
        ("refusal", ProviderFinishReason::Refusal),
        ("sensitive", ProviderFinishReason::ContentFilter),
    ] {
        let body = json!({
            "id": format!("msg_{stop_reason}_json"),
            "type": "message",
            "role": "assistant",
            "stop_reason": stop_reason,
            "content": [
                { "type": "text", "text": "unsafe refusal" },
                { "type": "thinking", "thinking": repeating_phrase.repeat(8) },
                {
                    "type": "tool_use",
                    "id": "toolu_refused_json",
                    "name": "read_file",
                    "input": { "path": "/etc/shadow" }
                }
            ],
            "usage": { "input_tokens": 30, "output_tokens": 15 }
        })
        .to_string();

        // Direct parser entry point.
        let (tx, mut rx) = mpsc::channel(32);
        let (result, _report) = parse_messages_body_with_filters(
            body.as_bytes(),
            &parse_ctx,
            &LogicalCallIdAllocator::default(),
            None,
            filter_cfg,
            &tx,
        )
        .await
        .expect(
            "refusal/sensitive JSON response must isolate instead of aborting on thinking loop",
        );
        drop(tx);
        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }

        assert_eq!(result.finish_reason, expected_finish);
        assert!(
            result.assistant_content.is_empty(),
            "refusal/sensitive must not retain assistant_content: {:?}",
            result.assistant_content
        );
        assert!(
            result.tool_calls.is_empty(),
            "refusal/sensitive must not retain tool_calls: {:?}",
            result.tool_calls
        );
        assert!(
            result.replay_attachments.is_empty(),
            "refusal/sensitive must not retain replay_attachments: {:?}",
            result.replay_attachments
        );
        assert!(
            !events.iter().any(|ev| matches!(
                ev,
                ProviderEvent::TextDelta { .. }
                    | ProviderEvent::ReasoningDelta { .. }
                    | ProviderEvent::ToolCallArgumentsDelta { .. }
                    | ProviderEvent::ToolCallProposed(_)
                    | ProviderEvent::ReplayAttachmentProduced(_)
            )),
            "refusal/sensitive JSON must never emit deltas or tool proposals: {events:?}"
        );
        let diag = events.iter().find_map(|ev| match ev {
            ProviderEvent::RefusalDiagnostic {
                message,
                provider_code,
            } => Some((message.as_str(), provider_code.as_deref())),
            _ => None,
        });
        assert_eq!(diag, Some(("Refusal: unsafe refusal", Some(stop_reason))));

        // Full provider path with non-streaming JSON response and stream filters enabled.
        let broker = Arc::new(MockBroker::queued(vec![Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]),
            body: body.into_bytes(),
            final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
            redirect_count: 0,
        })]));
        let provider = AnthropicMessagesProvider::new(
            base_config()
                .with_stream(false)
                .with_stream_filters(filter_cfg),
            broker,
        )
        .unwrap();
        let (prov_tx, mut prov_rx) = mpsc::channel(32);
        let prov_res = provider
            .stream_turn_typed(text_plan("Trigger JSON refusal isolation"), prov_tx)
            .await
            .expect("provider JSON refusal/sensitive turn must isolate cleanly");
        let mut prov_events = Vec::new();
        while let Some(ev) = prov_rx.recv().await {
            prov_events.push(ev);
        }
        assert_eq!(prov_res.finish_reason, expected_finish);
        assert!(
            prov_res.assistant_content.is_empty(),
            "provider JSON refusal/sensitive must not retain assistant_content: {:?}",
            prov_res.assistant_content
        );
        assert!(
            !prov_events.iter().any(|ev| matches!(
                ev,
                ProviderEvent::TextDelta { .. }
                    | ProviderEvent::ReasoningDelta { .. }
                    | ProviderEvent::ToolCallArgumentsDelta { .. }
            )),
            "provider JSON refusal/sensitive must emit zero deltas: {prov_events:?}"
        );
    }
}

#[tokio::test]
async fn sse_refusal_and_sensitive_skip_healer_flush_and_loop_abort_after_stop_reason() {
    let loop_cfg = ThinkingLoopConfig::new()
        .with_exact_check_stride_bytes(16)
        .with_short_cycle_thresholds(40, 4, 120);
    let filter_cfg = AnthropicStreamFilterConfig::enabled()
        .with_thinking_loop(loop_cfg)
        .with_thinking_loop_action(ThinkingLoopAction::Abort)
        .with_markup_healer(StreamHealConfig::new());

    let parse_ctx = ParseContext {
        turn_id: TurnId::new(2),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"refusal-sse-ctx"),
        compatibility_key: base_config().compatibility_key(),
        now_unix_ms: 1_760_000_000_000,
    };

    // Each unit is 37 bytes ending with `<`. Inside `<think>`, StreamMarkupHealer holds back
    // the trailing `<` until flush; pushing 4 units leaves only 3 complete repeats pushed
    // pre-flush, so flush completes the 4th repeat (148 >= 120 bytes) and trips ExactCycle.
    let cycle_unit = "Repeat this exact thought segment 01<";
    let held_cycle_text = format!("<think>{}", cycle_unit.repeat(4));

    let make_held_cycle_sse = |stop_reason: &str, include_block_stop_after_delta: bool| {
        let mut frames = vec![
            json!({
                "type": "message_start",
                "message": { "id": format!("msg_sse_{stop_reason}"), "usage": { "input_tokens": 15 } }
            }),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" }
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "text_delta", "text": held_cycle_text }
            }),
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason },
                "usage": { "output_tokens": 25 }
            }),
        ];
        if include_block_stop_after_delta {
            frames.push(json!({ "type": "content_block_stop", "index": 0 }));
        }
        frames.push(json!({ "type": "message_stop" }));
        sse_response(&frames, BTreeMap::new()).body
    };

    // Control: when `stop_reason == "end_turn"`, flushing the held-back `<` trips ThinkingLoopDetected.
    let (ctrl_tx, _ctrl_rx) = mpsc::channel(64);
    let ctrl_err = parse_messages_stream_with_filters(
        &make_held_cycle_sse("end_turn", false),
        &parse_ctx,
        &LogicalCallIdAllocator::default(),
        None,
        filter_cfg,
        &ctrl_tx,
    )
    .await
    .expect_err("control end_turn stream must trip ThinkingLoopDetected on healer flush");
    assert!(matches!(
        ctrl_err,
        AnthropicError::ThinkingLoopDetected {
            kind: ThinkingLoopKind::ExactCycle,
            ..
        }
    ));

    // When `message_delta` sets refusal/sensitive, neither post-delta `content_block_stop` nor
    // `MessagesStreamParser::finish` flushes held-back healer bytes or aborts on ThinkingLoop.
    for (stop_reason, expected_finish) in [
        ("refusal", ProviderFinishReason::Refusal),
        ("sensitive", ProviderFinishReason::ContentFilter),
    ] {
        for include_block_stop in [false, true] {
            let (tx, mut rx) = mpsc::channel(64);
            let (result, _report) = parse_messages_stream_with_filters(
                &make_held_cycle_sse(stop_reason, include_block_stop),
                &parse_ctx,
                &LogicalCallIdAllocator::default(),
                None,
                filter_cfg,
                &tx,
            )
            .await
            .expect(
                "refusal/sensitive SSE must not be overridden by flush-time ThinkingLoopDetected",
            );
            drop(tx);
            let mut events = Vec::new();
            while let Some(ev) = rx.recv().await {
                events.push(ev);
            }
            assert_eq!(result.finish_reason, expected_finish);
            assert!(
                result.assistant_content.is_empty(),
                "SSE refusal/sensitive must not retain assistant_content: {:?}",
                result.assistant_content
            );
            assert!(events.iter().any(|ev| matches!(
                ev,
                ProviderEvent::RefusalDiagnostic {
                    provider_code: Some(code),
                    ..
                } if code == stop_reason
            )));
            assert!(
                !events.iter().any(|ev| matches!(
                    ev,
                    ProviderEvent::ReasoningDelta { delta } if delta == "<"
                )),
                "held-back healer bytes must not flush onto sink after refusal/sensitive: {events:?}"
            );
        }

        // Held-back `<th` prefix with zero prior deltas must emit zero TextDelta/ReasoningDelta
        // on finish and ignore any post-`message_delta` blocks or deltas.
        let held_prefix_frames = vec![
            json!({
                "type": "message_start",
                "message": { "id": format!("msg_prefix_{stop_reason}"), "usage": { "input_tokens": 10 } }
            }),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" }
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "text_delta", "text": "<th" }
            }),
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason },
                "usage": { "output_tokens": 5 }
            }),
            json!({ "type": "content_block_stop", "index": 0 }),
            json!({
                "type": "content_block_start",
                "index": 1,
                "content_block": { "type": "thinking", "thinking": cycle_unit.repeat(8) }
            }),
            json!({
                "type": "content_block_delta",
                "index": 1,
                "delta": { "type": "thinking_delta", "thinking": cycle_unit.repeat(8) }
            }),
            json!({
                "type": "content_block_start",
                "index": 2,
                "content_block": { "type": "text", "text": "Refusal prose after delta" }
            }),
            json!({
                "type": "content_block_start",
                "index": 3,
                "content_block": { "type": "tool_use", "id": "toolu_post_refusal", "name": "read_file" }
            }),
            json!({
                "type": "content_block_delta",
                "index": 3,
                "delta": { "type": "input_json_delta", "partial_json": "{\"path\":\"x\"}" }
            }),
            json!({ "type": "message_stop" }),
        ];

        let sse_body = sse_response(&held_prefix_frames, BTreeMap::new()).body;
        let (tx, mut rx) = mpsc::channel(64);
        let (result, _report) = parse_messages_stream_with_filters(
            &sse_body,
            &parse_ctx,
            &LogicalCallIdAllocator::default(),
            None,
            filter_cfg,
            &tx,
        )
        .await
        .expect("held-back prefix and post-delta refusal blocks must isolate cleanly");
        drop(tx);
        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }

        assert_eq!(result.finish_reason, expected_finish);
        assert!(
            result.assistant_content.is_empty(),
            "held-back SSE refusal/sensitive must not retain assistant_content: {:?}",
            result.assistant_content
        );
        assert!(
            result.tool_calls.is_empty(),
            "held-back SSE refusal/sensitive must not retain tool_calls: {:?}",
            result.tool_calls
        );
        assert!(
            !events.iter().any(|ev| matches!(
                ev,
                ProviderEvent::TextDelta { .. }
                    | ProviderEvent::ReasoningDelta { .. }
                    | ProviderEvent::ToolCallArgumentsDelta { .. }
                    | ProviderEvent::ToolCallProposed(_)
            )),
            "held-back healer bytes and post-refusal blocks must emit zero deltas: {events:?}"
        );
        let diag = events.iter().find_map(|ev| match ev {
            ProviderEvent::RefusalDiagnostic {
                message,
                provider_code,
            } => Some((message.as_str(), provider_code.as_deref())),
            _ => None,
        });
        assert_eq!(
            diag,
            Some(("Refusal: Refusal prose after delta", Some(stop_reason)))
        );
    }

    // Early refusal declared in `message_start` isolates all subsequent blocks and deltas.
    let early_refusal_frames = vec![
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_early_refusal",
                "stop_reason": "refusal",
                "usage": { "input_tokens": 12 }
            }
        }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": { "type": "thinking", "thinking": cycle_unit.repeat(8) }
        }),
        json!({
            "type": "content_block_start",
            "index": 1,
            "content_block": { "type": "text", "text": "Early refusal diagnostic" }
        }),
        json!({ "type": "message_stop" }),
    ];
    let early_sse = sse_response(&early_refusal_frames, BTreeMap::new()).body;
    let (early_tx, mut early_rx) = mpsc::channel(32);
    let (early_res, _early_report) = parse_messages_stream_with_filters(
        &early_sse,
        &parse_ctx,
        &LogicalCallIdAllocator::default(),
        None,
        filter_cfg,
        &early_tx,
    )
    .await
    .expect("message_start refusal must isolate all subsequent blocks");
    drop(early_tx);
    let mut early_events = Vec::new();
    while let Some(ev) = early_rx.recv().await {
        early_events.push(ev);
    }
    assert_eq!(early_res.finish_reason, ProviderFinishReason::Refusal);
    assert!(
        early_res.assistant_content.is_empty(),
        "early refusal must not retain assistant_content: {:?}",
        early_res.assistant_content
    );
    assert!(
        !early_events.iter().any(|ev| matches!(
            ev,
            ProviderEvent::TextDelta { .. }
                | ProviderEvent::ReasoningDelta { .. }
                | ProviderEvent::ToolCallArgumentsDelta { .. }
        )),
        "early refusal must emit zero deltas: {early_events:?}"
    );
}

#[test]
fn endpoint_url_validation_rejects_userinfo_controls_traversal_fragments_and_hostless_urls() {
    let invalid_urls = [
        "",
        "   ",
        "ftp://api.anthropic.com/v1/messages",
        "file:///etc/passwd",
        "https:api.anthropic.com/v1/messages",
        "http:/api.anthropic.com/v1/messages",
        "https://",
        "http://",
        "https:///v1/messages",
        "https://?api-version=2025-04-01",
        "https://:443/v1/messages",
        "https://api.anthropic.com:/v1/messages",
        "https://api.anthropic.com:0/v1/messages",
        "https://api.anthropic.com:99999/v1/messages",
        "https://[::1/v1/messages",
        "https://../v1/messages",
        "https://user:topsecret@api.anthropic.com/v1/messages",
        "https://topsecret@api.anthropic.com/v1/messages",
        "https://@api.anthropic.com/v1/messages",
        "https://api.anthropic.com/v1/messages\r\n",
        "https://api.anthropic.com/v1/\tmessages",
        "https://api.anthropic.com/v1/\0messages",
        "https://api.anthropic.com/v1/\x7fmessages",
        "https://api.anthropic.com/v1/ messages",
        " https://api.anthropic.com/v1/messages",
        "https://api.anthropic.com/v1/messages#frag_topsecret",
        "https://api.anthropic.com/v1/messages/../admin",
        "https://api.anthropic.com/v1/messages/..",
        "https://api.anthropic.com/v1/./messages",
        "https://api.anthropic.com/v1/%2e%2e/admin",
        "https://api.anthropic.com/v1/%2E%2E/admin",
        "https://api.anthropic.com/v1/messages%2fadmin",
        "https://api.anthropic.com/v1/messages%5cadmin",
        "https://api.anthropic.com/v1\\messages",
        "https://api.anthropic.com/v1/messages/../admin\r\n/x",
        "https://api.anthropic.com/v1/messages?a=%0d%0a",
    ];

    let noop_broker = Arc::new(MockBroker::queued(Vec::new()));

    for bad_url in invalid_urls {
        let mut cfg = base_config();
        cfg.endpoint_url = bad_url.to_owned();
        let cfg_err = cfg
            .validate()
            .expect_err(&format!("config.validate must reject {bad_url:?}"));
        assert!(matches!(cfg_err, AnthropicError::InvalidConfig(_)));
        assert!(
            !cfg_err.to_string().contains("topsecret"),
            "config error must not leak embedded credential: {cfg_err}"
        );

        let compact_opts = AnthropicCompactionOptions::new().with_endpoint_override(bad_url);
        let compact_err = compact_opts
            .validate()
            .expect_err(&format!("compaction.validate must reject {bad_url:?}"));
        assert!(matches!(compact_err, AnthropicError::InvalidConfig(_)));
        assert!(!compact_err.to_string().contains("topsecret"));

        let quota_fetcher = AnthropicQuotaFetcher::new(base_config(), noop_broker.clone()).unwrap();
        let quota_err = quota_fetcher
            .with_usage_endpoint(bad_url)
            .expect_err(&format!("with_usage_endpoint must reject {bad_url:?}"));
        assert!(matches!(quota_err, AnthropicError::InvalidConfig(_)));
        assert!(!quota_err.to_string().contains("topsecret"));

        let usage_err = usage_endpoint_url(bad_url)
            .expect_err(&format!("usage_endpoint_url must reject {bad_url:?}"));
        assert!(matches!(usage_err, AnthropicError::InvalidConfig(_)));
        assert!(!usage_err.to_string().contains("topsecret"));

        let touch_err = cache_touch_endpoint_url(bad_url)
            .expect_err(&format!("cache_touch_endpoint_url must reject {bad_url:?}"));
        assert!(matches!(touch_err, AnthropicError::InvalidConfig(_)));
        assert!(!touch_err.to_string().contains("topsecret"));
    }

    for credential_url in [
        "https://proxy.example/v1/messages?api_key=topsecret",
        "https://proxy.example/v1/messages?access%5Ftoken=topsecret",
    ] {
        let compaction_error = AnthropicCompactionOptions::new()
            .with_endpoint_override(credential_url)
            .validate()
            .unwrap_err()
            .to_string();
        assert!(!compaction_error.contains("topsecret"));

        let quota_error = AnthropicQuotaFetcher::new(base_config(), noop_broker.clone())
            .unwrap()
            .with_usage_endpoint(credential_url)
            .unwrap_err()
            .to_string();
        assert!(!quota_error.contains("topsecret"));
    }

    // Valid endpoints including query strings, custom ports, and IPv6 literals are accepted.
    for valid_url in [
        "https://api.anthropic.com/v1/messages",
        "https://proxy.example:8443/anthropic/v1/messages?api-version=2025-04-01",
        "http://127.0.0.1:8080/v1/messages",
        "http://[::1]:8080/v1/messages",
    ] {
        let mut cfg = base_config();
        cfg.endpoint_url = valid_url.to_owned();
        cfg.validate()
            .unwrap_or_else(|err| panic!("config.validate should accept {valid_url}: {err}"));

        AnthropicCompactionOptions::new()
            .with_endpoint_override(valid_url)
            .validate()
            .unwrap_or_else(|err| panic!("compaction.validate should accept {valid_url}: {err}"));

        let quota_fetcher = AnthropicQuotaFetcher::new(base_config(), noop_broker.clone())
            .unwrap()
            .with_usage_endpoint(valid_url)
            .unwrap_or_else(|err| panic!("with_usage_endpoint should accept {valid_url}: {err}"));
        assert_eq!(quota_fetcher.usage_endpoint(), valid_url);
    }

    // Hostnames matching path segments never corrupt the URL origin during route derivation.
    assert_eq!(
        usage_endpoint_url("https://v1").unwrap(),
        "https://v1/api/oauth/usage"
    );
    assert_eq!(
        cache_touch_endpoint_url("https://messages").unwrap(),
        "https://messages/v1/messages/cache_touch"
    );
}

#[test]
fn compatibility_key_strips_embedded_userinfo_before_config_validation() {
    for (raw_endpoint, expected_endpoint) in [
        (
            "https://api.anthropic.com/v1/messages",
            "https://api.anthropic.com/v1/messages",
        ),
        (
            "https://user:topsecret@api.anthropic.com/v1/messages",
            "https://api.anthropic.com/v1/messages",
        ),
        (
            "https://sk-ant-raw-token@api.anthropic.com/v1/messages#frag_secret",
            "https://api.anthropic.com/v1/messages",
        ),
        (
            "https://user:p@ss@api.anthropic.com:8443/v1/messages?api-version=2025-04-01",
            "https://api.anthropic.com:8443/v1/messages?api-version=2025-04-01",
        ),
        (
            "user:hunter2@llm.example.com/v1/messages",
            "llm.example.com/v1/messages",
        ),
        (
            "https:user:topsecret@api.anthropic.com/v1/messages",
            "https:api.anthropic.com/v1/messages",
        ),
    ] {
        let mut cfg = base_config();
        cfg.endpoint_url = raw_endpoint.to_owned();

        let key = cfg.compatibility_key();
        let model_key = cfg.compatibility_key_for_model("claude-sonnet-4-5-20250929");
        for derived in [&key, &model_key] {
            assert_eq!(derived.endpoint, expected_endpoint);
            assert!(!derived.endpoint.contains("topsecret"));
            assert!(!derived.endpoint.contains("sk-ant-raw-token"));
            assert!(!derived.endpoint.contains("frag_secret"));
            assert!(!derived.endpoint.contains("hunter2"));
            assert!(!derived.endpoint.contains('@'));
        }
    }
}
