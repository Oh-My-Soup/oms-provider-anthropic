//! Comprehensive test suite for `oms-provider-anthropic`
//! (RFC-0001 v5 §§4.4 Slot 1, 5.2, 7 Phase 2, R9–R11, R19, B4).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ArtifactDigest, AttemptId, AuthorizationDomain, BlobRef, BranchId,
    CanonicalMessage, CapabilityEpoch, CapabilitySpec, ContentBlock, ContentDigest, ContractSlot,
    DeliveryState, EffectLifecycleState, ExecutionContextScope, ExecutionOwner, HttpBrokerRequest,
    HttpBrokerResponse, InjectionReceipt, LeaseEpoch, LogicalCallId, MessageRole, ModuleId,
    ModuleManifest, MountMode, NetworkProtocol, PolicyEpoch, PromptRegion, ProviderAccountAffinity,
    ProviderCallId, ProviderEvent, ProviderFinishReason, ProviderRequestPlan, ProviderTurnResult,
    RedirectPolicy, ReplayAttachment, ReplayCompatibilityKey, ReplayMode, RunId, SchedulingClass,
    SecretHandleId, SessionId, SpeculationClass, ToolCallSpec, ToolDescriptor, ToolOutcome,
    ToolOutput, ToolResultBlock, TrustClass, TurnId,
};
use oms_provider_anthropic::{
    ANTHROPIC_MESSAGES_API_FAMILY, AnthropicAuthMode, AnthropicCacheTtl, AnthropicError,
    AnthropicMessagesConfig, AnthropicMessagesProvider, AnthropicThinkingConfig,
    AtomicEpochProvider, CACHE_LOOKBACK_BLOCKS, COMPACTION_BETA,
    DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT, DEFAULT_ANTHROPIC_VERSION, EXTENDED_CACHE_TTL_BETA,
    EncodeOptions, EpochSnapshot, FixedClock, INTERLEAVED_THINKING_BETA,
    InMemoryContributionResolver, InMemoryReplayPayloadStore, LogicalCallIdAllocator,
    MAX_CACHE_BREAKPOINTS, MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, MalformedCorrelationKind,
    PROVIDER_MODULE_ID, ParseContext, ReplayPayloadStore, RetryPolicy,
    encode_messages_request_with_options, encode_tool_outcome, parse_messages_stream,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
use serde_json::{Value, json};
use tokio::sync::mpsc;

// ============================================================================
// Mock Host HTTP/Credential Broker & Fixtures
// ============================================================================

struct MockHttpBroker {
    captured_requests: Mutex<Vec<HttpBrokerRequest>>,
    queued_responses: Mutex<VecDeque<Result<HttpBrokerResponse, SdkError>>>,
}

impl MockHttpBroker {
    fn new(responses: Vec<Result<HttpBrokerResponse, SdkError>>) -> Self {
        Self {
            captured_requests: Mutex::new(Vec::new()),
            queued_responses: Mutex::new(responses.into()),
        }
    }

    fn captured(&self) -> Vec<HttpBrokerRequest> {
        self.captured_requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl HttpCredentialBroker for MockHttpBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.captured_requests.lock().unwrap().push(req);
        self.queued_responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("MockHttpBroker ran out of queued responses")
    }
}

fn sse_ok(body: &str) -> HttpBrokerResponse {
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "text/event-stream".to_owned());
    HttpBrokerResponse {
        status: 200,
        headers,
        body: body.as_bytes().to_vec(),
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    }
}

fn json_ok_raw(raw_json: &str) -> HttpBrokerResponse {
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    HttpBrokerResponse {
        status: 200,
        headers,
        body: raw_json.as_bytes().to_vec(),
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    }
}

fn default_config() -> AnthropicMessagesConfig {
    AnthropicMessagesConfig::new(
        DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT,
        "claude-sonnet-4-5",
        ProviderAccountAffinity::new("acct-anthropic-primary").unwrap(),
        SecretHandleId::new("anthropic-api-key").unwrap(),
    )
    .with_system_override("You are a precise OMS engineering assistant.")
    .with_thinking(AnthropicThinkingConfig::enabled_with_budget(4096))
    .with_max_tokens(8192)
}

fn sample_tool(name: &str) -> ToolDescriptor {
    ToolDescriptor {
        tool_id: name.to_owned(),
        description: format!("Execute {name} via brokered host capabilities"),
        input_schema_json: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" }
            },
            "required": ["path"]
        }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}

fn msg(
    entry_id: u64,
    parent_entry_id: Option<u64>,
    turn_id: u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id,
        turn_id: TurnId::new(turn_id),
        role,
        content,
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn base_plan(
    turn_id: u64,
    messages: Vec<CanonicalMessage>,
    tools: Vec<ToolDescriptor>,
) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::initial(),
        model: "claude-sonnet-4-5".to_owned(),
        messages,
        tools,
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-anthropic-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(format!("plan-{turn_id}").as_bytes()),
    }
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(ev) = rx.recv().await {
        events.push(ev);
    }
    events
}

fn count_all_cache_breakpoints(body: &Value) -> (usize, Vec<String>) {
    let mut count = 0usize;
    let mut locations = Vec::new();

    if let Some(sys) = body.get("system").and_then(Value::as_array) {
        for (index, block) in sys.iter().enumerate() {
            if block.get("cache_control").is_some() {
                count += 1;
                locations.push(format!("system[{index}]"));
            }
        }
    }
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        for (index, tool) in tools.iter().enumerate() {
            if tool.get("cache_control").is_some() {
                count += 1;
                locations.push(format!("tools[{index}]"));
            }
        }
    }
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for (message_index, msg) in msgs.iter().enumerate() {
            if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
                for (block_index, block) in blocks.iter().enumerate() {
                    if block.get("cache_control").is_some() {
                        count += 1;
                        let ty = block
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown");
                        assert!(
                            matches!(ty, "text" | "image" | "tool_use" | "tool_result"),
                            "cache_control MUST NEVER be placed on non-cacheable block type `{ty}`"
                        );
                        locations.push(format!(
                            "messages[{message_index}].content[{block_index}]({ty})"
                        ));
                    }
                }
            }
        }
    }
    (count, locations)
}

// ============================================================================
// TEST 1: SSE Streaming Text + Signed Thinking (Including Empty-Text Signed!)
//         + Redacted Thinking + tool_use -> Byte-for-Byte Replay on Next Turn
// ============================================================================

#[tokio::test]
async fn test_1_sse_signed_thinking_empty_text_redacted_and_verbatim_replay() {
    let empty_sig = "EqoBCkYIAxgCIkBEMPTY_TEXT_SIGNATURE_BYTES_==/+99";
    let rich_sig_part1 = "EqoBCkYIAxgCIkBRICH_SIG_PART1_";
    let rich_sig_part2 = "PART2_VERBATIM==";
    let rich_sig_full = format!("{rich_sig_part1}{rich_sig_part2}");
    let redacted_raw =
        r#"{"type":"redacted_thinking","data":"EmwK_OPAQUE_REDACTED_PAYLOAD_XYZ=="}"#;

    let sse_turn1 = format!(
        concat!(
            "event: ping\n",
            "data: {{\"type\":\"ping\"}}\n\n",
            "event: message_start\n",
            "data: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_ant_001\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-sonnet-4-5\",\"usage\":{{\"input_tokens\":210,\"cache_creation_input_tokens\":50,\"cache_read_input_tokens\":100,\"output_tokens\":1}}}}}}\n\n",
            // Block 0: Signed thinking with EMPTY visible text!
            "event: content_block_start\n",
            "data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"{empty_sig}\"}}}}\n\n",
            "event: content_block_stop\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n",
            // Block 1: Signed thinking with streamed reasoning + split signature_delta
            "event: content_block_start\n",
            "data: {{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"Inspecting \"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"Cargo.toml.\"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"{rich_sig_part1}\"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"{rich_sig_part2}\"}}}}\n\n",
            "event: content_block_stop\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":1}}\n\n",
            // Block 2: Redacted thinking block (verbatim raw JSON)
            "event: content_block_start\n",
            "data: {{\"type\":\"content_block_start\",\"index\":2,\"content_block\":{redacted_raw}}}\n\n",
            "event: content_block_stop\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":2}}\n\n",
            // Block 3: Text block
            "event: content_block_start\n",
            "data: {{\"type\":\"content_block_start\",\"index\":3,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":3,\"delta\":{{\"type\":\"text_delta\",\"text\":\"Let me read Cargo.toml.\"}}}}\n\n",
            "event: content_block_stop\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":3}}\n\n",
            // Block 4: tool_use block
            "event: content_block_start\n",
            "data: {{\"type\":\"content_block_start\",\"index\":4,\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_01ABC\",\"name\":\"read_file\",\"input\":{{}}}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":4,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{{\\\"path\\\":\"}}}}\n\n",
            "event: content_block_delta\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":4,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"Cargo.toml\\\"}}\"}}}}\n\n",
            "event: content_block_stop\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":4}}\n\n",
            "event: message_delta\n",
            "data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"tool_use\",\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":77}}}}\n\n",
            "event: message_stop\n",
            "data: {{\"type\":\"message_stop\"}}\n\n"
        ),
        empty_sig = empty_sig,
        rich_sig_part1 = rich_sig_part1,
        rich_sig_part2 = rich_sig_part2,
        redacted_raw = redacted_raw,
    );

    let sse_turn2 = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_ant_002\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":400,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"All set!\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":12}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n"
    );

    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(sse_ok(&sse_turn1)),
        Ok(sse_ok(sse_turn2)),
    ]));
    let clock = Arc::new(FixedClock::new(1_700_000_200_000));
    let provider = AnthropicMessagesProvider::new(default_config(), broker.clone())
        .unwrap()
        .with_clock(clock);

    assert_eq!(provider.provider_id(), PROVIDER_MODULE_ID);

    // Turn 1
    let plan1 = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Check Cargo.toml".to_owned(),
            }],
        )],
        vec![sample_tool("read_file")],
    );

    let (tx1, rx1) = mpsc::channel(64);
    let result1 = provider.stream_turn(plan1, tx1).await.unwrap();
    let events1 = drain_events(rx1).await;

    assert_eq!(result1.response_id.as_deref(), Some("msg_ant_001"));
    assert_eq!(result1.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(result1.usage.input_tokens, 360); // 210 + 50 + 100
    assert_eq!(result1.usage.cached_input_tokens, 100);
    assert_eq!(result1.usage.output_tokens, 77);
    assert_eq!(result1.tool_calls.len(), 1);
    assert_eq!(
        result1.tool_calls[0]
            .provider_call_id
            .as_ref()
            .unwrap()
            .as_str(),
        "toolu_01ABC"
    );
    assert_eq!(
        result1.tool_calls[0].arguments_json,
        json!({ "path": "Cargo.toml" })
    );

    // Verify empty-text signed thinking block is preserved in assistant_content!
    assert!(result1.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Reasoning { text, signature: Some(sig) }
        if text.is_empty() && sig == empty_sig
    )));
    assert!(result1.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Reasoning { text, signature: Some(sig) }
        if text == "Inspecting Cargo.toml." && sig == &rich_sig_full
    )));

    // Verify SignedBlock ReplayAttachment was produced and emitted.
    let signed_att = result1
        .replay_attachments
        .iter()
        .find(|attachment| attachment.replay_mode == ReplayMode::SignedBlock)
        .expect("expected SignedBlock ReplayAttachment");
    assert_eq!(signed_att.owner.as_str(), PROVIDER_MODULE_ID);
    assert_eq!(
        signed_att.compatibility_key.api_family,
        ANTHROPIC_MESSAGES_API_FAMILY
    );
    assert!(events1.iter().any(|event| matches!(
        event,
        ProviderEvent::ReplayAttachmentProduced(attachment) if attachment.replay_mode == ReplayMode::SignedBlock
    )));

    // Turn 2: feed Turn 1 assistant content + tool result + Turn 1 replay_attachments back!
    let mut plan2 = base_plan(
        2,
        vec![
            msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Check Cargo.toml".to_owned(),
                }],
            ),
            msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                result1.assistant_content,
            ),
            msg(
                3,
                Some(2),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: result1.tool_calls[0].logical_call_id,
                    provider_call_id: result1.tool_calls[0].provider_call_id.clone(),
                    provider_item_id: None,
                    tool_name: "read_file".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput::text("[package]\nname = \"demo\""),
                    },
                })],
            ),
        ],
        vec![sample_tool("read_file")],
    );
    plan2.replay_attachments = result1.replay_attachments.clone();

    // Verify ProjectionConstraints protects the signed block span & groups atomic tool exchange!
    let constraints = provider.projection_constraints(&plan2).await.unwrap();
    assert!(
        constraints
            .atomic_exchange_groups
            .iter()
            .any(|group| group == &vec![2, 3]),
        "expected atomic exchange group [2, 3], got {:?}",
        constraints.atomic_exchange_groups
    );
    assert!(
        constraints
            .protected_spans
            .iter()
            .any(|span| span.start_entry <= 2 && span.end_entry >= 2),
        "expected signed assistant entry 2 in protected_spans: {:?}",
        constraints.protected_spans
    );

    let (tx2, _rx2) = mpsc::channel(32);
    let result2 = provider.stream_turn(plan2, tx2).await.unwrap();
    assert_eq!(result2.finish_reason, ProviderFinishReason::Stop);

    // Inspect exact wire bytes sent on Turn 2!
    let captured = broker.captured();
    assert_eq!(captured.len(), 2);
    let turn2_raw_body = std::str::from_utf8(&captured[1].body).unwrap();

    // Exact byte-for-byte signed blocks must appear verbatim in Turn 2's HTTP request body!
    let expected_empty_thinking =
        format!("{{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"{empty_sig}\"}}");
    let expected_rich_thinking = format!(
        "{{\"type\":\"thinking\",\"thinking\":\"Inspecting Cargo.toml.\",\"signature\":\"{rich_sig_full}\"}}"
    );
    assert!(
        turn2_raw_body.contains(&expected_empty_thinking),
        "missing verbatim empty-text signed thinking in Turn 2 body: {turn2_raw_body}"
    );
    assert!(
        turn2_raw_body.contains(&expected_rich_thinking),
        "missing verbatim rich signed thinking in Turn 2 body: {turn2_raw_body}"
    );
    assert!(
        turn2_raw_body.contains(redacted_raw),
        "missing verbatim redacted_thinking in Turn 2 body: {turn2_raw_body}"
    );

    // Verify none of the signed blocks received `cache_control`!
    let turn2_json: Value = serde_json::from_slice(&captured[1].body).unwrap();
    let (bp_count, _locs) = count_all_cache_breakpoints(&turn2_json);
    assert!(bp_count <= MAX_CACHE_BREAKPOINTS);
}

// ============================================================================
// TEST 2: 4-Breakpoint Cap & 20-Block Lookback Placement Across Large
//         Multi-Turn Conversations and Parallel Tool Batches
// ============================================================================

#[tokio::test]
async fn test_2_four_breakpoint_cap_and_20_block_lookback_parallel_tool_batches() {
    let config = default_config().with_cache_ttl(AnthropicCacheTtl::Extended1h);
    let broker = Arc::new(MockHttpBroker::new(Vec::new()));
    let provider = AnthropicMessagesProvider::new(config.clone(), broker).unwrap();

    // Build a multi-turn transcript followed by a HUGE parallel tool batch (24 tool calls +
    // 24 tool results = 48 blocks > CACHE_LOOKBACK_BLOCKS = 20!).
    let mut messages = Vec::new();
    let mut entry_id = 1u64;

    // 4 historical user/assistant turns first (8 messages -> 8 blocks).
    for turn in 1..=4u64 {
        messages.push(msg(
            entry_id,
            entry_id.checked_sub(1).filter(|&parent| parent > 0),
            turn,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: format!("Historical user question {turn}"),
            }],
        ));
        entry_id += 1;
        messages.push(msg(
            entry_id,
            Some(entry_id - 1),
            turn,
            MessageRole::Assistant,
            vec![ContentBlock::Text {
                text: format!("Historical assistant reply {turn}"),
            }],
        ));
        entry_id += 1;
    }

    // Turn 5 user prompt (this ends the historical warm prefix before the giant parallel batch!).
    let pre_batch_user_entry = entry_id;
    messages.push(msg(
        pre_batch_user_entry,
        Some(pre_batch_user_entry - 1),
        5,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Scan 24 files in parallel.".to_owned(),
        }],
    ));
    entry_id += 1;

    // Turn 5 assistant emits 24 parallel tool_use calls!
    let batch_size = 24usize;
    let mut parallel_calls = Vec::with_capacity(batch_size);
    let mut parallel_results = Vec::with_capacity(batch_size);
    for i in 0..batch_size {
        let logical_id = LogicalCallId::new((i + 1) as u64);
        let native_id = ProviderCallId::new(format!("toolu_par_{i:02}")).unwrap();
        parallel_calls.push(ContentBlock::ToolCall(ToolCallSpec {
            logical_call_id: logical_id,
            provider_call_id: Some(native_id.clone()),
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: "read_file".to_owned(),
            arguments_json: json!({ "path": format!("src/mod_{i:02}.rs") }),
        }));
        parallel_results.push(ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: logical_id,
            provider_call_id: Some(native_id),
            provider_item_id: None,
            tool_name: "read_file".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput::text(format!("contents of mod_{i:02}.rs")),
            },
        }));
    }

    let assistant_batch_entry = entry_id;
    messages.push(msg(
        assistant_batch_entry,
        Some(pre_batch_user_entry),
        5,
        MessageRole::Assistant,
        parallel_calls,
    ));
    entry_id += 1;

    // Reverse tool results to also verify canonical ordering restoration!
    parallel_results.reverse();
    let tool_batch_entry = entry_id;
    messages.push(msg(
        tool_batch_entry,
        Some(assistant_batch_entry),
        5,
        MessageRole::Tool,
        parallel_results,
    ));

    let plan = base_plan(
        6,
        messages,
        vec![sample_tool("read_file"), sample_tool("list_dir")],
    );

    let encoded =
        encode_messages_request_with_options(&config, &plan, &EncodeOptions::new()).unwrap();
    let body = encoded.body().unwrap();

    // 1. Hard 4-breakpoint cap strictly enforced across system + tools + messages!
    let (total_bp, locations) = count_all_cache_breakpoints(&body);
    assert_eq!(
        total_bp, MAX_CACHE_BREAKPOINTS,
        "expected exactly 4 breakpoints (system, tools, historical warm prefix, continuation edge), got {locations:?}"
    );
    assert_eq!(encoded.cache_plan.breakpoints.len(), MAX_CACHE_BREAKPOINTS);

    // 2. Lookback bridge was placed because the 48-block parallel tool exchange exceeds 20-block lookback!
    assert!(encoded.cache_plan.lookback_bridge_placed);

    // Verify system[0], tools[1], historical pre-batch user message, and trailing tool_result all got cache_control!
    assert!(locations.iter().any(|location| location == "system[0]"));
    assert!(locations.iter().any(|location| location == "tools[1]"));
    let msg_bps: Vec<_> = encoded
        .cache_plan
        .breakpoints
        .iter()
        .filter_map(|bp| match *bp {
            oms_provider_anthropic::BreakpointTarget::Message {
                message_index,
                block_index,
                flat_block_position,
            } => Some((message_index, block_index, flat_block_position)),
            _ => None,
        })
        .collect();
    assert_eq!(msg_bps.len(), 2);
    // Gap between historical warm prefix breakpoint and continuation edge exceeds CACHE_LOOKBACK_BLOCKS!
    assert!(
        (msg_bps[1].2 - msg_bps[0].2) as usize > CACHE_LOOKBACK_BLOCKS,
        "expected bridge gap > 20 blocks across parallel tool batch, got {msg_bps:?}"
    );
    // Historical breakpoint sits on the pre-batch user message (index 8) so the prior warm prefix hits!
    assert_eq!(msg_bps[0].0, 8);
    // Continuation edge sits on the final tool_result (message 10, block 23)!
    assert_eq!(msg_bps[1].0, 10);
    assert_eq!(msg_bps[1].1, 23);

    // 3. Extended 1h cache TTL emitted both `ttl: "1h"` and the beta header token.
    assert!(
        encoded
            .required_betas
            .iter()
            .any(|beta| beta == EXTENDED_CACHE_TTL_BETA)
    );
    assert_eq!(
        body["system"][0]["cache_control"],
        json!({ "type": "ephemeral", "ttl": "1h" })
    );

    // 4. Canonical ordering of reversed parallel tool_results was restored!
    let tool_msg_blocks = body["messages"][10]["content"].as_array().unwrap();
    assert_eq!(tool_msg_blocks.len(), 24);
    assert_eq!(tool_msg_blocks[0]["tool_use_id"], "toolu_par_00");
    assert_eq!(tool_msg_blocks[23]["tool_use_id"], "toolu_par_23");

    // 5. ProjectionConstraints counts provider-visible blocks separately from tokens and reports
    //    atomic exchange groups & warm prefix boundaries.
    let constraints = provider.projection_constraints(&plan).await.unwrap();
    // 1 system + 2 tools + 9 prior messages + 24 tool_use + 24 tool_result = 60 provider blocks!
    assert_eq!(encoded.cache_plan.total_provider_blocks, 60);
    assert_eq!(constraints.cacheable_block_positions.len(), 60);
    assert!(constraints.warm_prefix_boundaries.contains(&msg_bps[0].2));
    assert!(constraints.warm_prefix_boundaries.contains(&msg_bps[1].2));
    assert!(
        constraints
            .atomic_exchange_groups
            .iter()
            .any(|group| group == &vec![assistant_batch_entry, tool_batch_entry])
    );
}

// ============================================================================
// TEST 3: Signed Compaction (`NativeCompaction`) + Verbatim `tool_changes`
//         Preserved Byte-for-Byte; Foreign Attachment Ignored Safely
// ============================================================================

#[tokio::test]
async fn test_3_signed_compaction_verbatim_tool_changes_and_foreign_attachment_isolation() {
    // Deliberately unsorted key order inside compaction & tool_changes to prove ZERO re-serialization!
    let exact_compaction_raw = r#"{"type":"compaction","signature":"sig_compact_EXACT_987==","content":"Compacted summary of turns 1..10","tool_changes":[{"z_action":"added","a_tool":"read_file","meta":{"zeta":2,"alpha":1}}]}"#;

    let compaction_sse = format!(
        concat!(
            "event: message_start\n",
            "data: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_cmp_01\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"usage\":{{\"input_tokens\":5000,\"output_tokens\":1}}}}}}\n\n",
            "event: content_block_start\n",
            "data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{exact_compaction_raw}}}\n\n",
            "event: content_block_stop\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n",
            "event: message_delta\n",
            "data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"compaction\"}},\"usage\":{{\"output_tokens\":320,\"iterations\":[{{\"type\":\"compaction\",\"input_tokens\":5000,\"output_tokens\":320,\"cache_read_input_tokens\":2000,\"cache_creation_input_tokens\":100}}]}}}}\n\n",
            "event: message_stop\n",
            "data: {{\"type\":\"message_stop\"}}\n\n"
        ),
        exact_compaction_raw = exact_compaction_raw
    );

    let turn2_json = r#"{"id":"msg_after_cmp","type":"message","role":"assistant","content":[{"type":"text","text":"Continuing from compaction."}],"stop_reason":"end_turn","usage":{"input_tokens":800,"output_tokens":15}}"#;

    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(sse_ok(&compaction_sse)),
        Ok(json_ok_raw(turn2_json)),
    ]));
    let provider = AnthropicMessagesProvider::new(default_config(), broker.clone()).unwrap();

    // Turn 1: compaction turn
    let plan1 = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Summarize long history.".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let (tx1, _rx1) = mpsc::channel(32);
    let res1 = provider.stream_turn(plan1, tx1).await.unwrap();

    // Iteration billing summed cleanly: 5000 + 2000 + 100 = 7100 total input, 2000 cached.
    assert_eq!(res1.usage.input_tokens, 7100);
    assert_eq!(res1.usage.cached_input_tokens, 2000);
    assert_eq!(res1.usage.output_tokens, 320);

    let comp_att = res1
        .replay_attachments
        .iter()
        .find(|attachment| attachment.replay_mode == ReplayMode::NativeCompaction)
        .expect("expected NativeCompaction ReplayAttachment")
        .clone();

    // Construct a FOREIGN ReplayAttachment (from OpenAI / incompatible key) and verify it is
    // stripped/ignored safely without failing or leaking into Anthropic wire body!
    let foreign_att = ReplayAttachment {
        owner: ModuleId::new("oms/provider-openai").unwrap(),
        format_version: semver::Version::new(0, 1, 0),
        scope: "turn:1:signed_blocks".to_owned(),
        covered_entries: vec![2],
        base_projection_digest: ContentDigest::sha256_of(b"foreign"),
        compatibility_key: ReplayCompatibilityKey {
            provider_impl: "oms/provider-openai".to_owned(),
            api_family: "openai_responses".to_owned(),
            endpoint: "https://api.openai.com/v1/responses".to_owned(),
            account_scope: ProviderAccountAffinity::new("acct-other").unwrap(),
            model_compat_class: "openai-responses-v1".to_owned(),
            encoding_rev: "responses-v1".to_owned(),
        },
        payload_ref: BlobRef::new(
            "blob:sha256:0000000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap(),
        replay_mode: ReplayMode::SignedBlock,
    };

    // Also test same-owner attachment with mismatched compatibility_key (different account scope).
    let mut mismatched_acct_att = comp_att.clone();
    mismatched_acct_att.compatibility_key.account_scope =
        ProviderAccountAffinity::new("acct-different-org").unwrap();

    // Turn 2: replay native compaction + follow-up user turn + foreign attachments.
    let mut plan2 = base_plan(
        2,
        vec![
            msg(2, None, 1, MessageRole::Assistant, Vec::new()),
            msg(
                3,
                Some(2),
                2,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Now apply the fix.".to_owned(),
                }],
            ),
        ],
        Vec::new(),
    );
    plan2.replay_attachments = vec![comp_att, foreign_att, mismatched_acct_att];

    // Check encoding stats for foreign stripping.
    let encoded_check = encode_messages_request_with_options(
        provider.config(),
        &plan2,
        &EncodeOptions::new().with_replay_store(provider.replay_store().as_ref()),
    )
    .unwrap();
    assert_eq!(encoded_check.stripped_foreign_attachments, 2);

    let (tx2, _rx2) = mpsc::channel(32);
    let res2 = provider.stream_turn(plan2, tx2).await.unwrap();
    assert_eq!(res2.response_id.as_deref(), Some("msg_after_cmp"));

    let captured = broker.captured();
    let replay_request = &captured[1];
    let raw_body = std::str::from_utf8(&replay_request.body).unwrap();

    // Exact verbatim compaction + unsorted `tool_changes` bytes MUST be preserved byte-for-byte!
    assert!(
        raw_body.contains(exact_compaction_raw),
        "verbatim compaction block with unsorted tool_changes was mutated!\nbody={raw_body}"
    );
    // Compaction beta header automatically enabled when replaying signed compaction!
    let beta_hdr = replay_request
        .headers
        .get("anthropic-beta")
        .expect("expected anthropic-beta header");
    assert!(
        beta_hdr.contains(COMPACTION_BETA),
        "expected {COMPACTION_BETA} in anthropic-beta header `{beta_hdr}`"
    );
}

// ============================================================================
// TEST 4: Non-Empty `is_error: true` Tool Result Guarantee & Refusal Isolation
// ============================================================================

#[tokio::test]
async fn test_4_non_empty_error_tool_results_and_refusal_isolation() {
    // Part A: Every error-like ToolOutcome guarantees `is_error: true` AND non-empty,
    // non-whitespace content — even when caller supplied empty or whitespace-only text!
    let cases = vec![
        ToolOutcome::Failed {
            error_code: String::new(),
            message: "   ".to_owned(),
            retryable: false,
        },
        ToolOutcome::Denied {
            reason: String::new(),
            hard_denial: true,
        },
        ToolOutcome::Cancelled {
            reason: "\t\n ".to_owned(),
            non_execution_proven: false,
        },
        ToolOutcome::OutcomeUnknown {
            reason: String::new(),
            last_observed_state: EffectLifecycleState::Dispatched,
        },
        ToolOutcome::Completed {
            output: ToolOutput {
                content_blocks: vec![ContentBlock::Text {
                    text: "   ".to_owned(),
                }],
                details_json: Value::Null,
                is_error: true,
                artifacts: Vec::new(),
            },
        },
    ];

    for outcome in &cases {
        let (content, is_error) = encode_tool_outcome(outcome);
        assert!(is_error, "expected is_error=true for {outcome:?}");
        assert!(
            !content.trim().is_empty(),
            "expected non-empty non-whitespace content for {outcome:?}, got `{content}`"
        );
    }

    // Verify wire encoding sets `"is_error": true` and non-empty `"content"`.
    let call_id = ProviderCallId::new("toolu_err_01").unwrap();
    let err_plan = base_plan(
        1,
        vec![
            msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Run tool".to_owned(),
                }],
            ),
            msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                vec![ContentBlock::ToolCall(ToolCallSpec {
                    logical_call_id: LogicalCallId::new(1),
                    provider_call_id: Some(call_id.clone()),
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: "read_file".to_owned(),
                    arguments_json: json!({ "path": "secret.txt" }),
                })],
            ),
            msg(
                3,
                Some(2),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: LogicalCallId::new(1),
                    provider_call_id: Some(call_id),
                    provider_item_id: None,
                    tool_name: "read_file".to_owned(),
                    outcome: ToolOutcome::Denied {
                        reason: "   ".to_owned(),
                        hard_denial: true,
                    },
                })],
            ),
        ],
        vec![sample_tool("read_file")],
    );
    let encoded_err =
        encode_messages_request_with_options(&default_config(), &err_plan, &EncodeOptions::new())
            .unwrap();
    let encoded_err_body = encoded_err.body().unwrap();
    let tr_block = &encoded_err_body["messages"][2]["content"][0];
    assert_eq!(tr_block["type"], "tool_result");
    assert_eq!(tr_block["is_error"], true);
    assert!(
        !tr_block["content"].as_str().unwrap().trim().is_empty(),
        "tool_result content must be non-empty when is_error=true"
    );

    // Part B: Refusal continuation isolation (`stop_reason == "refusal"`).
    let refusal_sse = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_refusal_01\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":50,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"I cannot assist with that.\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_refused_call\",\"name\":\"read_file\",\"input\":{\"path\":\"x\"}}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\",\"stop_details\":{\"type\":\"refusal\",\"category\":\"cyber\",\"explanation\":\"Policy restriction triggered\"}},\"usage\":{\"output_tokens\":18}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n"
    );

    let broker = Arc::new(MockHttpBroker::new(vec![Ok(sse_ok(refusal_sse))]));
    let provider = AnthropicMessagesProvider::new(default_config(), broker).unwrap();
    let plan = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Sensitive request".to_owned(),
            }],
        )],
        vec![sample_tool("read_file")],
    );

    let (tx, rx) = mpsc::channel(32);
    let result = provider.stream_turn(plan, tx).await.unwrap();
    let events = drain_events(rx).await;

    assert_eq!(result.finish_reason, ProviderFinishReason::Refusal);
    // Refusal diagnostics and refused tool calls MUST NOT enter canonical assistant_content or tool_calls!
    assert!(
        result.assistant_content.is_empty(),
        "refusal content leaked into canonical replay: {:?}",
        result.assistant_content
    );
    assert_eq!(result.tool_calls, [] as [ToolCallSpec; 0]);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_))),
        "refused turn MUST NOT propose client tool calls"
    );
    let refusal_ev = events.iter().find_map(|event| match event {
        ProviderEvent::RefusalDiagnostic {
            message,
            provider_code,
        } => Some((message.as_str(), provider_code.as_deref())),
        _ => None,
    });
    assert_eq!(
        refusal_ev,
        Some((
            "Refusal (cyber): Policy restriction triggered",
            Some("cyber")
        ))
    );
}

// ============================================================================
// TEST 5: RFC-0001 B4 Duplicate & Missing/Empty `tool_use.id` Rejected
//         BEFORE Execution (Zero Synthetic IDs, Zero ToolCallProposed)
// ============================================================================

#[tokio::test]
async fn test_5_b4_duplicate_and_missing_tool_use_id_rejected_before_execution() {
    // Case A: Duplicate `tool_use.id` across two parallel calls in the same batch.
    let dup_sse = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_dup_01\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_DUP_42\",\"name\":\"read_file\",\"input\":{\"path\":\"a.rs\"}}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_DUP_42\",\"name\":\"list_dir\",\"input\":{\"path\":\".\"}}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":25}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n"
    );

    // Case B: Empty/whitespace `tool_use.id`.
    let empty_id_sse = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_empty_01\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"   \",\"name\":\"read_file\",\"input\":{\"path\":\"a.rs\"}}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":10}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n"
    );

    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(sse_ok(dup_sse)),
        Ok(sse_ok(empty_id_sse)),
    ]));
    let provider = AnthropicMessagesProvider::new(default_config(), broker).unwrap();

    let plan = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Inspect files".to_owned(),
            }],
        )],
        vec![sample_tool("read_file"), sample_tool("list_dir")],
    );

    // Duplicate ID rejection
    let (tx1, rx1) = mpsc::channel(32);
    let err1 = provider
        .stream_turn_typed(plan.clone(), tx1)
        .await
        .expect_err("duplicate tool_use.id batch MUST be rejected");
    let events1 = drain_events(rx1).await;

    assert!(err1.is_malformed_native_correlation());
    match err1 {
        AnthropicError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            ..
        } => {
            assert_eq!(kind, MalformedCorrelationKind::DuplicateToolUseId);
            assert_eq!(logical_call_ids.len(), 2);
            assert_ne!(logical_call_ids[0], logical_call_ids[1]);
            assert_eq!(native_call_id.as_deref(), Some("toolu_DUP_42"));
        }
        other => panic!("expected MalformedNativeCorrelation, got {other:?}"),
    }
    assert!(!events1.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // Missing/whitespace ID rejection
    let (tx2, rx2) = mpsc::channel(32);
    let err2 = provider
        .stream_turn_typed(plan, tx2)
        .await
        .expect_err("empty tool_use.id MUST be rejected");
    let events2 = drain_events(rx2).await;

    assert!(err2.is_malformed_native_correlation());
    match err2 {
        AnthropicError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            ..
        } => {
            assert_eq!(kind, MalformedCorrelationKind::MissingOrEmptyToolUseId);
            assert_eq!(logical_call_ids.len(), 1);
            assert_eq!(native_call_id, None);
        }
        other => panic!("expected MalformedNativeCorrelation, got {other:?}"),
    }
    assert!(!events2.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));
}

// ============================================================================
// TEST 6: Brokered `x-api-key` + OAuth Mode + `RedirectPolicy::DenyAll`
//         + `oms-module.toml` Manifest Validation
// ============================================================================

#[tokio::test]
async fn test_6_brokered_auth_redirect_policy_and_manifest_validation() {
    // 1. Validate `oms-module.toml` against `oms_contracts::ModuleManifest`.
    let manifest_toml = include_str!("../oms-module.toml");
    let manifest = ModuleManifest::from_toml_str(manifest_toml)
        .expect("oms-module.toml MUST parse and pass ModuleManifest::validate");
    assert_eq!(manifest.module_id.as_str(), "oms/provider-anthropic");
    assert_eq!(
        manifest.module_package_version,
        semver::Version::new(0, 1, 0)
    );
    assert_eq!(manifest.trust_class, TrustClass::TrustedStatic);
    assert_eq!(manifest.interfaces.len(), 1);
    let iface = &manifest.interfaces[0];
    assert_eq!(iface.slot, ContractSlot::Provider);
    assert!(iface.capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::NetworkConnect {
            origin,
            protocol: NetworkProtocol::Https,
            redirect_policy: RedirectPolicy::DenyAll,
        } if origin == "https://api.anthropic.com"
    )));
    assert!(iface.capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::SecretUse {
            secret_handle,
            destination_origin,
            ..
        } if secret_handle.as_str() == "anthropic-api-key"
            && destination_origin == "https://api.anthropic.com"
    )));

    // 2. Reject forbidden `RedirectPolicy::AllowListedOrigins`.
    let bad_cfg = default_config().with_redirect_policy(RedirectPolicy::AllowListedOrigins {
        origins: vec!["https://evil.example".to_owned()],
    });
    let broker_err = Arc::new(MockHttpBroker::new(Vec::new()));
    assert!(matches!(
        AnthropicMessagesProvider::new(bad_cfg, broker_err),
        Err(AnthropicError::InvalidConfig(_))
    ));

    // 3. Verify brokered `x-api-key`, `anthropic-version`, `anthropic-beta`, `RedirectPolicy::DenyAll`,
    //    live fencing epochs, and ZERO raw key headers in request!
    let ok_json = r#"{"id":"msg_auth_01","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":2}}"#;
    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(json_ok_raw(ok_json)),
        Ok(json_ok_raw(ok_json)),
    ]));
    let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot {
        lease_epoch: LeaseEpoch::new(7),
        policy_epoch: PolicyEpoch::new(3),
        capability_epoch: CapabilityEpoch::new(11),
    }));

    let api_key_provider = AnthropicMessagesProvider::new(default_config(), broker.clone())
        .unwrap()
        .with_epoch_provider(epochs.clone());

    let plan = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "ping".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let (tx1, _rx1) = mpsc::channel(16);
    api_key_provider
        .stream_turn(plan.clone(), tx1)
        .await
        .unwrap();

    // Also test OAuth bearer mode (`authorization` + `"Bearer "`).
    let oauth_cfg = default_config()
        .with_auth_mode(AnthropicAuthMode::OAuthBearer)
        .with_compaction_beta(true);
    let oauth_provider = AnthropicMessagesProvider::new(oauth_cfg, broker.clone())
        .unwrap()
        .with_epoch_provider(epochs);
    let (tx2, _rx2) = mpsc::channel(16);
    oauth_provider.stream_turn(plan, tx2).await.unwrap();

    let captured = broker.captured();
    assert_eq!(captured.len(), 2);

    // Check API-key brokered request
    let req_key = &captured[0];
    assert_eq!(req_key.method, "POST");
    assert_eq!(req_key.url, DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT);
    assert_eq!(
        req_key.secret_handle.as_ref().unwrap().as_str(),
        "anthropic-api-key"
    );
    assert_eq!(req_key.credential_header.as_deref(), Some("x-api-key"));
    assert_eq!(req_key.credential_prefix, None);
    assert_eq!(req_key.redirect_policy, RedirectPolicy::DenyAll);
    assert_eq!(
        req_key.headers.get("anthropic-version").map(String::as_str),
        Some(DEFAULT_ANTHROPIC_VERSION)
    );
    assert!(
        req_key
            .headers
            .get("anthropic-beta")
            .unwrap()
            .contains(INTERLEAVED_THINKING_BETA)
    );
    assert!(!req_key.headers.contains_key("x-api-key"));
    assert!(!req_key.headers.contains_key("authorization"));
    assert_eq!(req_key.lease_epoch, LeaseEpoch::new(7));
    assert_eq!(req_key.policy_epoch, PolicyEpoch::new(3));
    assert_eq!(req_key.capability_epoch, CapabilityEpoch::new(11));

    // Check OAuth brokered request
    let req_oauth = &captured[1];
    assert_eq!(
        req_oauth.credential_header.as_deref(),
        Some("authorization")
    );
    assert_eq!(req_oauth.credential_prefix.as_deref(), Some("Bearer "));
    assert!(
        req_oauth
            .headers
            .get("anthropic-beta")
            .unwrap()
            .contains(COMPACTION_BETA)
    );
    assert!(!req_oauth.headers.contains_key("authorization"));
}

// ============================================================================
// TEST 7: Replay Store SHA-256 Digest Integrity Tamper Detection
// ============================================================================

#[tokio::test]
async fn test_7_replay_payload_integrity_tamper_rejected() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let valid_ref = BlobRef::new(
        "blob:sha256:1111111111111111111111111111111111111111111111111111111111111111",
    )
    .unwrap();
    store.store_bytes(valid_ref.clone(), b"tampered-payload-bytes".to_vec());

    let cfg = default_config();
    let mut plan = base_plan(
        1,
        vec![msg(1, None, 1, MessageRole::Assistant, Vec::new())],
        Vec::new(),
    );
    plan.replay_attachments.push(ReplayAttachment {
        owner: ModuleId::new(PROVIDER_MODULE_ID).unwrap(),
        format_version: semver::Version::new(0, 1, 0),
        scope: "turn:1:signed_blocks".to_owned(),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"base"),
        compatibility_key: cfg.compatibility_key(),
        payload_ref: valid_ref,
        replay_mode: ReplayMode::SignedBlock,
    });

    let err = encode_messages_request_with_options(
        &cfg,
        &plan,
        &EncodeOptions::new().with_replay_store(store.as_ref()),
    )
    .expect_err("tampered SHA-256 replay blob MUST fail integrity check");

    assert!(matches!(err, AnthropicError::ReplayIntegrityError(_)));
}

// ============================================================================
// TEST 8: Multi-Turn 20-Block Lookback + Non-Cacheable Block Counting +
//         SSE Error Frame & HTTP Status Mapping
// ============================================================================

#[tokio::test]
async fn test_8_multiturn_lookback_non_cacheable_skipping_and_error_handling() {
    // 1. Verify non-cacheable blocks (`thinking` / `redacted_thinking`) occupy flat provider
    //    block positions while being excluded from `cacheable_block_positions` and NEVER
    //    receiving `cache_control`.
    let raw_thinking = r#"{"type":"thinking","thinking":"deep thought","signature":"sig_nc_001"}"#;
    let json_turn1 = format!(
        r#"{{"id":"msg_nc_1","type":"message","role":"assistant","content":[{raw_thinking},{{"type":"text","text":"answer 1"}}],"stop_reason":"end_turn","usage":{{"input_tokens":100,"output_tokens":20}}}}"#
    );

    // 2. SSE `error` frame -> AnthropicError::ProviderResponseFailed.
    let err_sse = concat!(
        "event: error\n",
        "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n"
    );

    // 3. HTTP 429 status -> AnthropicError::HttpStatus.
    let http_429 = Ok(HttpBrokerResponse {
        status: 429,
        headers: BTreeMap::new(),
        body:
            br#"{"type":"error","error":{"type":"rate_limit_error","message":"Too many requests"}}"#
                .to_vec(),
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    });

    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(json_ok_raw(&json_turn1)),
        Ok(sse_ok(err_sse)),
        http_429,
    ]));
    let provider = AnthropicMessagesProvider::new(
        default_config().with_retry_policy(RetryPolicy::no_retry()),
        broker,
    )
    .unwrap();

    let (tx1, _rx1) = mpsc::channel(16);
    let r1 = provider
        .stream_turn(
            base_plan(
                1,
                vec![msg(
                    1,
                    None,
                    1,
                    MessageRole::User,
                    vec![ContentBlock::Text {
                        text: "Turn 1".to_owned(),
                    }],
                )],
                Vec::new(),
            ),
            tx1,
        )
        .await
        .unwrap();

    // Build 26-message multi-turn history where message index 1 carries the signed thinking block!
    let mut long_msgs = vec![
        msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Turn 1".to_owned(),
            }],
        ),
        msg(2, Some(1), 1, MessageRole::Assistant, r1.assistant_content),
    ];
    let mut eid = 3u64;
    for turn in 2..=14u64 {
        long_msgs.push(msg(
            eid,
            Some(eid - 1),
            turn,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: format!("Question {turn}"),
            }],
        ));
        eid += 1;
        long_msgs.push(msg(
            eid,
            Some(eid - 1),
            turn,
            MessageRole::Assistant,
            vec![ContentBlock::Text {
                text: format!("Answer {turn}"),
            }],
        ));
        eid += 1;
    }

    let mut long_plan = base_plan(15, long_msgs, Vec::new());
    long_plan.replay_attachments = r1.replay_attachments;

    let encoded = encode_messages_request_with_options(
        provider.config(),
        &long_plan,
        &EncodeOptions::new().with_replay_store(provider.replay_store().as_ref()),
    )
    .unwrap();
    let body = encoded.body().unwrap();

    // 1 system block + 28 message blocks + 1 non-cacheable thinking block = 30 total blocks,
    // while only 29 blocks are cacheable (thinking at flat index 2 is skipped)!
    assert_eq!(encoded.cache_plan.total_provider_blocks, 30);
    assert_eq!(encoded.cache_plan.cacheable_block_positions.len(), 29);
    assert!(!encoded.cache_plan.cacheable_block_positions.contains(&2));
    assert!(encoded.cache_plan.lookback_bridge_placed);
    let (bp_count, _) = count_all_cache_breakpoints(&body);
    assert!(bp_count <= MAX_CACHE_BREAKPOINTS);

    // SSE error event handling
    let (tx2, _rx2) = mpsc::channel(16);
    let err_sse_res = provider
        .stream_turn_typed(
            base_plan(
                16,
                vec![msg(
                    1,
                    None,
                    16,
                    MessageRole::User,
                    vec![ContentBlock::Text {
                        text: "hi".to_owned(),
                    }],
                )],
                Vec::new(),
            ),
            tx2,
        )
        .await
        .expect_err("SSE error event must return ProviderResponseFailed");
    assert!(matches!(
        err_sse_res,
        AnthropicError::ProviderResponseFailed {
            code: Some(ref code),
            ..
        } if code == "overloaded_error"
    ));

    // HTTP 429 handling
    let (tx3, _rx3) = mpsc::channel(16);
    let err_http_res = provider
        .stream_turn_typed(
            base_plan(
                17,
                vec![msg(
                    1,
                    None,
                    17,
                    MessageRole::User,
                    vec![ContentBlock::Text {
                        text: "hi".to_owned(),
                    }],
                )],
                Vec::new(),
            ),
            tx3,
        )
        .await
        .expect_err("HTTP 429 must return HttpStatus");
    assert!(matches!(
        err_http_res,
        AnthropicError::HttpStatus {
            status: 429,
            provider_code: Some(ref code),
            ..
        } if code == "rate_limit_error"
    ));
}

// ============================================================================
// TEST 9: HTTP Error-Body Credential Scrubbing & Bounded Lazy SSE Parsing
// ============================================================================

#[tokio::test]
async fn test_9_error_body_scrubbing_and_sse_line_body_bounds() {
    let plan = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Ping".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let in_band_plan = plan.clone();

    // 9A: JSON HTTP 401 echoing `sk-ant-...` and `x-api-key: ...`
    let http_401_json = Ok(HttpBrokerResponse {
        status: 401,
        headers: BTreeMap::new(),
        body: br#"{"type":"error","error":{"type":"authentication_error","message":"Invalid x-api-key: sk-ant-api03-supersecret999999. Also rejected Bearer oauth_tok_abc123 and sk-legacy-secret42."}}"#
            .to_vec(),
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    });

    // 9B: Raw non-JSON HTTP 502 error body leaking `x-api-key: raw_key_777` and `Bearer jwt.part.sig`
    let http_502_raw = Ok(HttpBrokerResponse {
        status: 502,
        headers: BTreeMap::new(),
        body: b"Proxy upstream error for x-api-key: raw_key_777 with Authorization: Bearer jwt.part.sig777 on sk-ant-rawkey888".to_vec(),
        final_url: DEFAULT_ANTHROPIC_MESSAGES_ENDPOINT.to_owned(),
        redirect_count: 0,
    });

    let broker = Arc::new(MockHttpBroker::new(vec![http_401_json, http_502_raw]));
    let provider = AnthropicMessagesProvider::new(
        default_config().with_retry_policy(RetryPolicy::no_retry()),
        broker,
    )
    .unwrap();

    let (tx1, _rx1) = mpsc::channel(8);
    let err1 = provider
        .stream_turn_typed(plan.clone(), tx1)
        .await
        .expect_err("HTTP 401 must fail");
    match err1 {
        AnthropicError::HttpStatus {
            status,
            provider_code,
            body_excerpt,
            ..
        } => {
            assert_eq!(status, 401);
            assert_eq!(provider_code.as_deref(), Some("authentication_error"));
            assert!(!body_excerpt.contains("sk-ant-api03"));
            assert!(!body_excerpt.contains("supersecret999999"));
            assert!(!body_excerpt.contains("oauth_tok_abc123"));
            assert!(!body_excerpt.contains("sk-legacy-secret42"));
            assert!(body_excerpt.contains("x-api-key: [REDACTED]."));
            assert!(body_excerpt.contains("Bearer [REDACTED]"));
        }
        other => panic!("expected HttpStatus, got {other:?}"),
    }

    let (tx2, _rx2) = mpsc::channel(8);
    let err2 = provider
        .stream_turn_typed(plan, tx2)
        .await
        .expect_err("HTTP 502 must fail");
    match err2 {
        AnthropicError::HttpStatus {
            status,
            body_excerpt,
            ..
        } => {
            assert_eq!(status, 502);
            assert!(!body_excerpt.contains("raw_key_777"));
            assert!(!body_excerpt.contains("sig777"));
            assert!(!body_excerpt.contains("sk-ant-rawkey888"));
            assert!(body_excerpt.contains("x-api-key: [REDACTED]"));
            assert!(body_excerpt.contains("Bearer [REDACTED]"));
        }
        other => panic!("expected HttpStatus, got {other:?}"),
    }

    // 9C: Oversize SSE line (> MAX_SSE_LINE_BYTES) and oversize SSE body (> MAX_SSE_BODY_BYTES)
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"anth-bounds"),
        compatibility_key: default_config().compatibility_key(),
        now_unix_ms: 1_700_000_000_000,
    };
    let alloc = LogicalCallIdAllocator::default();

    // In-band error.
    let event = json!({ "type": "error", "error": {
        "type": format!("sk-in-type {}", "c ".repeat(200)),
        "message": format!("bad sk-in-message {}", "m ".repeat(600))
    }});
    let error_sse = format!("event: error\ndata: {event}\n\n");
    let broker = Arc::new(MockHttpBroker::new(vec![Ok(sse_ok(&error_sse))]));
    let provider = AnthropicMessagesProvider::new(default_config(), broker).unwrap();
    let (tx3, _rx3) = mpsc::channel(8);
    match provider
        .stream_turn_typed(in_band_plan, tx3)
        .await
        .expect_err("an in-band error must fail")
    {
        AnthropicError::ProviderResponseFailed { code, message } => {
            let code = code.unwrap();
            assert!(code.starts_with("[REDACTED] c"), "{code}");
            assert!(code.len() <= 131, "{}", code.len());
            assert!(message.starts_with("bad [REDACTED] m"), "{message}");
            assert!(message.len() <= 515, "{}", message.len());
        }
        other => panic!("expected ProviderResponseFailed, got {other:?}"),
    }

    let mut oversize_line = String::with_capacity(MAX_SSE_LINE_BYTES + 32);
    oversize_line.push_str("data: ");
    oversize_line.extend(std::iter::repeat_n('z', MAX_SSE_LINE_BYTES + 1));
    oversize_line.push_str("\n\n");
    let (tx3, _rx3) = mpsc::channel(8);
    let err_line = parse_messages_stream(oversize_line.as_bytes(), &ctx, &alloc, None, &tx3)
        .await
        .expect_err("oversize Anthropic SSE line must be rejected");
    assert!(matches!(
        err_line,
        AnthropicError::MalformedResponse(ref message) if message.contains("frame data length")
    ));

    let oversize_body = vec![b':'; MAX_SSE_BODY_BYTES + 1];
    let (tx4, _rx4) = mpsc::channel(8);
    let err_body = parse_messages_stream(&oversize_body, &ctx, &alloc, None, &tx4)
        .await
        .expect_err("oversize Anthropic SSE body must be rejected");
    assert!(matches!(
        err_body,
        AnthropicError::MalformedResponse(ref message) if message.contains("body length")
    ));

    // 9D: Mixed CRLF/LF/CR SSE stream parses cleanly without allocating `.replace()` copies.
    let mixed_eol_sse = concat!(
        "event: message_start\r\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_eol\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}}\r\n\r\n",
        "event: content_block_start\r",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\r\r",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Lazy OK\"}}\n\n",
        "event: message_delta\r\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\r\n\r\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n"
    );
    let (tx5, _rx5) = mpsc::channel(16);
    let res = parse_messages_stream(mixed_eol_sse.as_bytes(), &ctx, &alloc, None, &tx5)
        .await
        .expect("mixed EOL Anthropic SSE must succeed");
    assert_eq!(res.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        res.assistant_content,
        vec![ContentBlock::Text {
            text: "Lazy OK".to_owned(),
        }]
    );
}

// ============================================================================
// Replies in a Tool Loop & Streamed Responses
// ============================================================================

type Chunk = Result<Vec<u8>, SdkError>;

/// Broker that returns one response as a stream. A buffered request fails.
struct StreamingBroker {
    response: Mutex<Option<HttpBrokerStreamResponse>>,
}

#[async_trait]
impl HttpCredentialBroker for StreamingBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("the provider must stream".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        _req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        Ok(self.response.lock().unwrap().take().unwrap())
    }
}

/// Provider whose next response has `chunks`. The response stays open while the sender lives.
fn streaming_provider(
    status: u16,
    content_type: Option<&str>,
    chunks: Vec<Chunk>,
) -> (AnthropicMessagesProvider, mpsc::Sender<Chunk>) {
    let (sender, receiver) = mpsc::channel(chunks.len() + 1);
    for chunk in chunks {
        sender.try_send(chunk).unwrap();
    }
    let response = HttpBrokerStreamResponse {
        status,
        headers: content_type
            .map(|value| ("content-type".to_owned(), value.to_owned()))
            .into_iter()
            .collect(),
        final_url: "https://provider.example".to_owned(),
        redirect_count: 0,
        chunks: receiver,
    };
    let broker = StreamingBroker {
        response: Mutex::new(Some(response)),
    };
    let provider = AnthropicMessagesProvider::new(
        default_config().with_retry_policy(RetryPolicy::no_retry()),
        Arc::new(broker),
    )
    .unwrap()
    .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)));
    (provider, sender)
}

fn first_plan() -> ProviderRequestPlan {
    base_plan(1, vec![first_message()], vec![sample_tool("read_file")])
}

fn first_message() -> CanonicalMessage {
    msg(
        1,
        None,
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Read a.rs".to_owned(),
        }],
    )
}

async fn run_chunks(
    status: u16,
    content_type: Option<&str>,
    chunks: Vec<Chunk>,
) -> (
    Result<ProviderTurnResult, AnthropicError>,
    Vec<ProviderEvent>,
) {
    let (provider, sender) = streaming_provider(status, content_type, chunks);
    drop(sender);
    let (tx, rx) = mpsc::channel(32);
    let result = provider.stream_turn_typed(first_plan(), tx).await;
    let mut events = drain_events(rx).await;
    for event in &mut events {
        // The time differs between runs.
        if let ProviderEvent::RequestAcknowledged {
            acknowledged_at_unix_ms,
            ..
        } = event
        {
            *acknowledged_at_unix_ms = 0;
        }
    }
    (result, events)
}

fn split_chunks(body: &str, split: usize) -> Vec<Chunk> {
    let (head, tail) = body.as_bytes().split_at(split);
    vec![Ok(head.to_vec()), Ok(tail.to_vec())]
}

fn sse_body(frames: &[Value]) -> String {
    let frames: Vec<String> = frames
        .iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .collect();
    frames.concat()
}

/// Reply with signed thinking and one `read_file` call.
fn signed_tool_reply(step: u64) -> String {
    sse_body(&[
        json!({ "type": "message_start", "message": { "id": format!("msg_{step}") } }),
        json!({ "type": "content_block_start", "index": 0, "content_block": {
            "type": "thinking", "thinking": ""
        }}),
        json!({ "type": "content_block_delta", "index": 0, "delta": {
            "type": "thinking_delta", "thinking": format!("Step {step} 東🦀")
        }}),
        json!({ "type": "content_block_delta", "index": 0, "delta": {
            "type": "signature_delta", "signature": format!("sig_{step}")
        }}),
        json!({ "type": "content_block_start", "index": 1, "content_block": {
            "type": "tool_use", "id": format!("toolu_{step}"), "name": "read_file", "input": {}
        }}),
        json!({ "type": "content_block_delta", "index": 1, "delta": {
            "type": "input_json_delta", "partial_json": "{\"path\":\"a.rs\"}"
        }}),
        json!({ "type": "content_block_stop", "index": 1 }),
        json!({ "type": "message_delta", "delta": { "stop_reason": "tool_use" }, "usage": {
            "input_tokens": 3, "output_tokens": 2
        }}),
        json!({ "type": "message_stop" }),
    ])
}

fn reply_signatures(step: u64) -> Vec<String> {
    vec![format!("sig_{step}")]
}

/// Signatures of the thinking blocks in each assistant message of a request.
fn signatures_by_reply(body: &Value) -> Vec<Vec<String>> {
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "assistant")
        .map(|message| {
            message["content"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|block| block["signature"].as_str().map(ToOwned::to_owned))
                .collect()
        })
        .collect()
}

/// Messages of a tool loop with `steps` provider steps, and the attachments of the replies.
async fn run_tool_loop(
    steps: u64,
) -> (
    Vec<HttpBrokerRequest>,
    Vec<CanonicalMessage>,
    Vec<ReplayAttachment>,
    Arc<InMemoryReplayPayloadStore>,
) {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let broker = Arc::new(MockHttpBroker::new(
        (1..=steps)
            .map(|step| Ok(sse_ok(&signed_tool_reply(step))))
            .collect(),
    ));
    let provider = AnthropicMessagesProvider::new(default_config(), broker.clone())
        .unwrap()
        .with_replay_store(store.clone());

    let mut messages = vec![first_message()];
    let mut attachments = Vec::new();
    for step in 1..=steps {
        // The runtime gives each provider step its own turn ID.
        let mut plan = base_plan(step, messages.clone(), vec![sample_tool("read_file")]);
        plan.replay_attachments.clone_from(&attachments);
        let (tx, _rx) = mpsc::channel(32);
        let reply = provider.stream_turn(plan, tx).await.unwrap();
        attachments.extend(reply.replay_attachments);

        let call = reply.tool_calls[0].clone();
        messages.push(msg(
            2 * step,
            Some(2 * step - 1),
            step,
            MessageRole::Assistant,
            reply.assistant_content,
        ));
        messages.push(msg(
            2 * step + 1,
            Some(2 * step),
            step,
            MessageRole::Tool,
            vec![ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: call.logical_call_id,
                provider_call_id: call.provider_call_id,
                provider_item_id: None,
                tool_name: call.tool_name,
                outcome: ToolOutcome::Completed {
                    output: ToolOutput::text("fn main() {}"),
                },
            })],
        ));
    }
    (broker.captured(), messages, attachments, store)
}

#[tokio::test]
async fn signed_blocks_stay_with_their_reply_in_a_tool_loop() {
    let (requests, ..) = run_tool_loop(4).await;
    assert_eq!(requests.len(), 4);
    for (replies, request) in (0u64..).zip(&requests) {
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        let expected: Vec<Vec<String>> = (1..=replies).map(reply_signatures).collect();
        assert_eq!(
            signatures_by_reply(&body),
            expected,
            "after {replies} replies"
        );
    }
}

#[tokio::test]
async fn a_signed_block_never_moves_to_another_reply() {
    let (_, messages, attachments, store) = run_tool_loop(1).await;
    for (turn, parent, expected) in [
        // The turn ID is enough.
        (1, None, reply_signatures(1)),
        // Without it, the reply is the child of the last covered entry.
        (50, Some(1), reply_signatures(1)),
        // A compaction dropped the reply, and a later one now follows the covered entry.
        (50, Some(3), Vec::new()),
    ] {
        let mut reply = messages[1].clone();
        reply.turn_id = TurnId::new(turn);
        reply.parent_entry_id = parent;
        let mut plan = base_plan(
            60,
            vec![first_message(), reply],
            vec![sample_tool("read_file")],
        );
        plan.replay_attachments.clone_from(&attachments);
        let encoded = encode_messages_request_with_options(
            &default_config(),
            &plan,
            &EncodeOptions::new().with_replay_store(store.as_ref()),
        )
        .unwrap();
        assert_eq!(
            signatures_by_reply(&encoded.body().unwrap()),
            [expected],
            "turn {turn}, parent {parent:?}"
        );
    }
}

#[tokio::test]
async fn signed_blocks_are_only_replayed_to_their_account_and_model_family() {
    let (_, messages, attachments, store) = run_tool_loop(1).await;
    let mut other_account = default_config();
    other_account.account_affinity = ProviderAccountAffinity::new("another account").unwrap();
    for (config, model, is_replayed) in [
        (default_config(), "claude-sonnet-4-5", true),
        (default_config(), "claude-sonnet-4-5-20250929", true),
        (default_config(), "claude-opus-4-5", false),
        (other_account, "claude-sonnet-4-5", false),
    ] {
        let mut plan = base_plan(2, messages.clone(), vec![sample_tool("read_file")]);
        model.clone_into(&mut plan.model);
        plan.replay_attachments.clone_from(&attachments);
        let encoded = encode_messages_request_with_options(
            &config,
            &plan,
            &EncodeOptions::new().with_replay_store(store.as_ref()),
        )
        .unwrap();
        let expected = if is_replayed {
            reply_signatures(1)
        } else {
            Vec::new()
        };
        assert_eq!(
            signatures_by_reply(&encoded.body().unwrap()),
            [expected],
            "{model}"
        );
    }
}

#[tokio::test]
async fn a_reply_does_not_depend_on_where_the_stream_is_split() {
    let body = signed_tool_reply(1);
    let sse = Some("text/event-stream");
    let (whole, whole_events) = run_chunks(200, sse, vec![Ok(body.clone().into_bytes())]).await;
    let whole = whole.unwrap();
    assert_eq!(
        whole.tool_calls[0].arguments_json,
        json!({ "path": "a.rs" })
    );
    assert!(whole.assistant_content.contains(&ContentBlock::Reasoning {
        text: "Step 1 東🦀".to_owned(),
        signature: Some(reply_signatures(1)[0].clone()),
    }));

    for content_type in [sse, None] {
        for split in 0..=body.len() {
            let (result, events) = run_chunks(200, content_type, split_chunks(&body, split)).await;
            assert_eq!(result.unwrap(), whole, "split at {split}, {content_type:?}");
            assert_eq!(events, whole_events, "split at {split}, {content_type:?}");
        }
    }
}

#[tokio::test]
async fn json_and_error_bodies_are_read_to_the_end() {
    let json_body = json!({
        "id": "msg_1",
        "type": "message",
        "content": [{ "type": "text", "text": "Done 東🦀" }],
        "stop_reason": "end_turn"
    })
    .to_string();
    for content_type in [Some("application/json"), None] {
        for split in 0..=json_body.len() {
            let (result, _) = run_chunks(200, content_type, split_chunks(&json_body, split)).await;
            assert_eq!(
                result.unwrap().assistant_content,
                [ContentBlock::Text {
                    text: "Done 東🦀".to_owned()
                }],
                "split at {split}, {content_type:?}"
            );
        }
    }

    let error_body =
        json!({ "error": { "type": "overloaded_error", "message": "Try again" } }).to_string();
    for split in 0..=error_body.len() {
        // The content type does not matter for an error.
        let chunks = split_chunks(&error_body, split);
        let (result, events) = run_chunks(503, Some("text/event-stream"), chunks).await;
        assert_eq!(
            result,
            Err(AnthropicError::HttpStatus {
                status: 503,
                provider_code: Some("overloaded_error".to_owned()),
                body_excerpt: "Try again".to_owned(),
                retryable: true,
                retry_after: None,
            }),
            "split at {split}"
        );
        assert_eq!(events, []);
    }
}

#[tokio::test]
async fn events_arrive_before_the_response_ends() {
    let body = signed_tool_reply(1);
    let (head, tail) = body.split_at(body.find("signature").unwrap());
    let open_turn = || {
        let chunks = vec![Ok(head.as_bytes().to_vec())];
        let (provider, sender) = streaming_provider(200, Some("text/event-stream"), chunks);
        let (tx, rx) = mpsc::channel(32);
        let turn = tokio::spawn(async move { provider.stream_turn(first_plan(), tx).await });
        (turn, sender, rx)
    };

    // The first events are there while the rest of the response is still missing.
    let (turn, sender, mut events) = open_turn();
    assert!(matches!(
        events.recv().await,
        Some(ProviderEvent::RequestAcknowledged { .. })
    ));
    assert_eq!(
        events.recv().await,
        Some(ProviderEvent::ReasoningDelta {
            delta: "Step 1 東🦀".to_owned()
        })
    );
    sender.send(Ok(tail.as_bytes().to_vec())).await.unwrap();
    // The message is complete, so the turn does not wait for the end of the response.
    let result = turn.await.unwrap().unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::ToolCalls);

    // A cancelled turn stops the transfer.
    let (turn, sender, mut events) = open_turn();
    assert!(events.recv().await.is_some());
    turn.abort();
    sender.closed().await;

    // A turn whose events nobody reads stops too.
    let (turn, sender, events) = open_turn();
    drop(events);
    sender.closed().await;
    assert!(matches!(turn.await.unwrap(), Err(SdkError::Cancelled(_))));
}

#[tokio::test]
async fn a_broken_or_oversized_stream_fails_after_its_first_events() {
    let body = signed_tool_reply(1);
    let (head, _) = body.split_at(body.find("signature").unwrap());
    let reset = SdkError::Internal("connection reset".to_owned());
    let chunks = vec![Ok(head.as_bytes().to_vec()), Err(reset.clone())];
    let (result, events) = run_chunks(200, Some("text/event-stream"), chunks).await;
    assert_eq!(result, Err(AnthropicError::Broker(reset)));
    assert!(events.contains(&ProviderEvent::ReasoningDelta {
        delta: "Step 1 東🦀".to_owned()
    }));

    let part = vec![b'z'; MAX_SSE_BODY_BYTES / 2];
    let chunks = vec![Ok(b"data: ".to_vec()), Ok(part.clone()), Ok(part)];
    let (result, _) = run_chunks(200, Some("text/event-stream"), chunks).await;
    assert!(matches!(
        result,
        Err(AnthropicError::Broker(SdkError::Internal(_)))
    ));

    let part = vec![b'z'; MAX_SSE_LINE_BYTES / 2 + 1];
    let chunks = vec![
        Ok(b"data: ".to_vec()),
        Ok(part.clone()),
        Ok(part),
        Ok(b"\n\n".to_vec()),
    ];
    let (result, _) = run_chunks(200, Some("text/event-stream"), chunks).await;
    assert!(matches!(
        result,
        Err(AnthropicError::MalformedResponse(ref message)) if message.contains("frame data length")
    ));
}

#[tokio::test]
async fn calls_without_a_native_id_are_replayed_with_a_derived_one() {
    let (_, mut messages, ..) = run_tool_loop(2).await;
    // The first call came from a provider without call IDs.
    for message in &mut messages[1..3] {
        for block in &mut message.content {
            match block {
                ContentBlock::ToolCall(call) => call.provider_call_id = None,
                ContentBlock::ToolResult(result) => result.provider_call_id = None,
                _ => {}
            }
        }
    }
    let plan = base_plan(3, messages, Vec::new());
    let encode = |plan: &ProviderRequestPlan| {
        encode_messages_request_with_options(&default_config(), plan, &EncodeOptions::new())
    };

    let body = encode(&plan).unwrap().body().unwrap();
    let blocks: Vec<&Value> = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|message| message["content"].as_array().unwrap())
        .collect();
    let ids = |field: &'static str| -> Vec<&str> {
        blocks
            .iter()
            .filter_map(|block| block[field].as_str())
            .collect()
    };
    assert_eq!(ids("id"), ["oms_call_1", "toolu_2"]);
    assert_eq!(ids("tool_use_id"), ["oms_call_1", "toolu_2"]);

    // A native ID that is equal to the derived one would make the pair ambiguous.
    let mut conflicting = plan;
    for block in &mut conflicting.messages[3].content {
        if let ContentBlock::ToolCall(call) = block {
            call.provider_call_id = Some(ProviderCallId::new("oms_call_1").unwrap());
        }
    }
    assert!(matches!(
        encode(&conflicting),
        Err(AnthropicError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateToolUseId,
            ..
        })
    ));
}

/// Content blocks of each assistant message of a request, without cache breakpoints.
fn replies(body: &Value) -> Vec<Vec<Value>> {
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "assistant")
        .map(|message| {
            let mut blocks = message["content"].as_array().unwrap().clone();
            for block in &mut blocks {
                block.as_object_mut().unwrap().remove("cache_control");
            }
            blocks
        })
        .collect()
}

fn json_reply(content: &[Value]) -> HttpBrokerResponse {
    json_ok_raw(
        &json!({ "id": "msg_1", "content": content, "stop_reason": "tool_use" }).to_string(),
    )
}

fn thinking_block(signature: &str) -> Value {
    json!({ "type": "thinking", "thinking": "", "signature": signature })
}

/// Reply to [`first_plan`] with `content`, and the request that replays it as `history`.
async fn replay_reply(
    content: &[Value],
    change: impl FnOnce(&mut Vec<ContentBlock>),
) -> Vec<Value> {
    let broker = Arc::new(MockHttpBroker::new(vec![Ok(json_reply(content))]));
    let provider = AnthropicMessagesProvider::new(default_config(), broker).unwrap();
    let (tx, _rx) = mpsc::channel(32);
    let mut reply = provider.stream_turn(first_plan(), tx).await.unwrap();
    change(&mut reply.assistant_content);
    let assistant = msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        reply.assistant_content,
    );
    let mut plan = base_plan(
        2,
        vec![first_message(), assistant],
        vec![sample_tool("read_file")],
    );
    plan.replay_attachments = reply.replay_attachments;
    let encoded = encode_messages_request_with_options(
        provider.config(),
        &plan,
        &EncodeOptions::new().with_replay_store(provider.replay_store().as_ref()),
    )
    .unwrap();
    replies(&encoded.body().unwrap()).remove(0)
}

#[tokio::test]
async fn a_reply_is_sent_back_in_its_original_order() {
    let call = |id: &str| json!({ "type": "tool_use", "id": id, "name": "read_file", "input": {} });
    let content = [
        thinking_block("sig_a"),
        call("toolu_1"),
        json!({ "type": "redacted_thinking", "data": "opaque" }),
        json!({ "type": "text", "text": "And now the second file." }),
        thinking_block("sig_b"),
        call("toolu_2"),
    ];
    assert_eq!(replay_reply(&content, |_| {}).await, content);
}

#[tokio::test]
async fn thinking_after_a_changed_block_of_the_same_reply_is_left_out() {
    let content = [
        thinking_block("sig_a"),
        json!({ "type": "text", "text": "The key is hunter2." }),
        thinking_block("sig_b"),
        json!({ "type": "text", "text": "Done." }),
    ];
    let replayed = replay_reply(&content, |blocks| {
        for block in blocks {
            if let ContentBlock::Text { text } = block {
                *text = text.replace("hunter2", "[REDACTED]");
            }
        }
    })
    .await;
    assert_eq!(
        replayed,
        [
            thinking_block("sig_a"),
            json!({ "type": "text", "text": "The key is [REDACTED]." }),
            json!({ "type": "text", "text": "Done." }),
        ]
    );
}

#[tokio::test]
async fn signed_blocks_are_left_out_from_the_first_change_before_them() {
    let (_, messages, attachments, store) = run_tool_loop(3).await;
    let tools = vec![sample_tool("read_file")];
    let encode = |config: &AnthropicMessagesConfig,
                  messages: &[CanonicalMessage],
                  tools: &[ToolDescriptor],
                  attachments: &[ReplayAttachment]| {
        let mut plan = base_plan(9, messages.to_vec(), tools.to_vec());
        plan.replay_attachments = attachments.to_vec();
        let options = EncodeOptions::new().with_replay_store(store.as_ref());
        let body = encode_messages_request_with_options(config, &plan, &options)
            .unwrap()
            .body()
            .unwrap();
        signatures_by_reply(&body).concat()
    };
    let config = default_config();
    let changed = |index: usize| {
        let mut messages = messages.clone();
        if let Some(ContentBlock::ToolResult(result)) = messages[index].content.first_mut() {
            result.outcome = ToolOutcome::Completed {
                output: ToolOutput::text("[shortened]"),
            };
        } else {
            messages[index].content = vec![ContentBlock::Text {
                text: "Read b.rs".to_owned(),
            }];
        }
        messages
    };

    let all = ["sig_1", "sig_2", "sig_3"];
    assert_eq!(encode(&config, &messages, &tools, &attachments), all);
    // Entries 1, 3 and 5 are the prompt and the results of the first two steps.
    for (index, expected) in [(0, &all[..0]), (2, &all[..1]), (4, &all[..2])] {
        let changed = changed(index);
        assert_eq!(encode(&config, &changed, &tools, &attachments), expected);
    }
    let more_tools = [tools.clone(), vec![sample_tool("list_dir")]].concat();
    assert_eq!(
        encode(&config, &messages, &more_tools, &attachments),
        all[..0]
    );
    let other_system = default_config().with_system_override("Another system prompt.");
    assert_eq!(
        encode(&other_system, &messages, &tools, &attachments),
        all[..0]
    );
    let mut old = attachments.clone();
    for attachment in &mut old {
        attachment.base_projection_digest = ContentDigest::sha256_of(b"digest of another scheme");
    }
    assert_eq!(encode(&config, &messages, &tools, &old), all[..0]);

    // A reply to the changed history is valid with it, and keeps its thinking.
    let broker = Arc::new(MockHttpBroker::new(vec![Ok(sse_ok(&signed_tool_reply(4)))]));
    let provider = AnthropicMessagesProvider::new(default_config(), broker)
        .unwrap()
        .with_initial_logical_call_id(LogicalCallId::new(4))
        .with_replay_store(store.clone());
    let mut messages = changed(2);
    let mut plan = base_plan(4, messages.clone(), tools.clone());
    plan.replay_attachments.clone_from(&attachments);
    let (tx, _rx) = mpsc::channel(32);
    let reply = provider.stream_turn(plan, tx).await.unwrap();
    messages.push(msg(
        8,
        Some(7),
        4,
        MessageRole::Assistant,
        reply.assistant_content,
    ));
    let attachments = [attachments, reply.replay_attachments].concat();
    assert_eq!(
        encode(&config, &messages, &tools, &attachments),
        ["sig_1", "sig_4"]
    );
}

#[tokio::test]
async fn turn_local_recall_goes_next_to_the_last_user_message() {
    let (_, mut messages, attachments, store) = run_tool_loop(1).await;
    messages.push(msg(
        4,
        Some(3),
        2,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "And b.rs?".to_owned(),
        }],
    ));
    let mut resolver = InMemoryContributionResolver::new();
    let mut plan = base_plan(2, messages, vec![sample_tool("read_file")]);
    plan.replay_attachments = attachments;
    for (id, placement) in [
        ("tail", PromptRegion::VolatileTail),
        ("recall", PromptRegion::TurnLocalRecall),
    ] {
        let content_ref = BlobRef::new(format!("blob:{id}")).unwrap();
        resolver.insert(content_ref.clone(), id);
        plan.rendered_contributions.push(InjectionReceipt {
            injection_id: id.to_owned(),
            module_digest: ArtifactDigest::sha256_of(b"module"),
            config_digest: ContentDigest::sha256_of(b"config"),
            renderer_version: semver::Version::new(1, 0, 0),
            placement,
            ordering_key: "a".to_owned(),
            rendered_content_ref: content_ref,
            rendered_content_digest: ContentDigest::sha256_of(id.as_bytes()),
            visibility_scope: ExecutionContextScope::UserGlobal,
            delivery_state: DeliveryState::Submitted,
            delivered_at_unix_ms: None,
        });
    }
    let encoded = encode_messages_request_with_options(
        &default_config(),
        &plan,
        &EncodeOptions::new()
            .with_replay_store(store.as_ref())
            .with_contribution_resolver(&resolver),
    )
    .unwrap();
    let body = encoded.body().unwrap();

    // The older history is unchanged, so its signed block is still valid.
    assert_eq!(signatures_by_reply(&body), [["sig_1"]]);
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages[0]["content"].as_array().unwrap().len(), 1);
    let last: Vec<Option<&str>> = messages[2]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|block| block["text"].as_str())
        .collect();
    assert_eq!(
        last,
        [None, Some("recall"), Some("tail"), Some("And b.rs?")]
    );
}

#[test]
fn the_thinking_type_depends_on_the_model() {
    let adaptive = |effort: &str| {
        (
            json!({ "type": "adaptive", "display": "summarized" }),
            json!({ "effort": effort }),
        )
    };
    let budget = |tokens: u32| {
        (
            json!({ "type": "enabled", "budget_tokens": tokens }),
            Value::Null,
        )
    };
    for (model, effort, (thinking, output_config)) in [
        ("claude-opus-5-6", "high", adaptive("high")),
        ("claude-haiku-5-5", "minimal", adaptive("low")),
        ("claude-fable-5-2", "max", adaptive("max")),
        ("claude-opus-4-7", "xhigh", adaptive("xhigh")),
        ("claude-sonnet-4-6", "xhigh", adaptive("high")),
        ("anthropic/claude-opus-4.6", "max", adaptive("max")),
        ("claude-opus-4-5-20251101", "high", budget(8_192)),
        ("claude-sonnet-4-20250514", "medium", budget(4_096)),
        ("claude-haiku-4-5", "low", budget(2_048)),
        ("another-model", "low", budget(2_048)),
        (
            "claude-3-5-haiku-20241022",
            "high",
            (Value::Null, Value::Null),
        ),
        ("claude-opus-5-6", "off", (Value::Null, Value::Null)),
    ] {
        let mut config = default_config();
        config.thinking = None;
        model.clone_into(&mut config.model);
        let config = config.with_thinking_effort(effort);
        let mut plan = first_plan();
        plan.model.clear();
        let body = encode_messages_request_with_options(&config, &plan, &EncodeOptions::new())
            .unwrap()
            .body()
            .unwrap();
        assert_eq!(body["thinking"], thinking, "{model} {effort}");
        assert_eq!(body["output_config"], output_config, "{model} {effort}");
        let budget = thinking["budget_tokens"].as_u64().unwrap_or(0);
        assert!(body["max_tokens"].as_u64().unwrap() > budget, "{model}");
    }
}

#[tokio::test]
async fn a_cut_off_reply_is_an_error_and_its_calls_never_run() {
    let body = signed_tool_reply(1);
    let without = |frame_type: &str| {
        let marker = format!("\"type\":\"{frame_type}\"");
        let frames: Vec<&str> = body
            .split_inclusive("\n\n")
            .filter(|frame| !frame.contains(&marker))
            .collect();
        frames.concat()
    };
    // The arguments end at the output limit, before the first piece of them.
    let no_arguments = without("input_json_delta").replace(
        "\"stop_reason\":\"tool_use\"",
        "\"stop_reason\":\"max_tokens\"",
    );
    assert!(no_arguments.contains("max_tokens"));
    let done_before_stop = format!("{}data: [DONE]\n\n", without("message_stop"));
    for (cut_off, expected) in [
        (without("message_stop"), "before `message_stop`"),
        (done_before_stop, "required `message_stop`"),
        (without("content_block_stop"), "inside the arguments"),
        (no_arguments, "inside the arguments"),
    ] {
        let (result, events) = run_chunks(
            200,
            Some("text/event-stream"),
            vec![Ok(cut_off.into_bytes())],
        )
        .await;
        let error = result.unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
        assert!(!events.iter().any(|event| matches!(
            event,
            ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
        )));
    }
}

#[tokio::test]
async fn repeated_ids_of_old_ollama_sessions_become_unique() {
    let (_, mut messages, ..) = run_tool_loop(2).await;
    for message in &mut messages {
        for block in &mut message.content {
            let call_id = match block {
                ContentBlock::ToolCall(call) => &mut call.provider_call_id,
                ContentBlock::ToolResult(result) => &mut result.provider_call_id,
                _ => continue,
            };
            *call_id = Some(ProviderCallId::new("ollama-call-0").unwrap());
        }
    }
    let plan = base_plan(3, messages, Vec::new());
    let body =
        encode_messages_request_with_options(&default_config(), &plan, &EncodeOptions::new())
            .unwrap()
            .body()
            .unwrap();
    let blocks: Vec<&Value> = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|message| message["content"].as_array().unwrap())
        .collect();
    for field in ["id", "tool_use_id"] {
        let ids: Vec<&str> = blocks
            .iter()
            .filter_map(|block| block[field].as_str())
            .collect();
        assert_eq!(ids, ["oms_call_1", "oms_call_2"]);
    }
}

async fn run_json(content: &Value, stop_reason: &str, usage: &Value) -> ProviderTurnResult {
    let body = json!({
        "id": "msg_1", "type": "message", "role": "assistant",
        "content": content, "stop_reason": stop_reason, "usage": usage
    });
    let chunks = vec![Ok(body.to_string().into_bytes())];
    run_chunks(200, Some("application/json"), chunks)
        .await
        .0
        .unwrap()
}

#[tokio::test]
async fn iterations_without_a_compaction_do_not_hide_the_token_counts() {
    let content = json!([{ "type": "text", "text": "Done." }]);
    for iterations in [
        Value::Null,
        json!([]),
        json!([{ "type": "message", "input_tokens": 40, "output_tokens": 7 }]),
    ] {
        let usage = json!({
            "input_tokens": 40, "output_tokens": 7, "cache_read_input_tokens": 100,
            "iterations": iterations
        });
        let counted = run_json(&content, "end_turn", &usage).await.usage;
        assert_eq!(counted.input_tokens, 140, "{usage}");
        assert_eq!(counted.cached_input_tokens, 100, "{usage}");
        assert_eq!(counted.output_tokens, 7, "{usage}");
    }
}

#[tokio::test]
async fn compaction_iterations_sum_reasoning_and_cache_usage() {
    let content = json!([{ "type": "text", "text": "Done." }]);
    let usage = json!({
        "input_tokens": 1,
        "output_tokens": 1,
        "output_tokens_details": { "thinking_tokens": 999 },
        "iterations": [
            {
                "type": "compaction",
                "input_tokens": 10,
                "output_tokens": 4,
                "cache_read_input_tokens": 3,
                "cache_creation_input_tokens": 2,
                "output_tokens_details": { "thinking_tokens": 1 }
            },
            {
                "type": "message",
                "input_tokens": 20,
                "output_tokens": 8,
                "cache_read_input_tokens": 5,
                "output_tokens_details": { "reasoning_tokens": 6 }
            }
        ]
    });
    let counted = run_json(&content, "end_turn", &usage).await.usage;
    assert_eq!(counted.input_tokens, 40);
    assert_eq!(counted.cached_input_tokens, 8);
    assert_eq!(counted.output_tokens, 12);
    assert_eq!(counted.reasoning_tokens, 7);
}

#[tokio::test]
async fn a_reply_that_fills_the_context_window_is_reported_as_cut_off() {
    let content = json!([{ "type": "text", "text": "Half of" }]);
    for (stop_reason, expected) in [
        (
            "model_context_window_exceeded",
            ProviderFinishReason::Length,
        ),
        ("max_tokens", ProviderFinishReason::Length),
        ("end_turn", ProviderFinishReason::Stop),
    ] {
        let reply = run_json(&content, stop_reason, &Value::Null).await;
        assert_eq!(reply.finish_reason, expected, "{stop_reason}");
    }
}

#[tokio::test]
async fn hostile_blocks_give_a_short_error() {
    let long_name = "n".repeat(4_096);
    let start = |index: Option<u64>, block: Value| {
        let mut frame = json!({ "type": "content_block_start", "content_block": block });
        if let Some(index) = index {
            frame["index"] = index.into();
        }
        frame
    };
    let text = json!({ "type": "text", "text": "a" });
    let call = json!({ "type": "tool_use", "id": "toolu_1", "name": long_name, "input": {} });
    for (frames, expected) in [
        (
            vec![start(Some(u64::MAX), text.clone()), start(None, text)],
            "has no index",
        ),
        (
            vec![
                start(Some(0), call),
                json!({ "type": "content_block_delta", "index": 0,
                    "delta": { "type": "input_json_delta", "partial_json": "{]" } }),
                json!({ "type": "content_block_stop", "index": 0 }),
                json!({ "type": "message_stop" }),
            ],
            "invalid JSON input",
        ),
    ] {
        let chunks = vec![Ok(sse_body(&frames).into_bytes())];
        let (result, _) = run_chunks(200, Some("text/event-stream"), chunks).await;
        let error = result.unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
        assert!(error.len() < 512, "{error}");
    }
}

#[tokio::test]
async fn text_of_white_space_only_is_not_sent_back() {
    let call = json!({ "type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {} });
    let blank = json!({ "type": "text", "text": "\n\n" });
    let content = [thinking_block("sig_a"), blank, call.clone()];
    assert_eq!(
        replay_reply(&content, |_| {}).await,
        [thinking_block("sig_a"), call]
    );

    let text = |text: &str| ContentBlock::Text {
        text: text.to_owned(),
    };
    let user = msg(1, None, 1, MessageRole::User, vec![text(" \n"), text("Hi")]);
    let body = encode_messages_request_with_options(
        &default_config(),
        &base_plan(1, vec![user], Vec::new()),
        &EncodeOptions::new(),
    )
    .unwrap()
    .body()
    .unwrap();
    let blocks = body["messages"][0]["content"].as_array().unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["text"], "Hi");
}

#[test]
fn an_endpoint_error_does_not_show_the_endpoint() {
    let mut config = default_config();
    config.endpoint_url = "user:hunter2@llm.example.com".to_owned();
    let message = config.validate().unwrap_err().to_string();
    assert!(message.contains("must start with https://"), "{message}");
    assert!(!message.contains("hunter2"), "{message}");
}

#[test]
fn an_endpoint_with_credentials_is_refused() {
    let validate = |endpoint: &str| {
        let mut config = default_config();
        config.endpoint_url = endpoint.to_owned();
        config.validate()
    };

    for endpoint in [
        "https://user:hunter2@llm.example.com/v1/messages",
        "https://llm.example.com/v1/messages?api_key=hunter2",
        "https://llm.example.com/v1/messages?beta=true&access%5Ftoken=hunter2",
    ] {
        let message = validate(endpoint).unwrap_err().to_string();
        assert!(!message.contains("hunter2"), "{message}");
    }

    validate("https://llm.example.com/v1/messages?beta=true").unwrap();
}

#[test]
fn request_validation_rejects_header_injection_empty_messages_and_sensitive_debug_output() {
    let injected_secret = "sk-ant-must-not-appear";

    let mut version_injection = default_config();
    version_injection.anthropic_version = format!("2023-06-01\r\nx-api-key: {injected_secret}");
    let version_error = version_injection.validate().unwrap_err().to_string();
    assert!(!version_error.contains(injected_secret), "{version_error}");

    let mut empty_version = default_config();
    empty_version.anthropic_version.clear();
    assert!(matches!(
        empty_version.validate(),
        Err(AnthropicError::InvalidConfig(message))
            if message.contains("anthropic_version")
    ));

    let mut non_ascii_version = default_config();
    non_ascii_version.anthropic_version = "2023-06-01\u{85}".to_owned();
    assert!(matches!(
        non_ascii_version.validate(),
        Err(AnthropicError::InvalidConfig(message))
            if message.contains("ASCII graphic")
    ));

    let mut padded_model_plan = base_plan(1, Vec::new(), Vec::new());
    padded_model_plan.model = " claude-sonnet-4-5".to_owned();
    assert!(matches!(
        encode_messages_request_with_options(
            &default_config(),
            &padded_model_plan,
            &EncodeOptions::new()
        ),
        Err(AnthropicError::InvalidConfig(message))
            if message.contains("plan.model")
    ));

    let beta_injection =
        default_config().with_extra_beta(format!("feature-1,x-api-key:{injected_secret}"));
    let beta_error = beta_injection.validate().unwrap_err().to_string();
    assert!(!beta_error.contains(injected_secret), "{beta_error}");

    let empty_plan = base_plan(1, Vec::new(), Vec::new());
    assert!(matches!(
        encode_messages_request_with_options(
            &default_config(),
            &empty_plan,
            &EncodeOptions::new()
        ),
        Err(AnthropicError::InvalidConfig(message))
            if message.contains("at least one user or assistant message")
    ));

    let mut resolver = InMemoryContributionResolver::new();
    let content_ref = BlobRef::new("blob:turn-local-only").unwrap();
    resolver.insert(content_ref.clone(), "contribution-only prompt");
    let mut contribution_only_plan = base_plan(1, Vec::new(), Vec::new());
    contribution_only_plan
        .rendered_contributions
        .push(InjectionReceipt {
            injection_id: "turn-local-only".to_owned(),
            module_digest: ArtifactDigest::sha256_of(b"module"),
            config_digest: ContentDigest::sha256_of(b"config"),
            renderer_version: semver::Version::new(1, 0, 0),
            placement: PromptRegion::TurnLocalRecall,
            ordering_key: "a".to_owned(),
            rendered_content_ref: content_ref,
            rendered_content_digest: ContentDigest::sha256_of(b"contribution-only prompt"),
            visibility_scope: ExecutionContextScope::UserGlobal,
            delivery_state: DeliveryState::Submitted,
            delivered_at_unix_ms: None,
        });
    let contribution_only = encode_messages_request_with_options(
        &default_config(),
        &contribution_only_plan,
        &EncodeOptions::new().with_contribution_resolver(&resolver),
    )
    .expect("turn-local contribution must supply the request's only user message");
    assert_eq!(
        contribution_only.body().unwrap()["messages"][0]["content"][0]["text"],
        "contribution-only prompt"
    );

    let sensitive_prompt = "private prompt payload must not be formatted";
    let encoded = encode_messages_request_with_options(
        &default_config(),
        &base_plan(
            1,
            vec![msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: sensitive_prompt.to_owned(),
                }],
            )],
            Vec::new(),
        ),
        &EncodeOptions::new(),
    )
    .unwrap();
    assert!(!format!("{encoded:?}").contains(sensitive_prompt));
}

#[tokio::test]
async fn unknown_stop_reasons_are_reported_as_errors() {
    let cases = [
        // Controls: documented benign stops and absent stop_reason stay Stop.
        (Some("end_turn"), ProviderFinishReason::Stop),
        (Some("stop_sequence"), ProviderFinishReason::Stop),
        (Some("compaction"), ProviderFinishReason::Stop),
        (Some("pause_turn"), ProviderFinishReason::Stop),
        (None, ProviderFinishReason::Stop),
        // Gateway cancellation maps explicitly to Cancelled.
        (Some("cancelled"), ProviderFinishReason::Cancelled),
        // Unrecognized or abnormal stop reasons fail closed to Error.
        (Some("guardrail_intervened"), ProviderFinishReason::Error),
        (Some("content_filtered"), ProviderFinishReason::Error),
        (Some("error"), ProviderFinishReason::Error),
        (Some(""), ProviderFinishReason::Error),
        (Some("future_abnormal_reason"), ProviderFinishReason::Error),
    ];

    for (stop_reason, expected) in cases {
        let stop_value = match stop_reason {
            Some(reason) => Value::String(reason.to_owned()),
            None => Value::Null,
        };

        // Non-streaming JSON response.
        let json_body = json!({
            "id": "msg_stop_json",
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "text", "text": "Partial text" }],
            "stop_reason": stop_value,
        });
        let (json_res, json_events) = run_chunks(
            200,
            Some("application/json"),
            vec![Ok(json_body.to_string().into_bytes())],
        )
        .await;
        let json_reply = json_res.unwrap();
        assert_eq!(
            json_reply.finish_reason, expected,
            "json stop_reason={stop_reason:?}"
        );
        assert_eq!(
            json_reply.assistant_content,
            [ContentBlock::Text {
                text: "Partial text".to_owned()
            }],
            "json stop_reason={stop_reason:?}"
        );
        assert!(
            json_events.iter().any(|event| matches!(
                event,
                ProviderEvent::Completed(done) if done.finish_reason == expected
            )),
            "json Completed event finish_reason mismatch for {stop_reason:?}"
        );

        // Streaming SSE response.
        let sse = sse_body(&[
            json!({ "type": "message_start", "message": { "id": "msg_stop_sse" } }),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" }
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "text_delta", "text": "Partial text" }
            }),
            json!({ "type": "content_block_stop", "index": 0 }),
            json!({ "type": "message_delta", "delta": { "stop_reason": stop_value } }),
            json!({ "type": "message_stop" }),
        ]);
        let (sse_res, sse_events) =
            run_chunks(200, Some("text/event-stream"), vec![Ok(sse.into_bytes())]).await;
        let sse_reply = sse_res.unwrap();
        assert_eq!(
            sse_reply.finish_reason, expected,
            "sse stop_reason={stop_reason:?}"
        );
        assert_eq!(
            sse_reply.assistant_content,
            [ContentBlock::Text {
                text: "Partial text".to_owned()
            }],
            "sse stop_reason={stop_reason:?}"
        );
        assert!(
            sse_events.iter().any(|event| matches!(
                event,
                ProviderEvent::Completed(done) if done.finish_reason == expected
            )),
            "sse Completed event finish_reason mismatch for {stop_reason:?}"
        );
    }
}

#[tokio::test]
async fn aborted_and_unknown_stop_reasons_suppress_tool_calls_and_replay_attachments() {
    let cases = [
        ("cancelled", ProviderFinishReason::Cancelled),
        ("error", ProviderFinishReason::Error),
        ("guardrail_intervened", ProviderFinishReason::Error),
        ("content_filtered", ProviderFinishReason::Error),
        ("", ProviderFinishReason::Error),
        ("future_abnormal_reason", ProviderFinishReason::Error),
    ];

    let expected_content = [
        ContentBlock::Reasoning {
            text: "Arrived thought".to_owned(),
            signature: None,
        },
        ContentBlock::Text {
            text: "Arrived text".to_owned(),
        },
    ];

    for (stop_reason, expected) in cases {
        // Non-streaming JSON with completed host tool_use, server_tool_use, signed thinking,
        // empty signed thinking, redacted_thinking, and compaction blocks.
        let json_body = json!({
            "id": "msg_aborted_json",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "Arrived thought",
                    "signature": "sig_should_not_be_replayed"
                },
                {
                    "type": "thinking",
                    "thinking": "",
                    "signature": "sig_empty_thinking"
                },
                {
                    "type": "redacted_thinking",
                    "data": "opaque_redacted_bytes"
                },
                {
                    "type": "compaction",
                    "content": "Compaction summary",
                    "signature": "sig_compaction"
                },
                { "type": "text", "text": "Arrived text" },
                {
                    "type": "tool_use",
                    "id": "toolu_aborted_host",
                    "name": "read_file",
                    "input": { "path": "a.rs" }
                },
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_aborted_provider",
                    "name": "web_search",
                    "input": { "query": "oms" }
                }
            ],
            "stop_reason": stop_reason,
            "usage": { "input_tokens": 20, "output_tokens": 9 }
        });
        let json_store = Arc::new(InMemoryReplayPayloadStore::new());
        let (provider, sender) = streaming_provider(
            200,
            Some("application/json"),
            vec![Ok(json_body.to_string().into_bytes())],
        );
        drop(sender);
        let provider = provider.with_replay_store(json_store.clone());
        let (tx, rx) = mpsc::channel(32);
        let json_reply = provider.stream_turn_typed(first_plan(), tx).await.unwrap();
        let json_events = drain_events(rx).await;

        assert_eq!(
            json_reply.finish_reason, expected,
            "json stop_reason={stop_reason:?}"
        );
        assert_eq!(
            json_reply.assistant_content, expected_content,
            "json stop_reason={stop_reason:?}"
        );
        assert_eq!(
            json_reply.tool_calls,
            [] as [ToolCallSpec; 0],
            "json aborted turn must return zero tool calls for {stop_reason:?}"
        );
        assert_eq!(
            json_reply.replay_attachments,
            [] as [ReplayAttachment; 0],
            "json aborted turn must return zero replay attachments for {stop_reason:?}"
        );
        assert!(
            json_store.is_empty(),
            "json aborted turn must persist zero replay payloads for {stop_reason:?}"
        );
        assert_eq!(json_reply.usage.input_tokens, 20);
        assert_eq!(json_reply.usage.output_tokens, 9);
        assert!(
            !json_events.iter().any(|event| matches!(
                event,
                ProviderEvent::ToolCallProposed(_) | ProviderEvent::ReplayAttachmentProduced(_)
            )),
            "json aborted turn emitted forbidden tool or replay event for {stop_reason:?}"
        );
        assert!(
            json_events
                .iter()
                .any(|event| matches!(event, ProviderEvent::UsageUpdate(_))),
            "json aborted turn must still emit UsageUpdate for {stop_reason:?}"
        );
        assert!(
            json_events.iter().any(
                |event| matches!(event, ProviderEvent::Completed(done) if done == &json_reply)
            ),
            "json Completed event mismatch for {stop_reason:?}"
        );

        // Streaming SSE with completed host tool_use, server_tool_use, and signed thinking.
        let sse = sse_body(&[
            json!({
                "type": "message_start",
                "message": {
                    "id": "msg_aborted_sse",
                    "usage": { "input_tokens": 20, "output_tokens": 1 }
                }
            }),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "thinking", "thinking": "" }
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "thinking_delta", "thinking": "Arrived thought" }
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "signature_delta", "signature": "sig_sse_aborted" }
            }),
            json!({ "type": "content_block_stop", "index": 0 }),
            json!({
                "type": "content_block_start",
                "index": 1,
                "content_block": { "type": "text", "text": "" }
            }),
            json!({
                "type": "content_block_delta",
                "index": 1,
                "delta": { "type": "text_delta", "text": "Arrived text" }
            }),
            json!({ "type": "content_block_stop", "index": 1 }),
            json!({
                "type": "content_block_start",
                "index": 2,
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_sse_aborted",
                    "name": "read_file",
                    "input": {}
                }
            }),
            json!({
                "type": "content_block_delta",
                "index": 2,
                "delta": { "type": "input_json_delta", "partial_json": "{\"path\":\"a.rs\"}" }
            }),
            json!({ "type": "content_block_stop", "index": 2 }),
            json!({
                "type": "content_block_start",
                "index": 3,
                "content_block": {
                    "type": "server_tool_use",
                    "id": "srvtoolu_sse_aborted",
                    "name": "web_search",
                    "input": { "query": "oms" }
                }
            }),
            json!({ "type": "content_block_stop", "index": 3 }),
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason },
                "usage": { "output_tokens": 9 }
            }),
            json!({ "type": "message_stop" }),
        ]);
        let sse_store = Arc::new(InMemoryReplayPayloadStore::new());
        let (provider, sender) =
            streaming_provider(200, Some("text/event-stream"), vec![Ok(sse.into_bytes())]);
        drop(sender);
        let provider = provider.with_replay_store(sse_store.clone());
        let (tx, rx) = mpsc::channel(32);
        let sse_reply = provider.stream_turn_typed(first_plan(), tx).await.unwrap();
        let sse_events = drain_events(rx).await;

        assert_eq!(
            sse_reply.finish_reason, expected,
            "sse stop_reason={stop_reason:?}"
        );
        assert_eq!(
            sse_reply.assistant_content, expected_content,
            "sse stop_reason={stop_reason:?}"
        );
        assert_eq!(
            sse_reply.tool_calls,
            [] as [ToolCallSpec; 0],
            "sse aborted turn must return zero tool calls for {stop_reason:?}"
        );
        assert_eq!(
            sse_reply.replay_attachments,
            [] as [ReplayAttachment; 0],
            "sse aborted turn must return zero replay attachments for {stop_reason:?}"
        );
        assert!(
            sse_store.is_empty(),
            "sse aborted turn must persist zero replay payloads for {stop_reason:?}"
        );
        assert!(
            !sse_events.iter().any(|event| matches!(
                event,
                ProviderEvent::ToolCallProposed(_) | ProviderEvent::ReplayAttachmentProduced(_)
            )),
            "sse aborted turn emitted forbidden tool or replay event for {stop_reason:?}"
        );
        assert!(
            sse_events
                .iter()
                .any(|event| matches!(event, ProviderEvent::Completed(done) if done == &sse_reply)),
            "sse Completed event mismatch for {stop_reason:?}"
        );
    }
}

#[tokio::test]
async fn aborted_sse_turns_with_incomplete_tool_calls_preserve_arrived_text() {
    for (stop_reason, expected) in [
        ("cancelled", ProviderFinishReason::Cancelled),
        ("error", ProviderFinishReason::Error),
        ("guardrail_intervened", ProviderFinishReason::Error),
    ] {
        // The stream is aborted mid-tool_use (missing native id, truncated JSON args, and
        // no content_block_stop). It must cleanly report Cancelled/Error with arrived text
        // instead of failing validation and discarding text.
        let sse = sse_body(&[
            json!({ "type": "message_start", "message": { "id": "msg_aborted_incomplete" } }),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "thinking", "thinking": "" }
            }),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "thinking_delta", "thinking": "Partial reasoning" }
            }),
            json!({ "type": "content_block_stop", "index": 0 }),
            json!({
                "type": "content_block_start",
                "index": 1,
                "content_block": { "type": "text", "text": "" }
            }),
            json!({
                "type": "content_block_delta",
                "index": 1,
                "delta": { "type": "text_delta", "text": "Partial answer before abort" }
            }),
            json!({ "type": "content_block_stop", "index": 1 }),
            json!({
                "type": "content_block_start",
                "index": 2,
                "content_block": { "type": "tool_use", "id": "", "name": "read_file", "input": {} }
            }),
            json!({
                "type": "content_block_delta",
                "index": 2,
                "delta": { "type": "input_json_delta", "partial_json": "{\"path\":\"unterminated" }
            }),
            json!({ "type": "message_delta", "delta": { "stop_reason": stop_reason } }),
            json!({ "type": "message_stop" }),
        ]);

        let (result, events) =
            run_chunks(200, Some("text/event-stream"), vec![Ok(sse.into_bytes())]).await;
        let reply = result.unwrap();

        assert_eq!(reply.finish_reason, expected, "stop_reason={stop_reason:?}");
        assert_eq!(
            reply.assistant_content,
            [
                ContentBlock::Reasoning {
                    text: "Partial reasoning".to_owned(),
                    signature: None,
                },
                ContentBlock::Text {
                    text: "Partial answer before abort".to_owned(),
                },
            ],
            "stop_reason={stop_reason:?}"
        );
        assert_eq!(reply.tool_calls, [] as [ToolCallSpec; 0]);
        assert_eq!(reply.replay_attachments, [] as [ReplayAttachment; 0]);
        assert!(!events.iter().any(|event| matches!(
            event,
            ProviderEvent::ToolCallProposed(_) | ProviderEvent::ReplayAttachmentProduced(_)
        )));
        assert!(
            events
                .iter()
                .any(|event| matches!(event, ProviderEvent::Completed(done) if done == &reply))
        );
    }
}

#[tokio::test]
async fn non_string_sse_stop_reason_fails_closed_as_malformed_response() {
    for (bad_stop_reason, expected_kind) in [
        (json!(true), "boolean"),
        (json!(42), "number"),
        (json!({ "code": "error" }), "object"),
        (json!(["error"]), "array"),
    ] {
        // Include a completed tool_use block before the malformed message_delta to verify
        // zero ToolCallProposed / Completed events are emitted.
        let sse = sse_body(&[
            json!({ "type": "message_start", "message": { "id": "msg_bad_stop_sse" } }),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_before_bad_stop",
                    "name": "read_file",
                    "input": { "path": "a.rs" }
                }
            }),
            json!({ "type": "content_block_stop", "index": 0 }),
            json!({ "type": "message_delta", "delta": { "stop_reason": bad_stop_reason } }),
            json!({ "type": "message_stop" }),
        ]);

        let (sse_result, sse_events) =
            run_chunks(200, Some("text/event-stream"), vec![Ok(sse.into_bytes())]).await;
        match sse_result {
            Err(AnthropicError::MalformedResponse(message)) => {
                assert!(
                    message.contains("stop_reason") && message.contains(expected_kind),
                    "unexpected error message for {bad_stop_reason}: {message}"
                );
                assert!(message.len() < 256, "{message}");
            }
            other => panic!(
                "expected MalformedResponse for SSE stop_reason={bad_stop_reason}, got {other:?}"
            ),
        }
        assert!(
            !sse_events.iter().any(|event| matches!(
                event,
                ProviderEvent::ToolCallProposed(_)
                    | ProviderEvent::ReplayAttachmentProduced(_)
                    | ProviderEvent::Completed(_)
            )),
            "malformed stop_reason must not emit tool, replay, or Completed events"
        );

        // Matching non-streaming JSON parity check.
        let json_body = json!({
            "id": "msg_bad_stop_json",
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "text", "text": "Hello" }],
            "stop_reason": bad_stop_reason,
        });
        let (json_result, _) = run_chunks(
            200,
            Some("application/json"),
            vec![Ok(json_body.to_string().into_bytes())],
        )
        .await;
        assert!(
            matches!(json_result, Err(AnthropicError::MalformedResponse(_))),
            "expected MalformedResponse for JSON stop_reason={bad_stop_reason}, got {json_result:?}"
        );
    }

    // Non-null, non-object `delta` in `message_delta` also fails closed.
    for (bad_delta, expected_kind) in [
        (json!("cancelled"), "string"),
        (json!(123), "number"),
        (json!(false), "boolean"),
        (json!([]), "array"),
    ] {
        let sse = sse_body(&[
            json!({ "type": "message_start", "message": { "id": "msg_bad_delta_sse" } }),
            json!({ "type": "message_delta", "delta": bad_delta }),
            json!({ "type": "message_stop" }),
        ]);
        let (result, events) =
            run_chunks(200, Some("text/event-stream"), vec![Ok(sse.into_bytes())]).await;
        match result {
            Err(AnthropicError::MalformedResponse(message)) => {
                assert!(
                    message.contains("delta") && message.contains(expected_kind),
                    "unexpected error message for delta={bad_delta}: {message}"
                );
            }
            other => panic!("expected MalformedResponse for delta={bad_delta}, got {other:?}"),
        }
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, ProviderEvent::Completed(_)))
        );
    }

    // Control: a follow-up usage-only message_delta with `stop_reason: null` preserves an
    // earlier string `stop_reason` instead of erroring or resetting it.
    let sse = sse_body(&[
        json!({ "type": "message_start", "message": { "id": "msg_null_followup" } }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": { "type": "text", "text": "Half" }
        }),
        json!({ "type": "content_block_stop", "index": 0 }),
        json!({ "type": "message_delta", "delta": { "stop_reason": "cancelled" } }),
        json!({
            "type": "message_delta",
            "delta": { "stop_reason": null },
            "usage": { "output_tokens": 5 }
        }),
        json!({ "type": "message_stop" }),
    ]);
    let (result, _) = run_chunks(200, Some("text/event-stream"), vec![Ok(sse.into_bytes())]).await;
    let reply = result.unwrap();
    assert_eq!(reply.finish_reason, ProviderFinishReason::Cancelled);
    assert_eq!(reply.usage.output_tokens, 5);
}
