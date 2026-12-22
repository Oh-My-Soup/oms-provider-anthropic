//! Anthropic 20-block lookback & 4-breakpoint ephemeral prompt cache planner and
//! [`oms_contracts::ProjectionConstraints`] calculator (RFC-0001 §4.4 Slot 1, R9–R11).
//!
//! # Anthropic Prompt Caching Rules Modeled Here
//! 1. **Hard 4-Breakpoint Cap**: Anthropic counts at most [`MAX_CACHE_BREAKPOINTS`] (4)
//!    `cache_control` breakpoints across the entire request (system blocks + tool definitions +
//!    message content blocks combined).
//! 2. **Cacheable Block Eligibility**: Only `text`, `image`, `tool_use`, `tool_result`, system
//!    `text` blocks, and tool definitions may carry `cache_control`. Non-cacheable blocks
//!    (`thinking`, `redacted_thinking`, `compaction`) NEVER receive `cache_control`, yet they
//!    still consume provider-visible block slots in the lookback window.
//! 3. **~20-Block Lookback Window**: Anthropic searches backwards at most ~[`CACHE_LOOKBACK_BLOCKS`]
//!    (20) provider-visible content blocks from each breakpoint to hit a prior cached prefix.
//!    In large multi-turn sessions or turns with large parallel tool batches (`tool_use` +
//!    `tool_result`), placing only a trailing breakpoint misses the prior warm prefix. This
//!    planner places breakpoints across `(system, tools, historical warm prefix / bridge,
//!    continuation edge)` so warm prefixes stay reachable without ever exceeding 4 breakpoints.

use std::collections::{BTreeSet, HashMap, HashSet};

use oms_contracts::{
    ContentBlock, ExecutionOwner, LogicalCallId, MessageRole, ProjectionConstraints,
    ProviderRequestPlan, ReplayMode, SpanRange,
};
use serde_json::{Value, json};

use crate::{
    config::{
        AnthropicCacheTtl, AnthropicMessagesConfig, CACHE_LOOKBACK_BLOCKS, MAX_CACHE_BREAKPOINTS,
    },
    replay::VerbatimJson,
};

/// Wire-ready block inside an encoded Anthropic message.
///
/// Separates cacheable JSON blocks (`text`, `image`, `tool_use`, `tool_result`) from
/// immutable non-cacheable verbatim signed blocks (`thinking`, `redacted_thinking`, `compaction`),
/// guaranteeing signed bytes can never be mutated or annotated with `cache_control`.
#[derive(Debug, Clone, PartialEq)]
pub enum EncodedWireBlock {
    /// Cacheable block (`text`, `image`, `tool_use`, `tool_result`).
    CacheableJson(Value),
    /// Non-cacheable immutable raw JSON block (`thinking`, `redacted_thinking`, `compaction`).
    VerbatimNonCacheable(VerbatimJson),
}

impl EncodedWireBlock {
    /// Returns `true` if Anthropic allows `cache_control` on this content block.
    pub fn is_cacheable(&self) -> bool {
        match self {
            Self::CacheableJson(val) => is_cacheable_json_block(val),
            Self::VerbatimNonCacheable(_) => false,
        }
    }
}

/// Wire-ready Anthropic message (`"user"` or `"assistant"`) with source provenance for
/// warm-prefix boundary and lookback planning.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedWireMessage {
    pub role: &'static str,
    pub content: Vec<EncodedWireBlock>,
    /// Canonical transcript entry IDs mapped into this wire message.
    pub source_entries: Vec<u64>,
    /// True when this message ends an exchange boundary (assistant reply or completed tool batch).
    pub is_exchange_boundary: bool,
}

/// Selected location for one Anthropic `cache_control` breakpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BreakpointTarget {
    /// Breakpoint placed on `system[block_index]`.
    System {
        block_index: usize,
        flat_block_position: u32,
    },
    /// Breakpoint placed on `tools[tool_index]`.
    Tool {
        tool_index: usize,
        flat_block_position: u32,
    },
    /// Breakpoint placed on `messages[message_index].content[block_index]`.
    Message {
        message_index: usize,
        block_index: usize,
        flat_block_position: u32,
    },
}

impl BreakpointTarget {
    /// Flat 0-based provider-visible content-block index across `(system, tools, messages)`.
    pub const fn flat_block_position(self) -> u32 {
        match self {
            Self::System {
                flat_block_position,
                ..
            }
            | Self::Tool {
                flat_block_position,
                ..
            }
            | Self::Message {
                flat_block_position,
                ..
            } => flat_block_position,
        }
    }
}

/// Deterministic result of Anthropic 4-breakpoint, 20-block lookback cache planning.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheBreakpointPlan {
    /// Selected breakpoints (guaranteed `len() <= MAX_CACHE_BREAKPOINTS` = 4).
    pub breakpoints: Vec<BreakpointTarget>,
    /// Total provider-visible blocks counted across `(system, tools, messages)`.
    pub total_provider_blocks: u32,
    /// Flat 0-based positions of all cacheable provider-visible blocks.
    pub cacheable_block_positions: Vec<u32>,
    /// Flat 0-based positions of warm prefix boundaries.
    pub warm_prefix_boundaries: Vec<u32>,
    /// True when a historical warm-prefix / lookback-bridge breakpoint was placed
    /// to keep a prior warm prefix reachable across a >20-block gap or parallel tool batch.
    pub lookback_bridge_placed: bool,
}

/// Check whether a JSON message content block has an Anthropic-cacheable `type`.
pub fn is_cacheable_json_block(block: &Value) -> bool {
    matches!(
        block.get("type").and_then(Value::as_str),
        Some("text" | "image" | "tool_use" | "tool_result")
    )
}

#[derive(Debug, Clone, Copy)]
struct MsgCacheableCandidate {
    message_index: usize,
    block_index: usize,
    flat_pos: u32,
}

/// Plan at most 4 ephemeral cache breakpoints across `system`, `tools`, and `messages`,
/// counting provider-visible content blocks separately from tokens and respecting
/// Anthropic's ~20-block lookback window.
pub fn plan_cache_breakpoints(
    system_blocks: &[Value],
    tools: &[Value],
    messages: &[EncodedWireMessage],
    acknowledged_entries: Option<&[u64]>,
) -> CacheBreakpointPlan {
    let mut flat_pos: u32 = 0;
    let mut cacheable_positions: Vec<u32> = Vec::new();
    let mut warm_boundaries: BTreeSet<u32> = BTreeSet::new();

    // 1. System blocks.
    let mut last_system_candidate: Option<(usize, u32)> = None;
    for (idx, block) in system_blocks.iter().enumerate() {
        let pos = flat_pos;
        flat_pos = flat_pos.saturating_add(1);
        if block.get("type").and_then(Value::as_str) == Some("text") {
            cacheable_positions.push(pos);
            last_system_candidate = Some((idx, pos));
        }
    }
    if let Some((_, pos)) = last_system_candidate {
        warm_boundaries.insert(pos);
    }

    // 2. Tool definitions.
    let mut last_tool_candidate: Option<(usize, u32)> = None;
    for (idx, _tool) in tools.iter().enumerate() {
        let pos = flat_pos;
        flat_pos = flat_pos.saturating_add(1);
        cacheable_positions.push(pos);
        last_tool_candidate = Some((idx, pos));
    }
    if let Some((_, pos)) = last_tool_candidate {
        warm_boundaries.insert(pos);
    }

    // 3. Message content blocks (count EVERY block, including non-cacheable signed thinking/compaction!).
    let mut all_msg_cacheable: Vec<MsgCacheableCandidate> = Vec::new();
    let mut last_cacheable_per_msg: Vec<Option<MsgCacheableCandidate>> =
        Vec::with_capacity(messages.len());
    let mut first_cacheable_per_msg: Vec<Option<MsgCacheableCandidate>> =
        Vec::with_capacity(messages.len());

    let ack_set: Option<HashSet<u64>> = acknowledged_entries
        .filter(|entries| !entries.is_empty())
        .map(|entries| entries.iter().copied().collect());
    let mut ack_boundary_candidate: Option<MsgCacheableCandidate> = None;

    for (m_idx, msg) in messages.iter().enumerate() {
        let mut first_in_msg: Option<MsgCacheableCandidate> = None;
        let mut last_in_msg: Option<MsgCacheableCandidate> = None;

        for (b_idx, block) in msg.content.iter().enumerate() {
            let pos = flat_pos;
            flat_pos = flat_pos.saturating_add(1);
            if block.is_cacheable() {
                cacheable_positions.push(pos);
                let cand = MsgCacheableCandidate {
                    message_index: m_idx,
                    block_index: b_idx,
                    flat_pos: pos,
                };
                if first_in_msg.is_none() {
                    first_in_msg = Some(cand);
                }
                last_in_msg = Some(cand);
                all_msg_cacheable.push(cand);
            }
        }

        first_cacheable_per_msg.push(first_in_msg);
        last_cacheable_per_msg.push(last_in_msg);

        if let Some(cand) = last_in_msg {
            if msg.is_exchange_boundary {
                warm_boundaries.insert(cand.flat_pos);
            }
            if let Some(ref set) = ack_set {
                if !msg.source_entries.is_empty()
                    && msg.source_entries.iter().all(|id| set.contains(id))
                {
                    ack_boundary_candidate = Some(cand);
                    warm_boundaries.insert(cand.flat_pos);
                }
            }
        }
    }

    // 4. Allocate breakpoints up to MAX_CACHE_BREAKPOINTS (4).
    let mut breakpoints: Vec<BreakpointTarget> = Vec::with_capacity(MAX_CACHE_BREAKPOINTS);

    if let Some((block_index, pos)) = last_system_candidate {
        breakpoints.push(BreakpointTarget::System {
            block_index,
            flat_block_position: pos,
        });
    }
    if let Some((tool_index, pos)) = last_tool_candidate {
        if breakpoints.len() < MAX_CACHE_BREAKPOINTS {
            breakpoints.push(BreakpointTarget::Tool {
                tool_index,
                flat_block_position: pos,
            });
        }
    }

    let msg_budget = MAX_CACHE_BREAKPOINTS.saturating_sub(breakpoints.len());
    let mut lookback_bridge_placed = false;

    if let (true, Some(&oldest), Some(&tail)) = (
        msg_budget > 0,
        all_msg_cacheable.first(),
        all_msg_cacheable.last(),
    ) {
        let mut selected_msg_cands: Vec<MsgCacheableCandidate> = Vec::with_capacity(msg_budget);
        let mut selected_positions: HashSet<u32> = HashSet::new();

        // Continuation edge: always anchor the newest cacheable block to write the latest turn.
        selected_msg_cands.push(tail);
        selected_positions.insert(tail.flat_pos);
        warm_boundaries.insert(tail.flat_pos);

        if msg_budget >= 2 {
            // Determine the historical warm prefix boundary strictly prior to the trailing turn.
            let prev_warm = choose_historical_warm_prefix(
                messages,
                &last_cacheable_per_msg,
                ack_boundary_candidate,
                tail,
            );

            if let Some(hist) = prev_warm {
                let gap = tail.flat_pos.saturating_sub(hist.flat_pos) as usize;
                if gap > CACHE_LOOKBACK_BLOCKS {
                    // Gap exceeds Anthropic's ~20-block lookback window (e.g., large parallel
                    // tool batch or long multi-turn tail): place the historical warm-prefix
                    // anchor so the previous cached prefix hits cleanly instead of rewriting!
                    if selected_positions.insert(hist.flat_pos) {
                        selected_msg_cands.push(hist);
                        warm_boundaries.insert(hist.flat_pos);
                        lookback_bridge_placed = true;
                    }
                } else {
                    // Tail already reaches `hist`, but if total message history spans beyond
                    // 20 blocks from the message start, anchor the best warm checkpoint near
                    // `tail - CACHE_LOOKBACK_BLOCKS`; otherwise anchor `hist` as the warm prefix!
                    let target_anchor =
                        choose_checkpoint_within_lookback(messages, &last_cacheable_per_msg, tail)
                            .unwrap_or(hist);
                    if selected_positions.insert(target_anchor.flat_pos) {
                        selected_msg_cands.push(target_anchor);
                        warm_boundaries.insert(target_anchor.flat_pos);
                        let first_msg_pos = oldest.flat_pos;
                        if (tail.flat_pos.saturating_sub(first_msg_pos) as usize)
                            > CACHE_LOOKBACK_BLOCKS
                        {
                            lookback_bridge_placed = true;
                        }
                    }
                }
            }

            // If extra message breakpoint slots remain (e.g., when system or tools are absent),
            // fill them with intermediate warm checkpoints spaced by <= CACHE_LOOKBACK_BLOCKS,
            // prioritizing newest-first while respecting the hard 4-breakpoint cap.
            if selected_msg_cands.len() < msg_budget {
                fill_additional_checkpoints(
                    messages,
                    &last_cacheable_per_msg,
                    &first_cacheable_per_msg,
                    msg_budget,
                    &mut selected_msg_cands,
                    &mut selected_positions,
                    &mut warm_boundaries,
                    &mut lookback_bridge_placed,
                );
            }
        }

        // Order message breakpoints monotonically by flat block position.
        selected_msg_cands.sort_by_key(|cand| cand.flat_pos);
        for cand in selected_msg_cands {
            if breakpoints.len() >= MAX_CACHE_BREAKPOINTS {
                break;
            }
            breakpoints.push(BreakpointTarget::Message {
                message_index: cand.message_index,
                block_index: cand.block_index,
                flat_block_position: cand.flat_pos,
            });
        }
    }

    debug_assert!(breakpoints.len() <= MAX_CACHE_BREAKPOINTS);

    CacheBreakpointPlan {
        breakpoints,
        total_provider_blocks: flat_pos,
        cacheable_block_positions: cacheable_positions,
        warm_prefix_boundaries: warm_boundaries.into_iter().collect(),
        lookback_bridge_placed,
    }
}

/// Select the best historical warm-prefix anchor strictly preceding `tail`.
fn choose_historical_warm_prefix(
    messages: &[EncodedWireMessage],
    last_cacheable_per_msg: &[Option<MsgCacheableCandidate>],
    ack_boundary: Option<MsgCacheableCandidate>,
    tail: MsgCacheableCandidate,
) -> Option<MsgCacheableCandidate> {
    // 1. Explicit acknowledged continuation prefix takes priority when strictly before `tail`.
    if let Some(ack) = ack_boundary {
        if ack.flat_pos < tail.flat_pos {
            return Some(ack);
        }
    }

    // 2. If the tail sits inside a trailing `(assistant tool_use, user tool_result)` exchange,
    //    the previous request ended right BEFORE that assistant turn! Anchoring there gives an
    //    exact cache read hit even if the parallel tool batch added 30+ blocks.
    let trailing_exchange_start = find_trailing_exchange_start(messages, tail.message_index);
    if let Some(start_idx) = trailing_exchange_start {
        for &cand in last_cacheable_per_msg
            .iter()
            .take(start_idx)
            .rev()
            .flatten()
        {
            if cand.flat_pos < tail.flat_pos {
                return Some(cand);
            }
        }
    }

    // 3. Otherwise, pick the latest warm checkpoint before `tail` whose distance to `tail`
    //    stays within or right at the ~20-block lookback boundary, falling back to the
    //    immediately preceding message's last cacheable block.
    if let Some(within) = choose_checkpoint_within_lookback(messages, last_cacheable_per_msg, tail)
    {
        return Some(within);
    }

    last_cacheable_per_msg
        .iter()
        .take(tail.message_index)
        .rev()
        .flatten()
        .find(|candidate| candidate.flat_pos < tail.flat_pos)
        .copied()
}

/// If `tail_msg_idx` is a `user` message carrying `tool_result` blocks immediately preceded
/// by an `assistant` message carrying `tool_use` blocks, return the index of that `assistant`
/// message (so we know where the trailing atomic tool exchange began).
fn find_trailing_exchange_start(
    messages: &[EncodedWireMessage],
    tail_msg_idx: usize,
) -> Option<usize> {
    let tail_msg = messages.get(tail_msg_idx)?;
    if tail_msg.role == "user" && message_has_block_type(tail_msg, "tool_result") {
        let preceding_call = tail_msg_idx.checked_sub(1).filter(|&idx| {
            messages.get(idx).is_some_and(|prev| {
                prev.role == "assistant" && message_has_block_type(prev, "tool_use")
            })
        });
        if preceding_call.is_some() {
            return preceding_call;
        }
    }
    if tail_msg.role == "assistant" && message_has_block_type(tail_msg, "tool_use") {
        return Some(tail_msg_idx);
    }
    None
}

fn message_has_block_type(msg: &EncodedWireMessage, expected_type: &str) -> bool {
    msg.content.iter().any(|block| match block {
        EncodedWireBlock::CacheableJson(val) => {
            val.get("type").and_then(Value::as_str) == Some(expected_type)
        }
        EncodedWireBlock::VerbatimNonCacheable(_) => false,
    })
}

/// Find the furthest exchange boundary strictly before `tail` that is still reachable within
/// `CACHE_LOOKBACK_BLOCKS` (20) from `tail` (maximizing cache stability across turns).
fn choose_checkpoint_within_lookback(
    messages: &[EncodedWireMessage],
    last_cacheable_per_msg: &[Option<MsgCacheableCandidate>],
    tail: MsgCacheableCandidate,
) -> Option<MsgCacheableCandidate> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "CACHE_LOOKBACK_BLOCKS is the constant 20"
    )]
    let lookback_floor = tail.flat_pos.saturating_sub(CACHE_LOOKBACK_BLOCKS as u32);
    let mut best_in_window: Option<MsgCacheableCandidate> = None;

    for (msg, &last_cacheable) in messages
        .iter()
        .zip(last_cacheable_per_msg)
        .take(tail.message_index)
    {
        if !msg.is_exchange_boundary {
            continue;
        }
        if let Some(cand) = last_cacheable {
            if cand.flat_pos < tail.flat_pos && cand.flat_pos >= lookback_floor {
                // Earliest exchange boundary still reachable within 20 blocks of `tail`
                // provides the deepest warm prefix cache hit!
                if best_in_window.is_none() {
                    best_in_window = Some(cand);
                }
            }
        }
    }
    best_in_window
}

#[expect(
    clippy::too_many_arguments,
    reason = "private helper threading the planner's mutable selection state"
)]
fn fill_additional_checkpoints(
    messages: &[EncodedWireMessage],
    last_cacheable_per_msg: &[Option<MsgCacheableCandidate>],
    first_cacheable_per_msg: &[Option<MsgCacheableCandidate>],
    msg_budget: usize,
    selected: &mut Vec<MsgCacheableCandidate>,
    selected_positions: &mut HashSet<u32>,
    warm_boundaries: &mut BTreeSet<u32>,
    lookback_bridge_placed: &mut bool,
) {
    // First, if there is a gap > CACHE_LOOKBACK_BLOCKS between two selected message breakpoints,
    // try to insert an intermediate bridge point (e.g., first cacheable block of the tool_result
    // message or an intermediate exchange boundary).
    while selected.len() < msg_budget {
        selected.sort_by_key(|cand| cand.flat_pos);
        let mut inserted = false;

        // Check gaps from newest to oldest.
        for pair in selected.windows(2).rev() {
            let &[left, right] = pair else {
                continue;
            };
            let gap = right.flat_pos.saturating_sub(left.flat_pos) as usize;
            if gap > CACHE_LOOKBACK_BLOCKS {
                // Prefer an exchange boundary or first cacheable block of a message strictly inside (left, right).
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "CACHE_LOOKBACK_BLOCKS is the constant 20"
                )]
                let target_pos = right
                    .flat_pos
                    .saturating_sub((CACHE_LOOKBACK_BLOCKS as u32) / 2);
                let mut best: Option<MsgCacheableCandidate> = None;
                let mut best_dist = u32::MAX;

                for (&last_cacheable, &first_cacheable) in last_cacheable_per_msg
                    .iter()
                    .zip(first_cacheable_per_msg)
                    .take(right.message_index + 1)
                    .skip(left.message_index)
                {
                    for cand in [last_cacheable, first_cacheable].into_iter().flatten() {
                        if cand.flat_pos > left.flat_pos
                            && cand.flat_pos < right.flat_pos
                            && !selected_positions.contains(&cand.flat_pos)
                        {
                            let dist = cand.flat_pos.abs_diff(target_pos);
                            if dist < best_dist {
                                best_dist = dist;
                                best = Some(cand);
                            }
                        }
                    }
                }

                if let Some(bridge) = best {
                    selected_positions.insert(bridge.flat_pos);
                    selected.push(bridge);
                    warm_boundaries.insert(bridge.flat_pos);
                    *lookback_bridge_placed = true;
                    inserted = true;
                    break;
                }
            }
        }

        if !inserted {
            // Next, try earlier exchange boundaries before the earliest selected checkpoint.
            let earliest_pos = selected.first().map_or(0, |cand| cand.flat_pos);
            let mut earlier_boundary: Option<MsgCacheableCandidate> = None;
            for (msg, &last_cacheable) in messages.iter().zip(last_cacheable_per_msg).rev() {
                if !msg.is_exchange_boundary {
                    continue;
                }
                if let Some(cand) = last_cacheable {
                    if cand.flat_pos < earliest_pos && !selected_positions.contains(&cand.flat_pos)
                    {
                        earlier_boundary = Some(cand);
                        break;
                    }
                }
            }
            if let Some(eb) = earlier_boundary {
                selected_positions.insert(eb.flat_pos);
                selected.push(eb);
                warm_boundaries.insert(eb.flat_pos);
            } else {
                break;
            }
        }
    }
}

/// Construct the Anthropic `cache_control` JSON object for the configured TTL.
pub fn cache_control_value(ttl: AnthropicCacheTtl) -> Value {
    match ttl {
        AnthropicCacheTtl::Default5m => json!({ "type": "ephemeral" }),
        AnthropicCacheTtl::Extended1h => json!({ "type": "ephemeral", "ttl": "1h" }),
    }
}

/// Apply the selected [`CacheBreakpointPlan`] onto `system_blocks`, `tools`, and `messages`.
///
/// First strips any stale `cache_control` from all cacheable entries, then attaches
/// `cache_control` ONLY to the planned breakpoint targets (at most 4 total).
/// Non-cacheable [`EncodedWireBlock::VerbatimNonCacheable`] blocks are never touched.
pub fn apply_cache_breakpoints(
    system_blocks: &mut [Value],
    tools: &mut [Value],
    messages: &mut [EncodedWireMessage],
    plan: &CacheBreakpointPlan,
    ttl: AnthropicCacheTtl,
) {
    // Strip stale cache_control fields first.
    for block in system_blocks.iter_mut() {
        if let Some(obj) = block.as_object_mut() {
            obj.remove("cache_control");
        }
    }
    for tool in tools.iter_mut() {
        if let Some(obj) = tool.as_object_mut() {
            obj.remove("cache_control");
        }
    }
    for msg in messages.iter_mut() {
        for block in &mut msg.content {
            if let EncodedWireBlock::CacheableJson(val) = block {
                if let Some(obj) = val.as_object_mut() {
                    obj.remove("cache_control");
                }
            }
        }
    }

    let cc = cache_control_value(ttl);

    for target in plan.breakpoints.iter().take(MAX_CACHE_BREAKPOINTS) {
        match *target {
            BreakpointTarget::System { block_index, .. } => {
                if let Some(obj) = system_blocks
                    .get_mut(block_index)
                    .and_then(Value::as_object_mut)
                {
                    obj.insert("cache_control".to_owned(), cc.clone());
                }
            }
            BreakpointTarget::Tool { tool_index, .. } => {
                if let Some(obj) = tools.get_mut(tool_index).and_then(Value::as_object_mut) {
                    obj.insert("cache_control".to_owned(), cc.clone());
                }
            }
            BreakpointTarget::Message {
                message_index,
                block_index,
                ..
            } => {
                if let Some(EncodedWireBlock::CacheableJson(val)) = messages
                    .get_mut(message_index)
                    .and_then(|msg| msg.content.get_mut(block_index))
                {
                    if is_cacheable_json_block(val) {
                        if let Some(obj) = val.as_object_mut() {
                            obj.insert("cache_control".to_owned(), cc.clone());
                        }
                    }
                }
            }
        }
    }
}

/// Compute provider-specific [`ProjectionConstraints`] for `oms-kernel` / `PromptPlanner`,
/// reporting exact flat provider-visible `cacheable_block_positions`, `warm_prefix_boundaries`,
/// atomic `(tool_use, tool_result)` exchange groups, and protected signed-block/compaction spans.
pub fn compute_projection_constraints(
    config: &AnthropicMessagesConfig,
    plan: &ProviderRequestPlan,
    cache_plan: &CacheBreakpointPlan,
) -> ProjectionConstraints {
    let messages = &plan.messages;
    let compat_key = config.compatibility_key();

    // 1. Atomic `(tool_use, tool_result)` exchange groups.
    let mut atomic_exchange_groups: Vec<Vec<u64>> = Vec::new();
    let mut entry_to_group_idx: HashMap<u64, usize> = HashMap::new();
    let mut call_logical_to_group: HashMap<LogicalCallId, usize> = HashMap::new();
    let mut call_native_to_group: HashMap<String, usize> = HashMap::new();

    for msg in messages {
        if msg.role == MessageRole::Assistant {
            let host_calls: Vec<_> = msg
                .content
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::ToolCall(spec)
                        if spec.execution_owner == ExecutionOwner::Host =>
                    {
                        Some(spec)
                    }
                    _ => None,
                })
                .collect();

            if !host_calls.is_empty() {
                let group_idx = atomic_exchange_groups.len();
                atomic_exchange_groups.push(vec![msg.entry_id]);
                entry_to_group_idx.insert(msg.entry_id, group_idx);
                for spec in host_calls {
                    call_logical_to_group.insert(spec.logical_call_id, group_idx);
                    if let Some(ref native_id) = spec.provider_call_id {
                        call_native_to_group.insert(native_id.as_str().to_owned(), group_idx);
                    }
                }
            }
        } else {
            let mut matched_groups: BTreeSet<usize> = BTreeSet::new();
            for block in &msg.content {
                if let ContentBlock::ToolResult(res) = block {
                    if let Some(&g_idx) = call_logical_to_group.get(&res.logical_call_id) {
                        matched_groups.insert(g_idx);
                    } else if let Some(ref native_id) = res.provider_call_id {
                        if let Some(&g_idx) = call_native_to_group.get(native_id.as_str()) {
                            matched_groups.insert(g_idx);
                        }
                    }
                }
            }
            for g_idx in matched_groups {
                if let Some(group) = atomic_exchange_groups.get_mut(g_idx) {
                    if !group.contains(&msg.entry_id) {
                        group.push(msg.entry_id);
                    }
                    entry_to_group_idx.insert(msg.entry_id, g_idx);
                }
            }
        }
    }

    // 2. Protected spans: leading System/Developer prefix, compatible SignedBlock and
    //    NativeCompaction ReplayAttachments, assistant messages carrying signed Reasoning,
    //    and the trailing active exchange.
    let mut protected_spans: Vec<SpanRange> = Vec::new();
    let mut protected_indices: HashSet<usize> = HashSet::new();

    let entry_to_index: HashMap<u64, usize> = messages
        .iter()
        .enumerate()
        .map(|(index, msg)| (msg.entry_id, index))
        .collect();

    let mut leading_sys_end: Option<usize> = None;
    for (idx, msg) in messages.iter().enumerate() {
        if matches!(msg.role, MessageRole::System | MessageRole::Developer) {
            leading_sys_end = Some(idx);
            protected_indices.insert(idx);
        } else {
            break;
        }
    }
    if let (Some(first_msg), Some(end_msg)) = (
        messages.first(),
        leading_sys_end.and_then(|idx| messages.get(idx)),
    ) {
        push_unique_span(
            &mut protected_spans,
            SpanRange {
                start_entry: first_msg.entry_id,
                end_entry: end_msg.entry_id,
            },
        );
    }

    // Protect compatible SignedBlock / NativeCompaction ReplayAttachments.
    for att in &plan.replay_attachments {
        if att.compatibility_key == compat_key
            && matches!(
                att.replay_mode,
                ReplayMode::SignedBlock | ReplayMode::NativeCompaction
            )
        {
            if let (Some(&first), Some(&last)) =
                (att.covered_entries.first(), att.covered_entries.last())
            {
                push_unique_span(
                    &mut protected_spans,
                    SpanRange {
                        start_entry: first,
                        end_entry: last,
                    },
                );
                for entry_id in &att.covered_entries {
                    if let Some(&idx) = entry_to_index.get(entry_id) {
                        protected_indices.insert(idx);
                    }
                }
            }
        }
    }

    // Also protect any assistant message carrying signed Reasoning blocks directly.
    for (idx, msg) in messages.iter().enumerate() {
        if msg.role == MessageRole::Assistant
            && msg.content.iter().any(|block| {
                matches!(
                    block,
                    ContentBlock::Reasoning {
                        signature: Some(sig),
                        ..
                    } if !sig.is_empty()
                )
            })
        {
            protected_indices.insert(idx);
            push_unique_span(
                &mut protected_spans,
                SpanRange {
                    start_entry: msg.entry_id,
                    end_entry: msg.entry_id,
                },
            );
        }
    }

    // Protect trailing active exchange.
    if let Some(last_msg) = messages.last() {
        if let Some(&g_idx) = entry_to_group_idx.get(&last_msg.entry_id) {
            if let Some(group) = atomic_exchange_groups.get(g_idx) {
                if let (Some(&first), Some(&last)) = (group.first(), group.last()) {
                    push_unique_span(
                        &mut protected_spans,
                        SpanRange {
                            start_entry: first,
                            end_entry: last,
                        },
                    );
                    for entry_id in group {
                        if let Some(&idx) = entry_to_index.get(entry_id) {
                            protected_indices.insert(idx);
                        }
                    }
                }
            }
        } else {
            let last_idx = messages.len() - 1;
            if protected_indices.insert(last_idx) {
                push_unique_span(
                    &mut protected_spans,
                    SpanRange {
                        start_entry: last_msg.entry_id,
                        end_entry: last_msg.entry_id,
                    },
                );
            }
        }
    }

    // 3. Permitted rewrite regions: contiguous unprotected spans respecting atomic groups.
    let mut permitted_rewrite_regions: Vec<SpanRange> = Vec::new();
    let mut region_start: Option<u64> = None;
    let mut region_end: Option<u64> = None;

    for (idx, msg) in messages.iter().enumerate() {
        if protected_indices.contains(&idx) {
            if let (Some(start_entry), Some(end_entry)) = (region_start.take(), region_end.take()) {
                permitted_rewrite_regions.push(SpanRange {
                    start_entry,
                    end_entry,
                });
            }
        } else {
            if region_start.is_none() {
                region_start = Some(msg.entry_id);
            }
            region_end = Some(msg.entry_id);
        }
    }
    if let (Some(start_entry), Some(end_entry)) = (region_start, region_end) {
        permitted_rewrite_regions.push(SpanRange {
            start_entry,
            end_entry,
        });
    }

    // 4. Deterministic approximate input token cost estimate (~4 bytes/token).
    let estimated_input_cost = estimate_plan_token_cost(config, plan);

    ProjectionConstraints {
        protected_spans,
        atomic_exchange_groups,
        cacheable_block_positions: cache_plan.cacheable_block_positions.clone(),
        warm_prefix_boundaries: cache_plan.warm_prefix_boundaries.clone(),
        permitted_rewrite_regions,
        native_replay_requirements: vec![
            "anthropic_max_4_cache_breakpoints".to_owned(),
            "anthropic_20_block_lookback_window".to_owned(),
            "preserve_atomic_tool_use_tool_result_pairs".to_owned(),
            "preserve_verbatim_signed_thinking_and_redacted_blocks".to_owned(),
            "preserve_verbatim_signed_compaction_and_tool_changes".to_owned(),
            "require_non_empty_error_tool_results".to_owned(),
            "require_unique_non_empty_tool_use_ids".to_owned(),
            "isolate_refusal_diagnostics_from_replay".to_owned(),
        ],
        estimated_input_cost,
    }
}

fn push_unique_span(spans: &mut Vec<SpanRange>, span: SpanRange) {
    if !spans.contains(&span) {
        spans.push(span);
    }
}

fn estimate_plan_token_cost(config: &AnthropicMessagesConfig, plan: &ProviderRequestPlan) -> u64 {
    let mut total_bytes: u64 = 0;

    if let Some(ref sys) = config.system_override {
        total_bytes = total_bytes.saturating_add(sys.len() as u64);
    }

    for msg in &plan.messages {
        for block in &msg.content {
            match block {
                ContentBlock::Text { text } | ContentBlock::Reasoning { text, .. } => {
                    total_bytes = total_bytes.saturating_add(text.len() as u64);
                }
                ContentBlock::ToolCall(spec) => {
                    total_bytes = total_bytes.saturating_add(spec.tool_name.len() as u64);
                    if let Ok(encoded) = serde_json::to_string(&spec.arguments_json) {
                        total_bytes = total_bytes.saturating_add(encoded.len() as u64);
                    }
                }
                ContentBlock::ToolResult(res) => {
                    total_bytes = total_bytes.saturating_add(res.tool_name.len() as u64);
                    if let Ok(encoded) = serde_json::to_string(&res.outcome) {
                        total_bytes = total_bytes.saturating_add(encoded.len() as u64);
                    }
                }
                ContentBlock::ImageRef { media_type, .. } => {
                    total_bytes = total_bytes.saturating_add(media_type.len() as u64 + 64);
                }
                ContentBlock::ArtifactRef {
                    media_type, label, ..
                } => {
                    total_bytes = total_bytes.saturating_add(media_type.len() as u64);
                    if let Some(label_text) = label {
                        total_bytes = total_bytes.saturating_add(label_text.len() as u64);
                    }
                }
                ContentBlock::Redacted { reason, .. } => {
                    total_bytes = total_bytes.saturating_add(reason.len() as u64);
                }
            }
        }
    }

    for tool in &plan.tools {
        total_bytes = total_bytes
            .saturating_add(tool.tool_id.len() as u64)
            .saturating_add(tool.description.len() as u64);
        if let Ok(encoded) = serde_json::to_string(&tool.input_schema_json) {
            total_bytes = total_bytes.saturating_add(encoded.len() as u64);
        }
    }

    total_bytes.saturating_add(3) / 4
}
