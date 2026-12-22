//! [`ProjectionConstraints`] of an Anthropic request plan (RFC-0001 §4.4 Slot 1, R9–R11).

use oms_contracts::{ProjectionConstraints, ProviderRequestPlan, ReplayMode};
use oms_provider_support::{ProjectionOutline, estimate_plan_tokens};

use crate::{cache::CacheBreakpointPlan, config::AnthropicMessagesConfig, encode::effective_model};

/// Compute provider-specific [`ProjectionConstraints`] for `oms-kernel` / `PromptPlanner`,
/// reporting exact flat provider-visible `cacheable_block_positions`, `warm_prefix_boundaries`,
/// atomic `(tool_use, tool_result)` exchange groups, and protected signed-block/compaction spans.
pub fn compute_projection_constraints(
    config: &AnthropicMessagesConfig,
    plan: &ProviderRequestPlan,
    cache_plan: &CacheBreakpointPlan,
) -> ProjectionConstraints {
    let compat_key = config.compatibility_key_for_model(effective_model(config, plan));
    let mut outline = ProjectionOutline::new(&plan.messages);
    outline.protect_attachments(plan.replay_attachments.iter().filter(|att| {
        att.compatibility_key == compat_key
            && matches!(
                att.replay_mode,
                ReplayMode::SignedBlock | ReplayMode::NativeCompaction
            )
    }));
    outline.protect_signed_reasoning();

    ProjectionConstraints {
        cacheable_block_positions: cache_plan.cacheable_block_positions.clone(),
        warm_prefix_boundaries: cache_plan.warm_prefix_boundaries.clone(),
        ..outline.into_constraints(
            &[
                "anthropic_max_4_cache_breakpoints",
                "anthropic_20_block_lookback_window",
                "preserve_atomic_tool_use_tool_result_pairs",
                "preserve_verbatim_signed_thinking_and_redacted_blocks",
                "preserve_verbatim_signed_compaction_and_tool_changes",
                "require_non_empty_error_tool_results",
                "require_unique_non_empty_tool_use_ids",
                "isolate_refusal_diagnostics_from_replay",
            ],
            estimate_plan_tokens(plan, config.system_override.as_deref(), true),
        )
    }
}
