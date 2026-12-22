//! Thinking settings by model (<https://platform.claude.com/docs/en/build-with-claude/thinking>).

use oms_provider_support::{ModelRule, find_model_rule};
use serde::{Deserialize, Serialize};

use crate::config::{AnthropicMessagesConfig, AnthropicThinkingConfig};

/// `max_tokens` for adaptive thinking, which counts toward it.
const ADAPTIVE_MAX_TOKENS: u32 = 32_000;

/// `max_tokens` for adaptive thinking above high effort.
const ADAPTIVE_DEEP_MAX_TOKENS: u32 = 64_000;

/// Level of `output_config.effort`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnthropicEffort {
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl AnthropicEffort {
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }
}

/// `thinking.type` that a model accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkingMode {
    Unsupported,
    /// `enabled` with `budget_tokens`.
    Budget,
    /// `adaptive`, steered by the effort level.
    Adaptive {
        has_xhigh: bool,
    },
}

const fn rule(pattern: &'static str, capabilities: ThinkingMode) -> ModelRule<ThinkingMode> {
    ModelRule {
        pattern,
        capabilities,
    }
}

/// Names are compared with `-` in place of `.`, because gateways write `claude-opus-4.5`. A new
/// Claude model has adaptive thinking. Other models behind a compatible endpoint get a budget.
const THINKING_RULES: &[ModelRule<ThinkingMode>] = &[
    rule("*claude-3-7-*", ThinkingMode::Budget),
    rule("*claude-3-*", ThinkingMode::Unsupported),
    rule(
        "*claude-*-4-6*",
        ThinkingMode::Adaptive { has_xhigh: false },
    ),
    rule(
        "*claude-mythos-preview*",
        ThinkingMode::Adaptive { has_xhigh: false },
    ),
    rule("*claude-*-4-7*", ThinkingMode::Adaptive { has_xhigh: true }),
    rule("*claude-*-4-8*", ThinkingMode::Adaptive { has_xhigh: true }),
    rule("*claude-opus-4*", ThinkingMode::Budget),
    rule("*claude-sonnet-4*", ThinkingMode::Budget),
    rule("*claude-haiku-4*", ThinkingMode::Budget),
    rule("*claude-*", ThinkingMode::Adaptive { has_xhigh: true }),
    rule("*", ThinkingMode::Budget),
];

impl AnthropicMessagesConfig {
    /// Set the thinking type and `max_tokens` that the configured model needs for `effort`:
    /// `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. Any other value changes nothing.
    pub fn with_thinking_effort(self, effort: &str) -> Self {
        let (level, budget) = match effort.trim().to_ascii_lowercase().as_str() {
            "minimal" => (AnthropicEffort::Low, 1_024u32),
            "low" => (AnthropicEffort::Low, 2_048),
            "medium" => (AnthropicEffort::Medium, 4_096),
            "high" => (AnthropicEffort::High, 8_192),
            "xhigh" => (AnthropicEffort::Xhigh, 16_384),
            "max" => (AnthropicEffort::Max, 16_384),
            _ => return self,
        };
        let model = self.model.replace('.', "-");
        match find_model_rule(THINKING_RULES, &model) {
            Some(ThinkingMode::Adaptive { has_xhigh }) => {
                let level = match level {
                    AnthropicEffort::Xhigh if !has_xhigh => AnthropicEffort::High,
                    level => level,
                };
                let max_tokens = match level {
                    AnthropicEffort::Xhigh | AnthropicEffort::Max => ADAPTIVE_DEEP_MAX_TOKENS,
                    AnthropicEffort::Low | AnthropicEffort::Medium | AnthropicEffort::High => {
                        ADAPTIVE_MAX_TOKENS
                    }
                };
                self.with_thinking(AnthropicThinkingConfig::adaptive(level))
                    .with_max_tokens(max_tokens)
            }
            Some(ThinkingMode::Budget) => self
                .with_thinking(AnthropicThinkingConfig::enabled_with_budget(budget))
                .with_max_tokens(budget.saturating_add(4_096).max(8_192)),
            Some(ThinkingMode::Unsupported) | None => self,
        }
    }
}
