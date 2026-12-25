//! Thinking and sampling compatibility rules by model
//! (<https://platform.claude.com/docs/en/build-with-claude/thinking>).

use oms_contracts::SamplingParams;
use oms_provider_support::{ModelRule, find_model_rule};
use serde::{Deserialize, Serialize};

use crate::{
    config::{AnthropicMessagesConfig, AnthropicThinkingConfig},
    error::AnthropicError,
};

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

/// Sampling parameter support class for a model on the Anthropic Messages API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SamplingSupport {
    /// Standard Claude / compatible sampling: `temperature` in `0..=1`, `top_p`, `top_k`
    /// (mutually exclusive `temperature` and `top_p`; restricted when thinking is enabled).
    Standard,
    /// Claude 4.7 and newer models: only `temperature == 1.0` or `top_p == 0.99`, and no `top_k`.
    FixedOnly,
}

const fn sampling_rule(
    pattern: &'static str,
    capabilities: SamplingSupport,
) -> ModelRule<SamplingSupport> {
    ModelRule {
        pattern,
        capabilities,
    }
}

/// Sampling rules by model (`-` replaces `.` so gateway names like `claude-opus-4.7` match).
const SAMPLING_RULES: &[ModelRule<SamplingSupport>] = &[
    sampling_rule("*claude-3-*", SamplingSupport::Standard),
    sampling_rule("*claude-*-4-0*", SamplingSupport::Standard),
    sampling_rule("*claude-*-4-1*", SamplingSupport::Standard),
    sampling_rule("*claude-*-4-5*", SamplingSupport::Standard),
    sampling_rule("*claude-*-4-6*", SamplingSupport::Standard),
    sampling_rule("*claude-mythos-preview*", SamplingSupport::Standard),
    sampling_rule("*claude-*-4-7*", SamplingSupport::FixedOnly),
    sampling_rule("*claude-*-4-8*", SamplingSupport::FixedOnly),
    sampling_rule("*claude-opus-4*", SamplingSupport::Standard),
    sampling_rule("*claude-sonnet-4*", SamplingSupport::Standard),
    sampling_rule("*claude-haiku-4*", SamplingSupport::Standard),
    sampling_rule("*claude-*", SamplingSupport::FixedOnly),
    sampling_rule("*", SamplingSupport::Standard),
];

/// Validate `ModelRequestOptions::sampling` against `model`, `thinking`, and `config_max_tokens`
/// before sending a request to the Anthropic Messages API (`CS-34`).
pub(crate) fn validate_sampling_options(
    model: &str,
    thinking: Option<&AnthropicThinkingConfig>,
    config_max_tokens: u32,
    sampling: &SamplingParams,
) -> Result<(), AnthropicError> {
    const FLOAT_EPSILON: f64 = 1e-6;

    if sampling.temperature().is_some() && sampling.top_p().is_some() {
        return Err(AnthropicError::InvalidConfig(
            "Anthropic Messages API does not allow setting both `temperature` and `top_p`"
                .to_owned(),
        ));
    }

    if let Some(temperature) = sampling.temperature() {
        if temperature > 1.0 + FLOAT_EPSILON {
            return Err(AnthropicError::InvalidConfig(
                "Anthropic Messages API requires `temperature` to be at most 1.0".to_owned(),
            ));
        }
    }

    let normalized_model = model.replace('.', "-");
    let support = find_model_rule(SAMPLING_RULES, &normalized_model)
        .copied()
        .unwrap_or(SamplingSupport::Standard);
    if support == SamplingSupport::FixedOnly {
        if let Some(temperature) = sampling.temperature() {
            if (temperature - 1.0).abs() > FLOAT_EPSILON {
                return Err(AnthropicError::InvalidConfig(format!(
                    "model `{model}` only accepts `temperature` of 1.0"
                )));
            }
        }
        if let Some(top_p) = sampling.top_p() {
            if (top_p - 0.99).abs() > FLOAT_EPSILON {
                return Err(AnthropicError::InvalidConfig(format!(
                    "model `{model}` only accepts `top_p` of 0.99"
                )));
            }
        }
        if sampling.top_k().is_some() {
            return Err(AnthropicError::InvalidConfig(format!(
                "model `{model}` does not accept `top_k`"
            )));
        }
    }

    if let Some(thinking_cfg) = thinking.filter(|cfg| cfg.enabled) {
        if let Some(temperature) = sampling.temperature() {
            if (temperature - 1.0).abs() > FLOAT_EPSILON {
                return Err(AnthropicError::InvalidConfig(
                    "Anthropic extended thinking requires `temperature` to be 1.0 when set"
                        .to_owned(),
                ));
            }
        }
        if let Some(top_p) = sampling.top_p() {
            if top_p < 0.95 - FLOAT_EPSILON || top_p > 1.0 + FLOAT_EPSILON {
                return Err(AnthropicError::InvalidConfig(
                    "Anthropic extended thinking requires `top_p` to be between 0.95 and 1.0"
                        .to_owned(),
                ));
            }
        }
        if sampling.top_k().is_some() {
            return Err(AnthropicError::InvalidConfig(
                "Anthropic extended thinking does not accept `top_k`".to_owned(),
            ));
        }
        if let Some(budget) = thinking_cfg.budget_tokens {
            if !thinking_cfg.interleaved {
                let effective_max_tokens =
                    sampling.max_output_tokens().unwrap_or(config_max_tokens);
                if effective_max_tokens <= budget {
                    return Err(AnthropicError::InvalidConfig(format!(
                        "effective `max_tokens` ({effective_max_tokens}) must exceed `thinking.budget_tokens` ({budget}) without interleaved thinking"
                    )));
                }
            }
        }
    }

    Ok(())
}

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
