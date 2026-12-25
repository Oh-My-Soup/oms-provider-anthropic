//! Thinking, sampling, and vision request-limit rules by model
//! (<https://platform.claude.com/docs/en/build-with-claude/thinking>,
//! <https://platform.claude.com/docs/en/build-with-claude/vision#request-limits>).

use oms_contracts::SamplingParams;
use oms_provider_support::{ModelRule, find_model_rule};
use serde::{Deserialize, Serialize};

use crate::{
    config::{AnthropicMessagesConfig, AnthropicThinkingConfig, INTERLEAVED_THINKING_BETA},
    encode::{ANTHROPIC_MAX_REQUEST_IMAGES, ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT},
    error::AnthropicError,
};

/// `max_tokens` for adaptive thinking, which counts toward it.
const ADAPTIVE_MAX_TOKENS: u32 = 32_000;

/// `max_tokens` for adaptive thinking above high effort.
const ADAPTIVE_DEEP_MAX_TOKENS: u32 = 64_000;

/// First Anthropic API version that rejects all sampling parameters (`temperature`, `top_p`,
/// `top_k`) regardless of model.
const NO_SAMPLING_API_VERSION: &str = "2026-10-21";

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

/// Sampling parameter support class for a model on the Anthropic Messages API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SamplingSupport {
    /// Standard Claude / compatible sampling: `temperature` in `0..=1`, `top_p`, `top_k`
    /// (mutually exclusive `temperature` and `top_p`; restricted when thinking is enabled).
    Standard,
    /// Claude 4.7, Mythos Preview, and newer models: only `temperature == 1.0` or `top_p == 0.99`,
    /// and no `top_k`.
    FixedOnly,
}

/// Unified per-model thinking, sampling, and vision request-limit capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ModelCapabilities {
    thinking: ThinkingMode,
    sampling: SamplingSupport,
    max_request_images: usize,
}

const fn rule(
    pattern: &'static str,
    thinking: ThinkingMode,
    sampling: SamplingSupport,
    max_request_images: usize,
) -> ModelRule<ModelCapabilities> {
    ModelRule {
        pattern,
        capabilities: ModelCapabilities {
            thinking,
            sampling,
            max_request_images,
        },
    }
}

/// Unified model rules (`-` replaces `.`, because gateways write `claude-opus-4.5`).
///
/// - Models with a 200k default context window accept up to 100 images per request; 1M-context
///   models accept up to 600 images per request.
/// - Claude 4.7+, Mythos Preview, and newer Claude models use adaptive thinking and fixed-only
///   sampling (`temperature == 1.0` or `top_p == 0.99`, no `top_k`).
const MODEL_RULES: &[ModelRule<ModelCapabilities>] = &[
    rule(
        "*claude-3-7-*",
        ThinkingMode::Budget,
        SamplingSupport::Standard,
        ANTHROPIC_MAX_REQUEST_IMAGES,
    ),
    rule(
        "*claude-3-*",
        ThinkingMode::Unsupported,
        SamplingSupport::Standard,
        ANTHROPIC_MAX_REQUEST_IMAGES,
    ),
    rule(
        "*claude-*-4-6*",
        ThinkingMode::Adaptive { has_xhigh: false },
        SamplingSupport::Standard,
        ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT,
    ),
    rule(
        "*claude-mythos-preview*",
        ThinkingMode::Adaptive { has_xhigh: false },
        SamplingSupport::FixedOnly,
        ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT,
    ),
    rule(
        "*claude-*-4-7*",
        ThinkingMode::Adaptive { has_xhigh: true },
        SamplingSupport::FixedOnly,
        ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT,
    ),
    rule(
        "*claude-*-4-8*",
        ThinkingMode::Adaptive { has_xhigh: true },
        SamplingSupport::FixedOnly,
        ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT,
    ),
    rule(
        "*claude-opus-4*",
        ThinkingMode::Budget,
        SamplingSupport::Standard,
        ANTHROPIC_MAX_REQUEST_IMAGES,
    ),
    rule(
        "*claude-sonnet-4*",
        ThinkingMode::Budget,
        SamplingSupport::Standard,
        ANTHROPIC_MAX_REQUEST_IMAGES,
    ),
    rule(
        "*claude-haiku-4*",
        ThinkingMode::Budget,
        SamplingSupport::Standard,
        ANTHROPIC_MAX_REQUEST_IMAGES,
    ),
    rule(
        "*claude-*",
        ThinkingMode::Adaptive { has_xhigh: true },
        SamplingSupport::FixedOnly,
        ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT,
    ),
    rule(
        "*",
        ThinkingMode::Budget,
        SamplingSupport::Standard,
        ANTHROPIC_MAX_REQUEST_IMAGES,
    ),
];

fn lookup_model_capabilities(model: &str) -> ModelCapabilities {
    let normalized = model.replace('.', "-");
    find_model_rule(MODEL_RULES, &normalized)
        .copied()
        .unwrap_or(ModelCapabilities {
            thinking: ThinkingMode::Budget,
            sampling: SamplingSupport::Standard,
            max_request_images: ANTHROPIC_MAX_REQUEST_IMAGES,
        })
}

/// Return the maximum number of inline images accepted in a single Anthropic Messages request for
/// `model` (`100` for 200k-context models, `600` for 1M-context models).
pub fn anthropic_max_request_images(model: &str) -> usize {
    lookup_model_capabilities(model).max_request_images
}

/// Effective per-request image cap accounting for explicit `context-1m` beta headers.
pub(crate) fn anthropic_max_request_images_for_config(
    model: &str,
    extra_betas: &[String],
) -> usize {
    if extra_betas
        .iter()
        .any(|beta| beta.trim().starts_with("context-1m-"))
    {
        return ANTHROPIC_MAX_REQUEST_IMAGES_LONG_CONTEXT;
    }
    anthropic_max_request_images(model)
}

fn version_forbids_sampling_params(anthropic_version: &str) -> bool {
    let version = anthropic_version.trim();
    let [y0, y1, y2, y3, b'-', m0, m1, b'-', d0, d1] = version.as_bytes() else {
        return false;
    };
    [y0, y1, y2, y3, m0, m1, d0, d1]
        .into_iter()
        .all(u8::is_ascii_digit)
        && version >= NO_SAMPLING_API_VERSION
}

fn unsupported_sampling(parameter: &str, model: &str, reason: impl Into<String>) -> AnthropicError {
    AnthropicError::UnsupportedSampling {
        parameter: parameter.to_owned(),
        model: model.to_owned(),
        reason: reason.into(),
    }
}

/// Validate `ModelRequestOptions::sampling` against `model`, `anthropic_version`, `thinking`,
/// and `config_max_tokens` before sending a request to the Anthropic Messages API (`CS-34`).
pub(crate) fn validate_sampling_options(
    model: &str,
    anthropic_version: &str,
    thinking: Option<&AnthropicThinkingConfig>,
    config_max_tokens: u32,
    extra_betas: &[String],
    sampling: &SamplingParams,
) -> Result<(), AnthropicError> {
    const FLOAT_EPSILON: f64 = 1e-6;

    if version_forbids_sampling_params(anthropic_version) {
        if sampling.temperature().is_some() {
            return Err(unsupported_sampling(
                "temperature",
                model,
                format!("API version `{anthropic_version}` does not accept `temperature`"),
            ));
        }
        if sampling.top_p().is_some() {
            return Err(unsupported_sampling(
                "top_p",
                model,
                format!("API version `{anthropic_version}` does not accept `top_p`"),
            ));
        }
        if sampling.top_k().is_some() {
            return Err(unsupported_sampling(
                "top_k",
                model,
                format!("API version `{anthropic_version}` does not accept `top_k`"),
            ));
        }
    }

    if sampling.temperature().is_some() && sampling.top_p().is_some() {
        return Err(unsupported_sampling(
            "temperature+top_p",
            model,
            "Anthropic Messages API does not allow setting both `temperature` and `top_p`",
        ));
    }

    if let Some(temperature) = sampling.temperature() {
        if temperature > 1.0 + FLOAT_EPSILON {
            return Err(unsupported_sampling(
                "temperature",
                model,
                "Anthropic Messages API requires `temperature` to be at most 1.0",
            ));
        }
    }

    let caps = lookup_model_capabilities(model);
    if caps.sampling == SamplingSupport::FixedOnly {
        if let Some(temperature) = sampling.temperature() {
            if (temperature - 1.0).abs() > FLOAT_EPSILON {
                return Err(unsupported_sampling(
                    "temperature",
                    model,
                    "model only accepts `temperature` of 1.0",
                ));
            }
        }
        if let Some(top_p) = sampling.top_p() {
            if (top_p - 0.99).abs() > FLOAT_EPSILON {
                return Err(unsupported_sampling(
                    "top_p",
                    model,
                    "model only accepts `top_p` of 0.99",
                ));
            }
        }
        if sampling.top_k().is_some() {
            return Err(unsupported_sampling(
                "top_k",
                model,
                "model does not accept `top_k`",
            ));
        }
    }

    if let Some(thinking_cfg) = thinking.filter(|cfg| cfg.enabled) {
        if let Some(temperature) = sampling.temperature() {
            if (temperature - 1.0).abs() > FLOAT_EPSILON {
                return Err(unsupported_sampling(
                    "temperature",
                    model,
                    "Anthropic extended thinking requires `temperature` to be 1.0 when set",
                ));
            }
        }
        if let Some(top_p) = sampling.top_p() {
            if top_p < 0.95 - FLOAT_EPSILON || top_p > 1.0 + FLOAT_EPSILON {
                return Err(unsupported_sampling(
                    "top_p",
                    model,
                    "Anthropic extended thinking requires `top_p` to be between 0.95 and 1.0",
                ));
            }
        }
        if sampling.top_k().is_some() {
            return Err(unsupported_sampling(
                "top_k",
                model,
                "Anthropic extended thinking does not accept `top_k`",
            ));
        }
        if let Some(budget) = thinking_cfg.budget_tokens {
            let interleaved = thinking_cfg.interleaved
                || extra_betas
                    .iter()
                    .any(|beta| beta.trim() == INTERLEAVED_THINKING_BETA);
            if !interleaved {
                let effective_max_tokens =
                    sampling.max_output_tokens().unwrap_or(config_max_tokens);
                if effective_max_tokens <= budget {
                    return Err(unsupported_sampling(
                        "max_output_tokens",
                        model,
                        format!(
                            "effective `max_tokens` ({effective_max_tokens}) must exceed `thinking.budget_tokens` ({budget}) without interleaved thinking"
                        ),
                    ));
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
        match lookup_model_capabilities(&self.model).thinking {
            ThinkingMode::Adaptive { has_xhigh } => {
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
            ThinkingMode::Budget => self
                .with_thinking(AnthropicThinkingConfig::enabled_with_budget(budget))
                .with_max_tokens(budget.saturating_add(4_096).max(8_192)),
            ThinkingMode::Unsupported => self,
        }
    }
}
