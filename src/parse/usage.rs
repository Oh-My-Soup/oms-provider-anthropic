//! Token counts of a reply, collected from its `usage` objects.

use oms_contracts::TokenUsage;
use serde_json::Value;

#[derive(Debug, Default)]
pub(crate) struct UsageAccumulator {
    pub(crate) seen: bool,
    uncached_input_tokens: u64,
    cache_creation_input_tokens: u64,
    cache_read_input_tokens: u64,
    output_tokens: u64,
    reasoning_tokens: u64,
}

impl UsageAccumulator {
    pub(crate) fn ingest(&mut self, val: &Value) {
        if !val.is_object() {
            return;
        }
        self.seen = true;

        // The totals leave out a compaction (<https://platform.claude.com/docs/en/build-with-claude/compaction-threshold>),
        // so all iterations are added up when there was one. Otherwise the totals are right.
        let iterations = val
            .get("iterations")
            .and_then(Value::as_array)
            .filter(|iterations| {
                iterations
                    .iter()
                    .any(|it| it.get("type").and_then(Value::as_str) == Some("compaction"))
            });
        if let Some(iterations) = iterations {
            let sum = |field: &str| {
                iterations
                    .iter()
                    .filter_map(|it| it.get(field).and_then(Value::as_u64))
                    .fold(0, u64::saturating_add)
            };
            self.uncached_input_tokens = sum("input_tokens");
            self.output_tokens = sum("output_tokens");
            self.cache_read_input_tokens = sum("cache_read_input_tokens");
            self.cache_creation_input_tokens = sum("cache_creation_input_tokens");
        } else {
            for (field, count) in [
                ("input_tokens", &mut self.uncached_input_tokens),
                (
                    "cache_creation_input_tokens",
                    &mut self.cache_creation_input_tokens,
                ),
                ("cache_read_input_tokens", &mut self.cache_read_input_tokens),
                ("output_tokens", &mut self.output_tokens),
            ] {
                if let Some(tokens) = val.get(field).and_then(Value::as_u64) {
                    *count = tokens;
                }
            }
        }

        let iteration_reasoning = iterations.and_then(|iterations| {
            let mut seen = false;
            let sum = iterations
                .iter()
                .filter_map(|iteration| {
                    let tokens = iteration
                        .pointer("/output_tokens_details/thinking_tokens")
                        .or_else(|| iteration.pointer("/output_tokens_details/reasoning_tokens"))
                        .and_then(Value::as_u64);
                    seen |= tokens.is_some();
                    tokens
                })
                .fold(0, u64::saturating_add);
            seen.then_some(sum)
        });
        if let Some(tokens) = iteration_reasoning.or_else(|| {
            val.pointer("/output_tokens_details/thinking_tokens")
                .or_else(|| val.pointer("/output_tokens_details/reasoning_tokens"))
                .and_then(Value::as_u64)
        }) {
            self.reasoning_tokens = tokens;
        }
    }

    pub(crate) fn to_token_usage(&self) -> TokenUsage {
        let total_input = self
            .uncached_input_tokens
            .saturating_add(self.cache_creation_input_tokens)
            .saturating_add(self.cache_read_input_tokens);
        TokenUsage {
            input_tokens: total_input,
            output_tokens: self.output_tokens,
            cached_input_tokens: self.cache_read_input_tokens,
            reasoning_tokens: self.reasoning_tokens,
        }
    }
}
