//! Token counts of a reply, collected from its `usage` objects.

use oms_contracts::TokenUsage;
use serde_json::Value;

#[derive(Debug, Default)]
pub(super) struct UsageAccumulator {
    pub(super) seen: bool,
    uncached_input_tokens: u64,
    cache_creation_input_tokens: u64,
    cache_read_input_tokens: u64,
    output_tokens: u64,
    reasoning_tokens: u64,
}

impl UsageAccumulator {
    pub(super) fn ingest(&mut self, val: &Value) {
        if !val.is_object() {
            return;
        }
        self.seen = true;

        // On compaction responses, sum across sampling iterations when `iterations` includes
        // a `"compaction"` iteration (per Anthropic billing semantics).
        if let Some(iterations) = val.get("iterations").and_then(Value::as_array) {
            if iterations
                .iter()
                .any(|it| it.get("type").and_then(Value::as_str) == Some("compaction"))
            {
                let mut inp = 0u64;
                let mut out = 0u64;
                let mut read = 0u64;
                let mut write = 0u64;
                for it in iterations {
                    inp = inp.saturating_add(
                        it.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
                    );
                    out = out.saturating_add(
                        it.get("output_tokens").and_then(Value::as_u64).unwrap_or(0),
                    );
                    read = read.saturating_add(
                        it.get("cache_read_input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0),
                    );
                    write = write.saturating_add(
                        it.get("cache_creation_input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0),
                    );
                }
                self.uncached_input_tokens = inp;
                self.output_tokens = out;
                self.cache_read_input_tokens = read;
                self.cache_creation_input_tokens = write;
            }
        } else {
            if let Some(tokens) = val.get("input_tokens").and_then(Value::as_u64) {
                self.uncached_input_tokens = tokens;
            }
            if let Some(tokens) = val
                .get("cache_creation_input_tokens")
                .and_then(Value::as_u64)
            {
                self.cache_creation_input_tokens = tokens;
            }
            if let Some(tokens) = val.get("cache_read_input_tokens").and_then(Value::as_u64) {
                self.cache_read_input_tokens = tokens;
            }
            if let Some(tokens) = val.get("output_tokens").and_then(Value::as_u64) {
                self.output_tokens = tokens;
            }
        }

        if let Some(tokens) = val
            .pointer("/output_tokens_details/thinking_tokens")
            .or_else(|| val.pointer("/output_tokens_details/reasoning_tokens"))
            .and_then(Value::as_u64)
        {
            self.reasoning_tokens = tokens;
        }
    }

    pub(super) fn to_token_usage(&self) -> TokenUsage {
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
