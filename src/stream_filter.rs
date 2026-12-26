//! Configurable streaming filters integrating [`ThinkingLoopDetector`] and
//! [`StreamMarkupHealer`] from `oms-provider-support` without ever altering valid
//! Anthropic signed `thinking` or `redacted_thinking` blocks (`CS-35`, `CS-37`).
//!
//! # Invariants
//! - [`StreamMarkupHealer`] ONLY inspects visible `text` content blocks (`text_delta` /
//!   initial text) and NEVER touches `thinking`, `redacted_thinking`, or `compaction` blocks.
//! - [`ThinkingLoopDetector`] strictly observes reasoning deltas (from both native
//!   `thinking_delta` streams and any leaked reasoning healed out of `text` blocks) and NEVER
//!   rewrites signed thinking text or cryptographic signatures.
//! - When `ThinkingLoopAction::Abort` is active and a degenerate reasoning loop is detected,
//!   parsing fails closed immediately with [`AnthropicError::ThinkingLoopDetected`].

pub use oms_provider_support::{
    DsmlHealMode, StreamHealChunk, StreamHealConfig, StreamMarkupHealer, ThinkingLoopConfig,
    ThinkingLoopDetection, ThinkingLoopDetector, ThinkingLoopKind,
};
use serde::{Deserialize, Serialize};

use crate::error::AnthropicError;

/// Policy governing how [`crate::AnthropicMessagesProvider`] reacts when
/// [`ThinkingLoopDetector`] recognizes a degenerate reasoning loop.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingLoopAction {
    /// Fail closed immediately with [`AnthropicError::ThinkingLoopDetected`] so the runtime
    /// recovery policy can nudge or recover without burning further output tokens.
    #[default]
    Abort,
    /// Record the loop detection in [`StreamFilterReport`] without aborting the turn or
    /// mutating signed thinking blocks.
    ObserveOnly,
}

/// Configurable stream filters applied during Anthropic SSE and JSON response parsing.
///
/// Defaults to disabled (`thinking_loop: None`, `markup_healer: None`) for backwards
/// compatibility with callers that do not configure stream filters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AnthropicStreamFilterConfig {
    /// Optional degenerate thinking-loop detector configuration.
    pub thinking_loop: Option<ThinkingLoopConfig>,
    /// Action taken when [`ThinkingLoopDetector`] detects a loop.
    pub thinking_loop_action: ThinkingLoopAction,
    /// Optional streaming markup healer configuration for visible `text` blocks ONLY.
    pub markup_healer: Option<StreamHealConfig>,
}

impl AnthropicStreamFilterConfig {
    /// Both filters disabled (the default).
    pub const fn disabled() -> Self {
        Self {
            thinking_loop: None,
            thinking_loop_action: ThinkingLoopAction::Abort,
            markup_healer: None,
        }
    }

    /// Enable both [`ThinkingLoopDetector`] (with `ThinkingLoopAction::Abort`) and
    /// [`StreamMarkupHealer`] with their calibrated production defaults.
    pub const fn enabled() -> Self {
        Self {
            thinking_loop: Some(ThinkingLoopConfig::new()),
            thinking_loop_action: ThinkingLoopAction::Abort,
            markup_healer: Some(StreamHealConfig::new()),
        }
    }

    /// Enable degenerate thinking-loop detection with `config`.
    pub const fn with_thinking_loop(mut self, config: ThinkingLoopConfig) -> Self {
        self.thinking_loop = Some(config);
        self
    }

    /// Configure the [`ThinkingLoopAction`] taken on a loop hit.
    pub const fn with_thinking_loop_action(mut self, action: ThinkingLoopAction) -> Self {
        self.thinking_loop_action = action;
        self
    }

    /// Enable visible-text [`StreamMarkupHealer`] filtering with `config`.
    ///
    /// Never modifies Anthropic signed `thinking` or `redacted_thinking` blocks.
    pub const fn with_markup_healer(mut self, config: StreamHealConfig) -> Self {
        self.markup_healer = Some(config);
        self
    }

    /// Returns `true` when at least one stream filter is configured.
    pub const fn is_any_enabled(&self) -> bool {
        self.thinking_loop.is_some() || self.markup_healer.is_some()
    }
}

/// Typed record of a thinking loop detected during a stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ThinkingLoopObservation {
    /// Loop heuristic that fired.
    pub kind: ThinkingLoopKind,
    /// Loop excerpt length, repeat count, and observed byte total.
    pub detection: ThinkingLoopDetection,
}

/// Summary of stream filter activity collected during a single Anthropic turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamFilterReport {
    /// First degenerate thinking loop detected during the turn, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_loop: Option<ThinkingLoopObservation>,
    /// Number of leaked internal markup tokens/envelopes stripped from visible `text` blocks.
    pub stripped_markup_tokens: usize,
    /// Total reasoning bytes routed out of leaked thinking markup inside `text` blocks.
    pub healed_thinking_bytes: usize,
    /// True if a stray closing thinking tag appeared outside an open thinking block in text.
    pub saw_stray_thinking_close: bool,
}

/// Result of passing a visible-text chunk (or block flush) through [`ActiveStreamFilters`].
#[derive(Debug, Default)]
pub(crate) struct FilteredTextOutput {
    pub(crate) text_delta: String,
    pub(crate) healed_thinking_delta: String,
    pub(crate) modified: bool,
}

/// Stateful per-attempt stream filter runner bound to one response stream.
#[derive(Debug)]
pub(crate) struct ActiveStreamFilters {
    thinking_loop: Option<ThinkingLoopDetector>,
    thinking_loop_action: ThinkingLoopAction,
    markup_healer: Option<StreamMarkupHealer>,
    report: StreamFilterReport,
}

impl Default for ActiveStreamFilters {
    fn default() -> Self {
        Self::new(AnthropicStreamFilterConfig::disabled())
    }
}

impl ActiveStreamFilters {
    pub(crate) fn new(config: AnthropicStreamFilterConfig) -> Self {
        Self {
            thinking_loop: config.thinking_loop.map(ThinkingLoopDetector::new),
            thinking_loop_action: config.thinking_loop_action,
            markup_healer: config.markup_healer.map(StreamMarkupHealer::with_config),
            report: StreamFilterReport::default(),
        }
    }

    pub(crate) const fn report(&self) -> StreamFilterReport {
        self.report
    }

    /// Observe a native Anthropic `thinking` delta WITHOUT modifying a single byte of it.
    pub(crate) fn observe_thinking(&mut self, delta: &str) -> Result<(), AnthropicError> {
        let Some(detector) = self.thinking_loop.as_mut() else {
            return Ok(());
        };
        if let Some(detection) = detector.push(delta) {
            let kind = detector
                .detection_kind()
                .unwrap_or(ThinkingLoopKind::ExactCycle);
            return self.handle_loop_hit(kind, detection);
        }
        Ok(())
    }

    /// Filter a visible `text` delta through [`StreamMarkupHealer`] (if enabled) and observe
    /// any healed thinking deltas through [`ThinkingLoopDetector`].
    pub(crate) fn filter_text_delta(
        &mut self,
        piece: &str,
    ) -> Result<FilteredTextOutput, AnthropicError> {
        let Some(healer) = self.markup_healer.as_mut() else {
            return Ok(FilteredTextOutput {
                text_delta: piece.to_owned(),
                healed_thinking_delta: String::new(),
                modified: false,
            });
        };
        let chunk = healer.push(piece);
        self.record_and_check_heal_chunk(chunk)
    }

    /// Flush held-back bytes at the end of a `text` content block and reset the healer
    /// for any subsequent `text` block in the same message.
    pub(crate) fn flush_text_block(&mut self) -> Result<FilteredTextOutput, AnthropicError> {
        let Some(healer) = self.markup_healer.as_mut() else {
            return Ok(FilteredTextOutput::default());
        };
        let chunk = healer.flush();
        healer.reset();
        self.record_and_check_heal_chunk(chunk)
    }

    /// Run final EOF scan on [`ThinkingLoopDetector`].
    pub(crate) fn finish_thinking_loop(&mut self) -> Result<(), AnthropicError> {
        let Some(detector) = self.thinking_loop.as_mut() else {
            return Ok(());
        };
        if let Some(detection) = detector.flush() {
            let kind = detector
                .detection_kind()
                .unwrap_or(ThinkingLoopKind::ExactCycle);
            return self.handle_loop_hit(kind, detection);
        }
        Ok(())
    }

    fn record_and_check_heal_chunk(
        &mut self,
        chunk: StreamHealChunk,
    ) -> Result<FilteredTextOutput, AnthropicError> {
        let modified = chunk.stripped_tokens > 0
            || !chunk.thinking_delta.is_empty()
            || chunk.saw_stray_thinking_close;
        self.report.stripped_markup_tokens = self
            .report
            .stripped_markup_tokens
            .saturating_add(chunk.stripped_tokens);
        self.report.healed_thinking_bytes = self
            .report
            .healed_thinking_bytes
            .saturating_add(chunk.thinking_delta.len());
        self.report.saw_stray_thinking_close |= chunk.saw_stray_thinking_close;

        if !chunk.thinking_delta.is_empty() {
            self.observe_thinking(&chunk.thinking_delta)?;
        }

        Ok(FilteredTextOutput {
            text_delta: chunk.text_delta,
            healed_thinking_delta: chunk.thinking_delta,
            modified,
        })
    }

    fn handle_loop_hit(
        &mut self,
        kind: ThinkingLoopKind,
        detection: ThinkingLoopDetection,
    ) -> Result<(), AnthropicError> {
        if self.report.thinking_loop.is_none() {
            self.report.thinking_loop = Some(ThinkingLoopObservation { kind, detection });
        }
        match self.thinking_loop_action {
            ThinkingLoopAction::Abort => {
                Err(AnthropicError::ThinkingLoopDetected { kind, detection })
            }
            ThinkingLoopAction::ObserveOnly => Ok(()),
        }
    }
}
