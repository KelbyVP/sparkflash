// Copyright (c) 2026 Hunter L. Allen
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Qwen3.8-Flash-Next's output dialect: `<think>` reasoning and `<tool_call>` XML.
//!
//! The prompt codec renders the released ChatML template, which ends a thinking request with
//! `<|im_start|>assistant\n<think>\n` and teaches the model to answer in
//! `<tool_call><function=name><parameter=key>value</parameter></function></tool_call>` XML (see
//! `sparkflash-model-qwen4-exp::codec`). The raw engine stream therefore carries both channels as
//! one content stream. [`QwenResponseEngine`] is the adapter that splits them back into the
//! engine's reasoning/content/tool-call events, so every API surface (Chat Completions, Responses,
//! Anthropic Messages) sees the same shape it sees from the V4.1 engine.
//!
//! The streaming parser holds back only the bytes that could still become a `</think>` or
//! `<tool_call>` marker. A tool block is parsed once its `</tool_call>` arrives; the resulting
//! arguments object is emitted as one fragment, so concatenating fragments still yields exactly
//! the buffered parser's OpenAI `arguments` string.

use std::sync::Arc;

use futures::StreamExt;
use futures::stream::BoxStream;
use serde_json::Value;

use crate::engine::{
    Capabilities, ClusterStatsSnapshot, EngineEvent, EngineRequest, FinishReason, InferenceEngine,
    MissingCapability,
};
use crate::telemetry_types::{DeepSeekSparkRequestStats, OpenAiUsageWithCache};

const THINK_CLOSE: &str = "</think>";
const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";
const FUNCTION_OPEN: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAMETER_OPEN: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";

/// One parsed Qwen answer fragment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QwenEvent {
    /// A fragment of the reasoning channel.
    Reasoning(String),
    /// Visible answer text.
    Content(String),
    /// A complete function call.
    ArgumentFragment {
        /// Position in the emitted tool-call array.
        index: usize,
        /// Function name.
        name: String,
        /// The complete OpenAI `arguments` JSON string.
        arguments: String,
    },
}

/// A buffered Qwen answer split into the channels the API exposes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedQwenCompletion {
    /// Text before `</think>`, when the request enabled thinking.
    pub reasoning: String,
    /// Visible content outside tool-call blocks.
    pub content: String,
    /// Tool calls in emission order.
    pub tool_calls: Vec<ParsedQwenToolCall>,
}

/// One tool call lifted out of a Qwen completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedQwenToolCall {
    /// Function name from `<function=...>`.
    pub name: String,
    /// OpenAI `arguments` JSON string.
    pub arguments: String,
}

/// Parses a complete Qwen answer.
#[must_use]
pub fn parse_completion(text: &str, thinking: bool) -> ParsedQwenCompletion {
    let mut parser = QwenStreamParser::new(thinking);
    let mut events = parser.feed(text);
    events.extend(parser.finish());
    let mut parsed = ParsedQwenCompletion {
        reasoning: String::new(),
        content: String::new(),
        tool_calls: Vec::new(),
    };
    for event in events {
        match event {
            QwenEvent::Reasoning(text) => parsed.reasoning.push_str(&text),
            QwenEvent::Content(text) => parsed.content.push_str(&text),
            QwenEvent::ArgumentFragment {
                name, arguments, ..
            } => parsed
                .tool_calls
                .push(ParsedQwenToolCall { name, arguments }),
        }
    }
    parsed
}

/// The incremental Qwen answer parser.
#[derive(Debug)]
pub struct QwenStreamParser {
    thinking: bool,
    reasoning_done: bool,
    /// True until the leading `<think>` echo has been removed or ruled out. A delta can carry
    /// the open tag without the close, and a later delta must not be the first chance to strip it.
    think_open_pending: bool,
    /// True when `<think>` was removed and the template newline was not in that same buffer.
    /// The next non-empty delta drops one leading newline, matching a one-shot parse.
    drop_echo_newline: bool,
    newlines_after_reasoning: usize,
    buffer: String,
    calls: usize,
}

impl QwenStreamParser {
    /// A parser for one answer. `thinking` comes from the resolved request and says whether the
    /// prompt opened a `<think>` block, so a non-thinking answer is never mistaken for reasoning.
    #[must_use]
    pub fn new(thinking: bool) -> Self {
        Self {
            thinking,
            reasoning_done: !thinking,
            think_open_pending: thinking,
            drop_echo_newline: false,
            newlines_after_reasoning: 0,
            buffer: String::new(),
            calls: 0,
        }
    }

    /// How many complete tool calls the parser has emitted.
    #[must_use]
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// Consumes one content delta.
    pub fn feed(&mut self, text: &str) -> Vec<QwenEvent> {
        if text.is_empty() {
            return Vec::new();
        }
        self.buffer.push_str(text);
        let mut events = Vec::new();
        self.take_echo_newline();
        // Hold a proper prefix of `<think>` until the next delta shows whether it is the
        // template echo. Stripping only the chunk that also contains `</think>` leaves the
        // open tag in the reasoning channel when the two markers arrive apart.
        if self.thinking && !self.reasoning_done && self.think_open_pending {
            const THINK_OPEN: &str = "<think>";
            if let Some(rest) = self.buffer.strip_prefix(THINK_OPEN) {
                self.think_open_pending = false;
                if rest.is_empty() {
                    self.buffer.clear();
                    // The template writes `<think>\n`. The newline can be the next delta.
                    self.drop_echo_newline = true;
                } else {
                    let rest = rest.strip_prefix('\n').unwrap_or(rest);
                    self.buffer = rest.to_owned();
                }
            } else if self.buffer.len() < THINK_OPEN.len() && THINK_OPEN.starts_with(&self.buffer) {
                return events;
            } else {
                self.think_open_pending = false;
            }
        }
        if self.thinking && !self.reasoning_done {
            let Some(index) = self.buffer.find(THINK_CLOSE) else {
                let cut = hold_back(&self.buffer, &[THINK_CLOSE]);
                if cut > 0 {
                    let reasoning = self.buffer[..cut].to_owned();
                    self.buffer.drain(..cut);
                    push_reasoning(&mut events, reasoning);
                }
                return events;
            };
            // The leading `<think>` was removed when it completed. A later `<think>` is the
            // model's text, including one that starts the chunk that also carries `</think>`.
            let reasoning = self.buffer[..index].to_owned();
            self.buffer.drain(..index + THINK_CLOSE.len());
            self.newlines_after_reasoning = 2;
            self.skip_after_reasoning();
            push_reasoning(&mut events, reasoning);
            self.reasoning_done = true;
        }
        self.skip_after_reasoning();
        events.extend(self.advance_content());
        events
    }

    /// Flushes the end of the answer.
    pub fn finish(&mut self) -> Vec<QwenEvent> {
        let mut events = Vec::new();
        self.take_echo_newline();
        if self.thinking && !self.reasoning_done {
            let reasoning = std::mem::take(&mut self.buffer);
            push_reasoning(&mut events, reasoning);
            self.reasoning_done = true;
        }
        self.skip_after_reasoning();
        events.extend(self.advance_content());
        if !self.buffer.is_empty() {
            // An unterminated or malformed call stays visible: dropping it would lose the model's
            // answer, and inventing a call from a partial block would be worse.
            let text = std::mem::take(&mut self.buffer);
            events.push(QwenEvent::Content(text));
        }
        events
    }

    /// Drops one template newline that arrived after `<think>` had already been removed.
    /// An empty buffer keeps the flag: the newline may still be in a later delta.
    fn take_echo_newline(&mut self) {
        if !self.drop_echo_newline || self.buffer.is_empty() {
            return;
        }
        if self.buffer.starts_with('\n') {
            self.buffer.drain(..1);
        }
        self.drop_echo_newline = false;
    }

    /// Consumes the template's blank line after `</think>`. The marker and the newlines can be
    /// split across deltas, so the count has to survive a feed boundary.
    fn skip_after_reasoning(&mut self) {
        while self.newlines_after_reasoning > 0 && self.buffer.starts_with('\n') {
            self.buffer.drain(..1);
            self.newlines_after_reasoning -= 1;
        }
        if !self.buffer.is_empty() && !self.buffer.starts_with('\n') {
            self.newlines_after_reasoning = 0;
        }
    }

    fn advance_content(&mut self) -> Vec<QwenEvent> {
        let mut events = Vec::new();
        loop {
            if self.buffer.is_empty() {
                break;
            }
            let Some(index) = self.buffer.find(CALL_OPEN) else {
                let cut = hold_back(&self.buffer, &[CALL_OPEN]);
                if cut > 0 {
                    let content = self.buffer[..cut].to_owned();
                    self.buffer.drain(..cut);
                    events.push(QwenEvent::Content(content));
                }
                break;
            };
            if index > 0 {
                let content = self.buffer[..index].to_owned();
                self.buffer.drain(..index);
                events.push(QwenEvent::Content(content));
            }
            let Some(relative_end) = self.buffer[CALL_OPEN.len()..].find(CALL_CLOSE) else {
                break;
            };
            let body_end = CALL_OPEN.len() + relative_end;
            let body = self.buffer[CALL_OPEN.len()..body_end].to_owned();
            self.buffer.drain(..body_end + CALL_CLOSE.len());
            match parse_tool_block(&body) {
                Some((name, arguments)) => {
                    let index = self.calls;
                    self.calls += 1;
                    events.push(QwenEvent::ArgumentFragment {
                        index,
                        name,
                        arguments,
                    });
                }
                None => events.push(QwenEvent::Content(format!("{CALL_OPEN}{body}{CALL_CLOSE}"))),
            }
        }
        events
    }
}

fn push_reasoning(events: &mut Vec<QwenEvent>, reasoning: String) {
    if !reasoning.is_empty() {
        events.push(QwenEvent::Reasoning(reasoning));
    }
}

/// Parses the body of one `<tool_call>` block.
fn parse_tool_block(body: &str) -> Option<(String, String)> {
    let body = body.trim();
    if body.starts_with(FUNCTION_OPEN) {
        parse_xml_function(body)
    } else if body.starts_with('{') {
        parse_json_function(body)
    } else {
        None
    }
}

fn parse_xml_function(body: &str) -> Option<(String, String)> {
    let rest = body.strip_prefix(FUNCTION_OPEN)?;
    let (name, mut rest) = rest.split_once('>')?;
    let name = name.trim();
    if name.is_empty() {
        return None;
    }
    let mut arguments = serde_json::Map::new();
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix(FUNCTION_CLOSE) {
            return after
                .trim()
                .is_empty()
                .then(|| (name.to_owned(), Value::Object(arguments).to_string()));
        }
        let after = rest.strip_prefix(PARAMETER_OPEN)?;
        let (parameter, after) = after.split_once('>')?;
        let parameter = parameter.trim();
        if parameter.is_empty() {
            return None;
        }
        let end = after.find(PARAMETER_CLOSE)?;
        let mut value = &after[..end];
        if let Some(stripped) = value.strip_prefix('\n') {
            value = stripped;
        }
        if let Some(stripped) = value.strip_suffix('\n') {
            value = stripped;
        }
        let value = serde_json::from_str::<Value>(value)
            .unwrap_or_else(|_| Value::String(value.to_owned()));
        arguments.insert(parameter.to_owned(), value);
        rest = &after[end + PARAMETER_CLOSE.len()..];
    }
}

fn parse_json_function(body: &str) -> Option<(String, String)> {
    let value: Value = serde_json::from_str(body).ok()?;
    let object = value.as_object()?;
    let function = object.get("function").unwrap_or(&value);
    let function = function.as_object()?;
    let name = function.get("name")?.as_str()?;
    let arguments = function.get("arguments")?;
    let arguments = match arguments {
        Value::String(text) => text.clone(),
        other => serde_json::to_string(other).ok()?,
    };
    Some((name.to_owned(), arguments))
}

/// The longest suffix of `buffer` that could still become one of `markers`.
fn hold_back(buffer: &str, markers: &[&str]) -> usize {
    let longest = markers.iter().map(|marker| marker.len()).max().unwrap_or(0);
    let mut cut = buffer.len();
    for (offset, _) in buffer.char_indices().rev() {
        let suffix = &buffer[offset..];
        if suffix.len() >= longest {
            break;
        }
        if markers.iter().any(|marker| marker.starts_with(suffix)) {
            cut = offset;
        }
    }
    cut
}

/// An engine adapter that turns Qwen's raw content stream into normalized engine events.
///
/// The wrapped engine's capabilities, telemetry and health are forwarded unchanged; only the
/// decode-event shape is rewritten.
pub struct QwenResponseEngine {
    inner: Arc<dyn InferenceEngine>,
}

impl QwenResponseEngine {
    /// Wraps an engine serving Qwen3.8-Flash-Next.
    #[must_use]
    pub fn new(inner: Arc<dyn InferenceEngine>) -> Self {
        Self { inner }
    }

    /// Wraps an engine as a shared trait object.
    #[must_use]
    pub fn layer(inner: Arc<dyn InferenceEngine>) -> Arc<dyn InferenceEngine> {
        Arc::new(Self::new(inner))
    }
}

impl InferenceEngine for QwenResponseEngine {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn generate(&self, request: EngineRequest) -> BoxStream<'static, EngineEvent> {
        let thinking = request.thinking;
        let inner = Arc::clone(&self.inner);
        Box::pin(async_stream::stream! {
            let mut parser = QwenStreamParser::new(thinking);
            let mut events = inner.generate(request);
            let mut finished: Option<(
                FinishReason,
                OpenAiUsageWithCache,
                Box<DeepSeekSparkRequestStats>,
            )> = None;
            while let Some(event) = events.next().await {
                match event {
                    EngineEvent::ContentDelta(text) => {
                        for parsed in parser.feed(&text) {
                            yield qwen_engine_event(parsed);
                        }
                    }
                    EngineEvent::Finished {
                        finish_reason,
                        usage,
                        stats,
                    } => finished = Some((finish_reason, usage, stats)),
                    EngineEvent::Error { .. } => {
                        // A proper prefix of `<think>` or `</think>` is still in the parser.
                        // Emit it before the error, or that text never reaches the caller.
                        for parsed in parser.finish() {
                            yield qwen_engine_event(parsed);
                        }
                        yield event;
                        return;
                    }
                    other => yield other,
                }
            }
            for parsed in parser.finish() {
                yield qwen_engine_event(parsed);
            }
            if let Some((finish_reason, usage, stats)) = finished {
                let finish_reason = if parser.calls() > 0 {
                    FinishReason::ToolCalls
                } else {
                    finish_reason
                };
                yield EngineEvent::Finished {
                    finish_reason,
                    usage,
                    stats,
                };
            }
        })
    }

    fn vocab_size(&self) -> Option<usize> {
        self.inner.vocab_size()
    }

    fn independent_choices(&self) -> bool {
        self.inner.independent_choices()
    }

    fn cluster_stats(&self) -> ClusterStatsSnapshot {
        self.inner.cluster_stats()
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    fn health(&self) -> Result<(), String> {
        self.inner.health()
    }

    fn validate_request(&self, request: &EngineRequest) -> Result<(), MissingCapability> {
        self.inner.validate_request(request)
    }
}

fn qwen_engine_event(event: QwenEvent) -> EngineEvent {
    match event {
        QwenEvent::Reasoning(text) => EngineEvent::ReasoningDelta(text),
        QwenEvent::Content(text) => EngineEvent::ContentDelta(text),
        QwenEvent::ArgumentFragment {
            index,
            name,
            arguments,
        } => EngineEvent::ToolCallDelta {
            index,
            id: Some(format!("call_{index}")),
            name: Some(name),
            arguments_delta: arguments,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{EngineRequest, LogprobsRequest, MockEngine};

    fn request(thinking: bool) -> EngineRequest {
        EngineRequest {
            request_id: "req-qwen".to_owned(),
            model: "qwen".to_owned(),
            prompt_tokens: vec![1, 2, 3],
            logprobs: LogprobsRequest::default(),
            images: Vec::new(),
            vision: Vec::new(),
            max_tokens: 64,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            skip_special_tokens: true,
            thinking,
            reasoning_effort: Some(75),
            stop: Vec::new(),
            seed: None,
            trace_scopes: 0,
            trace_steps: 0,
            constraint: None,
            forced_tokens: Vec::new(),
        }
    }

    fn call(name: &str, arguments: &str) -> String {
        format!("<tool_call>\n<function={name}>\n{arguments}</function>\n</tool_call>")
    }

    fn parameter(name: &str, value: &str) -> String {
        format!("<parameter={name}>\n{value}\n</parameter>\n")
    }

    #[test]
    fn the_adapter_emits_reasoning_content_and_native_tool_calls() {
        let engine = MockEngine::new("qwen")
            .content(&[
                "I should inspect the repository.",
                "\n</think>\n\n",
                "I'll look.\n\n",
                "<tool_call>\n<function=read>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n",
                "</function>\n</tool_call>",
            ])
            .with_finish_reason(FinishReason::Stop);
        let engine = QwenResponseEngine::new(Arc::new(engine));
        let events =
            futures::executor::block_on(engine.generate(request(true)).collect::<Vec<_>>());
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut finish = None;
        for event in events {
            match event {
                EngineEvent::ReasoningDelta(text) => reasoning.push_str(&text),
                EngineEvent::ContentDelta(text) => content.push_str(&text),
                EngineEvent::ToolCallDelta {
                    index,
                    id,
                    name,
                    arguments_delta,
                } => tool_calls.push((index, id, name, arguments_delta)),
                EngineEvent::Finished { finish_reason, .. } => finish = Some(finish_reason),
                _ => {}
            }
        }
        assert_eq!(reasoning, "I should inspect the repository.\n");
        assert_eq!(content, "I'll look.\n\n");
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].0, 0);
        assert_eq!(tool_calls[0].2.as_deref(), Some("read"));
        assert_eq!(tool_calls[0].3, r#"{"path":"src/lib.rs"}"#);
        assert_eq!(finish, Some(FinishReason::ToolCalls));
    }

    #[test]
    fn the_adapter_leaves_a_non_thinking_answer_alone() {
        let engine = MockEngine::new("qwen")
            .content(&["The answer is 4."])
            .with_finish_reason(FinishReason::Stop);
        let engine = QwenResponseEngine::new(Arc::new(engine));
        let events =
            futures::executor::block_on(engine.generate(request(false)).collect::<Vec<_>>());
        let mut content = String::new();
        for event in events {
            if let EngineEvent::ContentDelta(text) = event {
                content.push_str(&text);
            }
        }
        assert_eq!(content, "The answer is 4.");
    }

    #[test]
    fn reasoning_is_split_before_the_visible_answer() {
        let text = "I should inspect the repository.\n</think>\n\nLet me look.";
        let parsed = parse_completion(text, true);
        assert_eq!(parsed.reasoning, "I should inspect the repository.\n");
        assert_eq!(parsed.content, "Let me look.");
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn a_non_thinking_answer_is_all_content() {
        let parsed = parse_completion("The answer is 4.", false);
        assert!(parsed.reasoning.is_empty());
        assert_eq!(parsed.content, "The answer is 4.");
    }

    #[test]
    fn xml_tool_calls_are_lifted_out_of_the_content() {
        let block = call(
            "get_weather",
            &format!("{}{}", parameter("city", "Beijing"), parameter("days", "3")),
        );
        let text = format!("Let me check.\n\n{block}");
        let parsed = parse_completion(&text, false);
        assert_eq!(parsed.content, "Let me check.\n\n");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(
            parsed.tool_calls[0].arguments,
            r#"{"city":"Beijing","days":3}"#
        );
    }

    #[test]
    fn several_xml_calls_keep_their_order() {
        let text = format!(
            "{}\n{}",
            call("first", &parameter("a", "x")),
            call("second", &parameter("b", "true"))
        );
        let parsed = parse_completion(&text, false);
        let names: Vec<&str> = parsed
            .tool_calls
            .iter()
            .map(|call| call.name.as_str())
            .collect();
        assert_eq!(names, ["first", "second"]);
        assert_eq!(parsed.tool_calls[1].arguments, r#"{"b":true}"#);
    }

    #[test]
    fn a_json_style_call_is_also_accepted() {
        let text = r#"<tool_call>
{"name": "read", "arguments": {"path": "src/lib.rs"}}
</tool_call>"#;
        let parsed = parse_completion(text, false);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "read");
        assert_eq!(parsed.tool_calls[0].arguments, r#"{"path":"src/lib.rs"}"#);
    }

    #[test]
    fn an_unterminated_block_stays_visible() {
        let text = "<tool_call>\n<function=broken>\n";
        let parsed = parse_completion(text, false);
        assert_eq!(parsed.content, text);
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn a_think_open_tag_split_from_its_close_matches_the_one_shot_parse() {
        let text = "<think>\nhello</think>\n\nanswer";
        let want = parse_completion(text, true);
        assert_eq!(want.reasoning, "hello");
        assert_eq!(want.content, "answer");
        for (left, right) in [
            ("<think>\nhello", "</think>\n\nanswer"),
            ("<thi", "nk>\nhello</think>\n\nanswer"),
        ] {
            let mut parser = QwenStreamParser::new(true);
            let mut events = parser.feed(left);
            events.extend(parser.feed(right));
            events.extend(parser.finish());
            let mut got = ParsedQwenCompletion {
                reasoning: String::new(),
                content: String::new(),
                tool_calls: Vec::new(),
            };
            for event in events {
                match event {
                    QwenEvent::Reasoning(text) => got.reasoning.push_str(&text),
                    QwenEvent::Content(text) => got.content.push_str(&text),
                    QwenEvent::ArgumentFragment { .. } => {}
                }
            }
            assert_eq!(
                got.reasoning, want.reasoning,
                "feed {left:?} then {right:?} kept the think tag in the reasoning channel"
            );
            assert_eq!(got.content, want.content);
        }
    }

    #[test]
    fn a_newline_that_arrives_after_the_think_open_tag_is_not_reasoning() {
        let text = "<think>\nhello</think>\n\nanswer";
        let want = parse_completion(text, true);
        assert_eq!(want.reasoning, "hello");
        assert_eq!(want.content, "answer");

        let mut parser = QwenStreamParser::new(true);
        let mut events = parser.feed("<think>");
        events.extend(parser.feed("\nhello</think>\n\nanswer"));
        events.extend(parser.finish());
        let got = parsed_from(events);
        assert_eq!(
            got.reasoning, want.reasoning,
            "the template newline arrived in the chunk after <think>"
        );
        assert_eq!(got.content, want.content);

        let mut parser = QwenStreamParser::new(true);
        let mut events = parser.feed("<think>");
        events.extend(parser.feed("\nhello"));
        events.extend(parser.finish());
        let got = parsed_from(events);
        assert_eq!(
            got.reasoning, "hello",
            "an unclosed think block still drops the template newline from a later chunk"
        );
        assert!(got.content.is_empty());
    }

    #[test]
    fn a_second_think_tag_stays_in_reasoning_at_every_split() {
        // The template echo is one `<think>` and one newline. Another `<think>` is the model's
        // text. It stays when it shares a buffer with `</think>`, and when a split emits it first.
        for (text, reasoning) in [
            ("<think><think>\nhello</think>\n\nanswer", "<think>\nhello"),
            (
                "<think>\n<think>\nhello</think>\n\nanswer",
                "<think>\nhello",
            ),
            ("hello<think>\nmore</think>\n\nanswer", "hello<think>\nmore"),
            (
                "<think>\nsee <think> tag</think>\n\nanswer",
                "see <think> tag",
            ),
        ] {
            let want = parse_completion(text, true);
            assert_eq!(want.reasoning, reasoning, "{text}");
            assert_eq!(want.content, "answer", "{text}");
            let mut boundaries: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
            boundaries.push(text.len());
            for split in boundaries {
                let mut parser = QwenStreamParser::new(true);
                let mut events = parser.feed(&text[..split]);
                events.extend(parser.feed(&text[split..]));
                events.extend(parser.finish());
                let got = parsed_from(events);
                assert_eq!(
                    got.reasoning, want.reasoning,
                    "split at byte {split} of {text}"
                );
                assert_eq!(got.content, want.content, "split at byte {split} of {text}");
            }
        }
    }

    #[test]
    fn an_engine_error_flushes_a_held_think_prefix() {
        let engine = QwenResponseEngine::new(Arc::new(HeldThenError {
            pieces: vec!["<thi".to_owned()],
        }));
        let events =
            futures::executor::block_on(engine.generate(request(true)).collect::<Vec<_>>());
        let reasoning_at = events
            .iter()
            .position(|event| matches!(event, EngineEvent::ReasoningDelta(text) if text == "<thi"));
        let error_at = events.iter().position(|event| {
            matches!(
                event,
                EngineEvent::Error { code, .. } if code == "engine"
            )
        });
        assert!(
            reasoning_at.is_some(),
            "a held prefix of <think> was dropped when the engine errored: {events:?}"
        );
        assert!(
            error_at.is_some(),
            "the engine error must still be delivered: {events:?}"
        );
        assert!(
            reasoning_at.unwrap() < error_at.unwrap(),
            "the held prefix must be flushed before the error: {events:?}"
        );

        let engine = QwenResponseEngine::new(Arc::new(HeldThenError {
            pieces: vec!["hello</thin".to_owned()],
        }));
        let events =
            futures::executor::block_on(engine.generate(request(true)).collect::<Vec<_>>());
        let mut reasoning = String::new();
        let mut saw_error = false;
        let mut reasoning_before_error = false;
        for event in &events {
            match event {
                EngineEvent::ReasoningDelta(text) => {
                    if !saw_error {
                        reasoning_before_error = true;
                    }
                    reasoning.push_str(text);
                }
                EngineEvent::Error { .. } => saw_error = true,
                _ => {}
            }
        }
        assert!(
            saw_error,
            "the engine error must still be delivered: {events:?}"
        );
        assert!(
            reasoning_before_error,
            "held reasoning bytes must be flushed before the error: {events:?}"
        );
        assert_eq!(
            reasoning, "hello</thin",
            "a held suffix of </think> must not be swallowed on error"
        );
    }

    /// Emits content pieces and then a terminal engine error. No `Finished` follows.
    struct HeldThenError {
        pieces: Vec<String>,
    }

    impl InferenceEngine for HeldThenError {
        fn model_id(&self) -> &str {
            "qwen"
        }

        fn generate(
            &self,
            _request: EngineRequest,
        ) -> futures::stream::BoxStream<'static, EngineEvent> {
            let mut events = Vec::new();
            for piece in &self.pieces {
                events.push(EngineEvent::ContentDelta(piece.clone()));
            }
            events.push(EngineEvent::Error {
                message: "device fault".to_owned(),
                code: "engine".to_owned(),
            });
            Box::pin(futures::stream::iter(events))
        }

        fn cluster_stats(&self) -> crate::engine::ClusterStatsSnapshot {
            crate::engine::ClusterStatsSnapshot::default()
        }
    }

    fn parsed_from(events: Vec<QwenEvent>) -> ParsedQwenCompletion {
        let mut got = ParsedQwenCompletion {
            reasoning: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
        };
        for event in events {
            match event {
                QwenEvent::Reasoning(text) => got.reasoning.push_str(&text),
                QwenEvent::Content(text) => got.content.push_str(&text),
                QwenEvent::ArgumentFragment { .. } => {}
            }
        }
        got
    }

    #[test]
    fn every_split_boundary_reassembles_the_same_answer() {
        let text = format!(
            "reasoning first\n</think>\n\nI will check.\n\n{}",
            call(
                "search",
                &format!(
                    "{}{}",
                    parameter("query", "a \"quoted\" value"),
                    parameter("limit", "{\"nested\": [1, 2]}")
                )
            )
        );
        let want = parse_completion(&text, true);
        let mut boundaries: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
        boundaries.push(text.len());
        for split in boundaries {
            let mut parser = QwenStreamParser::new(true);
            let mut events = parser.feed(&text[..split]);
            events.extend(parser.feed(&text[split..]));
            events.extend(parser.finish());
            let mut got = ParsedQwenCompletion {
                reasoning: String::new(),
                content: String::new(),
                tool_calls: Vec::new(),
            };
            for event in events {
                match event {
                    QwenEvent::Reasoning(text) => got.reasoning.push_str(&text),
                    QwenEvent::Content(text) => got.content.push_str(&text),
                    QwenEvent::ArgumentFragment {
                        index,
                        name,
                        arguments,
                    } => {
                        assert_eq!(index, got.tool_calls.len());
                        got.tool_calls.push(ParsedQwenToolCall { name, arguments });
                    }
                }
            }
            assert_eq!(got, want, "split at byte {split}");
        }
    }

    fn streamed(text: &str, thinking: bool, splits: &[usize]) -> ParsedQwenCompletion {
        let mut parser = QwenStreamParser::new(thinking);
        let mut events = Vec::new();
        let mut start = 0usize;
        for &split in splits {
            events.extend(parser.feed(&text[start..split]));
            start = split;
        }
        events.extend(parser.feed(&text[start..]));
        events.extend(parser.finish());
        let mut got = ParsedQwenCompletion {
            reasoning: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
        };
        for event in events {
            match event {
                QwenEvent::Reasoning(text) => got.reasoning.push_str(&text),
                QwenEvent::Content(text) => got.content.push_str(&text),
                QwenEvent::ArgumentFragment {
                    index,
                    name,
                    arguments,
                } => {
                    assert_eq!(index, got.tool_calls.len());
                    got.tool_calls.push(ParsedQwenToolCall { name, arguments });
                }
            }
        }
        got
    }

    #[test]
    fn tricky_answers_match_the_one_shot_parse_at_every_split() {
        let texts = [
            "<think>\nhello</think>\n\nanswer".to_owned(),
            format!(
                "<think>\nreason</think>\n\n{}\n{}",
                call(
                    "first",
                    &parameter("x", "{\"nested\": {\"text\": \"a\\\"b\\\\c\"}}")
                ),
                call("second", &parameter("y", "[1, 2.5, true, null]"))
            ),
            format!(
                "pre{}post",
                call("only", &parameter("v", "value with spaces"))
            ),
            "<tool_call>\n<function=broken>\n".to_owned(),
            "<tool_call>\n<function=a>\n<parameter=x>\nvalue".to_owned(),
            "<think>\nunclosed".to_owned(),
            "<think>".to_owned(),
            "<thi".to_owned(),
            "hello</think>\n\nplain".to_owned(),
            "<think></think>".to_owned(),
        ];
        for text in &texts {
            for thinking in [false, true] {
                let want = parse_completion(text, thinking);
                let boundaries: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
                let mut splits: Vec<Vec<usize>> =
                    boundaries.iter().map(|&split| vec![split]).collect();
                splits.push(boundaries.clone());
                for split_list in splits {
                    let got = streamed(text, thinking, &split_list);
                    assert_eq!(
                        got, want,
                        "text={text:?} thinking={thinking} splits={split_list:?}"
                    );
                }
            }
        }
    }
}
