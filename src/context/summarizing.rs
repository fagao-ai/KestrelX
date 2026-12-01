use std::sync::Arc;

use async_trait::async_trait;
use tracing::Instrument;

use crate::{
    Compression, CompressionContext, CompressionRequest, ContextCompressor, Error, FinishReason,
    Message, Model, ModelRequest, Result, Role, TokenCounter, ToolChoice, Usage,
};

use super::{
    SlidingWindowCompressor,
    compress::{is_context_overflow, remove_oldest_atomic_unit, split_to_budget, summary_message},
};

const SUMMARY_INSTRUCTION: &str = "You are performing a CONTEXT CHECKPOINT COMPACTION. \
Create a handoff summary for another LLM that will resume this task. Include current progress \
and key decisions, important constraints and user preferences, unresolved or next steps, and \
critical facts, identifiers, tool results, or references. Be concise and structured. Do not \
call tools, continue the task, or invent details. Return only the summary.";

/// Compresses old history into a model-generated summary.
///
/// The newest messages stay verbatim. If summarization fails, the compressor
/// can fall back to [`SlidingWindowCompressor`]-style truncation. The summary
/// request reuses the normal fixed prompt, full history, and tool definitions
/// so prefix caches are not discarded before compaction.
pub struct SummarizingCompressor {
    model: Arc<dyn Model>,
    max_tokens: usize,
    summary_tokens: usize,
    fallback_to_sliding: bool,
}

impl std::fmt::Debug for SummarizingCompressor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SummarizingCompressor")
            .field("model", &self.model.name())
            .field("max_tokens", &self.max_tokens)
            .field("summary_tokens", &self.summary_tokens)
            .field("fallback_to_sliding", &self.fallback_to_sliding)
            .finish()
    }
}

impl SummarizingCompressor {
    /// Creates a summarizer using `model` for summaries.
    pub fn new(model: Arc<dyn Model>, max_tokens: usize) -> Self {
        Self {
            model,
            max_tokens: max_tokens.max(1),
            summary_tokens: 512,
            fallback_to_sliding: true,
        }
    }

    /// Sets the expected summary size used to reserve history budget.
    ///
    /// This is a planning hint, not a hard output cap. Generated summaries are
    /// never text-truncated.
    pub fn with_summary_tokens(mut self, tokens: usize) -> Self {
        self.summary_tokens = tokens.max(32);
        self
    }

    /// Enables or disables deterministic truncation on summarizer failure.
    pub fn with_fallback(mut self, enabled: bool) -> Self {
        self.fallback_to_sliding = enabled;
        self
    }

    async fn summarize(
        &self,
        context: &CompressionContext,
        history: &[Message],
        counter: &dyn TokenCounter,
    ) -> (Result<String>, Usage) {
        let mut history = history.to_vec();
        let instruction = Message::user(SUMMARY_INSTRUCTION);
        let mut usage = Usage::default();
        let limit = self.summarize_input_limit(context);

        loop {
            if let Some(limit) = limit {
                while request_tokens(counter, context, &history, &instruction) > limit {
                    if !remove_oldest_atomic_unit(&mut history) {
                        return (
                            Err(Error::Context(format!(
                                "fixed prompt and tools need {} tokens, but the summary request \
                                 limit is {limit}",
                                request_tokens(counter, context, &history, &instruction)
                            ))),
                            usage,
                        );
                    }
                }
            }

            let mut messages = context.fixed_messages.clone();
            messages.extend(history.iter().cloned());
            messages.push(instruction.clone());
            let request = ModelRequest {
                messages,
                tools: context.tools.clone(),
                tool_choice: ToolChoice::None,
                temperature: None,
                max_tokens: None,
            };
            let span = tracing::info_span!(
                "model.call",
                purpose = "context_compression",
                model = %self.model.name(),
                messages = history.len(),
                tools = context.tools.len(),
                overflow_retry = tracing::field::Empty,
                input_tokens = tracing::field::Empty,
                output_tokens = tracing::field::Empty,
                cached_input_tokens = tracing::field::Empty,
                cache_write_input_tokens = tracing::field::Empty,
                finish_reason = tracing::field::Empty
            );
            let response = self.model.complete(request).instrument(span.clone()).await;
            let response = match response {
                Ok(response) => response,
                Err(error)
                    if is_context_overflow(&error) && remove_oldest_atomic_unit(&mut history) =>
                {
                    span.record("overflow_retry", true);
                    continue;
                }
                Err(error) => {
                    return (
                        Err(Error::Model(format!(
                            "context summarization failed: {error}"
                        ))),
                        usage,
                    );
                }
            };

            usage += response.usage;
            span.record("input_tokens", response.usage.input_tokens);
            span.record("output_tokens", response.usage.output_tokens);
            span.record("cached_input_tokens", response.usage.cached_input_tokens);
            span.record(
                "cache_write_input_tokens",
                response.usage.cache_write_input_tokens,
            );
            span.record("finish_reason", format!("{:?}", response.finish_reason));
            if response.finish_reason != FinishReason::Stop {
                return (
                    Err(Error::Model(format!(
                        "summarizer returned incomplete or unsupported finish reason: {:?}",
                        response.finish_reason
                    ))),
                    usage,
                );
            }

            if response.message.role != Role::Assistant {
                return (
                    Err(Error::Model(format!(
                        "summarizer returned a non-assistant message: {:?}",
                        response.message.role
                    ))),
                    usage,
                );
            }

            let summary = response.message.text().trim().to_owned();
            if summary.is_empty() {
                return (
                    Err(Error::Model(
                        "summarizer returned an empty response".to_owned(),
                    )),
                    usage,
                );
            }
            return (Ok(summary), usage);
        }
    }

    fn summarize_input_limit(&self, context: &CompressionContext) -> Option<usize> {
        let summarizer_limit = self
            .model
            .context_window()
            .map(|window| window.saturating_sub(self.summary_tokens));
        match (context.model_input_tokens, summarizer_limit) {
            (Some(agent), Some(summarizer)) => Some(agent.min(summarizer)),
            (Some(agent), None) => Some(agent),
            (None, Some(summarizer)) => Some(summarizer),
            (None, None) => None,
        }
    }
}

fn request_tokens(
    counter: &dyn TokenCounter,
    context: &CompressionContext,
    history: &[Message],
    instruction: &Message,
) -> usize {
    counter.count_messages(&context.fixed_messages)
        + counter.count_tools(&context.tools)
        + counter.count_messages(history)
        + counter.count_messages(std::slice::from_ref(instruction))
}

#[async_trait]
impl ContextCompressor for SummarizingCompressor {
    fn max_input_tokens(&self) -> Option<usize> {
        Some(self.max_tokens)
    }

    async fn compress(&self, request: CompressionRequest) -> Result<Compression> {
        self.compress_with_context(request, CompressionContext::default())
            .await
    }

    async fn compress_with_context(
        &self,
        request: CompressionRequest,
        context: CompressionContext,
    ) -> Result<Compression> {
        let before_tokens = request.token_counter.count_messages(&request.messages);
        if before_tokens <= request.budget_tokens || request.messages.is_empty() {
            return Ok(Compression {
                messages: request.messages,
                removed_messages: 0,
                summary: None,
                summarized: false,
                before_tokens,
                after_tokens: before_tokens,
                usage: Usage::default(),
            });
        }

        let summary_reserve = self.summary_tokens.min(request.budget_tokens / 3);
        let split = split_to_budget(
            &request.messages,
            request.budget_tokens.saturating_sub(summary_reserve),
            request.token_counter.as_ref(),
        );

        if split.removed_messages == 0 {
            if self.fallback_to_sliding {
                return SlidingWindowCompressor::new(request.budget_tokens).compress_with(
                    request.messages,
                    request.budget_tokens,
                    request.token_counter,
                );
            }
            return Err(Error::Context(format!(
                "the newest conversation group needs about {} tokens, but only {} are available",
                split.kept_tokens, request.budget_tokens
            )));
        }

        let (generated, usage) = self
            .summarize(&context, &request.messages, request.token_counter.as_ref())
            .await;
        let summary = match generated {
            Ok(summary) => summary,
            Err(_) if self.fallback_to_sliding => {
                let mut fallback = SlidingWindowCompressor::new(request.budget_tokens)
                    .compress_with(
                        request.messages,
                        request.budget_tokens,
                        request.token_counter.clone(),
                    )?;
                fallback.usage = usage;
                return Ok(fallback);
            }
            Err(error) => return Err(error),
        };

        let mut kept = split.kept;
        let (compacted, after_tokens) = loop {
            let mut compacted = Vec::with_capacity(kept.len() + 1);
            compacted.push(summary_message(&summary));
            compacted.extend(kept.iter().cloned());
            let after_tokens = request.token_counter.count_messages(&compacted);
            if after_tokens <= request.budget_tokens {
                break (compacted, after_tokens);
            }
            if !remove_oldest_atomic_unit(&mut kept) {
                if self.fallback_to_sliding {
                    let mut fallback = SlidingWindowCompressor::new(request.budget_tokens)
                        .compress_with(
                            request.messages,
                            request.budget_tokens,
                            request.token_counter,
                        )?;
                    fallback.usage = usage;
                    return Ok(fallback);
                }
                return Err(Error::Context(format!(
                    "summary needs {after_tokens} tokens, but only {} are available",
                    request.budget_tokens
                )));
            }
        };
        let removed_messages = request.messages.len().saturating_sub(kept.len());

        Ok(Compression {
            messages: compacted,
            removed_messages,
            summary: Some(summary),
            summarized: true,
            before_tokens,
            after_tokens,
            usage,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    struct FixedContextModel(usize);

    #[async_trait]
    impl Model for FixedContextModel {
        fn name(&self) -> &str {
            "fixed-context"
        }

        fn context_window(&self) -> Option<usize> {
            Some(self.0)
        }

        async fn complete(&self, _request: ModelRequest) -> Result<crate::ModelResponse> {
            unreachable!("the context-limit unit test does not call the model")
        }
    }

    struct OverflowOnceModel {
        calls: Mutex<usize>,
        requests: Mutex<Vec<ModelRequest>>,
    }

    #[async_trait]
    impl Model for OverflowOnceModel {
        fn name(&self) -> &str {
            "overflow-once"
        }

        async fn complete(&self, request: ModelRequest) -> Result<crate::ModelResponse> {
            self.requests.lock().unwrap().push(request);
            let mut calls = self.calls.lock().unwrap();
            *calls += 1;
            if *calls == 1 {
                return Err(Error::ContextWindowExceeded("too many tokens".to_owned()));
            }
            Ok(crate::ModelResponse {
                message: Message::assistant("summary"),
                finish_reason: FinishReason::Stop,
                usage: Usage::default(),
                model: Some("overflow-once".to_owned()),
                raw: None,
            })
        }
    }

    #[test]
    fn summary_limit_uses_the_smaller_model_window() {
        let context = CompressionContext {
            model_input_tokens: Some(800),
            ..Default::default()
        };
        let small = SummarizingCompressor::new(Arc::new(FixedContextModel(1_000)), 5_000);
        assert_eq!(small.summarize_input_limit(&context), Some(488));

        let large = SummarizingCompressor::new(Arc::new(FixedContextModel(2_000)), 5_000);
        assert_eq!(large.summarize_input_limit(&context), Some(800));
    }

    #[tokio::test]
    async fn retries_overflow_without_splitting_tool_groups() {
        let model = Arc::new(OverflowOnceModel {
            calls: Mutex::new(0),
            requests: Mutex::new(Vec::new()),
        });
        let compressor = SummarizingCompressor::new(model.clone(), 300).with_summary_tokens(32);
        let messages = vec![
            Message::user(format!(
                "old user context that should be removed first {}",
                "old ".repeat(500)
            )),
            Message::assistant_with_tool_calls(
                "",
                vec![crate::ToolCall {
                    id: "call-1".to_owned(),
                    name: "echo".to_owned(),
                    arguments: serde_json::json!({ "text": "hello" }),
                }],
            ),
            Message::tool_result("call-1", "tool output"),
            Message::user("latest"),
        ];

        let compression = compressor
            .compress(CompressionRequest {
                messages,
                budget_tokens: 300,
                token_counter: Arc::new(crate::HeuristicTokenCounter),
            })
            .await
            .unwrap();
        assert!(compression.summarized);

        let requests = model.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        let retried = &requests[1];
        assert_eq!(retried.messages[0].role, crate::Role::Assistant);
        assert_eq!(retried.messages[0].tool_calls[0].id, "call-1");
        assert_eq!(retried.messages[1].role, crate::Role::Tool);
        assert_eq!(retried.messages[1].tool_call_id.as_deref(), Some("call-1"));
    }
}
