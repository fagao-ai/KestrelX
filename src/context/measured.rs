use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use crate::{
    Error, FinishReason, Message, Model, ModelRequest, Result, Role, ToolChoice, ToolSpec, Usage,
};

use super::compress::{is_context_overflow, summary_message};

const SUMMARY_INSTRUCTION: &str = "You are performing a CONTEXT CHECKPOINT COMPACTION. \
Create a handoff summary for another LLM that will resume this task. Include current progress, \
key decisions, constraints and user preferences, unresolved work, and critical identifiers, \
tool results, or references. Be concise and structured. Do not call tools, continue the task, \
or invent details. Return only the summary.";

const OMITTED_NOTE: &str = "\n\nSome older history was omitted because it did not fit in the \
summarizer context window. Do not claim to know omitted details.";

pub(crate) fn build_compacted_context(
    history: &[Message],
    summary: &str,
    keep_exchanges: usize,
) -> Result<(Vec<Message>, usize, usize)> {
    let starts = user_exchange_starts(history);
    if starts.is_empty() {
        return Err(Error::Context(
            "cannot compact history without a real user exchange".to_owned(),
        ));
    }

    // At least one older exchange must be folded into the summary for compaction
    // to make progress. The configured count is therefore capped at len - 1.
    let keep = keep_exchanges.min(starts.len().saturating_sub(1));
    let tail_start = if keep == 0 {
        history.len()
    } else {
        starts[starts.len() - keep]
    };

    let mut messages = Vec::with_capacity(history.len() - tail_start + 1);
    messages.push(summary_message(summary));
    messages.extend(history[tail_start..].iter().cloned());
    Ok((messages, tail_start, keep))
}

pub(crate) struct SummaryResult {
    pub summary: String,
    pub usage: Usage,
    pub covered_exchanges: usize,
    pub trimmed: bool,
}

pub(crate) async fn summarize_history(
    model: &dyn Model,
    fixed_messages: &[Message],
    tools: &[ToolSpec],
    history: &[Message],
    cancellation: &CancellationToken,
) -> Result<SummaryResult> {
    let mut scope = history.to_vec();
    let mut omitted = false;
    let mut attempts = 0usize;

    loop {
        attempts += 1;
        let instruction = if omitted {
            format!("{SUMMARY_INSTRUCTION}{OMITTED_NOTE}")
        } else {
            SUMMARY_INSTRUCTION.to_owned()
        };
        let mut messages = fixed_messages.to_vec();
        messages.extend(scope.iter().cloned());
        messages.push(Message::user(instruction));
        let request = ModelRequest {
            messages,
            tools: tools.to_vec(),
            tool_choice: ToolChoice::None,
            temperature: None,
            max_tokens: None,
        };
        let span = tracing::info_span!(
            "model.call",
            purpose = "context_compression",
            model = %model.name(),
            messages = scope.len(),
            tools = tools.len(),
            attempt = attempts,
            omitted_history = omitted,
            input_tokens = tracing::field::Empty,
            output_tokens = tracing::field::Empty,
            cached_input_tokens = tracing::field::Empty,
            cache_write_input_tokens = tracing::field::Empty,
            context_tokens = tracing::field::Empty,
            finish_reason = tracing::field::Empty
        );
        let response = tokio::select! {
            biased;
            _ = cancellation.cancelled() => return Err(Error::Cancelled),
            response = model.complete(request).instrument(span.clone()) => response,
        };
        let response = match response {
            Ok(response) => response,
            Err(error) if is_context_overflow(&error) && drop_oldest_exchange(&mut scope) => {
                omitted = true;
                continue;
            }
            Err(error) => return Err(error),
        };

        span.record("input_tokens", response.usage.input_tokens);
        span.record("output_tokens", response.usage.output_tokens);
        span.record("cached_input_tokens", response.usage.cached_input_tokens);
        span.record(
            "cache_write_input_tokens",
            response.usage.cache_write_input_tokens,
        );
        span.record("context_tokens", response.usage.context_tokens);
        span.record("finish_reason", format!("{:?}", response.finish_reason));

        if response.finish_reason != FinishReason::Stop {
            return Err(Error::Model(format!(
                "summarizer returned incomplete or unsupported finish reason: {:?}",
                response.finish_reason
            )));
        }
        if response.message.role != Role::Assistant {
            return Err(Error::Model(format!(
                "summarizer returned a non-assistant message: {:?}",
                response.message.role
            )));
        }
        let summary = response.message.text().trim().to_owned();
        if summary.is_empty() {
            return Err(Error::Model(
                "summarizer returned an empty response".to_owned(),
            ));
        }
        return Ok(SummaryResult {
            summary,
            usage: response.usage,
            covered_exchanges: user_exchange_starts(&scope).len(),
            trimmed: omitted,
        });
    }
}

fn user_exchange_starts(messages: &[Message]) -> Vec<usize> {
    messages
        .iter()
        .enumerate()
        .filter_map(|(index, message)| {
            (message.role == Role::User && !message.is_context_marker()).then_some(index)
        })
        .collect()
}

fn drop_oldest_exchange(messages: &mut Vec<Message>) -> bool {
    let starts = user_exchange_starts(messages);
    match starts.as_slice() {
        [first, second, ..] => {
            let start = if *first > 0 { *first } else { 0 };
            messages.drain(start..*second);
            true
        }
        [first, ..] if *first > 0 => {
            messages.drain(..*first);
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exchange(user: &str, assistant: &str) -> Vec<Message> {
        vec![Message::user(user), Message::assistant(assistant)]
    }

    #[test]
    fn keeps_the_requested_number_of_complete_user_exchanges() {
        let history = exchange("u1", "a1")
            .into_iter()
            .chain(exchange("u2", "a2"))
            .chain(exchange("u3", "a3"))
            .collect::<Vec<_>>();
        let (compacted, removed, kept) = build_compacted_context(&history, "summary", 2).unwrap();
        assert_eq!(removed, 2);
        assert_eq!(kept, 2);
        assert!(compacted[0].is_context_marker());
        assert_eq!(compacted[1].text(), "u2");
        assert_eq!(compacted[3].text(), "u3");
    }

    #[test]
    fn summary_overflow_drops_oldest_exchanges_without_splitting_a_turn() {
        let mut history = exchange("u1", "a1")
            .into_iter()
            .chain(exchange("u2", "a2"))
            .chain(exchange("u3", "a3"))
            .collect::<Vec<_>>();

        assert!(drop_oldest_exchange(&mut history));
        assert_eq!(history[0].text(), "u2");
        assert_eq!(history[1].text(), "a2");
        assert!(drop_oldest_exchange(&mut history));
        assert_eq!(history[0].text(), "u3");
        assert!(!drop_oldest_exchange(&mut history));
    }
}
