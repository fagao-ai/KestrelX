use std::sync::Arc;

use async_trait::async_trait;

use crate::{
    Compression, CompressionRequest, ContextCompressor, Error, Message, Result, TokenCounter,
};

use super::compress::{omission_marker, remove_oldest_atomic_unit, split_to_budget};

/// Keeps the newest atomic message groups that fit in the budget.
///
/// This is deterministic, dependency-free, and does not call a model. Older
/// history is replaced with a short omission marker.
#[derive(Debug, Clone)]
pub struct SlidingWindowCompressor {
    max_tokens: usize,
}

impl SlidingWindowCompressor {
    /// Creates a compressor with a fallback history budget.
    pub fn new(max_tokens: usize) -> Self {
        Self {
            max_tokens: max_tokens.max(1),
        }
    }
}

#[async_trait]
impl ContextCompressor for SlidingWindowCompressor {
    fn max_input_tokens(&self) -> Option<usize> {
        Some(self.max_tokens)
    }

    async fn compress(&self, request: CompressionRequest) -> Result<Compression> {
        compress_with_counter(request)
    }
}

fn compress_with_counter(request: CompressionRequest) -> Result<Compression> {
    let CompressionRequest {
        messages,
        budget_tokens,
        token_counter,
    } = request;
    let before_tokens = token_counter.count_messages(&messages);
    if before_tokens <= budget_tokens || messages.is_empty() {
        return Ok(Compression {
            messages,
            removed_messages: 0,
            summary: None,
            summarized: false,
            before_tokens,
            after_tokens: before_tokens,
            usage: Default::default(),
        });
    }

    let marker_reserve = 32.min(budget_tokens / 4);
    let split = split_to_budget(
        &messages,
        budget_tokens.saturating_sub(marker_reserve),
        token_counter.as_ref(),
    );
    if split.removed_messages == 0 {
        return Err(Error::Context(format!(
            "the newest conversation group needs about {} tokens, but only {} are available",
            split.kept_tokens, budget_tokens
        )));
    }

    let mut kept = split.kept;
    let (marker, compacted, after_tokens) = loop {
        let removed_messages = messages.len().saturating_sub(kept.len());
        let marker = omission_marker(removed_messages);
        let mut compacted = Vec::with_capacity(kept.len() + 1);
        compacted.push(Message::user(marker.clone()).with_name(crate::CONTEXT_MESSAGE_NAME));
        compacted.extend(kept.iter().cloned());
        let after_tokens = token_counter.count_messages(&compacted);
        if after_tokens <= budget_tokens {
            break (marker, compacted, after_tokens);
        }
        if !remove_oldest_atomic_unit(&mut kept) {
            return Err(Error::Context(format!(
                "compaction marker and newest conversation group need {after_tokens} tokens, \
                 but only {budget_tokens} are available"
            )));
        }
    };

    Ok(Compression {
        messages: compacted,
        removed_messages: messages.len().saturating_sub(kept.len()),
        summary: Some(marker),
        summarized: false,
        before_tokens,
        after_tokens,
        usage: Default::default(),
    })
}

impl SlidingWindowCompressor {
    pub(crate) fn compress_with(
        &self,
        messages: Vec<Message>,
        budget_tokens: usize,
        token_counter: Arc<dyn TokenCounter>,
    ) -> Result<Compression> {
        compress_with_counter(CompressionRequest {
            messages,
            budget_tokens,
            token_counter,
        })
    }
}
