mod support;

use std::sync::Arc;

use kestrel::{
    Agent, AgentEventKind, CompressionRequest, ContextCompressor, HeuristicTokenCounter,
    InMemoryMemory, InMemorySessionStore, Memory, MemoryCategory, MemoryEntry, MemoryOptions,
    Message, ModelResponse, RunOptions, Session, SlidingWindowCompressor, SummarizingCompressor,
    Usage,
};
use support::{
    BlockingModel, ScriptedModel, ScriptedOutcomeModel, SummaryThenBlockingModel, text_response,
};
use tokio_util::sync::CancellationToken;

fn long_history() -> Session {
    let mut session = Session::new();
    for index in 0..12 {
        session.push(Message::user(format!(
            "Earlier user message {index} with enough text to consume context tokens."
        )));
        session.push(Message::assistant(format!(
            "Earlier assistant response {index} with enough text to consume context tokens."
        )));
    }
    session
}

fn response_with_context(text: &str, context_tokens: u32) -> ModelResponse {
    let mut response = text_response(text);
    response.usage.context_tokens = context_tokens;
    response
}

fn exchanges(count: usize) -> Session {
    let mut session = Session::new();
    for index in 0..count {
        session.push(Message::user(format!("question {index}")));
        session.push(Message::assistant(format!("answer {index}")));
    }
    session
}

#[tokio::test]
async fn proactively_compacts_at_the_measured_threshold() {
    let model = Arc::new(ScriptedModel::new([
        response_with_context("first answer", 750),
        response_with_context("summary of the conversation", 40),
        response_with_context("second answer", 120),
    ]));
    let (sender, mut receiver) = kestrel::event_channel();
    let agent = Agent::builder(model.clone())
        .context_window(1_000)
        .reserve_output_tokens(100)
        .max_output_tokens(300)
        .compact_threshold_percent(85)
        .keep_recent_exchanges(2)
        .event_sink(Arc::new(sender))
        .build()
        .unwrap();

    agent.run("first question").await.unwrap();
    assert_eq!(agent.session().await.measured_context.unwrap().tokens, 750);

    let output = agent.run("second question").await.unwrap();
    let requests = model.requests();
    assert_eq!(requests.len(), 3);
    assert!(
        requests[1]
            .messages
            .last()
            .unwrap()
            .text()
            .contains("CONTEXT CHECKPOINT COMPACTION")
    );
    let compacted_messages = &requests[2].messages;
    assert!(compacted_messages.iter().any(Message::is_context_marker));
    assert!(
        compacted_messages
            .iter()
            .any(|message| message.text() == "second question")
    );
    assert_eq!(output.text, "second answer");
    assert_eq!(agent.session().await.measured_context.unwrap().tokens, 120);

    let mut compressed = None;
    while let Ok(event) = receiver.try_recv() {
        if let AgentEventKind::ContextCompressed {
            before_tokens,
            after_tokens,
            summarized,
            trigger,
            kept_exchanges,
            summary_trimmed,
            ..
        } = event.kind
        {
            compressed = Some((
                before_tokens,
                after_tokens,
                summarized,
                trigger,
                kept_exchanges,
                summary_trimmed,
            ));
        }
    }
    assert_eq!(
        compressed,
        Some((
            750,
            120,
            true,
            kestrel::CompactionTrigger::Proactive,
            1,
            false,
        ))
    );
}

#[tokio::test]
async fn auto_compaction_can_be_disabled() {
    let model = Arc::new(ScriptedModel::new([
        response_with_context("first", 900),
        response_with_context("second", 910),
    ]));
    let agent = Agent::builder(model.clone())
        .context_window(1_000)
        .reserve_output_tokens(100)
        .max_output_tokens(100)
        .auto_compact(false)
        .build()
        .unwrap();

    agent.run("first question").await.unwrap();
    agent.run("second question").await.unwrap();
    assert_eq!(model.requests().len(), 2);
    assert!(
        !agent
            .messages()
            .await
            .iter()
            .any(Message::is_context_marker)
    );
}

#[tokio::test]
async fn compacts_and_retries_after_a_normal_request_overflow() {
    let model = Arc::new(ScriptedOutcomeModel::new([
        Err(kestrel::Error::ContextWindowExceeded(
            "too many tokens".to_owned(),
        )),
        Ok(response_with_context("summary", 20)),
        Ok(response_with_context("final answer", 80)),
    ]));
    let agent = Agent::builder(model.clone())
        .streaming(false)
        .build()
        .unwrap();

    let output = agent.run("question").await.unwrap();
    assert_eq!(output.text, "final answer");
    let requests = model.requests();
    assert_eq!(requests.len(), 3);
    assert!(requests[2].messages.iter().any(Message::is_context_marker));
    assert!(agent.messages().await[0].is_context_marker());
}

#[tokio::test]
async fn reduces_retained_exchanges_when_the_compacted_request_overflows() {
    let model = Arc::new(ScriptedOutcomeModel::new([
        Err(kestrel::Error::ContextWindowExceeded("first".to_owned())),
        Ok(response_with_context("summary", 20)),
        Err(kestrel::Error::ContextWindowExceeded("k=2".to_owned())),
        Ok(response_with_context("final", 80)),
    ]));
    let agent = Agent::builder(model.clone())
        .session(exchanges(3))
        .keep_recent_exchanges(2)
        .streaming(false)
        .build()
        .unwrap();

    let output = agent.run("latest").await.unwrap();
    assert_eq!(output.text, "final");
    let requests = model.requests();
    assert_eq!(requests.len(), 4);
    let final_messages = agent.messages().await;
    assert!(final_messages[0].is_context_marker());
    assert_eq!(final_messages[1].text(), "latest");
}

#[tokio::test]
async fn skips_retaining_the_same_exchange_boundary_twice() {
    let model = Arc::new(ScriptedOutcomeModel::new([
        Err(kestrel::Error::ContextWindowExceeded("first".to_owned())),
        Ok(response_with_context("summary", 20)),
        Err(kestrel::Error::ContextWindowExceeded("k=2".to_owned())),
        Ok(response_with_context("final", 80)),
    ]));
    let agent = Agent::builder(model.clone())
        .session(exchanges(1))
        .keep_recent_exchanges(2)
        .streaming(false)
        .build()
        .unwrap();

    agent.run("latest").await.unwrap();
    let requests = model.requests();
    assert_eq!(requests.len(), 4);
    assert!(agent.messages().await[0].is_context_marker());
}

#[tokio::test]
async fn errors_when_the_compacted_request_overflows_with_no_retained_exchanges() {
    let model = Arc::new(ScriptedOutcomeModel::new([
        Err(kestrel::Error::ContextWindowExceeded("first".to_owned())),
        Ok(response_with_context("summary", 20)),
        Err(kestrel::Error::ContextWindowExceeded("k=2".to_owned())),
        Err(kestrel::Error::ContextWindowExceeded("k=1".to_owned())),
        Err(kestrel::Error::ContextWindowExceeded("k=0".to_owned())),
    ]));
    let agent = Agent::builder(model)
        .session(exchanges(3))
        .keep_recent_exchanges(2)
        .streaming(false)
        .build()
        .unwrap();

    let error = agent.run("latest").await.unwrap_err();
    assert!(
        matches!(error, kestrel::Error::Context(message) if message.contains("no retained exchanges"))
    );
}

#[tokio::test]
async fn reuses_a_pending_summary_after_resume() {
    let store = Arc::new(InMemorySessionStore::new());
    let blocking = SummaryThenBlockingModel::new();
    let candidate_started = blocking.candidate_started();
    let first = Arc::new(
        Agent::builder(blocking)
            .session_id("pending-compaction")
            .session_store(store.clone())
            .streaming(false)
            .build()
            .unwrap(),
    );
    let cancellation = CancellationToken::new();
    let run = {
        let first = first.clone();
        let cancellation = cancellation.clone();
        tokio::spawn(async move {
            first
                .run_with(
                    "hello",
                    RunOptions::default().with_cancellation(cancellation),
                )
                .await
        })
    };
    candidate_started.notified().await;
    cancellation.cancel();
    assert!(matches!(run.await.unwrap(), Err(kestrel::Error::Cancelled)));

    let saved = store.require("pending-compaction").await.unwrap();
    let pending = saved.pending_compaction.expect("pending summary");
    assert_eq!(pending.usage.input_tokens, 30);
    assert_eq!(pending.usage.output_tokens, 5);

    let model = Arc::new(ScriptedModel::new([response_with_context(
        "resumed answer",
        100,
    )]));
    let resumed = Agent::builder(model.clone())
        .session_id("pending-compaction")
        .session_store(store)
        .streaming(false)
        .build()
        .unwrap();
    let output = resumed.resume().await.unwrap();
    assert_eq!(output.text, "resumed answer");
    assert_eq!(output.usage.input_tokens, 40);
    assert_eq!(output.usage.output_tokens, 10);
    assert!(
        model.requests()[0]
            .messages
            .iter()
            .any(Message::is_context_marker)
    );
    assert!(resumed.session().await.pending_compaction.is_none());
}

#[tokio::test]
async fn trims_the_oldest_exchange_when_the_summary_request_overflows() {
    let model = Arc::new(ScriptedOutcomeModel::new([
        Err(kestrel::Error::ContextWindowExceeded("first".to_owned())),
        Err(kestrel::Error::ContextWindowExceeded(
            "summary too long".to_owned(),
        )),
        Ok(response_with_context("summary", 20)),
        Ok(response_with_context("final", 80)),
    ]));
    let agent = Agent::builder(model.clone())
        .session(exchanges(3))
        .streaming(false)
        .build()
        .unwrap();

    agent.run("latest").await.unwrap();
    let requests = model.requests();
    assert_eq!(requests.len(), 4);
    let first_user_count = requests[1]
        .messages
        .iter()
        .filter(|message| message.role == kestrel::Role::User && !message.is_context_marker())
        .count();
    let retried_user_count = requests[2]
        .messages
        .iter()
        .filter(|message| message.role == kestrel::Role::User && !message.is_context_marker())
        .count();
    assert!(retried_user_count < first_user_count);
}

#[tokio::test]
async fn caps_retained_exchanges_to_the_summary_coverage() {
    let model = Arc::new(ScriptedOutcomeModel::new([
        Err(kestrel::Error::ContextWindowExceeded("first".to_owned())),
        Err(kestrel::Error::ContextWindowExceeded(
            "summary 1".to_owned(),
        )),
        Err(kestrel::Error::ContextWindowExceeded(
            "summary 2".to_owned(),
        )),
        Err(kestrel::Error::ContextWindowExceeded(
            "summary 3".to_owned(),
        )),
        Ok(response_with_context("summary", 20)),
        Ok(response_with_context("final", 80)),
    ]));
    let agent = Agent::builder(model.clone())
        .session(exchanges(4))
        .keep_recent_exchanges(2)
        .streaming(false)
        .build()
        .unwrap();

    agent.run("latest").await.unwrap();
    let messages = agent.messages().await;
    assert!(messages[0].is_context_marker());
    assert_eq!(messages[1].text(), "question 3");
    assert!(
        !messages
            .iter()
            .any(|message| message.text() == "question 2")
    );
}

#[tokio::test]
async fn rejects_an_invalid_runtime_context_window() {
    let model = Arc::new(ScriptedModel::new([]).with_context_window(1_000));
    let agent = Agent::builder(model.clone()).build().unwrap();

    let error = agent.run("hello").await.unwrap_err();
    assert!(
        matches!(error, kestrel::Error::Configuration(message) if message.contains("output reserve"))
    );
    assert!(model.requests().is_empty());
}

#[tokio::test]
async fn compacts_context_before_model_call() {
    let model = Arc::new(ScriptedModel::new([text_response("compacted run")]));
    let (sender, mut receiver) = kestrel::event_channel();
    let agent = Agent::builder(model.clone())
        .session(long_history())
        .compressor(Arc::new(SlidingWindowCompressor::new(220)))
        .event_sink(Arc::new(sender))
        .build()
        .unwrap();

    let session_id = agent.session().await.id;
    let output = agent.run("current question").await.unwrap();
    assert_eq!(output.session_id, session_id);
    let request = &model.requests()[0];
    assert!(request.messages.iter().any(|message| {
        message.role == kestrel::Role::User && message.text().contains("Context compacted")
    }));
    assert!(
        request
            .messages
            .iter()
            .any(|message| message.text() == "current question")
    );

    let session = agent.session().await;
    assert_eq!(session.messages[0].role, kestrel::Role::User);
    assert!(session.messages[0].text().contains("Context compacted"));
    assert!(session.messages[0].is_context_marker());

    let mut compressed = None;
    while let Ok(event) = receiver.try_recv() {
        if let AgentEventKind::ContextCompressed {
            before_tokens,
            after_tokens,
            ..
        } = event.kind
        {
            compressed = Some((before_tokens, after_tokens));
        }
    }
    let (before, after) = compressed.expect("compression event");
    assert!(after <= 220);
    assert!(before > after);
}

#[tokio::test]
async fn summarizes_old_history_with_a_model() {
    let summarizer = Arc::new(ScriptedModel::new([ModelResponse {
        message: Message::assistant("The user has been discussing context management."),
        finish_reason: kestrel::FinishReason::Stop,
        usage: Usage {
            input_tokens: 40,
            output_tokens: 8,
            cached_input_tokens: 32,
            cache_write_input_tokens: 4,
            ..Default::default()
        },
        model: Some("summary-model".to_owned()),
        raw: None,
    }]));
    let model = Arc::new(ScriptedModel::new([
        text_response("answer"),
        text_response("follow-up answer"),
    ]));
    let compressor = SummarizingCompressor::new(summarizer.clone(), 300).with_summary_tokens(64);
    let session = long_history();
    let original_messages = session.messages.clone();
    let echo = kestrel::function_tool(
        kestrel::ToolSpec::new(
            "echo",
            "Echo text",
            serde_json::json!({
                "type": "object",
                "properties": { "text": { "type": "string" } }
            }),
        ),
        |_arguments, _context| async move { Ok(kestrel::ToolOutput::new("ok")) },
    );
    let (sender, mut receiver) = kestrel::event_channel();
    let agent = Agent::builder(model.clone())
        .system_prompt("You are a precise assistant.")
        .tool(echo)
        .session(session)
        .compressor(Arc::new(compressor))
        .event_sink(Arc::new(sender))
        .build()
        .unwrap();

    let output = agent.run("next").await.unwrap();
    assert_eq!(summarizer.requests().len(), 1);
    let summary_request = &summarizer.requests()[0];
    assert_eq!(
        summary_request.messages[0].text(),
        "You are a precise assistant."
    );
    assert_eq!(
        &summary_request.messages[1..=original_messages.len()],
        original_messages.as_slice()
    );
    assert_eq!(
        summary_request.messages.last().unwrap().role,
        kestrel::Role::User
    );
    assert!(
        summary_request
            .messages
            .last()
            .unwrap()
            .text()
            .contains("CONTEXT CHECKPOINT COMPACTION")
    );
    assert_eq!(summary_request.tools[0].name, "echo");
    assert_eq!(summary_request.tool_choice, kestrel::ToolChoice::None);
    assert!(summary_request.temperature.is_none());
    assert!(summary_request.max_tokens.is_none());

    let request = &model.requests()[0];
    assert!(request.messages.iter().any(|message| {
        message.role == kestrel::Role::User
            && message.text().contains("Conversation summary")
            && message.text().contains("context management")
    }));
    assert_eq!(request.messages[0], summary_request.messages[0]);
    assert_eq!(request.tools, summary_request.tools);
    assert_eq!(output.usage.input_tokens, 50);
    assert_eq!(output.usage.output_tokens, 13);
    assert_eq!(output.usage.cached_input_tokens, 32);
    assert_eq!(output.usage.cache_write_input_tokens, 4);

    let mut compression_usage = None;
    while let Ok(event) = receiver.try_recv() {
        if let AgentEventKind::ContextCompressed { usage, .. } = event.kind {
            compression_usage = Some(usage);
        }
    }
    let compression_usage = compression_usage.expect("compression event");
    assert_eq!(compression_usage.input_tokens, 40);
    assert_eq!(compression_usage.output_tokens, 8);
    assert_eq!(compression_usage.cached_input_tokens, 32);
    assert_eq!(compression_usage.cache_write_input_tokens, 4);

    let first_request = model.requests()[0].messages.clone();
    agent.run("follow up").await.unwrap();
    let second_request = &model.requests()[1];
    assert_eq!(
        &second_request.messages[..first_request.len()],
        first_request.as_slice()
    );
    assert_eq!(summarizer.requests().len(), 1);
}

#[tokio::test]
async fn preserves_summary_usage_when_the_summary_is_empty() {
    let summarizer = Arc::new(ScriptedModel::new([ModelResponse {
        message: Message::assistant(""),
        finish_reason: kestrel::FinishReason::Stop,
        usage: Usage {
            input_tokens: 30,
            output_tokens: 6,
            cached_input_tokens: 20,
            cache_write_input_tokens: 2,
            ..Default::default()
        },
        model: Some("summary-model".to_owned()),
        raw: None,
    }]));
    let model = Arc::new(ScriptedModel::new([text_response("answer")]));
    let compressor = SummarizingCompressor::new(summarizer.clone(), 300).with_summary_tokens(64);
    let (sender, mut receiver) = kestrel::event_channel();
    let agent = Agent::builder(model.clone())
        .session(long_history())
        .compressor(Arc::new(compressor))
        .event_sink(Arc::new(sender))
        .build()
        .unwrap();

    let output = agent.run("next").await.unwrap();
    assert_eq!(summarizer.requests().len(), 1);
    assert!(
        model.requests()[0]
            .messages
            .iter()
            .any(|message| message.is_context_marker())
    );
    assert_eq!(output.usage.input_tokens, 40);
    assert_eq!(output.usage.output_tokens, 11);
    assert_eq!(output.usage.cached_input_tokens, 20);
    assert_eq!(output.usage.cache_write_input_tokens, 2);

    let mut compression_usage = None;
    while let Ok(event) = receiver.try_recv() {
        if let AgentEventKind::ContextCompressed { usage, .. } = event.kind {
            compression_usage = Some(usage);
        }
    }
    let compression_usage = compression_usage.expect("compression event");
    assert_eq!(compression_usage.input_tokens, 30);
    assert_eq!(compression_usage.output_tokens, 6);
    assert_eq!(compression_usage.cached_input_tokens, 20);
    assert_eq!(compression_usage.cache_write_input_tokens, 2);
}

#[tokio::test]
async fn rejects_an_incomplete_summary_and_preserves_its_usage() {
    let summarizer = Arc::new(ScriptedModel::new([ModelResponse {
        message: Message::assistant("partial summary"),
        finish_reason: kestrel::FinishReason::Length,
        usage: Usage {
            input_tokens: 25,
            output_tokens: 5,
            cached_input_tokens: 10,
            cache_write_input_tokens: 1,
            ..Default::default()
        },
        model: Some("summary-model".to_owned()),
        raw: None,
    }]));
    let model = Arc::new(ScriptedModel::new([text_response("answer")]));
    let compressor = SummarizingCompressor::new(summarizer, 300).with_summary_tokens(64);
    let agent = Agent::builder(model)
        .session(long_history())
        .compressor(Arc::new(compressor))
        .build()
        .unwrap();

    let output = agent.run("next").await.unwrap();
    assert_eq!(output.usage.input_tokens, 35);
    assert_eq!(output.usage.output_tokens, 10);
    assert_eq!(output.usage.cached_input_tokens, 10);
    assert_eq!(output.usage.cache_write_input_tokens, 1);
    let summary = &agent.session().await.messages[0];
    assert!(summary.is_context_marker());
    assert!(summary.text().contains("Context compacted"));
    assert!(!summary.text().contains("partial summary"));
}

#[tokio::test]
async fn ignores_non_assistant_summary_output() {
    let summarizer = Arc::new(ScriptedModel::new([ModelResponse {
        message: Message::user("not an assistant summary"),
        finish_reason: kestrel::FinishReason::Stop,
        usage: Usage {
            input_tokens: 15,
            output_tokens: 3,
            cached_input_tokens: 5,
            cache_write_input_tokens: 1,
            ..Default::default()
        },
        model: Some("summary-model".to_owned()),
        raw: None,
    }]));
    let model = Arc::new(ScriptedModel::new([text_response("answer")]));
    let compressor = SummarizingCompressor::new(summarizer, 300).with_summary_tokens(64);
    let agent = Agent::builder(model)
        .session(long_history())
        .compressor(Arc::new(compressor))
        .build()
        .unwrap();

    let output = agent.run("next").await.unwrap();
    assert_eq!(output.usage.input_tokens, 25);
    assert_eq!(output.usage.output_tokens, 8);
    let summary = &agent.session().await.messages[0];
    assert!(summary.is_context_marker());
    assert!(summary.text().contains("Context compacted"));
    assert!(!summary.text().contains("not an assistant summary"));
}

#[tokio::test]
async fn accepts_assistant_text_when_summary_also_contains_tool_calls() {
    let summarizer = Arc::new(ScriptedModel::new([ModelResponse {
        message: Message::assistant_with_tool_calls(
            "valid summary text",
            vec![kestrel::ToolCall {
                id: "unexpected-call".to_owned(),
                name: "echo".to_owned(),
                arguments: serde_json::json!({}),
            }],
        ),
        finish_reason: kestrel::FinishReason::Stop,
        usage: Usage::default(),
        model: Some("summary-model".to_owned()),
        raw: None,
    }]));
    let model = Arc::new(ScriptedModel::new([text_response("answer")]));
    let compressor = SummarizingCompressor::new(summarizer, 300).with_summary_tokens(64);
    let agent = Agent::builder(model)
        .session(long_history())
        .compressor(Arc::new(compressor))
        .build()
        .unwrap();

    agent.run("next").await.unwrap();
    let summary = &agent.session().await.messages[0];
    assert!(summary.is_context_marker());
    assert!(summary.text().contains("valid summary text"));
}

#[tokio::test]
async fn keeps_the_full_summary_and_shrinks_the_retained_tail() {
    let full_summary = "important facts and decisions. ".repeat(30);
    let summarizer = Arc::new(ScriptedModel::new([ModelResponse {
        message: Message::assistant(full_summary.clone()),
        finish_reason: kestrel::FinishReason::Stop,
        usage: Usage::default(),
        model: Some("summary-model".to_owned()),
        raw: None,
    }]));
    let model = Arc::new(ScriptedModel::new([text_response("answer")]));
    let compressor = SummarizingCompressor::new(summarizer.clone(), 300).with_summary_tokens(256);
    let agent = Agent::builder(model)
        .session(long_history())
        .compressor(Arc::new(compressor))
        .build()
        .unwrap();

    agent.run("next").await.unwrap();
    let summary = &agent.session().await.messages[0];
    assert!(summary.is_context_marker());
    assert!(summary.text().contains(full_summary.trim()));
}

#[tokio::test]
async fn falls_back_to_sliding_compression_when_summary_fails() {
    let summarizer = Arc::new(ScriptedModel::new([]));
    let model = Arc::new(ScriptedModel::new([text_response("answer")]));
    let compressor = SummarizingCompressor::new(summarizer, 300).with_summary_tokens(64);
    let agent = Agent::builder(model.clone())
        .session(long_history())
        .compressor(Arc::new(compressor))
        .build()
        .unwrap();

    agent.run("next").await.unwrap();
    let request = &model.requests()[0];
    assert!(request.messages.iter().any(|message| {
        message.role == kestrel::Role::User && message.text().contains("Context compacted")
    }));
}

#[tokio::test]
async fn preserves_compression_usage_when_resuming() {
    let summarizer = Arc::new(ScriptedModel::new([ModelResponse {
        message: Message::assistant("Checkpoint summary."),
        finish_reason: kestrel::FinishReason::Stop,
        usage: Usage {
            input_tokens: 40,
            output_tokens: 8,
            cached_input_tokens: 32,
            cache_write_input_tokens: 4,
            ..Default::default()
        },
        model: Some("summary-model".to_owned()),
        raw: None,
    }]));
    let blocking = BlockingModel::new();
    let started = blocking.started();
    let store = Arc::new(InMemorySessionStore::new());
    let mut session = long_history();
    session.id = "compression-resume".to_owned();
    let compressor = Arc::new(SummarizingCompressor::new(summarizer, 300).with_summary_tokens(64));
    let agent = Arc::new(
        Agent::builder(blocking)
            .session(session)
            .session_store(store.clone())
            .compressor(compressor)
            .build()
            .unwrap(),
    );
    let cancellation = CancellationToken::new();
    let run = {
        let agent = agent.clone();
        let token = cancellation.clone();
        tokio::spawn(async move {
            agent
                .run_with("next", RunOptions::default().with_cancellation(token))
                .await
        })
    };

    started.notified().await;
    cancellation.cancel();
    assert!(matches!(run.await.unwrap(), Err(kestrel::Error::Cancelled)));

    let saved = store.require("compression-resume").await.unwrap();
    let checkpoint = saved.active_run.expect("active checkpoint");
    assert_eq!(checkpoint.usage.input_tokens, 40);
    assert_eq!(checkpoint.usage.output_tokens, 8);
    assert_eq!(checkpoint.usage.cached_input_tokens, 32);
    assert_eq!(checkpoint.usage.cache_write_input_tokens, 4);
    assert!(saved.messages[0].text().contains("Conversation summary"));

    let model = Arc::new(ScriptedModel::new([text_response("resumed")]));
    let resumed = Agent::builder(model.clone())
        .session_store(store)
        .session_id("compression-resume")
        .compressor(Arc::new(SlidingWindowCompressor::new(300)))
        .build()
        .unwrap();
    let output = resumed.resume().await.unwrap();
    assert_eq!(output.session_id, "compression-resume");
    assert_eq!(output.usage.input_tokens, 50);
    assert_eq!(output.usage.output_tokens, 13);
    assert_eq!(output.usage.cached_input_tokens, 32);
    assert_eq!(output.usage.cache_write_input_tokens, 4);
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn injects_relevant_long_term_memory() {
    let memory = Arc::new(InMemoryMemory::new());
    memory
        .remember(MemoryEntry::new("The project codename is Kestrel"))
        .await
        .unwrap();
    memory
        .remember(MemoryEntry::new("Unrelated lunch preference"))
        .await
        .unwrap();
    let model = Arc::new(ScriptedModel::new([text_response("ok")]));
    let (sender, mut receiver) = kestrel::event_channel();
    let agent = Agent::builder(model.clone())
        .memory(memory)
        .memory_options(MemoryOptions {
            auto_recall: true,
            recall_limit: 3,
            max_context_tokens: 200,
            ..Default::default()
        })
        .event_sink(Arc::new(sender))
        .build()
        .unwrap();

    agent.run("What is the project codename?").await.unwrap();
    let request = &model.requests()[0];
    let memory_message = request
        .messages
        .iter()
        .find(|message| message.text().contains("<memory>"))
        .expect("memory message");
    assert!(memory_message.text().contains("Kestrel"));

    let mut recalled = false;
    while let Ok(event) = receiver.try_recv() {
        if matches!(event.kind, AgentEventKind::MemoryRecalled { count: 1 }) {
            recalled = true;
        }
    }
    assert!(recalled);
}

#[tokio::test]
async fn filters_long_term_memory_by_category() {
    let memory = Arc::new(InMemoryMemory::new());
    memory
        .remember(
            MemoryEntry::new("Project codename is Kestrel")
                .with_category(MemoryCategory::project("repo-1")),
        )
        .await
        .unwrap();
    memory
        .remember(
            MemoryEntry::new("User prefers dark mode")
                .with_category(MemoryCategory::user("user-1")),
        )
        .await
        .unwrap();
    memory
        .remember(
            MemoryEntry::new("Global memory should not be injected here")
                .with_category(MemoryCategory::global()),
        )
        .await
        .unwrap();

    let model = Arc::new(ScriptedModel::new([text_response("ok")]));
    let agent = Agent::builder(model.clone())
        .memory(memory)
        .memory_options(MemoryOptions {
            read_categories: vec![
                MemoryCategory::project("repo-1"),
                MemoryCategory::user("user-1"),
            ],
            ..Default::default()
        })
        .build()
        .unwrap();

    agent.run("What is the project codename?").await.unwrap();
    let memory_message = model.requests()[0]
        .messages
        .iter()
        .find(|message| message.text().contains("<memory>"))
        .expect("memory message")
        .text();
    assert!(memory_message.contains("[project:repo-1]"));
    assert!(memory_message.contains("Kestrel"));
    assert!(!memory_message.contains("Global memory"));
}

#[tokio::test]
async fn rejects_orphan_tool_results_in_loaded_history() {
    let model = Arc::new(ScriptedModel::new([]));
    let mut session = Session::new();
    session.push(Message::tool_result("missing", "orphan"));
    let agent = Agent::builder(model.clone())
        .session(session)
        .build()
        .unwrap();

    let result = agent.run("continue").await;
    assert!(matches!(result, Err(kestrel::Error::Context(_))));
    assert!(model.requests().is_empty());
}

#[tokio::test]
async fn never_splits_tool_calls_from_results() {
    let counter = HeuristicTokenCounter;
    let messages = vec![
        Message::user("one"),
        Message::assistant_with_tool_calls(
            "",
            vec![kestrel::ToolCall {
                id: "1".to_owned(),
                name: "lookup".to_owned(),
                arguments: serde_json::json!({}),
            }],
        ),
        Message::tool_result("1", "first result"),
        Message::user("two"),
        Message::assistant_with_tool_calls(
            "",
            vec![kestrel::ToolCall {
                id: "2".to_owned(),
                name: "lookup".to_owned(),
                arguments: serde_json::json!({}),
            }],
        ),
        Message::tool_result("2", "second result"),
        Message::user("latest"),
    ];
    let compressor = SlidingWindowCompressor::new(100);

    for budget in [8, 16, 24, 32, 48, 64] {
        let result = compressor
            .compress(CompressionRequest {
                messages: messages.clone(),
                budget_tokens: budget,
                token_counter: Arc::new(counter),
            })
            .await;
        let Ok(compression) = result else {
            continue;
        };
        for (index, message) in compression.messages.iter().enumerate() {
            if message.role != kestrel::Role::Tool {
                continue;
            }
            if index == 0 {
                panic!("orphan tool result at budget {budget}");
            }
            let parent = &compression.messages[index - 1];
            assert!(
                parent.role == kestrel::Role::Assistant || parent.role == kestrel::Role::Tool,
                "orphan tool result at budget {budget}"
            );
        }
    }
}
