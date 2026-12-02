# Changelog

## Unreleased

- Preserve the hot prompt prefix during summarizing compaction and emit a stable
  user checkpoint with a `kestrel_context` marker name.
- Trigger default compaction from provider-measured context usage at the
  configured percentage and output-reserved ceiling.
- Persist provider context measurements and pending compaction summaries in
  sessions so resume can reuse them.
- Retain recent complete user exchanges and reduce them only when a measured
  fallback request is rejected as too large.
- Keep generated summaries intact; never post-truncate a summary.
- Use the summarizer model's own output limit instead of a fixed compaction
  `max_tokens`, and reject incomplete summaries.
- Track cached/cache-write input tokens and normalized measured context size
  across built-in providers.
- Include model-assisted compression usage in `AgentOutput`, run checkpoints,
  events, and tracing.
- Add structured provider context-window errors.
- Support `extra_headers` (alias of `headers`) and recursive `extra_body`
  merging for every built-in provider; protocol fields such as `model`,
  `messages`, `input`, and `tools` remain protected.
- Add formal `top_p`, `reasoning_effort`, and `reasoning` provider settings,
  with provider-specific mappings and `none`/`disabled` support where allowed.
- Preserve provider reasoning/thinking text on assistant messages and stream it
  as `ModelDelta::Reasoning`.
- Retry retryable provider HTTP failures with `max_retries`, support optional
  proxy URLs, and allow Rust callers to inject a custom `reqwest::Client`.

### Breaking

- `Usage` adds `cached_input_tokens`, `cache_write_input_tokens`, and
  `context_tokens`.
- `Compression` adds `usage`; custom compressors must initialize it.
- `AgentEventKind::ContextCompressed` adds `usage`.
- `AgentEventKind::ContextCompressed` also adds `trigger`, `kept_exchanges`, and
  `summary_trimmed`.
- `AgentConfig` adds `auto_compact`, `compact_threshold_percent`, and
  `keep_recent_exchanges`.
- The binding contract schema is now version 2; version 1 configurations remain
  accepted.
