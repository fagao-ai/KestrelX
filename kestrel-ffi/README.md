# kestrel-ffi

`kestrel-ffi` exposes the Kestrel agent runtime through a JSON-first C ABI. It is
meant to be the base layer for Python, Node, Go, Ruby, JVM, or any other SDK.

```bash
cargo build -p kestrel-ffi --release
```

Artifacts:

- `libkestrel_ffi.dylib` / `.so` / `kestrel_ffi.dll`
- static library and rlib
- header: [`include/kestrel.h`](include/kestrel.h)

## API surface

The opaque `KestrelAgent` handle owns:

- the Rust agent and its conversation
- an internal multithreaded Tokio runtime
- an event callback slot
- cancellation state

Main functions:

| Function | Purpose |
|---|---|
| `kestrel_agent_new` | agent with a built-in HTTP provider from config JSON |
| `kestrel_agent_new_with_model` | agent backed by a host model callback |
| `kestrel_agent_new_with_streaming_model` | host model with token deltas |
| `kestrel_agent_register_tool` | register a synchronous host tool |
| `kestrel_agent_set_event_callback` | receive `AgentEvent` JSON |
| `kestrel_agent_run` | bidirectional blocking run for text input |
| `kestrel_agent_run_message` | same, with a full `Message` JSON input |
| `kestrel_agent_resume` | resume an interrupted run synchronously |
| `kestrel_agent_builder_*` | builder with host SessionStore/Memory callbacks |
| `kestrel_agent_start_run` | nonblocking run handle |
| `kestrel_agent_start_resume` | nonblocking resume handle |
| `kestrel_run_next_event` | poll the per-run event queue |
| `kestrel_run_wait` | wait for final output without blocking the start |
| `kestrel_run_is_done` / `kestrel_run_cancel` / `kestrel_run_free` | run lifecycle |
| `kestrel_agent_cancel` | cancel the active run from any thread |
| `kestrel_agent_session_json` | conversation snapshot |
| `kestrel_agent_todos_json` | todo snapshot when enabled |
| `kestrel_agent_reset` | clear history while retaining session ID |
| `kestrel_agent_delete_session` | delete the stored session and clear history |

All JSON-returning functions return a newly allocated C string on success. Free
it with `kestrel_string_free`. Errors use a `char **error` out-parameter and must
also be freed with `kestrel_string_free`.

## Configuration

```json
{
  "schema_version": 2,
  "system_prompt": "You are a concise assistant.",
  "prompt_sections": ["Prefer short answers."],
  "session_id": "user-42",
  "max_turns": 16,
  "max_output_tokens": 2048,
  "context_window": 128000,
  "reserve_output_tokens": 4096,
  "streaming": true,
  "auto_compact": true,
  "compact_threshold_percent": 85,
  "keep_recent_exchanges": 2,
  "fail_on_tool_error": false,
  "tool_choice": "auto",
  "todo": true,
  "memory": {
    "enabled": true,
    "tools": true,
    "auto_recall": true,
    "recall_limit": 5,
    "max_context_tokens": 2000,
    "read_categories": [
      { "name": "project", "owner_id": "kestrel" },
      { "name": "user", "owner_id": "alice" },
      { "name": "global" }
    ],
    "write_category": { "name": "project", "owner_id": "kestrel" }
  },
  "compression": {
    "kind": "sliding",
    "max_tokens": 80000
  },
  "subagent": {
    "name": "delegate",
    "description": "Delegate a self-contained task.",
    "max_depth": 2
  },
  "skills": {
    "paths": ["./skills"],
    "max_depth": 4
  },
  "mcp_servers": [
    {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
      "env": {},
      "cwd": ".",
      "request_timeout_seconds": 30,
      "protocol_version": "2025-06-18",
      "client_name": "kestrel"
    },
    {
      "url": "https://example.com/mcp",
      "headers": { "Authorization": "Bearer ..." },
      "request_timeout_seconds": 30
    }
  ],
  "provider": {
    "kind": "openai_responses",
    "model": "gpt-5",
    "api_key": "optional",
    "base_url": "optional",
    "api_version": "optional; Anthropic only",
    "context_window": 128000,
    "timeout_seconds": 120,
    "temperature": 0.2,
    "top_p": 0.8,
    "headers": {}
  }
}
```

`provider.kind` accepts `openai_chat`, `openai_responses`, `anthropic`, or
`gemini`. The legacy `"openai": {"model": "..."}` form remains supported and is
used when `provider` is absent. Explicit settings override the conventional
environment variables:

- OpenAI: `OPENAI_API_KEY`, `OPENAI_BASE_URL`
- Anthropic: `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL`, `ANTHROPIC_VERSION`
- Gemini: `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `GEMINI_BASE_URL`

`compression.kind` accepts `sliding` or `summarizing`.

The schema is shared with all SDKs through `kestrel-contract`. The ABI exposes:

- `kestrel_contract_version`
- `kestrel_capabilities_json`
- `kestrel_validate_config(config_json, has_custom_model, error)`

`schema_version` defaults to 1. Unknown fields and capabilities not compiled
into the FFI build are rejected.

`skills.paths` may contain multiple directories; duplicate skill names are
rejected. Each `mcp_servers` entry uses `url` for Streamable HTTP or `command`
for stdio. MCP connects during agent construction, which blocks and must not run
on a Tokio runtime thread.

For `kestrel_agent_new_with_model`, `provider.model` (or legacy
`openai.model`) is only used as the model's display name; no HTTP request is
made.

## Host persistence

Use `kestrel_agent_builder_new` or `kestrel_agent_builder_new_with_model`, then
register persistence before building:

```c
KestrelAgentBuilder *builder = kestrel_agent_builder_new(config_json, &error);
kestrel_agent_builder_set_session_store(
    builder, load_session, save_session, delete_session, store_ctx, &error);
kestrel_agent_builder_set_memory(
    builder, recall_memory, remember_memory, memory_ctx, &error);
KestrelAgent *agent = kestrel_agent_builder_build(builder, &error);
kestrel_agent_builder_free(builder);
```

Session callbacks:

- load: return `Session` JSON, or NULL when not found
- save: return 0 on success
- delete: optional

Memory callbacks:

- recall: receive `MemoryQuery` JSON and return an array of `MemoryEntry` JSON
- remember: receive `MemoryEntry` JSON and return 0 on success

All callback-returned JSON and error strings must be allocated with
`kestrel_string_new`; Kestrel takes ownership. Do not nest a builder build.

## Callback contracts

### Tool callback

```c
char *tool_callback(void *user_data, const char *call_id,
                    const char *arguments_json);
```

Return either:

- plain text, or
- `ToolOutput` JSON such as `{"content":"ok","is_error":false}`.

The return value must be allocated with `kestrel_string_new`; Kestrel takes
ownership and frees it. The callback runs on a Tokio blocking-pool thread and
must be thread-safe.

### Model callback

```c
char *model_callback(void *user_data, const char *request_json);
```

`request_json` is a serialized `kestrel::ModelRequest`. Return a serialized
`kestrel::ModelResponse`, allocated with `kestrel_string_new`.

The legacy callback path emits the final assistant text as one `model_delta`.
Use `KestrelStreamingModelCallback` for real-time deltas.

### Streaming model callback

The streaming callback receives a borrowed `emit` function and may send
`ModelDelta` JSON while generating:

```c
char *stream_model(void *user_data, const char *request_json,
                   KestrelDeltaEmitter emit, void *emit_ctx,
                   char **error) {
    emit(emit_ctx, "{\"type\":\"text\",\"text\":\"hello \"}");
    emit(emit_ctx, "{\"type\":\"text\",\"text\":\"world\"}");
    return kestrel_string_new(full_response_json);
}
```

`emit` and `emit_ctx` are valid only during the callback. Invalid delta JSON is
ignored. The returned `ModelResponse` remains the source of truth for tool calls
and conversation history.

### Event callback

```c
void event_callback(void *user_data, const char *event_json);
```

The string is borrowed and valid only for the duration of the callback. Copy it
before returning. Callbacks must be fast, must not block, and must not unwind.

Events include:

- `run_started`, `turn_started`
- `model_delta` with `ModelDelta::Text` or `ModelDelta::ToolCall`
- `model_completed`
- `tool_started`, `tool_completed`
- `memory_recalled`, `context_compressed`
- `run_completed`, `run_failed`

## Async run handles

`kestrel_agent_start_run*` and `kestrel_agent_start_resume` return immediately
with a `KestrelRun`. The agent accepts only one active run at a time, but the
host can keep processing its own event loop while the Rust runtime executes.

`kestrel_run_next_event` returns:

- `1`: an event JSON string was written
- `0`: timeout
- `2`: the queue has ended
- `-1`: FFI error

`kestrel_run_wait` returns:

- `1`: final `AgentOutput` JSON was written
- `0`: timeout
- `-1`: run or FFI error

`timeout_ms < 0` waits indefinitely. The event queue is unbounded; SDKs should
continuously drain it or rely on the global event callback instead.

Run-level event delivery still forwards to the agent event callback, while also
populating the per-run poll queue. `kestrel_run_free` cancels and waits for the
run and any in-flight host callbacks before returning.

## Threading and lifetime rules

- `kestrel_agent_run*` is synchronous and internally calls a blocking Tokio
  runtime. Do not call it from a Tokio runtime thread.
- `kestrel_agent_start_run*` is nonblocking, but `kestrel_run_next_event` and
  `kestrel_run_wait` are blocking C calls.
- An agent should outlive all of its async run handles.
- Agent construction with `mcp_servers` blocks while initializing MCP processes.
- Native SDKs should execute the blocking call on a worker thread.
- `kestrel_agent_cancel` is thread-safe.
- One agent accepts one active run at a time.
- `user_data` pointers must stay valid until `kestrel_agent_free`.
- Do not free an agent while a run is active.
- Do not block indefinitely in an event callback.
- Do not replace the event callback or free its `user_data` from inside the
  callback itself.
- A synchronous tool/model callback cannot be interrupted once entered. Cancel
  takes effect at the next await/check point, but the blocking run waits for
  already-started host callbacks to return before reporting cancellation. This
  keeps `user_data` valid for the full callback lifetime.

## Python reference binding

```bash
cargo build -p kestrel-ffi
PYTHONPATH=bindings/python python3 bindings/python/example.py
PYTHONPATH=bindings/python python3 bindings/python/example_async.py
PYTHONPATH=bindings/python python3 bindings/python/example_persistence.py
PYTHONPATH=bindings/python python3 bindings/python/example_stream_model.py
PYTHONPATH=bindings/python python3 bindings/python/example_resume.py
```

The ctypes wrapper supports OpenAI config, custom model callbacks, tools, events,
session snapshots, todos, reset, cancellation, `resume`, and `start_run` /
`start_resume` / `next_event_async` / `wait_async`, plus host-backed session and
memory objects. Custom models can stream through `stream_model=callback(request, emit)`.

## Go reference binding

`bindings/go` calls this C ABI directly with cgo and has no third-party
dependencies:

```bash
cargo build -p kestrel-ffi
cd bindings/go
go test ./...
go run ./examples/basic
```

It includes typed model/tool/event APIs, streaming callbacks, async runs,
SessionStore/Memory interfaces, and context cancellation. The default cgo link
path points at `target/debug`; release deployments should adjust
`bindings/go/callbacks.go` or provide the same library layout.

## Node reference binding

`bindings/node` is a native napi-rs addon. It links the Kestrel core directly
instead of going through the C ABI:

```bash
cargo build -p kestrel-node
cd bindings/node
node --test
node example.js
```

It supports async JavaScript models and tools, event callbacks, OpenAI config,
Todo, in-memory memory tools, compression, Skills, sub-agents, and TypeScript
declarations. JS-backed SessionStore/Memory, custom-model token streaming,
cancellable run handles, and stdio/HTTP MCP through `createAgentAsync()` are
also available.

## Current limits

- MCP supports stdio and Streamable HTTP, but not sampling, roots, or
  server-initiated request handling.
- Skills use the core flat frontmatter parser.
- If no host SessionStore/Memory callbacks are registered, state remains
  in-memory for the lifetime of the agent handle.
- Legacy `KestrelModelCallback` remains non-token-streaming; use
  `KestrelStreamingModelCallback` for deltas.
- Event delivery is synchronous callback delivery, not a bounded queue.
