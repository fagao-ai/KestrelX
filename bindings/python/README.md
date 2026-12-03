# Kestrel Agent Core for Python

Kestrel is a scenario-agnostic agent runtime with a Rust core and a Python
`ctypes` binding. Published platform wheels include the native library.

```bash
pip install kestrelx
```

```python
from kestrelx import Agent

with Agent({
    "provider": {
        "kind": "anthropic",
        "model": "claude-sonnet-4-5",
    },
}) as agent:
    print(agent.run("Hello")["text"])
```

The distribution name and import name are both `kestrelx`.

## Development install

From a source checkout, build the native library and put the Python package on
`PYTHONPATH`:

```bash
cargo build -p kestrel-ffi
PYTHONPATH=bindings/python python3 bindings/python/example.py
```

Set `KESTREL_FFI_PATH` to load a shared library outside the package or workspace
`target/` directory.

The basic example uses a Python model callback and a Python echo tool, so it
runs offline. For a built-in provider:

```python
from kestrelx import Agent

with Agent({
    "system_prompt": "Be concise.",
    "streaming": True,
    "provider": {"kind": "openai_chat", "model": "gpt-4.1-mini"},
}) as agent:
    agent.set_event_handler(lambda event: print(event))
    output = agent.run("Hello")
    print(output["text"])
```

`provider.kind` accepts `openai_chat`, `openai_responses`, `anthropic`, or
`gemini`. The legacy `openai` section remains supported. Provider configs may
also pass `extra_headers` (an alias for `headers`) and `extra_body`, which is
merged into the final provider request body:

```python
config = {
    "provider": {
        "kind": "openai_chat",
        "model": "deepseek/deepseek-flash",
        "temperature": 0.2,
        "top_p": 0.8,
        "reasoning_effort": "high",
        "reasoning": {
            "enabled": True,
            "effort": "high",
            "summary": "auto",
        },
        "max_retries": 2,
        "extra_headers": {"X-Tenant": "acme"},
        "extra_body": {
            "user": "acme",
        },
    },
}
```

Providers may return reasoning/thinking text. It is available on the assistant
message as `output["message"]["reasoning"]`; streaming events use the
`reasoning` delta type.

The native run is blocking. In an async Python application, call it through
`asyncio.to_thread` or your framework's equivalent worker mechanism.

For native asyncio integration, prefer the nonblocking run handle:

```python
run = agent.start_run("Hello")
event = await run.next_event_async(1000)
output = await run.wait_async()
run.close()
```

`Agent.close()` and `Run.close()` wait for active runs and in-flight native
callbacks. Do not call them from inside an event/tool/model callback; in async
code, move blocking close/wait operations to `asyncio.to_thread`.

`Agent(..., session_store=..., memory=...)` installs host-backed persistence.
Objects follow the same protocols as the Rust traits:

- session store: `load(id) -> dict | None`, `save(session)`, optional `delete(id)`
- memory: `recall(query) -> list[dict]`, `remember(entry)`

Memory queries include `categories`, and entries may include
`category: {"name": "project", "owner_id": "..."}`.

Use `agent.reset()` to clear history while preserving the session ID, or
`agent.delete_session()` to remove the stored session as well.

`agent.resume()` continues an interrupted run. `agent.start_resume()` returns
the same pollable `Run` handle as `start_run()`. Pass
`retry_uncertain_tools=True` only when re-running an interrupted tool is safe.

See `example_persistence.py` for an in-memory database example.

Contract helpers mirror the C ABI:

```python
import kestrelx as kestrel

kestrel.contract_version()          # 2
kestrel.capabilities()              # capability names
kestrel.validate_config(config, has_custom_model=True)
```

Custom Python models can stream tokens by accepting an `emit` function:

```python
def stream_model(request, emit):
    emit({"type": "text", "text": "hello "})
    emit({"type": "text", "text": "world"})
    return {...}  # complete ModelResponse

Agent(config, stream_model=stream_model)
```
