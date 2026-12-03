# Kestrel

Kestrel 是一个场景无关、库优先的 Rust agent core。它不假设你在做编程助手、办公助手或客服机器人，只提供可组合的运行时原语：

- LLM 抽象与 OpenAI Chat/Responses、Anthropic、Gemini 内置实现
- 带取消、token 流、事件流和错误恢复的 agent loop
- 工具注册与 JSON Schema 工具调用
- 上下文压缩（滑动窗口 / LLM 摘要）
- 会话持久化与长期记忆
- 可选 Todo、子 agent、MCP、Skills
- C ABI 与 Python/Go/Node 参考绑定

目标不是再做一个“什么都能做”的完整应用，而是让开发者用同一套内核构建自己的产品。

## 设计原则

1. **核心不认识业务场景。** 文件、Shell、浏览器、CRM 等能力都应作为 Tool 注入。
2. **依赖倒置。** Agent 只依赖 `Model`、`Tool`、`ContextCompressor`、`Memory`、`SessionStore` 和 `EventSink`。
3. **扩展不侵入主循环。** Todo、子 agent、MCP、Skills 通过工具、提示片段或独立模块接入。
4. **失败可恢复。** 工具错误默认回传给模型；模型错误、取消、turn limit、上下文溢出有明确类型。
5. **SDK 友好。** 消息、工具描述、输出和事件全部可序列化，提供稳定 JSON + C ABI 边界。
6. **文件保持可读。** 所有 Rust 源文件均低于 1200 行，模块按职责拆分。

## 快速开始

```toml
[dependencies]
kestrel = { path = "." }
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

```rust
use std::sync::Arc;
use kestrel::{Agent, OpenAiCompatible, SlidingWindowCompressor};

#[tokio::main]
async fn main() -> kestrel::Result<()> {
    let model = OpenAiCompatible::from_env("gpt-4.1-mini")?;

    let agent = Agent::builder(model)
        .system_prompt("You are a concise assistant.")
        .compressor(Arc::new(SlidingWindowCompressor::new(100_000)))
        .max_turns(8)
        .build()?;

    let output = agent.run("用一句话解释 agent loop").await?;
    println!("{}", output.text);
    Ok(())
}
```

设置 `OPENAI_API_KEY`；本地兼容服务可通过 `OPENAI_BASE_URL` 指向。完整示例见
[`examples/support_agent.rs`](examples/support_agent.rs)。

## 核心 API

### Model

`Model` 是唯一的 LLM 边界。厂商 SDK、HTTP API、本地推理都实现这个 trait：

```rust
use async_trait::async_trait;
use kestrel::{Model, ModelRequest, ModelResponse, Result};

struct MyModel;

#[async_trait]
impl Model for MyModel {
    fn name(&self) -> &str { "my-model" }

    async fn complete(&self, request: ModelRequest) -> Result<ModelResponse> {
        // 调用你自己的后端
        todo!()
    }
}
```

需要 token 级输出时可覆盖 `complete_stream`；默认实现会调用 `complete`，并把最终文本
作为单个 delta 发出，因此老 provider 不需要改代码。核心不强制 reasoning、prompt cache
等厂商差异。

内置 provider：

- `OpenAiCompatible`：OpenAI Chat Completions 兼容协议
- `OpenAiResponses`：OpenAI Responses API
- `Anthropic`：Anthropic Messages API
- `Gemini`：Gemini `generateContent` / `streamGenerateContent`

```rust
use kestrel::{Anthropic, Gemini, OpenAiResponses};

let responses = OpenAiResponses::from_env("gpt-5")?;
let claude = Anthropic::from_env("claude-sonnet-4-5")?;
let gemini = Gemini::from_env("gemini-2.5-pro")?;
```

```toml
kestrel = { path = ".", features = ["anthropic", "gemini"] }
```

Anthropic 和 Gemini 分别由 `anthropic`、`gemini` feature 控制。provider 层统一处理
tool schema、tool call、usage、SSE 增量、HTTP provider error 和流终止校验；agent loop
不包含厂商协议分支。OpenAI Responses 使用 `store: false` 并按本地历史重放，不依赖服务端
保存状态。

需要运行时选择协议时，使用统一的 `ProviderConfig`（会自动读取各厂商环境变量）：

```rust
use kestrel::{ProviderConfig, ProviderKind};

let model = ProviderConfig::new(ProviderKind::Gemini, "gemini-2.5-pro").build()?;
let agent = Agent::builder(model).build()?;
```

各协议的高级能力（thinking、prompt cache、server tools、Gemini thought signature 等）
目前还未全部暴露为强类型配置，部分原始响应保留在 `raw`。

### Tool

工具就是一个异步函数加 JSON Schema：

```rust
use kestrel::{function_tool, ToolOutput, ToolSpec};
use serde_json::json;

let echo = function_tool(
    ToolSpec::new(
        "echo",
        "Echo the supplied text",
        json!({
            "type": "object",
            "properties": { "text": { "type": "string" } },
            "required": ["text"]
        }),
    ),
    |args, _context| async move {
        Ok(ToolOutput::new(args["text"].as_str().unwrap_or_default()))
    },
);
```

工具错误默认为 recoverable：会作为 `Tool error: ...` 反馈给模型。设置
`.fail_on_tool_error(true)` 可以立即中止 run。

工具执行策略也是显式配置的：

```rust
use kestrel::ToolConcurrency;

let agent = Agent::builder(model)
    .tool_timeout_ms(Some(30_000))
    .max_tool_output_chars(Some(20_000))
    .tool_concurrency(ToolConcurrency::Parallel)
    .build()?;
```

默认无超时、不截断、串行执行。超时默认作为 recoverable tool error 回传给模型；
启用 `fail_on_tool_error` 后返回 `Error::ToolTimeout`。输出超过上限时会保留前 N 个字符
并附加截断标记。并行模式只影响同一条 assistant 消息里的多个 tool calls；结果仍按调用
顺序写入历史。若并行批次中断，checkpoint 会把整批视为不确定状态，默认需要显式
`retry_uncertain_tools` 才允许重跑。

### Agent loop

每次模型调用依次执行：

1. 注入基础 system prompt、skills/policy 提示片段和自动召回的记忆。
2. 在超过上下文预算时压缩历史。
3. 调用 `Model::complete_stream`；不支持的模型会回退为单次 `complete`。
4. 追加 assistant 消息；若有 tool call，则按配置串行或并行执行并追加结果。
5. 没有 tool call 时返回 `AgentOutput`；否则继续下一 turn。

同一 `Agent` 的并发 run 会串行化。`Agent::clone()` 共享会话；`Agent::fork()` 和
`AgentTemplate::spawn()` 创建隔离会话。

取消使用 `CancellationToken`：

```rust
use kestrel::RunOptions;
use tokio_util::sync::CancellationToken;

let token = CancellationToken::new();
let options = RunOptions::default().with_cancellation(token.clone());
// token.cancel() 可从任意任务触发
let output = agent.run_with("work", options).await?;
```

### 上下文压缩

默认压缩策略只使用 provider 返回的实测 `context_tokens`，本地不估算触发阈值。
provider 适配层会统一不同 API 的 token 口径，记录本次响应完成后的实际上下文大小。

触发阈值：

```text
min(context_window * 85%, context_window - max_output_tokens)
```

未配置 `max_output_tokens` 时，第二项使用 `reserve_output_tokens`。
如果模型和配置都没有声明 `context_window`，不会主动触发压缩，只保留 provider
返回上下文超限后的强制压缩兜底。

达到阈值后，在下一个安全模型调用点压缩。压缩请求复用原 system prompt、工具定义和完整
历史，再追加 checkpoint 指令。压缩后保留最近 `keep_recent_exchanges` 个完整用户
exchange，不会拆分 assistant tool call 和 tool result。

摘要不会二次截断，也不设置固定 `max_tokens`。只有正常停止、assistant role 且文本非空
的响应会被接受。压缩完成后历史变为“稳定的 user checkpoint + 最近 exchange”，后续
轮次只追加。

provider 硬性返回上下文超限时：

1. 普通模型请求超限：先压缩再重试；
2. 摘要请求超限：丢弃最旧的摘要输入 exchange 后重试；
3. 压缩后的请求仍超限：保留 exchange 数逐次减到 0；
4. 减到 0 仍超限时返回错误，不静默丢弃 summary。

压缩会改变上下文内容，但不会改变 `session_id`。压缩用量会计入 `AgentOutput.usage`
和 `ContextCompressed` 事件。
内置 checkpoint 带有 `kestrel_context` 名称，可通过 `Message::is_context_marker()`
识别，避免业务层误当成真实用户输入。

```rust
let agent = Agent::builder(model)
    .context_window(128_000)
    .reserve_output_tokens(8_000)
    .max_output_tokens(8_000)
    .compact_threshold_percent(85)
    .keep_recent_exchanges(2)
    .build()?;
```

显式安装 `.compressor(...)` 会使用旧的自定义 compressor 路径，并绕过 measured
自动压缩。`SlidingWindowCompressor`、`SummarizingCompressor` 和 `TokenCounter`
仍保留给需要自定义策略的调用方。
自定义 `Model` 实现应在 `Usage.context_tokens` 中返回 provider 归一化后的上下文大小；
缺失时不会主动触发压缩，但仍会在 provider 返回上下文超限时走强制压缩兜底。

OpenAI 和 Gemini 的前缀缓存由服务端自动管理，Kestrel 不注入 provider 专属缓存字段。
Anthropic 的显式缓存需要 `cache_control` 断点，目前默认不自动开启；核心仍通过复用稳定
前缀来提高这类自动缓存的命中率。

### 会话与记忆

两个层次刻意分开：

- `SessionStore`：保存完整对话，供下次 run 恢复。
- `Memory`：跨会话的长期事实、偏好和决策，通过检索注入上下文。

```rust
use std::sync::Arc;
use kestrel::{InMemoryMemory, InMemorySessionStore};

let sessions = Arc::new(InMemorySessionStore::new());
let memory = Arc::new(InMemoryMemory::new());

let agent = Agent::builder(model)
    .session_store(sessions)
    .session_id("user-42")
    .memory(memory)
    .memory_options(MemoryOptions {
        read_categories: vec![
            MemoryCategory::project("kestrel"),
            MemoryCategory::user("alice"),
            MemoryCategory::global(),
        ],
        write_category: Some(MemoryCategory::project("kestrel")),
        ..Default::default()
    })
    .with_memory_tools()
    .build()?;
```

`MemoryCategory` 只是 `name + owner_id`，core 不解释 `user`、`project`、`global`
等名称。召回只搜索 `read_categories`；内置 `memory_remember` 写入 `write_category`。
空分类列表保持旧行为：搜索所有分类。`global` 不放进写分类时就是只读公共记忆。

接入数据库时实现 `SessionStore` / `Memory` 即可。核心只提供 `InMemorySessionStore`
和 `InMemoryMemory`，不绑定数据库依赖，也不负责第三方 schema migration。

`Session` 带 `schema_version`、`revision` 和可选的 `active_run`。数据库 adapter 应保存
完整的版本化 JSON/BLOB，并用 `revision` 做乐观并发控制。官方 adapter 以独立 crate
发布：SQLite 和 PostgreSQL 都已提供；核心 `kestrel` 不依赖数据库。

```toml
[dependencies]
kestrel = { path = "." }
kestrel-store-sqlite = { path = "./kestrel-store-sqlite" }
kestrel-store-postgres = { path = "./kestrel-store-postgres" }
```

```rust
use std::sync::Arc;
use kestrel_store_sqlite::SqliteSessionStore;

let sessions = Arc::new(SqliteSessionStore::open("kestrel.sqlite")?);
let agent = Agent::builder(model)
    .session_store(sessions)
    .session_id("user-42")
    .build()?;
```

`SqliteSessionStore` 使用自己的 `PRAGMA user_version` migration，保存完整 Session JSON，
并在 `BEGIN IMMEDIATE` 事务中拒绝旧 revision 覆盖新 revision。

`PostgresSessionStore` 使用 `kestrel_store_meta` 记录 schema 版本，并通过 per-session
PostgreSQL advisory lock 串行化 revision 检查和写入。

`agent.reset()` 清空当前历史但保留 session ID；`agent.delete_session()` 会同时删除
持久化记录并清空本地历史，下一次 run 使用相同 ID 从空会话开始。

### 中断与恢复

每次 run 会在安全边界写入 checkpoint。恢复使用原来的 `run_id` 继续，而不是创建新 run：

```rust
let output = agent.resume().await?;
```

如果持久化 session 里有未完成的 run，直接调用 `run()` 会返回 `Error::ActiveRun`；
需要恢复就调用 `resume()`，需要放弃则先 `reset()`。

工具执行中断属于不确定状态：默认不会自动重跑，可能返回 `Error::UnsafeResume`。
只有明确接受副作用时才启用：

```rust
use kestrel::ResumeOptions;

let output = agent
    .resume_with(
        ResumeOptions::default().with_uncertain_tool_retry(true),
    )
    .await?;
```

模型调用中断可以安全重试；已完成的工具结果会从 checkpoint 恢复。Rust、FFI、
Node、Python 和 Go SDK 都提供同步 resume；FFI/Node/Python 还提供非阻塞 resume handle。

### 事件

```rust
use std::sync::Arc;
use kestrel::event_channel;

let (sender, mut events) = event_channel();
let agent = Agent::builder(model)
    .event_sink(Arc::new(sender))
    .build()?;

tokio::spawn(async move {
    while let Some(event) = events.recv().await {
        println!("{event:?}");
    }
});
```

`EventSink::emit` 是同步的，必须快速返回。跨语言 SDK 应转发到线程安全队列或 FFI
callback，不要在 sink 内阻塞。每个事件信封都带 `run_id`、`session_id` 和单调递增的
`sequence`，即使多个 agent 共用一个 channel 也能可靠归组。

### Tracing

核心使用 `tracing` facade。应用可以自行安装 subscriber 或 OTel bridge，无需修改
Kestrel：

```rust
tracing_subscriber::fmt()
    .with_env_filter("kestrel=debug")
    .init();
```

主要 span 包括：

- `agent.run`
- `model.call`
- `tool.call`
- `context.compress`
- `memory.recall`
- `session.load`
- `session.save`

span 只记录 `run_id`、`session_id`、turn、模型名、工具名、token 和耗时等元数据，
默认不记录 prompt、工具参数或工具输出，避免泄漏密钥和业务数据。`AgentEvent` 仍然是
面向 SDK/客户端的稳定事件流，`tracing` 用于服务端诊断和遥测。

`tool.call` 还会记录 `timeout_ms`、`timed_out`、`truncated` 和 `output_chars`，
便于定位慢工具和异常大的输出。

`Usage` 额外提供 `cached_input_tokens`、`cache_write_input_tokens` 和
`context_tokens`。前两者来自 provider 的缓存字段，用于观察缓存复用情况，不额外计入
`total()`；`context_tokens` 是 provider 归一化后的当前上下文实测大小，用于触发压缩。
`ContextCompressed` 事件还包含触发原因、最终保留 exchange 数和摘要输入是否被裁剪；
其 `usage` 字段表示本次压缩消耗的模型 token；`model.call` span 也带有缓存字段，并可用
`purpose = "context_compression"` 区分摘要调用。

### 流式输出

`Agent` 默认启用 streaming。文本和 tool-call 片段通过 `model_delta` 事件流出，
最终完整消息仍由 `AgentOutput` 返回：

```rust
use kestrel::{AgentEventKind, ModelDelta};

while let Some(event) = events.recv().await {
    if let AgentEventKind::ModelDelta {
        delta: ModelDelta::Text { text },
        ..
    } = event.kind {
        print!("{text}");
    }
}
```

OpenAI-compatible provider 使用 SSE，并在本地合并分片的 tool arguments。若服务端不支持
streaming，可关闭：

```rust
let agent = Agent::builder(model)
    .streaming(false)
    .build()?;
```

OpenAI 流式 usage 默认为开启；兼容服务不支持 `stream_options` 时，可对 provider 调用
`.stream_usage(false)`。

Provider 返回的 reasoning/thinking 文本会保存在 assistant message 的 `reasoning`
字段；流式调用还会发出 `ModelDelta::Reasoning`。最终
`AgentOutput.message.reasoning` 可读取，不会混入 `message.text()`。

## 可选能力

| Feature | 默认 | 内容 |
|---|---:|---|
| `openai` | 是 | OpenAI Chat Completions + Responses API provider |
| `anthropic` | 否 | Anthropic Messages API provider |
| `gemini` | 否 | Gemini generateContent / streaming provider |
| `todo` | 否 | `TodoList`、`todo_write`、`todo_read` |
| `subagent` | 是 | `SubAgentTool`，每次调用使用隔离会话 |
| `mcp` | 否 | stdio / Streamable HTTP MCP client |
| `skills` | 否 | `SKILL.md` 发现、catalog prompt、`read_skill` |
| `full` | 否 | 启用以上全部 |

只想要零网络依赖的核心：

```toml
kestrel = { path = ".", default-features = false }
```

### Todo：显式开启

先启用 Cargo feature，再在运行时安装工具。两步都需要：

```toml
kestrel = { path = ".", features = ["todo"] }
```

```rust
let todos = TodoList::new();
let agent = todos.install(Agent::builder(model)).build()?;
```

`TodoList` 是线程安全的共享状态，可以自行持久化/恢复。

### 子 agent

```rust
use std::sync::Arc;
use kestrel::SubAgentTool;

let delegate = SubAgentTool::from_agent(
    "delegate",
    "Delegate a self-contained task to a child agent.",
    &agent,
).with_max_depth(2);
agent.register_tool(Arc::new(delegate))?;
```

子 agent 共享 model、tools、prompt、memory、compressor，但使用独立会话和 run lock。
子 agent 默认不向父级 event sink 暴露内部事件，避免事件流失去上下文。

### MCP

当前支持 **stdio** 和 **Streamable HTTP**，两者都包含 initialize、tools/list 分页和
tools/call：

```rust
use kestrel::mcp::{McpClient, McpServerConfig};

let client = McpClient::connect(
    McpServerConfig::new("npx").args(["-y", "@modelcontextprotocol/server-filesystem", "."]),
).await?;
let tools = client.tools().await?;

let agent = Agent::builder(model).tools(tools).build()?;
// 应用退出前：
// client.close().await?;
```

HTTP endpoint：

```rust
use kestrel::mcp::{McpHttpClient, McpHttpConfig};

let client = McpHttpClient::connect(
    McpHttpConfig::new("https://example.com/mcp")
        .header("Authorization", "Bearer ..."),
).await?;
let tools = client.tools().await?;
```

MCP 工具名会规范化为模型友好的字符集，调用时仍映射回原始远端名称。Streamable HTTP
支持 JSON 和 SSE 响应、session header、协议版本 header 和 DELETE 会话终止；sampling、
roots 及服务端发起的请求仍不在当前实现内。

### Skills

```rust
use kestrel::skills::SkillRegistry;

let skills = SkillRegistry::load_dir("./skills")?;
let builder = skills.install(Agent::builder(model));
let agent = builder.build()?;
```

`install` 会注入 skill catalog，并注册 `read_skill` 工具。当前 frontmatter 支持扁平的
`key: value`，重点字段为 `name` 和 `description`；复杂嵌套 YAML 不在 MVP 内。

## 跨语言 SDK

仓库现在包含独立的 `kestrel-ffi` crate：

- 稳定 C ABI，头文件位于 `kestrel-ffi/include/kestrel.h`
- OpenAI Chat/Responses、Anthropic、Gemini 内置 provider 或宿主语言自定义 model callback
  （支持 token delta）
- 宿主语言 tool callback
- 同步事件 callback（包含 `model_delta`）
- 阻塞 run、非阻塞 `KestrelRun`、事件轮询、跨线程取消、Session/Todo JSON 快照
- 同步 resume 与非阻塞 `start_resume`
- 通过 builder callback 接入宿主数据库的 SessionStore 与长期 Memory
- 内置 Tokio runtime，不要求宿主语言理解 Rust async

```bash
cargo build -p kestrel-ffi --release
```

配置示例：

```json
{
  "schema_version": 2,
  "system_prompt": "You are a concise assistant.",
  "session_id": "user-42",
  "max_turns": 8,
  "streaming": true,
  "auto_compact": true,
  "compact_threshold_percent": 85,
  "keep_recent_exchanges": 2,
  "tool_timeout_ms": 30000,
  "max_tool_output_chars": 20000,
  "tool_concurrency": "serial",
  "todo": true,
  "memory": {
    "enabled": true,
    "tools": true,
    "read_categories": [
      { "name": "project", "owner_id": "kestrel" },
      { "name": "user", "owner_id": "alice" },
      { "name": "global" }
    ],
    "write_category": { "name": "project", "owner_id": "kestrel" }
  },
  "skills": { "paths": ["./skills"], "max_depth": 4 },
  "mcp_servers": [
    {
      "url": "https://example.com/mcp",
      "headers": { "Authorization": "Bearer ..." },
      "request_timeout_seconds": 30
    }
  ],
  "provider": {
    "kind": "anthropic",
    "model": "claude-sonnet-4-5",
    "api_key": "optional; falls back to ANTHROPIC_API_KEY",
    "base_url": "optional",
    "api_version": "optional; defaults to 2023-06-01",
    "context_window": 200000,
    "timeout_seconds": 120,
    "temperature": 0.2,
    "top_p": 0.8,
    "reasoning": {
      "enabled": true,
      "effort": "high",
      "budget_tokens": 4096
    },
    "max_retries": 2,
    "extra_headers": {
      "X-Provider-Trace": "enabled"
    }
  }
}
```

`provider.kind` 支持 `openai_chat`、`openai_responses`、`anthropic` 和 `gemini`。
旧版 `"openai": {...}` 配置继续兼容；两者同时出现时 `provider` 优先。C ABI、Python、
Go 和 Node 共享同一份配置契约。

`extra_headers` 是 `headers` 的兼容别名，二者选择其一即可。`extra_body` 会深度合并到
最终 provider 请求体，可用于 `reasoning_effort`、`thinking`、`top_p` 等厂商字段；
`model`、`messages`、`tools` 等协议结构字段不允许被覆盖。OpenAI-compatible 中常用：

```json
{
  "extra_body": {
    "reasoning_effort": "none",
    "thinking": { "type": "disabled" },
    "top_p": 0.8
  }
}
```

`top_p`、`reasoning_effort` 和 `reasoning` 是正式配置字段；
`reasoning.enabled=false` 或 `reasoning_effort="none"` 会在支持的模型上关闭思考。
`temperature` 也位于 `provider` 下；顶层 `temperature` 不再接受。
Provider 适配层会映射到对应协议，模型不支持的 level 由 provider 返回错误。
`max_retries` 控制 429/5xx 和连接失败的重试次数。Rust 调用方还可以用 provider
builder 的 `http_client(client)` 注入自定义 `reqwest::Client`；`proxy_url` 可从配置启用代理。

自定义模型通过 `kestrel_agent_new_with_model` 注册。callback 收到序列化的
`ModelRequest`，返回序列化的 `ModelResponse`。需要 token 级输出时使用
`kestrel_agent_new_with_streaming_model` 或 Python `stream_model`，生成过程中调用
传入的 `emit` 推送 `ModelDelta`。

`skills` 会在构造时加载并注入 catalog/`read_skill`；`mcp_servers` 会连接 stdio 或
Streamable HTTP MCP 并在构造时发现远端工具。包含 MCP 的构造会阻塞，且不能从 Tokio
runtime 线程调用。

配置契约由独立 `kestrel-contract` crate 提供。各 SDK 使用同一份 schema、
`schema_version`、capability 集合和 `fixtures/` 测试数据；不支持的配置字段或能力会
在构造 Agent 前明确报错，而不是被静默忽略。

Python 包发布名和导入名都是 `kestrelx`：

```bash
pip install kestrelx
```

```python
from kestrelx import Agent

with Agent({"provider": {"kind": "anthropic", "model": "claude-sonnet-4-5"}}) as agent:
    print(agent.run("Hello")["text"])
```

仓库包含 `.github/workflows/python-release.yml`，通过 PyPI Trusted Publishing
（OIDC，无需在仓库或 Secret 中保存 API token）构建并发布 sdist 与 macOS wheels。
具体配置和 tag 发布流程见 `bindings/python/PUBLISHING.md`。

源码开发模式：

```bash
cargo build -p kestrel-ffi
PYTHONPATH=bindings/python python3 bindings/python/example.py
PYTHONPATH=bindings/python python3 bindings/python/example_async.py
PYTHONPATH=bindings/python python3 bindings/python/example_persistence.py
PYTHONPATH=bindings/python python3 bindings/python/example_stream_model.py
PYTHONPATH=bindings/python python3 bindings/python/example_resume.py
```

`bindings/go` 是纯 cgo、无第三方 Go 依赖的参考 SDK：

```bash
cargo build -p kestrel-ffi
cd bindings/go
go test ./...
go run ./examples/basic
```

`bindings/node` 是 napi-rs 原生 addon：

```bash
cargo build -p kestrel-node
cd bindings/node
node --test
node example.js
```

Node SDK 的同步 `createAgent()` 不连接 MCP；含 `mcp_servers` 时使用
`await createAgentAsync(config, options)`。MCP 的 stdio 与 Streamable HTTP
连接都在 Tokio runtime 上完成，不阻塞 JavaScript 事件循环；结束时先
`await agent.closeMcp()` 再 `agent.close()`。

其他语言只需要实现 `kestrel.h` 中的函数指针和 JSON 编解码。详细 ABI、内存所有权与
线程约束见 [`kestrel-ffi/README.md`](kestrel-ffi/README.md)。

```text
kestrel             # 核心 Rust library
kestrel-store-sqlite # 独立 SQLite SessionStore adapter
kestrel-store-postgres # 独立 PostgreSQL SessionStore adapter
kestrel-ffi         # C ABI + opaque agent + callback runtime
kestrel-contract    # 版本化配置 schema 与 capability 校验
bindings/python     # ctypes 参考 SDK
bindings/go         # cgo 参考 SDK
bindings/node       # napi-rs 原生 addon
```

## 当前边界

- 内置 OpenAI/Anthropic/Gemini provider 和自定义 model callback 都支持 token/tool-call 增量。
- 工具默认串行；显式启用 `parallel` 后才并发，且结果仍保持调用顺序。
- 内置 provider 覆盖 Chat Completions、Responses、Anthropic Messages 和 Gemini
  generateContent；支持文本、图片 URL/data URL、工具调用和流式输出。厂商特有的高级
  参数尚未全部暴露为强类型 API。
- MCP 支持 stdio 与 Streamable HTTP；sampling/roots 和 server-initiated requests 尚未支持。
- FFI 同时提供同步 `run` 和异步 `start_run`；异步 handle 的 `poll/wait` 本身是同步
  C 调用，语言 SDK 应放到 worker 或 executor。
- FFI 的 tool callback 是同步回调；取消无法中断已经进入宿主 callback 的调用，但 run 会等
  在途 callback 返回后才报告取消，确保 `user_data` 生命周期安全。
- Node addon 的 MCP 连接必须通过异步 `createAgentAsync()` 创建；显式 run handle
  可通过 `startRun()` 获取。
- Resume 只支持从安全 checkpoint 继续；工具执行中的不确定状态需要显式允许重试。
- 会话压缩会更新持久化历史；如需保留完整审计日志，应在 SessionStore 外单独存 event/audit。
- 摘要压缩的额外模型调用，以及子 agent 的 token 用量，不计入父级 `AgentOutput.usage`。

这些边界都是可扩展点，而不是核心循环中的硬编码假设。

## 验证

```bash
cargo fmt --all -- --check
bash scripts/check-line-limits.sh
cargo clippy --workspace --all-features --all-targets -- -D warnings
cargo test --workspace --all-features
cargo test -p kestrel-store-sqlite
# 需要 KESTREL_POSTGRES_TEST_URL
cargo test -p kestrel-store-postgres
cargo check -p kestrel --no-default-features
cc -fsyntax-only -x c -include kestrel-ffi/include/kestrel.h /dev/null
cargo build -p kestrel-ffi
PYTHONPATH=bindings/python python3 bindings/python/example.py
PYTHONPATH=bindings/python python3 bindings/python/example_async.py
PYTHONPATH=bindings/python python3 bindings/python/example_persistence.py
PYTHONPATH=bindings/python python3 bindings/python/example_stream_model.py
PYTHONPATH=bindings/python python3 bindings/python/example_resume.py
cd bindings/python && python3 -m unittest test_contract.py
cd bindings/go && go vet ./... && go test ./...
cargo build -p kestrel-node
cd bindings/node && node --test
```

## 目录

```text
src/
  agent/        # config、builder、run loop
  context/      # token 估算、滑动窗口、摘要压缩
  memory/       # 长期记忆 trait、内存实现、工具
  session.rs    # 会话与持久化
  model.rs      # LLM 抽象
  provider_config.rs # 统一 provider 选择与构建
  tool.rs       # Tool trait、function_tool、registry
  event.rs      # 可序列化事件与 sink
  openai.rs     # 可选 OpenAI-compatible provider
  openai_responses.rs # 可选 OpenAI Responses provider
  anthropic.rs  # 可选 Anthropic Messages provider
  gemini.rs     # 可选 Gemini provider
  todo.rs       # 可选 Todo
  subagent.rs   # 可选子 agent 工具
  mcp/          # 可选 stdio / Streamable HTTP MCP
  skills/       # 可选 SKILL.md 加载
kestrel-ffi/
  include/      # C header
  src/          # opaque agent、callback、model/tool 适配
kestrel-store-sqlite/ # 独立 SQLite SessionStore adapter
kestrel-store-postgres/ # 独立 PostgreSQL SessionStore adapter
kestrel-contract/ # 共享配置 schema、capability、golden fixtures
kestrel-node/    # napi-rs Rust addon
bindings/python/
  kestrelx/     # ctypes Python package
  PUBLISHING.md # PyPI 构建与发布步骤
  example.py    # 离线 callback model + tool 示例
  example_async.py # 非阻塞 run + 事件轮询示例
  example_persistence.py # 宿主 SessionStore + Memory 示例
  example_stream_model.py # 自定义模型 token 流示例
bindings/go/
  types.go       # Message、Tool、Memory 等类型
  agent.go       # Agent/Run API
  callbacks.go   # cgo bridge 与 callback registry
  examples/      # 可运行示例
bindings/node/
  index.js       # native addon loader
  index.d.ts     # TypeScript 定义
  example.js     # Node 示例
```
