use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use async_trait::async_trait;
use reqwest::{
    Client,
    header::{HeaderMap, HeaderName, HeaderValue},
};
use serde_json::{Map, Value, json};

use crate::{
    ContentPart, Error, FinishReason, Message, Model, ModelDelta, ModelRequest, ModelResponse,
    ReasoningConfig, Result, Role, ToolSpec, Usage,
    provider::{
        build_http_client, effective_reasoning_effort, ensure_success, insert_extra_headers,
        json_response, merge_extra_body, model_error, parse_data_url, read_sse, send_with_retry,
        validate_provider_config,
    },
};

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// A Google Gemini Generative Language API provider.
#[derive(Clone)]
pub struct Gemini {
    client: Client,
    model: String,
    base_url: String,
    headers: HeaderMap,
    context_window: Option<usize>,
    temperature: Option<f32>,
    extra_body: BTreeMap<String, Value>,
    top_p: Option<f32>,
    reasoning_effort: Option<String>,
    reasoning: Option<ReasoningConfig>,
    max_retries: u32,
}

impl std::fmt::Debug for Gemini {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Gemini")
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field(
                "header_names",
                &self
                    .headers
                    .keys()
                    .map(|name| name.as_str())
                    .collect::<Vec<_>>(),
            )
            .field("context_window", &self.context_window)
            .field("temperature", &self.temperature)
            .field("extra_body", &self.extra_body.keys().collect::<Vec<_>>())
            .field("top_p", &self.top_p)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("reasoning", &self.reasoning)
            .field("max_retries", &self.max_retries)
            .finish_non_exhaustive()
    }
}

impl Gemini {
    /// Starts configuring a Gemini provider.
    pub fn builder(model: impl Into<String>) -> GeminiBuilder {
        GeminiBuilder::new(model)
    }

    /// Reads `GEMINI_API_KEY` / `GOOGLE_API_KEY` and `GEMINI_BASE_URL`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        let mut builder = Self::builder(model);
        if let Ok(api_key) =
            std::env::var("GEMINI_API_KEY").or_else(|_| std::env::var("GOOGLE_API_KEY"))
        {
            builder = builder.api_key(api_key);
        }
        if let Ok(base_url) = std::env::var("GEMINI_BASE_URL") {
            builder = builder.base_url(base_url);
        }
        builder.build()
    }

    fn endpoint(&self, method: &str) -> String {
        let model = self.model.trim_start_matches('/');
        let model = if model.starts_with("models/") {
            model.to_owned()
        } else {
            format!("models/{model}")
        };
        format!("{}/{model}:{method}", self.base_url.trim_end_matches('/'))
    }

    fn request_body(&self, request: &ModelRequest) -> Value {
        let mut body = Map::new();
        body.insert(
            "contents".to_owned(),
            Value::Array(wire_contents(
                &request.messages,
                requires_tool_call_id(&self.model),
            )),
        );
        if let Some(system) = collect_system(&request.messages) {
            body.insert(
                "systemInstruction".to_owned(),
                json!({ "parts": [{ "text": system }] }),
            );
        }
        if !request.tools.is_empty() {
            body.insert(
                "tools".to_owned(),
                json!([{
                    "functionDeclarations": request
                        .tools
                        .iter()
                        .map(wire_tool)
                        .collect::<Vec<_>>()
                }]),
            );
            body.insert(
                "toolConfig".to_owned(),
                json!({ "functionCallingConfig": wire_tool_choice(&request.tool_choice) }),
            );
        }
        let mut generation = Map::new();
        if let Some(temperature) = self.temperature {
            generation.insert("temperature".to_owned(), json!(temperature));
        }
        if let Some(max_tokens) = request.max_tokens {
            generation.insert("maxOutputTokens".to_owned(), json!(max_tokens));
        }
        if let Some(top_p) = self.top_p {
            generation.insert("topP".to_owned(), json!(top_p));
        }
        let effort =
            effective_reasoning_effort(self.reasoning_effort.as_deref(), self.reasoning.as_ref());
        let enabled = self
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.enabled);
        let budget = self
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.budget_tokens);
        if enabled == Some(false) || effort.as_deref() == Some("none") {
            generation.insert("thinkingConfig".to_owned(), json!({"thinkingBudget": 0}));
        } else if let Some(budget) = budget {
            generation.insert(
                "thinkingConfig".to_owned(),
                json!({"thinkingBudget": budget}),
            );
        } else if let Some(effort) = effort {
            generation.insert(
                "thinkingConfig".to_owned(),
                json!({"thinkingLevel": effort}),
            );
        }
        if !generation.is_empty() {
            body.insert("generationConfig".to_owned(), Value::Object(generation));
        }
        merge_extra_body(&mut body, &self.extra_body);
        Value::Object(body)
    }
}

#[async_trait]
impl Model for Gemini {
    fn name(&self) -> &str {
        &self.model
    }

    fn context_window(&self) -> Option<usize> {
        self.context_window
    }

    async fn complete(&self, request: ModelRequest) -> Result<ModelResponse> {
        let body = self.request_body(&request);
        let request = self
            .client
            .post(self.endpoint("generateContent"))
            .headers(self.headers.clone())
            .json(&body)
            .build()?;
        let response = send_with_retry(&self.client, request, self.max_retries).await?;
        let raw = json_response(response).await?;
        parse_response(&raw)
    }

    async fn complete_stream(
        &self,
        request: ModelRequest,
        on_delta: &(dyn Fn(ModelDelta) + Send + Sync),
    ) -> Result<ModelResponse> {
        let body = self.request_body(&request);
        let request = self
            .client
            .post(format!(
                "{}?alt=sse",
                self.endpoint("streamGenerateContent")
            ))
            .headers(self.headers.clone())
            .json(&body)
            .build()?;
        let response = send_with_retry(&self.client, request, self.max_retries).await?;
        let response = ensure_success(response).await?;
        let mut stream = GeminiStream::default();
        read_sse(response, |data| stream.consume(data, on_delta)).await?;
        stream.finish(&self.model)
    }
}

/// Builder for [`Gemini`].
pub struct GeminiBuilder {
    model: String,
    api_key: Option<String>,
    base_url: String,
    context_window: Option<usize>,
    timeout: Duration,
    headers: BTreeMap<String, String>,
    temperature: Option<f32>,
    extra_body: BTreeMap<String, Value>,
    top_p: Option<f32>,
    reasoning_effort: Option<String>,
    reasoning: Option<ReasoningConfig>,
    http_client: Option<Client>,
    proxy_url: Option<String>,
    max_retries: u32,
}

impl GeminiBuilder {
    fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            api_key: None,
            base_url: DEFAULT_BASE_URL.to_owned(),
            context_window: None,
            timeout: Duration::from_secs(120),
            headers: BTreeMap::new(),
            temperature: None,
            extra_body: BTreeMap::new(),
            top_p: None,
            reasoning_effort: None,
            reasoning: None,
            http_client: None,
            proxy_url: None,
            max_retries: 2,
        }
    }

    /// Sets the Google API key.
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Sets the API base URL, normally ending in `/v1beta`.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Sets a context window used by automatic compression.
    pub fn context_window(mut self, tokens: usize) -> Self {
        self.context_window = Some(tokens);
        self
    }

    /// Sets the per-request timeout.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sets sampling temperature.
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Adds one request header.
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    /// Merges extra JSON fields into every request body.
    pub fn extra_body(mut self, extra_body: BTreeMap<String, Value>) -> Self {
        self.extra_body = extra_body;
        self
    }

    /// Sets nucleus sampling.
    pub fn top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Sets a reasoning level.
    pub fn reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    /// Sets structured reasoning controls.
    pub fn reasoning(mut self, reasoning: ReasoningConfig) -> Self {
        self.reasoning = Some(reasoning);
        self
    }

    /// Uses a caller-supplied HTTP client. Provider headers are still applied.
    pub fn http_client(mut self, client: Client) -> Self {
        self.http_client = Some(client);
        self
    }

    /// Routes requests through an HTTP proxy.
    pub fn proxy_url(mut self, proxy_url: impl Into<String>) -> Self {
        self.proxy_url = Some(proxy_url.into());
        self
    }

    /// Sets retries for retryable HTTP and connection failures.
    pub fn max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Builds the provider.
    pub fn build(self) -> Result<Gemini> {
        validate_provider_config(&self.model, &self.base_url)?;

        let mut headers = HeaderMap::new();
        if let Some(api_key) = self.api_key.filter(|key| !key.trim().is_empty()) {
            let value = HeaderValue::from_str(api_key.trim())
                .map_err(|error| Error::Configuration(format!("invalid API key: {error}")))?;
            headers.insert(HeaderName::from_static("x-goog-api-key"), value);
        }
        insert_extra_headers(&mut headers, self.headers)?;

        let client = if let Some(client) = self.http_client {
            client
        } else {
            build_http_client(HeaderMap::new(), self.timeout, self.proxy_url.as_deref())?
        };
        Ok(Gemini {
            client,
            model: self.model,
            base_url: self.base_url,
            headers,
            context_window: self.context_window,
            temperature: self.temperature,
            extra_body: self.extra_body,
            top_p: self.top_p,
            reasoning_effort: self.reasoning_effort,
            reasoning: self.reasoning,
            max_retries: self.max_retries,
        })
    }
}

impl std::fmt::Debug for GeminiBuilder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GeminiBuilder")
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("context_window", &self.context_window)
            .field("timeout", &self.timeout)
            .field("proxy_url", &self.proxy_url.as_ref().map(|_| "[REDACTED]"))
            .field("max_retries", &self.max_retries)
            .finish_non_exhaustive()
    }
}

fn collect_system(messages: &[Message]) -> Option<String> {
    let system = messages
        .iter()
        .filter(|message| message.role == Role::System)
        .map(Message::text)
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    (!system.is_empty()).then_some(system)
}

fn wire_contents(messages: &[Message], include_tool_call_ids: bool) -> Vec<Value> {
    let mut contents = Vec::new();
    let mut index = 0;
    while index < messages.len() {
        match messages[index].role {
            Role::System => index += 1,
            Role::User => {
                contents.push(json!({
                    "role": "user",
                    "parts": wire_parts(&messages[index].content)
                }));
                index += 1;
            }
            Role::Assistant => {
                let mut parts = wire_parts(&messages[index].content);
                parts.extend(messages[index].tool_calls.iter().enumerate().map(
                    |(call_index, call)| {
                        let mut function_call = json!({
                            "name": call.name,
                            "args": call.arguments
                        });
                        if include_tool_call_ids {
                            function_call["id"] = json!(if call.id.is_empty() {
                                format!("call_{call_index}")
                            } else {
                                call.id.clone()
                            });
                        }
                        json!({ "functionCall": function_call })
                    },
                ));
                if !parts.is_empty() {
                    contents.push(json!({ "role": "model", "parts": parts }));
                }
                index += 1;
            }
            Role::Tool => {
                let mut parts = Vec::new();
                while index < messages.len() && messages[index].role == Role::Tool {
                    let text = messages[index].text();
                    let (kind, value) = match text.strip_prefix("Tool error: ") {
                        Some(error) => ("error", error.to_owned()),
                        None => ("output", text),
                    };
                    let mut response = Map::new();
                    response.insert(kind.to_owned(), Value::String(value));
                    let mut function_response = json!({
                        "name": messages[index]
                            .name
                            .clone()
                            .unwrap_or_else(|| "tool".to_owned()),
                        "response": Value::Object(response)
                    });
                    if include_tool_call_ids && let Some(call_id) = &messages[index].tool_call_id {
                        function_response["id"] = json!(call_id);
                    }
                    parts.push(json!({
                        "functionResponse": function_response
                    }));
                    index += 1;
                }
                if !parts.is_empty() {
                    contents.push(json!({ "role": "user", "parts": parts }));
                }
            }
        }
    }
    contents
}

fn requires_tool_call_id(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    model.starts_with("claude-")
        || model.starts_with("gpt-oss-")
        || gemini_major_version(&model).is_some_and(|version| version >= 3)
}

fn gemini_major_version(model: &str) -> Option<u32> {
    let start = model.find("gemini-")? + "gemini-".len();
    let version = model[start..]
        .strip_prefix("live-")
        .unwrap_or(&model[start..]);
    let digits = version
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>();
    (!digits.is_empty()).then(|| digits.parse().ok()).flatten()
}

fn wire_parts(content: &[ContentPart]) -> Vec<Value> {
    content
        .iter()
        .map(|part| match part {
            ContentPart::Text { text } => json!({ "text": text }),
            ContentPart::Image { url, mime_type } => match parse_data_url(url) {
                Some((data_mime, data)) => json!({
                    "inlineData": {
                        "mimeType": mime_type.as_deref().unwrap_or(&data_mime),
                        "data": data
                    }
                }),
                None => json!({
                    "fileData": {
                        "mimeType": mime_type.as_deref().unwrap_or("image/*"),
                        "fileUri": url
                    }
                }),
            },
        })
        .collect()
}

fn wire_tool(tool: &ToolSpec) -> Value {
    json!({
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.input_schema
    })
}

fn wire_tool_choice(choice: &crate::ToolChoice) -> Value {
    match choice {
        crate::ToolChoice::Auto => json!({ "mode": "AUTO" }),
        crate::ToolChoice::None => json!({ "mode": "NONE" }),
        crate::ToolChoice::Required => json!({ "mode": "ANY" }),
        crate::ToolChoice::Named(name) => {
            json!({ "mode": "ANY", "allowedFunctionNames": [name] })
        }
    }
}

fn parse_response(raw: &Value) -> Result<ModelResponse> {
    if let Some(message) = gemini_error_message(raw) {
        return Err(model_error(message));
    }
    if let Some(reason) = raw
        .pointer("/promptFeedback/blockReason")
        .and_then(Value::as_str)
    {
        return Err(Error::Model(format!("Gemini blocked the prompt: {reason}")));
    }
    let candidate = raw
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|candidates| candidates.first())
        .ok_or_else(|| Error::InvalidModelResponse("Gemini returned no candidates".to_owned()))?;
    let (text, reasoning, tool_calls) = parse_parts(candidate);
    Ok(ModelResponse {
        message: Message {
            role: Role::Assistant,
            content: (!text.is_empty())
                .then_some(vec![ContentPart::text(text)])
                .unwrap_or_default(),
            tool_calls,
            tool_call_id: None,
            name: None,
            reasoning: (!reasoning.is_empty()).then_some(reasoning),
        },
        finish_reason: parse_finish_reason(candidate, raw),
        usage: parse_usage(raw.get("usageMetadata")),
        model: raw
            .get("modelVersion")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        raw: Some(raw.clone()),
    })
}

fn parse_parts(candidate: &Value) -> (String, String, Vec<crate::ToolCall>) {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    let mut tool_call_ids = BTreeSet::new();
    for part in candidate
        .pointer("/content/parts")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(value) = part.get("text").and_then(Value::as_str) {
            if part.get("thought").and_then(Value::as_bool) == Some(true) {
                reasoning.push_str(value);
            } else {
                text.push_str(value);
            }
        }
        if let Some(call) = part.get("functionCall") {
            let index = tool_calls.len();
            tool_calls.push(crate::ToolCall {
                id: unique_tool_call_id(
                    call.get("id").and_then(Value::as_str),
                    index,
                    &mut tool_call_ids,
                ),
                name: call
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                arguments: call
                    .get("args")
                    .filter(|arguments| !arguments.is_null())
                    .cloned()
                    .unwrap_or_else(|| json!({})),
            });
        }
    }
    (text, reasoning, tool_calls)
}

fn parse_finish_reason(candidate: &Value, raw: &Value) -> FinishReason {
    if candidate
        .pointer("/content/parts")
        .and_then(Value::as_array)
        .is_some_and(|parts| parts.iter().any(|part| part.get("functionCall").is_some()))
    {
        return FinishReason::ToolCalls;
    }
    match candidate.get("finishReason").and_then(Value::as_str) {
        Some("STOP") => FinishReason::Stop,
        Some("MAX_TOKENS") => FinishReason::Length,
        Some(
            "SAFETY"
            | "RECITATION"
            | "BLOCKLIST"
            | "PROHIBITED_CONTENT"
            | "SPII"
            | "IMAGE_SAFETY"
            | "IMAGE_PROHIBITED_CONTENT",
        ) => FinishReason::ContentFilter,
        Some(reason @ ("MALFORMED_FUNCTION_CALL" | "UNEXPECTED_TOOL_CALL" | "OTHER")) => {
            FinishReason::Other(reason.to_lowercase())
        }
        Some(reason) => FinishReason::Other(reason.to_lowercase()),
        None if raw.get("promptFeedback").is_some() => FinishReason::ContentFilter,
        None => FinishReason::Other("missing".to_owned()),
    }
}

fn parse_usage(usage: Option<&Value>) -> Usage {
    let Some(usage) = usage else {
        return Usage::default();
    };
    let prompt = usage
        .get("promptTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let cached = usage
        .get("cachedContentTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let candidates = usage
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let thoughts = usage
        .get("thoughtsTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    Usage {
        input_tokens: prompt.saturating_sub(cached) as u32,
        output_tokens: candidates.saturating_add(thoughts) as u32,
        cached_input_tokens: cached as u32,
        cache_write_input_tokens: 0,
        context_tokens: prompt.saturating_add(candidates).saturating_add(thoughts) as u32,
    }
}

fn gemini_error_message(value: &Value) -> Option<String> {
    let error = value.get("error")?;
    let message = error
        .get("message")
        .and_then(Value::as_str)
        .or_else(|| error.as_str())
        .unwrap_or("unknown error");
    let code = error
        .get("code")
        .or_else(|| error.get("status"))
        .and_then(Value::as_str);
    Some(match code {
        Some(code) => format!("Gemini API error {code}: {message}"),
        None => format!("Gemini API error: {message}"),
    })
}

fn unique_tool_call_id(
    provided: Option<&str>,
    index: usize,
    used: &mut BTreeSet<String>,
) -> String {
    let base = provided
        .filter(|id| !id.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("call_{index}"));
    let mut id = base.clone();
    let mut suffix = 2;
    while !used.insert(id.clone()) {
        id = format!("{base}_{suffix}");
        suffix += 1;
    }
    id
}

#[derive(Default)]
struct GeminiStream {
    text: String,
    reasoning: String,
    tool_calls: Vec<crate::ToolCall>,
    tool_call_ids: BTreeSet<String>,
    finish_reason: Option<FinishReason>,
    usage: Usage,
    model: Option<String>,
    saw_chunk: bool,
}

impl GeminiStream {
    fn consume(
        &mut self,
        data: &str,
        on_delta: &(dyn Fn(ModelDelta) + Send + Sync),
    ) -> Result<bool> {
        let value: Value = serde_json::from_str(data)?;
        if let Some(message) = gemini_error_message(&value) {
            return Err(model_error(message));
        }
        if let Some(reason) = value
            .pointer("/promptFeedback/blockReason")
            .and_then(Value::as_str)
        {
            return Err(Error::Model(format!("Gemini blocked the prompt: {reason}")));
        }
        self.saw_chunk = true;
        if let Some(model) = value.get("modelVersion").and_then(Value::as_str) {
            self.model = Some(model.to_owned());
        }
        if let Some(usage) = value.get("usageMetadata") {
            self.usage = parse_usage(Some(usage));
        }
        if let Some(candidate) = value
            .get("candidates")
            .and_then(Value::as_array)
            .and_then(|candidates| candidates.first())
        {
            if let Some(parts) = candidate
                .pointer("/content/parts")
                .and_then(Value::as_array)
            {
                for part in parts {
                    if let Some(text) = part.get("text").and_then(Value::as_str)
                        && !text.is_empty()
                    {
                        if part.get("thought").and_then(Value::as_bool) == Some(true) {
                            self.reasoning.push_str(text);
                            on_delta(ModelDelta::Reasoning {
                                text: text.to_owned(),
                            });
                        } else {
                            self.text.push_str(text);
                            on_delta(ModelDelta::Text {
                                text: text.to_owned(),
                            });
                        }
                    }
                    if let Some(call) = part.get("functionCall") {
                        let index = self.tool_calls.len();
                        let call = crate::ToolCall {
                            id: unique_tool_call_id(
                                call.get("id").and_then(Value::as_str),
                                index,
                                &mut self.tool_call_ids,
                            ),
                            name: call
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned(),
                            arguments: call
                                .get("args")
                                .filter(|arguments| !arguments.is_null())
                                .cloned()
                                .unwrap_or_else(|| json!({})),
                        };
                        on_delta(ModelDelta::ToolCall {
                            index,
                            id: Some(call.id.clone()),
                            name: Some(call.name.clone()),
                            arguments: Some(call.arguments.to_string()),
                        });
                        self.tool_calls.push(call);
                    }
                }
            }
            let has_function_call = candidate
                .pointer("/content/parts")
                .and_then(Value::as_array)
                .is_some_and(|parts| parts.iter().any(|part| part.get("functionCall").is_some()));
            if candidate.get("finishReason").is_some() || has_function_call {
                self.finish_reason = Some(parse_finish_reason(candidate, &value));
            }
        }
        Ok(false)
    }

    fn finish(self, fallback_model: &str) -> Result<ModelResponse> {
        if !self.saw_chunk {
            return Err(Error::InvalidModelResponse(
                "Gemini stream contained no chunks".to_owned(),
            ));
        }
        let finish_reason = self.finish_reason.ok_or_else(|| {
            Error::InvalidModelResponse("Gemini stream ended before a finish reason".to_owned())
        })?;
        Ok(ModelResponse {
            message: Message {
                role: Role::Assistant,
                content: (!self.text.is_empty())
                    .then_some(vec![ContentPart::text(self.text)])
                    .unwrap_or_default(),
                tool_calls: self.tool_calls,
                tool_call_id: None,
                name: None,
                reasoning: (!self.reasoning.is_empty()).then_some(self.reasoning),
            },
            finish_reason,
            usage: self.usage,
            model: Some(self.model.unwrap_or_else(|| fallback_model.to_owned())),
            raw: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    fn gemini() -> Gemini {
        Gemini::builder("gemini-test")
            .api_key("test")
            .build()
            .unwrap()
    }

    #[test]
    fn encodes_gemini_tools_and_function_results() {
        let request = ModelRequest {
            messages: vec![
                Message::system("Be concise."),
                Message::user("use a tool"),
                Message::assistant_with_tool_calls(
                    "",
                    vec![crate::ToolCall {
                        id: "call-1".to_owned(),
                        name: "echo".to_owned(),
                        arguments: json!({ "text": "hi" }),
                    }],
                ),
                Message::tool_result("call-1", "ok").with_name("echo"),
            ],
            tools: vec![ToolSpec::new(
                "echo",
                "Echo",
                json!({ "type": "object", "properties": {} }),
            )],
            tool_choice: crate::ToolChoice::Auto,
            temperature: Some(0.2),
            max_tokens: Some(100),
        };
        let body = gemini().request_body(&request);
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "Be concise.");
        assert_eq!(
            body["contents"][1]["parts"][0]["functionCall"]["name"],
            "echo"
        );
        assert!(body["contents"][1]["parts"][0]["functionCall"]["id"].is_null());
        assert_eq!(
            body["contents"][2]["parts"][0]["functionResponse"]["name"],
            "echo"
        );
        assert!(body["contents"][2]["parts"][0]["functionResponse"]["id"].is_null());
        assert_eq!(body["tools"][0]["functionDeclarations"][0]["name"], "echo");
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 100);
    }

    #[test]
    fn merges_nested_extra_body_into_gemini_generation_config() {
        let request = ModelRequest {
            messages: vec![Message::user("hello")],
            tools: Vec::new(),
            tool_choice: crate::ToolChoice::Auto,
            temperature: Some(0.2),
            max_tokens: Some(100),
        };
        let provider = Gemini::builder("gemini-test")
            .api_key("test")
            .temperature(0.2)
            .extra_body(BTreeMap::from([(
                "generationConfig".to_owned(),
                json!({
                    "topP": 0.8,
                    "thinkingConfig": {"thinkingBudget": 0}
                }),
            )]))
            .build()
            .unwrap();
        let body = provider.request_body(&request);

        let temperature = body["generationConfig"]["temperature"]
            .as_f64()
            .expect("temperature");
        assert!((temperature - 0.2).abs() < 1e-6);
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 100);
        assert!((body["generationConfig"]["topP"].as_f64().unwrap() - 0.8).abs() < 1e-6);
        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["thinkingBudget"],
            0
        );
    }

    #[test]
    fn encodes_formal_top_p_and_reasoning_disable() {
        let request = ModelRequest {
            messages: vec![Message::user("hello")],
            tools: Vec::new(),
            tool_choice: crate::ToolChoice::Auto,
            temperature: None,
            max_tokens: None,
        };
        let provider = Gemini::builder("gemini-test")
            .api_key("test")
            .top_p(0.8)
            .reasoning(ReasoningConfig {
                enabled: Some(false),
                effort: None,
                summary: None,
                budget_tokens: None,
            })
            .build()
            .unwrap();

        let body = provider.request_body(&request);
        assert!((body["generationConfig"]["topP"].as_f64().unwrap() - 0.8).abs() < 1e-6);
        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["thinkingBudget"],
            0
        );
    }

    #[test]
    fn sends_tool_call_ids_for_gemini_3_and_maps_tool_errors() {
        let request = ModelRequest {
            messages: vec![
                Message::user("use a tool"),
                Message::assistant_with_tool_calls(
                    "",
                    vec![crate::ToolCall {
                        id: "call-1".to_owned(),
                        name: "echo".to_owned(),
                        arguments: json!({ "text": "hi" }),
                    }],
                ),
                Message::tool_result("call-1", "Tool error: denied").with_name("echo"),
            ],
            tools: Vec::new(),
            tool_choice: crate::ToolChoice::Auto,
            temperature: None,
            max_tokens: None,
        };
        let body = Gemini::builder("gemini-3-pro-preview")
            .api_key("test")
            .build()
            .unwrap()
            .request_body(&request);

        assert_eq!(
            body["contents"][1]["parts"][0]["functionCall"]["id"],
            "call-1"
        );
        assert_eq!(
            body["contents"][2]["parts"][0]["functionResponse"]["id"],
            "call-1"
        );
        assert_eq!(
            body["contents"][2]["parts"][0]["functionResponse"]["response"]["error"],
            "denied"
        );
    }

    #[test]
    fn decodes_gemini_response() {
        let raw = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "hello"},
                        {"functionCall": {"id": "call-1", "name": "echo", "args": {"text": "hi"}}}
                    ]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4},
            "modelVersion": "gemini-test"
        });
        let response = parse_response(&raw).unwrap();
        assert_eq!(response.message.text(), "hello");
        assert_eq!(response.message.tool_calls[0].id, "call-1");
        assert_eq!(response.finish_reason, FinishReason::ToolCalls);
        assert_eq!(response.usage.output_tokens, 4);
    }

    #[test]
    fn parses_gemini_thought_parts() {
        let raw = json!({
            "candidates": [{
                "content": {"parts": [
                    {"text": "private thought", "thought": true},
                    {"text": "hello"}
                ]},
                "finishReason": "STOP"
            }]
        });
        let response = parse_response(&raw).unwrap();
        assert_eq!(
            response.message.reasoning.as_deref(),
            Some("private thought")
        );
        assert_eq!(response.message.text(), "hello");
    }

    #[test]
    fn assembles_gemini_stream() {
        let deltas = Mutex::new(Vec::new());
        let on_delta = |delta| deltas.lock().unwrap().push(delta);
        let mut stream = GeminiStream::default();
        stream
            .consume(
                r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"thought","thought":true}]}}],"usageMetadata":{"promptTokenCount":8}}"#,
                &on_delta,
            )
            .unwrap();
        stream
            .consume(
                r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"hel"}]}}],"usageMetadata":{"promptTokenCount":8}}"#,
                &on_delta,
            )
            .unwrap();
        stream
            .consume(
                r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"lo"},{"functionCall":{"id":"call-1","name":"echo","args":{"text":"hi"}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":8,"candidatesTokenCount":4},"modelVersion":"gemini-test"}"#,
                &on_delta,
            )
            .unwrap();
        let response = stream.finish("fallback").unwrap();
        assert_eq!(response.message.text(), "hello");
        assert_eq!(response.message.reasoning.as_deref(), Some("thought"));
        assert_eq!(
            response.message.tool_calls[0].arguments,
            json!({ "text": "hi" })
        );
        assert_eq!(response.finish_reason, FinishReason::ToolCalls);
        assert_eq!(response.usage.output_tokens, 4);
        assert_eq!(deltas.lock().unwrap().len(), 4);
    }

    #[test]
    fn encodes_data_url_images_as_inline_data() {
        let request = ModelRequest {
            messages: vec![Message::user_with_content(vec![
                ContentPart::text("describe"),
                ContentPart::image("data:image/png;base64,aGVsbG8="),
            ])],
            tools: Vec::new(),
            tool_choice: crate::ToolChoice::Auto,
            temperature: None,
            max_tokens: None,
        };

        let body = gemini().request_body(&request);
        assert_eq!(
            body["contents"][0]["parts"][1]["inlineData"]["mimeType"],
            "image/png"
        );
        assert_eq!(
            body["contents"][0]["parts"][1]["inlineData"]["data"],
            "aGVsbG8="
        );
    }

    #[test]
    fn skips_thoughts_and_deduplicates_tool_call_ids() {
        let raw = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "private reasoning", "thought": true},
                        {"functionCall": {"id": "same", "name": "first", "args": {}}},
                        {"functionCall": {"id": "same", "name": "second", "args": {}}}
                    ]
                },
                "finishReason": "STOP"
            }]
        });

        let response = parse_response(&raw).unwrap();
        assert!(response.message.text().is_empty());
        assert_eq!(
            response.message.reasoning.as_deref(),
            Some("private reasoning")
        );
        assert_eq!(response.message.tool_calls[0].id, "same");
        assert_eq!(response.message.tool_calls[1].id, "same_2");
        assert_eq!(response.finish_reason, FinishReason::ToolCalls);
    }

    #[test]
    fn surfaces_stream_errors_and_missing_finish_reason() {
        let on_delta = |_delta| {};
        let mut stream = GeminiStream::default();
        let error = stream
            .consume(
                r#"{"error":{"status":"INVALID_ARGUMENT","message":"bad request"}}"#,
                &on_delta,
            )
            .unwrap_err();
        assert!(error.to_string().contains("bad request"));

        let mut stream = GeminiStream::default();
        stream
            .consume(
                r#"{"candidates":[{"content":{"parts":[{"text":"partial"}]}}]}"#,
                &on_delta,
            )
            .unwrap();
        let error = stream.finish("test").unwrap_err();
        assert!(error.to_string().contains("finish reason"));
    }
}
