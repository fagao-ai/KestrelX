use std::{collections::BTreeMap, time::Duration};

use reqwest::{
    Client, Request, Response, StatusCode,
    header::{HeaderMap, HeaderName, HeaderValue},
};
use serde_json::{Map, Value};

use crate::{Error, ReasoningConfig, Result};

pub(crate) fn provider_http_error(status: StatusCode, body: &[u8]) -> Error {
    let body = String::from_utf8_lossy(body);
    let message = provider_error_message(&body).unwrap_or_else(|| truncate(&body, 2_000));
    if matches!(
        status,
        StatusCode::BAD_REQUEST | StatusCode::PAYLOAD_TOO_LARGE | StatusCode::UNPROCESSABLE_ENTITY
    ) && is_context_overflow_message(&message)
    {
        Error::ContextWindowExceeded(message)
    } else {
        Error::Provider {
            status: status.as_u16(),
            message,
        }
    }
}

pub(crate) fn model_error(message: impl Into<String>) -> Error {
    let message = message.into();
    if is_context_overflow_message(&message) {
        Error::ContextWindowExceeded(message)
    } else {
        Error::Model(message)
    }
}

pub(crate) fn is_context_overflow_message(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    if [
        "rate limit",
        "rate_limit",
        "per minute",
        "too many requests",
        "quota",
    ]
    .iter()
    .any(|needle| message.contains(needle))
    {
        return false;
    }
    [
        "context length",
        "context window",
        "context limit",
        "context_length_exceeded",
        "maximum context",
        "prompt is too long",
        "input is too long",
        "too many tokens",
        "token count exceeds",
        "request too large",
        "exceeds the maximum",
    ]
    .iter()
    .any(|needle| message.contains(needle))
}

fn provider_error_message(body: &str) -> Option<String> {
    let value: Value = serde_json::from_str(body).ok()?;
    let error = value.get("error").unwrap_or(&value);
    let message = error
        .get("message")
        .and_then(Value::as_str)
        .or_else(|| error.as_str())?;
    let code = error
        .get("code")
        .or_else(|| error.get("type"))
        .and_then(Value::as_str)
        .filter(|code| !code.is_empty());
    Some(match code {
        Some(code) => truncate(&format!("{code}: {message}"), 2_000),
        None => truncate(message, 2_000),
    })
}

pub(crate) fn validate_provider_config(model: &str, base_url: &str) -> Result<()> {
    if model.trim().is_empty() {
        return Err(Error::Configuration(
            "model name cannot be empty".to_owned(),
        ));
    }
    if base_url.trim().is_empty() {
        return Err(Error::Configuration("base URL cannot be empty".to_owned()));
    }
    Ok(())
}

pub(crate) fn insert_extra_headers(
    headers: &mut HeaderMap,
    values: BTreeMap<String, String>,
) -> Result<()> {
    for (name, value) in values {
        let name = HeaderName::from_bytes(name.as_bytes()).map_err(|error| {
            Error::Configuration(format!("invalid HTTP header name `{name}`: {error}"))
        })?;
        let value = HeaderValue::from_str(&value).map_err(|error| {
            Error::Configuration(format!("invalid HTTP header value for `{name}`: {error}"))
        })?;
        headers.insert(name, value);
    }
    Ok(())
}

pub(crate) fn merge_extra_body(body: &mut Map<String, Value>, extra: &BTreeMap<String, Value>) {
    for (key, value) in extra {
        if let (Some(Value::Object(target)), Value::Object(source)) = (body.get_mut(key), value) {
            merge_object(target, source);
        } else {
            body.insert(key.clone(), value.clone());
        }
    }
}

fn merge_object(target: &mut Map<String, Value>, source: &Map<String, Value>) {
    for (key, value) in source {
        if let (Some(Value::Object(current)), Value::Object(incoming)) =
            (target.get_mut(key), value)
        {
            merge_object(current, incoming);
        } else {
            target.insert(key.clone(), value.clone());
        }
    }
}

pub(crate) fn effective_reasoning_effort(
    explicit: Option<&str>,
    reasoning: Option<&ReasoningConfig>,
) -> Option<String> {
    if reasoning.and_then(|reasoning| reasoning.enabled) == Some(false) {
        return Some("none".to_owned());
    }
    reasoning
        .and_then(|reasoning| reasoning.effort.clone())
        .or_else(|| explicit.map(ToOwned::to_owned))
}

pub(crate) fn build_http_client(
    headers: HeaderMap,
    timeout: Duration,
    proxy_url: Option<&str>,
) -> Result<Client> {
    let mut builder = Client::builder().default_headers(headers).timeout(timeout);
    if let Some(proxy_url) = proxy_url {
        builder = builder.proxy(reqwest::Proxy::all(proxy_url)?);
    }
    Ok(builder.build()?)
}

pub(crate) async fn send_with_retry(
    client: &Client,
    request: Request,
    max_retries: u32,
) -> Result<Response> {
    let mut attempt = 0u32;
    loop {
        let current = request
            .try_clone()
            .ok_or_else(|| Error::Configuration("provider request cannot be cloned".to_owned()))?;
        match client.execute(current).await {
            Ok(response) if attempt < max_retries && retryable_status(response.status()) => {
                let delay = retry_delay(&response, attempt);
                drop(response);
                tokio::time::sleep(delay).await;
                attempt += 1;
            }
            Ok(response) => return Ok(response),
            Err(error) if attempt < max_retries && (error.is_timeout() || error.is_connect()) => {
                tokio::time::sleep(retry_backoff(attempt)).await;
                attempt += 1;
            }
            Err(error) => return Err(error.into()),
        }
    }
}

fn retryable_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::REQUEST_TIMEOUT
            | StatusCode::TOO_MANY_REQUESTS
            | StatusCode::INTERNAL_SERVER_ERROR
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT
    )
}

fn retry_delay(response: &Response, attempt: u32) -> Duration {
    response
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        .map(|seconds| Duration::from_secs(seconds.min(30)))
        .unwrap_or_else(|| retry_backoff(attempt))
}

fn retry_backoff(attempt: u32) -> Duration {
    Duration::from_millis(200u64.saturating_mul(1u64 << attempt.min(4)))
}

#[cfg(any(feature = "openai", test))]
pub(crate) fn resolve_endpoint(
    base_url: &str,
    suffix: &str,
    accepted_full_endpoints: &[&str],
) -> String {
    let base = base_url.trim_end_matches('/');
    if accepted_full_endpoints
        .iter()
        .any(|endpoint| base.ends_with(endpoint))
    {
        base.to_owned()
    } else {
        format!("{base}{suffix}")
    }
}

#[cfg(any(feature = "anthropic", test))]
pub(crate) fn resolve_versioned_endpoint(
    base_url: &str,
    version: &str,
    suffix: &str,
    accepted_full_endpoints: &[&str],
) -> String {
    let base = base_url.trim_end_matches('/');
    if accepted_full_endpoints
        .iter()
        .any(|endpoint| base.ends_with(endpoint))
    {
        base.to_owned()
    } else if base.ends_with(version) {
        format!("{base}{suffix}")
    } else {
        format!("{base}{version}{suffix}")
    }
}

#[cfg(any(feature = "anthropic", feature = "gemini", test))]
pub(crate) fn parse_data_url(url: &str) -> Option<(String, String)> {
    let (metadata, data) = url.strip_prefix("data:")?.split_once(',')?;
    let mime_type = metadata.strip_suffix(";base64")?;
    if mime_type.is_empty() || data.is_empty() {
        return None;
    }
    Some((mime_type.to_owned(), data.to_owned()))
}

#[cfg(any(feature = "openai", test))]
pub(crate) fn decode_tool_arguments(raw: &str) -> Value {
    if raw.trim().is_empty() {
        return Value::Object(Default::default());
    }
    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_owned()))
}

#[cfg(any(feature = "anthropic", test))]
pub(crate) fn object_tool_arguments(arguments: Value) -> Value {
    if arguments.is_null() {
        Value::Object(Default::default())
    } else {
        arguments
    }
}

pub(crate) async fn ensure_success(response: Response) -> Result<Response> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.bytes().await?;
    Err(provider_http_error(status, &body))
}

pub(crate) async fn json_response(response: Response) -> Result<Value> {
    let status = response.status();
    let bytes = response.bytes().await?;
    if !status.is_success() {
        return Err(provider_http_error(status, &bytes));
    }
    Ok(serde_json::from_slice(&bytes)?)
}

pub(crate) async fn read_sse(
    mut response: Response,
    mut on_data: impl FnMut(&str) -> Result<bool>,
) -> Result<()> {
    let mut buffer = Vec::new();
    loop {
        let Some(chunk) = response.chunk().await? else {
            break;
        };
        buffer.extend_from_slice(&chunk);
        for data in drain_sse_data(&mut buffer)? {
            if on_data(&data)? {
                return Ok(());
            }
        }
    }
    if !buffer.is_empty() {
        buffer.push(b'\n');
        for data in drain_sse_data(&mut buffer)? {
            if on_data(&data)? {
                return Ok(());
            }
        }
    }
    Ok(())
}

pub(crate) fn drain_sse_data(buffer: &mut Vec<u8>) -> Result<Vec<String>> {
    let mut payloads = Vec::new();
    let mut consumed = 0usize;

    while let Some(relative) = buffer[consumed..].iter().position(|byte| *byte == b'\n') {
        let end = consumed + relative;
        let mut line = &buffer[consumed..end];
        if line.ends_with(b"\r") {
            line = &line[..line.len() - 1];
        }
        if let Some(payload) = line.strip_prefix(b"data:") {
            let payload = payload.strip_prefix(b" ").unwrap_or(payload);
            if !payload.is_empty() {
                let payload = std::str::from_utf8(payload).map_err(|error| {
                    Error::Protocol(format!("invalid UTF-8 in SSE stream: {error}"))
                })?;
                payloads.push(payload.to_owned());
            }
        }
        consumed = end + 1;
    }

    buffer.drain(..consumed);
    Ok(payloads)
}

pub(crate) fn truncate(value: &str, max_chars: usize) -> String {
    let mut truncated = value.chars().take(max_chars).collect::<String>();
    if value.chars().count() > max_chars {
        truncated.push_str("...");
    }
    truncated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_sse_data_across_chunks() {
        let mut buffer = b"event: message\ndata: {\"choices\":[]}\n\ndata: [DONE]\r\n".to_vec();
        let payloads = drain_sse_data(&mut buffer).unwrap();
        assert_eq!(payloads, vec!["{\"choices\":[]}", "[DONE]"]);
        assert!(buffer.is_empty());
    }

    #[test]
    fn extracts_provider_error_message() {
        let body = br#"{"error":{"type":"invalid_request_error","message":"bad model"}}"#;
        let error = provider_http_error(StatusCode::BAD_REQUEST, body);
        assert!(
            error
                .to_string()
                .contains("invalid_request_error: bad model")
        );
    }

    #[test]
    fn classifies_context_window_errors() {
        let body = br#"{"error":{"code":"context_length_exceeded","message":"too many tokens"}}"#;
        let error = provider_http_error(StatusCode::BAD_REQUEST, body);
        assert!(matches!(error, Error::ContextWindowExceeded(_)));

        let error = model_error("prompt is too long: 205000 tokens");
        assert!(matches!(error, Error::ContextWindowExceeded(_)));

        let error = model_error("invalid API key");
        assert!(matches!(error, Error::Model(_)));

        let error = model_error("too many tokens per minute");
        assert!(matches!(error, Error::Model(_)));

        let body = br#"{"error":{"code":"rate_limit","message":"too many tokens per minute"}}"#;
        let error = provider_http_error(StatusCode::TOO_MANY_REQUESTS, body);
        assert!(matches!(error, Error::Provider { status: 429, .. }));
    }

    #[test]
    fn classifies_retryable_statuses() {
        assert!(retryable_status(StatusCode::TOO_MANY_REQUESTS));
        assert!(retryable_status(StatusCode::BAD_GATEWAY));
        assert!(retryable_status(StatusCode::SERVICE_UNAVAILABLE));
        assert!(!retryable_status(StatusCode::UNAUTHORIZED));
        assert!(!retryable_status(StatusCode::BAD_REQUEST));
    }

    #[test]
    fn resolves_versioned_endpoints() {
        assert_eq!(
            resolve_versioned_endpoint(
                "https://api.example.com",
                "/v1",
                "/messages",
                &["/messages"]
            ),
            "https://api.example.com/v1/messages"
        );
        assert_eq!(
            resolve_versioned_endpoint(
                "https://api.example.com/v1",
                "/v1",
                "/messages",
                &["/messages"]
            ),
            "https://api.example.com/v1/messages"
        );
        assert_eq!(
            resolve_versioned_endpoint(
                "https://api.example.com/v1/messages",
                "/v1",
                "/messages",
                &["/messages"]
            ),
            "https://api.example.com/v1/messages"
        );
    }

    #[test]
    fn parses_media_and_tool_arguments() {
        assert_eq!(
            parse_data_url("data:image/png;base64,aGVsbG8="),
            Some(("image/png".to_owned(), "aGVsbG8=".to_owned()))
        );
        assert!(parse_data_url("https://example.com/image.png").is_none());
        assert_eq!(decode_tool_arguments(""), Value::Object(Default::default()));
        assert_eq!(
            decode_tool_arguments(r#"{"text":"hi"}"#),
            serde_json::json!({"text": "hi"})
        );
        assert_eq!(
            object_tool_arguments(Value::Null),
            Value::Object(Default::default())
        );
    }
}
