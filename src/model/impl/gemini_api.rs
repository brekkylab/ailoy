//! A language model that calls the Gemini API (`generativelanguage.googleapis.com`)
//! directly over HTTP.
//!
//! Every call is streamed (`:streamGenerateContent?alt=sse`) and read as server-sent
//! events; [`infer`](InferLangModel::infer) accumulates the same stream.

use std::collections::HashMap;

use anyhow::{Context as _, bail};
use futures::{
    StreamExt as _,
    future::BoxFuture,
    stream::{self, BoxStream},
};

use crate::{
    datatype::Value,
    message::{
        Delta as _, FinishReason, Message, MessageDeltaOutput, MessageOutput, Part, PartDelta,
        PartDeltaFunction, PartFunction, PartImage, Role, TokenUsage,
    },
    model::{InferLangModel, LangModelOptions, ThinkingEffort, api_error},
    to_value,
    tool::ToolDesc,
};

const API_BASE: &str = "https://generativelanguage.googleapis.com/v1beta/models";

/// Runs Gemini through the Gemini API.
///
/// Unlike [`GeminiCliModel`](super::GeminiCliModel), images are sent too, as inline data;
/// image URLs other than `data:` URIs are rejected.
#[derive(Clone)]
pub struct GeminiApiModel {
    api_key: String,
    model: String,
}

impl std::fmt::Debug for GeminiApiModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiApiModel")
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .finish()
    }
}

impl GeminiApiModel {
    /// Runs `model`, an API model id (e.g. "gemini-3.5-flash"), with `api_key`.
    pub fn new(model: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            api_key: api_key.into(),
        }
    }

    /// Runs `model` with the key read from `GEMINI_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> anyhow::Result<Self> {
        let api_key = std::env::var("GEMINI_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .context("GEMINI_API_KEY is not set")?;
        Ok(Self::new(model, api_key))
    }

    /// The request body for one call.
    fn body(
        &self,
        messages: &[Message],
        tools: &[ToolDesc],
        options: &LangModelOptions,
    ) -> anyhow::Result<serde_json::Value> {
        let mut body = to_value!({"contents": contents(messages)?});
        let obj = body.as_object_mut().unwrap();

        let system = messages
            .iter()
            .filter(|m| m.role == Role::System)
            .flat_map(|m| m.contents.iter().filter_map(|p| p.as_text()))
            .collect::<Vec<_>>()
            .join("\n\n");
        if !system.is_empty() {
            obj.insert(
                "systemInstruction".into(),
                to_value!({"parts": [{"text": system}]}),
            );
        }

        if !tools.is_empty() {
            let declarations: Vec<Value> = tools
                .iter()
                .map(|tool| {
                    let mut out = to_value!({
                        "name": &tool.name,
                        "parametersJsonSchema": tool.parameters.clone(),
                    });
                    if let Some(desc) = &tool.description {
                        out.as_object_mut()
                            .unwrap()
                            .insert("description".into(), desc.into());
                    }
                    out
                })
                .collect();
            obj.insert(
                "tools".into(),
                to_value!([{"functionDeclarations": declarations}]),
            );
        }

        let mut config = Value::object_empty();
        let config_obj = config.as_object_mut().unwrap();
        // Unset keeps the model's default.
        if let Some(effort) = options.thinking_effort {
            // Gemini 2.x takes a token budget, later models a level. Thoughts come back
            // only when asked for.
            let thinking = if self.model.starts_with("gemini-2") {
                let budget: i64 = match effort {
                    ThinkingEffort::Low => 2048,
                    ThinkingEffort::Medium => 8192,
                    ThinkingEffort::High => 24576,
                };
                to_value!({"thinkingBudget": budget, "includeThoughts": true})
            } else {
                let level = match effort {
                    ThinkingEffort::Low => "low",
                    ThinkingEffort::Medium => "medium",
                    ThinkingEffort::High => "high",
                };
                to_value!({"thinkingLevel": level, "includeThoughts": true})
            };
            config_obj.insert("thinkingConfig".into(), thinking);
        }
        if let Some(schema) = &options.output_schema {
            config_obj.insert("responseMimeType".into(), "application/json".into());
            config_obj.insert("responseJsonSchema".into(), schema.clone());
        }
        if !config_obj.is_empty() {
            obj.insert("generationConfig".into(), config);
        }

        Ok(body.into())
    }
}

impl InferLangModel for GeminiApiModel {
    fn infer(
        &self,
        messages: &[Message],
        tools: &[ToolDesc],
        options: &LangModelOptions,
    ) -> BoxFuture<'static, anyhow::Result<MessageOutput>> {
        let mut deltas = self.infer_stream(messages, tools, options);
        Box::pin(async move {
            let mut acc = MessageDeltaOutput::new();
            while let Some(delta) = deltas.next().await {
                acc = acc.accumulate(delta?)?;
            }
            acc.finish()
        })
    }

    fn infer_stream(
        &self,
        messages: &[Message],
        tools: &[ToolDesc],
        options: &LangModelOptions,
    ) -> BoxStream<'static, anyhow::Result<MessageDeltaOutput>> {
        let body = match self.body(messages, tools, options) {
            Ok(body) => body,
            Err(e) => return Box::pin(stream::once(async move { Err(e) })),
        };
        let url = format!("{API_BASE}/{}:streamGenerateContent?alt=sse", self.model);
        let api_key = self.api_key.clone();

        Box::pin(async_stream::try_stream! {
            let response = send(&url, &api_key, &body).await?;

            let mut saw_finish = false;
            let mut bytes = response.bytes_stream();
            let mut buf = Vec::new();
            // Network chunks don't align with events, so events are cut out of a buffer.
            loop {
                let chunk = bytes.next().await.transpose()?;
                let at_eof = chunk.is_none();
                match chunk {
                    Some(chunk) => buf.extend_from_slice(&chunk),
                    // A final event may lack its trailing blank line.
                    None => buf.extend_from_slice(b"\n\n"),
                }
                while let Some(data) = next_event(&mut buf) {
                    if let Some(out) = parse_chunk(&data)? {
                        saw_finish |= out.finish_reason.is_some();
                        yield out;
                    }
                }
                if at_eof {
                    break;
                }
            }

            if !saw_finish {
                Err(anyhow::anyhow!("the Gemini stream ended before the reply finished"))?;
            }
        })
    }
}

/// One client for every call, so connections are reused. The read timeout bounds each
/// read, not the whole stream, so a long reply is not cut off.
static CLIENT: std::sync::LazyLock<reqwest::Client> = std::sync::LazyLock::new(|| {
    reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .read_timeout(std::time::Duration::from_secs(300))
        .build()
        .expect("the HTTP client builds")
});

/// POSTs `body`, retrying transient 429s and 5xx overloads with backoff, and returns the
/// successful response unread.
async fn send(
    url: &str,
    api_key: &str,
    body: &serde_json::Value,
) -> anyhow::Result<reqwest::Response> {
    const MAX_RETRIES: u32 = 3;
    const MAX_WAIT_SECS: u64 = 10;
    // The transient errors and overloads (529) servers recover from; 429 is checked apart.
    const RETRY_STATUSES: [u16; 5] = [500, 502, 503, 504, 529];

    for attempt in 0..=MAX_RETRIES {
        let response = CLIENT
            .post(url)
            .header("x-goog-api-key", api_key)
            .header("accept", "text/event-stream")
            .json(body)
            .send()
            .await?;

        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        if status.as_u16() == 429 && attempt < MAX_RETRIES {
            let text = response.text().await.unwrap_or_default();
            // A quota that is used up comes without a RetryInfo, and does not pass with time.
            if !text.contains("google.rpc.RetryInfo") {
                return Err(api_error(
                    status.as_u16(),
                    format!("Gemini API request failed with status {status}: {text}"),
                ));
            }
            let wait_secs = (1u64 << attempt).min(MAX_WAIT_SECS);
            log::warn!(
                "Rate limited (429). Retrying after {wait_secs}s (attempt {}/{MAX_RETRIES})",
                attempt + 1
            );
            tokio::time::sleep(std::time::Duration::from_secs(wait_secs)).await;
            continue;
        }
        if RETRY_STATUSES.contains(&status.as_u16()) && attempt < MAX_RETRIES {
            let wait_secs = (1u64 << attempt).min(MAX_WAIT_SECS);
            log::warn!(
                "Request failed with status {status}. Retrying after {wait_secs}s (attempt {}/{MAX_RETRIES})",
                attempt + 1
            );
            tokio::time::sleep(std::time::Duration::from_secs(wait_secs)).await;
            continue;
        }
        let text = response.text().await.unwrap_or_default();
        return Err(api_error(
            status.as_u16(),
            format!("Gemini API request failed with status {status}: {text}"),
        ));
    }
    unreachable!("retry loop returns or bails on every path")
}

/// Cuts the next complete SSE event out of `buf` and returns its joined `data:` lines;
/// `None` until a blank line ends one. Events without data come back empty.
fn next_event(buf: &mut Vec<u8>) -> Option<String> {
    let (pos, len) = buf
        .windows(2)
        .position(|w| w == b"\n\n")
        .map(|p| (p, 2))
        .or_else(|| {
            buf.windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map(|p| (p, 4))
        })?;
    let raw: Vec<u8> = buf.drain(..pos + len).collect();
    Some(
        String::from_utf8_lossy(&raw)
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(|data| data.strip_prefix(' ').unwrap_or(data))
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

/// Parses one streamed `GenerateContentResponse` into a delta; a chunk without a candidate
/// gives `None`, and an error chunk fails.
fn parse_chunk(data: &str) -> anyhow::Result<Option<MessageDeltaOutput>> {
    if data.is_empty() {
        return Ok(None);
    }
    let val: Value = serde_json::from_str(data)?;
    if let Some(error) = val.pointer("/error") {
        bail!(
            "Gemini stream error ({}): {}",
            error
                .pointer("/status")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown"),
            error
                .pointer("/message")
                .and_then(|v| v.as_str())
                .unwrap_or("(no message)")
        );
    }
    if let Some(reason) = val
        .pointer("/promptFeedback/blockReason")
        .and_then(|v| v.as_str())
    {
        bail!("Gemini blocked the prompt: {reason}");
    }
    let Some(candidate) = val.pointer("/candidates/0") else {
        return Ok(None);
    };

    let mut out = MessageDeltaOutput::new();
    // Candidates are always the model's; the role is set even on a chunk without content.
    out.delta.role = Some(Role::Assistant);
    // Whether the signature taken is a call's, which wins over a text's.
    let mut call_signed = false;
    for part in candidate
        .pointer("/content/parts")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
    {
        // Parallel calls carry the signature on the first only, which is where
        // `contents` puts it back.
        if let Some(sig) = part.pointer("/thoughtSignature").and_then(|v| v.as_str()) {
            let is_call = part.pointer("/functionCall").is_some();
            if !call_signed && (is_call || out.delta.signature.is_none()) {
                out.delta.signature = Some(sig.to_owned());
                call_signed = is_call;
            }
        }
        let is_thought = part.pointer("/thought").and_then(|v| v.as_bool()) == Some(true);
        if let Some(text) = part.pointer("/text").and_then(|v| v.as_str()) {
            if is_thought {
                out.delta.thinking = Some(out.delta.thinking.unwrap_or_default() + text);
            } else if !text.is_empty() {
                out.delta.contents.push(PartDelta::Text {
                    text: text.to_owned(),
                });
            }
        } else if let Some(call) = part.pointer("/functionCall") {
            // Newer models give each call an id; otherwise one is made up.
            let id = call
                .pointer("/id")
                .and_then(|v| v.as_str())
                .map(str::to_owned)
                .unwrap_or_else(|| {
                    format!("call-{}", &uuid::Uuid::new_v4().simple().to_string()[..12])
                });
            out.delta.tool_calls.push(PartDelta::Function {
                id: Some(id),
                function: PartDeltaFunction::WithParsedArgs {
                    name: call
                        .pointer("/name")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_owned(),
                    arguments: call.pointer("/args").cloned().unwrap_or(Value::Null),
                },
            });
        }
    }

    // Reported as STOP for tool calls too; `finish` turns it into a tool call.
    out.finish_reason = candidate
        .pointer("/finishReason")
        .and_then(|v| v.as_str())
        .map(|reason| match reason {
            "STOP" => FinishReason::Stop {},
            "MAX_TOKENS" => FinishReason::Length {},
            other => FinishReason::Refusal {
                reason: other.to_owned(),
            },
        });
    // Every chunk reports the usage so far; the last one is the total.
    if out.finish_reason.is_some() {
        out.usage = val.pointer("/usageMetadata").and_then(parse_usage);
    }
    Ok(Some(out))
}

fn parse_usage(usage: &Value) -> Option<TokenUsage> {
    let count = |key: &str| {
        usage
            .pointer(key)
            .and_then(|v| v.as_integer())
            .map(|v| v as u64)
    };
    usage.as_object()?;
    Some(TokenUsage {
        input_tokens: count("/promptTokenCount").unwrap_or(0),
        // Thinking is billed as output.
        output_tokens: count("/candidatesTokenCount").unwrap_or(0)
            + count("/thoughtsTokenCount").unwrap_or(0),
        cache_creation_input_tokens: None,
        cache_read_input_tokens: count("/cachedContentTokenCount"),
    })
}

/// The conversation as Gemini `contents`. System messages go in `systemInstruction`
/// instead; consecutive tool results go in one user turn, as the API expects.
fn contents(messages: &[Message]) -> anyhow::Result<Value> {
    // A function response names its function, which the tool message knows only by call id.
    let call_names: HashMap<&str, &str> = messages
        .iter()
        .flat_map(|m| m.tool_calls.iter().flatten())
        .filter_map(|call| match call {
            Part::Function { id, function } => Some((id.as_str(), function.name.as_str())),
            _ => None,
        })
        .collect();

    let mut contents: Vec<Value> = Vec::new();
    for msg in messages {
        match msg.role {
            Role::System => {}
            Role::Tool => {
                let id = msg
                    .id
                    .as_deref()
                    .context("a tool message has no id to match its call")?;
                let name = call_names
                    .get(id)
                    .with_context(|| format!("no tool call with id {id} precedes its result"))?;
                let parts = function_response_parts(id, name, &msg.contents)?;
                // Joins the previous tool results, if this follows them.
                match contents.last_mut() {
                    Some(last) if is_function_responses(last) => {
                        let list = last
                            .as_object_mut()
                            .unwrap()
                            .get_mut("parts")
                            .unwrap()
                            .as_array_mut()
                            .unwrap();
                        list.extend(parts);
                    }
                    _ => contents.push(to_value!({"role": "user", "parts": parts})),
                }
            }
            Role::User | Role::Assistant => {
                let mut parts: Vec<Value> = msg
                    .contents
                    .iter()
                    .map(content_part)
                    .collect::<anyhow::Result<_>>()?;
                let mut calls: Vec<Value> = msg
                    .tool_calls
                    .iter()
                    .flatten()
                    .filter_map(|call| match call {
                        Part::Function {
                            id,
                            function: PartFunction { name, arguments },
                        } => Some(to_value!({
                            "functionCall": {"id": id, "name": name, "args": arguments.clone()}
                        })),
                        _ => None,
                    })
                    .collect();
                // The signature goes back where it came from: the first call, or else the text.
                if let Some(sig) = &msg.signature {
                    let target = calls.first_mut().or(parts.last_mut());
                    if let Some(part) = target {
                        part.as_object_mut()
                            .unwrap()
                            .insert("thoughtSignature".into(), sig.into());
                    }
                }
                parts.extend(calls);
                if parts.is_empty() {
                    continue;
                }
                let role = if msg.role == Role::Assistant {
                    "model"
                } else {
                    "user"
                };
                contents.push(to_value!({"role": role, "parts": parts}));
            }
        }
    }
    Ok(Value::Array(contents))
}

/// Whether `content` is a user turn of function responses only.
fn is_function_responses(content: &Value) -> bool {
    content.pointer("/role").and_then(|v| v.as_str()) == Some("user")
        && content
            .pointer("/parts")
            .and_then(|v| v.as_array())
            .is_some_and(|parts| {
                parts.iter().all(|p| {
                    p.pointer("/functionResponse").is_some() || p.pointer("/inlineData").is_some()
                })
            })
}

/// A tool result as a `functionResponse`, with its images as inline data beside it.
fn function_response_parts(id: &str, name: &str, contents: &[Part]) -> anyhow::Result<Vec<Value>> {
    let mut texts = Vec::new();
    let mut images = Vec::new();
    for part in contents {
        match part {
            Part::Text { text } => texts.push(text.clone()),
            Part::Value { value } => texts.push(match value {
                Value::String(s) => s.clone(),
                other => serde_json::to_string(other).unwrap_or_default(),
            }),
            Part::Image { image } => images.push(inline_image(image)?),
            Part::Function { .. } => {}
        }
    }
    let mut parts = vec![to_value!({
        "functionResponse": {
            "id": id,
            "name": name,
            "response": {"result": texts.join("\n")},
        }
    })];
    parts.extend(images);
    Ok(parts)
}

fn content_part(part: &Part) -> anyhow::Result<Value> {
    Ok(match part {
        Part::Text { text } => to_value!({"text": text}),
        Part::Image { image } => inline_image(image)?,
        Part::Value { value } => to_value!({"text": match value {
            Value::String(s) => s.clone(),
            other => serde_json::to_string(other).unwrap_or_default(),
        }}),
        Part::Function {
            function: PartFunction { name, arguments },
            ..
        } => to_value!({"functionCall": {"name": name, "args": arguments.clone()}}),
    })
}

/// An image as `inlineData`. The API takes no image URLs, so only `data:` URIs pass.
pub(super) fn inline_image(image: &PartImage) -> anyhow::Result<Value> {
    let (mime_type, data) = match image {
        PartImage::Embedded { mime_type, data } => (mime_type.clone(), data.base64()),
        PartImage::Url { url } => {
            let rest = url
                .strip_prefix("data:")
                .with_context(|| format!("Gemini takes no image URLs, only data URIs: {url}"))?;
            let (meta, data) = rest
                .split_once(',')
                .with_context(|| format!("malformed data URI: {url}"))?;
            let mime_type = meta
                .strip_suffix(";base64")
                .with_context(|| format!("only base64 data URIs are supported: {url}"))?;
            (mime_type.to_owned(), data.to_owned())
        }
    };
    Ok(to_value!({"inlineData": {"mimeType": mime_type, "data": data}}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datatype::Bytes;

    fn accumulate(chunks: &[&str]) -> anyhow::Result<MessageOutput> {
        let mut acc = MessageDeltaOutput::new();
        for chunk in chunks {
            if let Some(out) = parse_chunk(chunk)? {
                acc = acc.accumulate(out)?;
            }
        }
        acc.finish()
    }

    fn as_json(value: Value) -> serde_json::Value {
        value.into()
    }

    #[test]
    fn next_event_lf_multiple_and_incomplete_buffer() {
        let mut buf = b"data: {\"a\":1}\n\ndata: {\"b\"".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("{\"a\":1}"));
        assert_eq!(buf, b"data: {\"b\"");
        assert_eq!(next_event(&mut buf), None);
        assert_eq!(buf, b"data: {\"b\"");

        buf.extend_from_slice(b":2}\n\ndata: {\"c\":3}\n\n");
        assert_eq!(next_event(&mut buf).as_deref(), Some("{\"b\":2}"));
        assert_eq!(next_event(&mut buf).as_deref(), Some("{\"c\":3}"));
        assert!(buf.is_empty());
        assert_eq!(next_event(&mut buf), None);
    }

    #[test]
    fn next_event_ends_at_crlf_crlf() {
        let mut buf = b"data: first\r\n\r\ndata: sec".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("first"));
        assert_eq!(buf, b"data: sec");
        assert_eq!(next_event(&mut buf), None);

        buf.extend_from_slice(b"ond\r\n\r\n");
        assert_eq!(next_event(&mut buf).as_deref(), Some("second"));
        assert!(buf.is_empty());
    }

    #[test]
    fn next_event_returns_keep_alive_comment_as_empty() {
        let mut buf = b": keep-alive\n\ndata: payload\n\n".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some(""));
        assert_eq!(next_event(&mut buf).as_deref(), Some("payload"));
        assert!(buf.is_empty());
    }

    #[test]
    fn next_event_joins_multiple_data_lines() {
        let mut buf = b"event: message\ndata: line1\ndata:line2\ndata:  indented\n\n".to_vec();
        assert_eq!(
            next_event(&mut buf).as_deref(),
            Some("line1\nline2\n indented")
        );
        assert!(buf.is_empty());
    }

    #[test]
    fn parse_chunk_skips_empty_and_missing_candidates() {
        assert!(parse_chunk("").unwrap().is_none());
        assert!(
            parse_chunk(r#"{"usageMetadata":{"promptTokenCount":5}}"#)
                .unwrap()
                .is_none()
        );
        assert!(parse_chunk(r#"{"candidates":[]}"#).unwrap().is_none());
    }

    #[test]
    fn parse_chunk_fails_on_provider_error_and_fallback() {
        let chunk =
            r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"Quota exceeded"}}"#;
        let err = parse_chunk(chunk).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Gemini stream error (RESOURCE_EXHAUSTED): Quota exceeded"
        );

        let fallback = parse_chunk(r#"{"error":{}}"#).unwrap_err();
        assert_eq!(
            fallback.to_string(),
            "Gemini stream error (unknown): (no message)"
        );
    }

    #[test]
    fn parse_chunk_fails_on_prompt_feedback_block_reason() {
        let chunk = r#"{"promptFeedback":{"blockReason":"SAFETY"}}"#;
        let err = parse_chunk(chunk).unwrap_err();
        assert_eq!(err.to_string(), "Gemini blocked the prompt: SAFETY");
    }

    #[test]
    fn parse_chunk_fails_on_invalid_json() {
        assert!(parse_chunk("{not valid json").is_err());
    }

    #[test]
    fn parse_chunk_extracts_text_and_thinking_parts() {
        let chunk = r#"{
            "candidates":[{
                "content":{
                    "role":"model",
                    "parts":[
                        {"text":"First thought. ","thought":true},
                        {"text":"Second thought.","thought":true},
                        {"text":""},
                        {"text":"Hello","thought":false},
                        {"text":", world"}
                    ]
                }
            }]
        }"#;
        let out = parse_chunk(chunk).unwrap().unwrap();
        assert_eq!(out.delta.role, Some(Role::Assistant));
        assert_eq!(
            out.delta.thinking.as_deref(),
            Some("First thought. Second thought.")
        );
        assert_eq!(
            out.delta.contents,
            vec![
                PartDelta::Text {
                    text: "Hello".into()
                },
                PartDelta::Text {
                    text: ", world".into()
                },
            ]
        );
        assert!(out.finish_reason.is_none());
        assert!(out.usage.is_none());
    }

    #[test]
    fn parse_chunk_extracts_function_calls_with_and_without_id() {
        let chunk = r#"{
            "candidates":[{
                "content":{
                    "parts":[
                        {"functionCall":{"id":"explicit_1","name":"get_weather","args":{"city":"Seoul"}}},
                        {"functionCall":{"name":"ping"}}
                    ]
                }
            }]
        }"#;
        let out = parse_chunk(chunk).unwrap().unwrap();
        assert_eq!(out.delta.tool_calls.len(), 2);

        assert_eq!(
            out.delta.tool_calls[0],
            PartDelta::Function {
                id: Some("explicit_1".into()),
                function: PartDeltaFunction::WithParsedArgs {
                    name: "get_weather".into(),
                    arguments: to_value!({"city": "Seoul"}),
                },
            }
        );

        match &out.delta.tool_calls[1] {
            PartDelta::Function {
                id: Some(id),
                function: PartDeltaFunction::WithParsedArgs { name, arguments },
            } => {
                assert!(id.starts_with("call-"), "expected call- prefix, got {id}");
                assert_eq!(id.len(), "call-".len() + 12);
                assert_eq!(name, "ping");
                assert_eq!(arguments, &Value::Null);
            }
            other => panic!("unexpected tool call delta: {other:?}"),
        }
    }

    #[test]
    fn parse_chunk_thought_signature_precedence() {
        // A functionCall signature overrides an earlier text signature.
        let call_overrides_text = r#"{
            "candidates":[{
                "content":{
                    "parts":[
                        {"text":"Checking...","thoughtSignature":"text_sig"},
                        {"functionCall":{"id":"c1","name":"f","args":{}},"thoughtSignature":"call_sig"}
                    ]
                }
            }]
        }"#;
        let out = parse_chunk(call_overrides_text).unwrap().unwrap();
        assert_eq!(out.delta.signature.as_deref(), Some("call_sig"));

        // A later text signature does not override a functionCall signature, nor does a
        // second functionCall signature override the first call's signature.
        let call_stays_over_later_parts = r#"{
            "candidates":[{
                "content":{
                    "parts":[
                        {"functionCall":{"id":"c1","name":"f","args":{}},"thoughtSignature":"call_1_sig"},
                        {"functionCall":{"id":"c2","name":"g","args":{}},"thoughtSignature":"call_2_sig"},
                        {"text":"Done","thoughtSignature":"later_text_sig"}
                    ]
                }
            }]
        }"#;
        let out = parse_chunk(call_stays_over_later_parts).unwrap().unwrap();
        assert_eq!(out.delta.signature.as_deref(), Some("call_1_sig"));
    }

    #[test]
    fn parse_chunk_maps_finish_reasons_and_attaches_usage_only_on_finish() {
        let non_final = r#"{
            "candidates":[{"content":{"parts":[{"text":"hi"}]}}],
            "usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2}
        }"#;
        let out = parse_chunk(non_final).unwrap().unwrap();
        assert!(out.finish_reason.is_none());
        assert!(out.usage.is_none());

        let finish = |reason: &str| {
            let chunk = format!(
                r#"{{"candidates":[{{"finishReason":"{reason}"}}],"usageMetadata":{{"promptTokenCount":10,"candidatesTokenCount":4,"thoughtsTokenCount":6}}}}"#
            );
            parse_chunk(&chunk).unwrap().unwrap()
        };

        let stop = finish("STOP");
        assert_eq!(stop.finish_reason, Some(FinishReason::Stop {}));
        assert_eq!(stop.delta.role, Some(Role::Assistant));
        assert_eq!(
            stop.usage,
            Some(TokenUsage {
                input_tokens: 10,
                output_tokens: 10,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: None,
            })
        );

        assert_eq!(
            finish("MAX_TOKENS").finish_reason,
            Some(FinishReason::Length {})
        );
        assert_eq!(
            finish("SAFETY").finish_reason,
            Some(FinishReason::Refusal {
                reason: "SAFETY".into()
            })
        );
    }

    #[test]
    fn multi_chunk_stream_accumulates_text_thinking_calls_and_usage() {
        let text_out = accumulate(&[
            r#"{"candidates":[{"content":{"parts":[{"text":"Hel"}]}}],"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":1}}"#,
            r#"{"candidates":[{"content":{"parts":[{"text":"lo, world"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":3,"cachedContentTokenCount":8}}"#,
        ])
        .unwrap();
        assert_eq!(text_out.message.role, Role::Assistant);
        assert_eq!(text_out.message.contents, vec![Part::text("Hello, world")]);
        assert_eq!(text_out.finish_reason, FinishReason::Stop {});
        assert_eq!(
            text_out.usage,
            Some(TokenUsage {
                input_tokens: 12,
                output_tokens: 3,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: Some(8),
            })
        );

        let tool_out = accumulate(&[
            r#"{"candidates":[{"content":{"parts":[{"text":"Need weather.","thought":true}]}}]}"#,
            r#"{"candidates":[{"content":{"parts":[{"functionCall":{"id":"call_1","name":"get_weather","args":{"city":"Seoul"}},"thoughtSignature":"sig_abc"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":20,"candidatesTokenCount":5,"thoughtsTokenCount":7}}"#,
        ])
        .unwrap();
        assert_eq!(tool_out.message.thinking.as_deref(), Some("Need weather."));
        assert_eq!(tool_out.message.signature.as_deref(), Some("sig_abc"));
        assert_eq!(
            tool_out.message.tool_calls,
            Some(vec![Part::function(
                "call_1",
                "get_weather",
                to_value!({"city": "Seoul"})
            )])
        );
        assert_eq!(tool_out.finish_reason, FinishReason::ToolCall {});
        assert_eq!(
            tool_out.usage,
            Some(TokenUsage {
                input_tokens: 20,
                output_tokens: 12,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: None,
            })
        );
    }

    #[test]
    fn parse_usage_maps_counts_defaults_and_rejects_non_object() {
        let full = to_value!({
            "promptTokenCount": 100,
            "candidatesTokenCount": 30,
            "thoughtsTokenCount": 15,
            "cachedContentTokenCount": 60,
        });
        assert_eq!(
            parse_usage(&full),
            Some(TokenUsage {
                input_tokens: 100,
                output_tokens: 45,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: Some(60),
            })
        );

        let empty = Value::object_empty();
        assert_eq!(
            parse_usage(&empty),
            Some(TokenUsage {
                input_tokens: 0,
                output_tokens: 0,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: None,
            })
        );

        assert_eq!(parse_usage(&Value::Null), None);
        assert_eq!(parse_usage(&to_value!([1, 2, 3])), None);
        assert_eq!(parse_usage(&Value::Integer(42)), None);
    }

    #[test]
    fn contents_maps_roles_omits_system_and_attaches_thought_signature() {
        let messages = [
            Message::new(Role::System).with_contents([Part::text("Be brief.")]),
            Message::new(Role::User).with_contents([Part::text("Check weather and time.")]),
            Message::new(Role::Assistant)
                .with_contents([Part::text("Sure.")])
                .with_signatured_thinking("Thinking...", "call_sig")
                .with_tool_calls([
                    Part::function("c1", "get_weather", to_value!({"city": "Seoul"})),
                    Part::function("c2", "get_time", to_value!({})),
                ]),
            Message::new(Role::Tool)
                .with_id("c1")
                .with_contents([Part::text("Sunny")]),
            Message::new(Role::Tool)
                .with_id("c2")
                .with_contents([Part::text("12:00")]),
            Message::new(Role::Assistant)
                .with_contents([Part::text("Part 1"), Part::text("Part 2")])
                .with_signatured_thinking("Final thought", "text_sig"),
        ];

        assert_eq!(
            as_json(contents(&messages).unwrap()),
            serde_json::json!([
                {
                    "role": "user",
                    "parts": [{"text": "Check weather and time."}],
                },
                {
                    "role": "model",
                    "parts": [
                        {"text": "Sure."},
                        {
                            "functionCall": {"id": "c1", "name": "get_weather", "args": {"city": "Seoul"}},
                            "thoughtSignature": "call_sig",
                        },
                        {
                            "functionCall": {"id": "c2", "name": "get_time", "args": {}},
                        },
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {"functionResponse": {"id": "c1", "name": "get_weather", "response": {"result": "Sunny"}}},
                        {"functionResponse": {"id": "c2", "name": "get_time", "response": {"result": "12:00"}}},
                    ],
                },
                {
                    "role": "model",
                    "parts": [
                        {"text": "Part 1"},
                        {"text": "Part 2", "thoughtSignature": "text_sig"},
                    ],
                },
            ])
        );
    }

    #[test]
    fn is_function_responses_checks_role_and_part_kinds() {
        let responses_only = to_value!({
            "role": "user",
            "parts": [
                {"functionResponse": {"id": "c1", "name": "f", "response": {"result": "ok"}}},
                {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
            ]
        });
        assert!(is_function_responses(&responses_only));

        let user_text = to_value!({
            "role": "user",
            "parts": [
                {"functionResponse": {"id": "c1", "name": "f", "response": {"result": "ok"}}},
                {"text": "hello"},
            ]
        });
        assert!(!is_function_responses(&user_text));

        let model_turn = to_value!({
            "role": "model",
            "parts": [{"functionResponse": {"id": "c1", "name": "f", "response": {"result": "ok"}}}]
        });
        assert!(!is_function_responses(&model_turn));
    }

    #[test]
    fn function_response_parts_formats_text_value_and_image() {
        let img = Part::image_embedded("image/png", Bytes::from(vec![1, 2, 3])).unwrap();
        let parts = function_response_parts(
            "call_1",
            "screenshot",
            &[
                Part::text("Captured"),
                Part::value(to_value!({"width": 800})),
                Part::value(Value::String("done".into())),
                img,
            ],
        )
        .unwrap();

        assert_eq!(
            as_json(Value::Array(parts)),
            serde_json::json!([
                {
                    "functionResponse": {
                        "id": "call_1",
                        "name": "screenshot",
                        "response": {"result": "Captured\n{\"width\":800}\ndone"},
                    }
                },
                {
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": "AQID",
                    }
                },
            ])
        );
    }

    #[test]
    fn contents_rejects_missing_or_unknown_tool_call_id() {
        let missing = [Message::new(Role::Tool).with_contents([Part::text("ok")])];
        let err = contents(&missing).unwrap_err();
        assert_eq!(
            err.to_string(),
            "a tool message has no id to match its call"
        );

        let unknown = [Message::new(Role::Tool)
            .with_id("call_missing")
            .with_contents([Part::text("ok")])];
        let err = contents(&unknown).unwrap_err();
        assert_eq!(
            err.to_string(),
            "no tool call with id call_missing precedes its result"
        );
    }

    #[test]
    fn contents_leaves_out_a_turn_without_parts() {
        let messages = [
            Message::new(Role::User).with_contents([Part::text("hi")]),
            Message::new(Role::Assistant),
        ];
        assert_eq!(
            contents(&messages).unwrap(),
            to_value!([{"role": "user", "parts": [{"text": "hi"}]}])
        );
    }

    #[test]
    fn inline_image_accepts_embedded_and_base64_data_uri_and_rejects_invalid() {
        let embedded = PartImage::Embedded {
            mime_type: "image/jpeg".into(),
            data: Bytes::from(b"hello".to_vec()),
        };
        assert_eq!(
            as_json(inline_image(&embedded).unwrap()),
            serde_json::json!({
                "inlineData": {"mimeType": "image/jpeg", "data": "aGVsbG8="}
            })
        );

        let data_uri = PartImage::Url {
            url: "data:image/png;base64,AQID".into(),
        };
        assert_eq!(
            as_json(inline_image(&data_uri).unwrap()),
            serde_json::json!({
                "inlineData": {"mimeType": "image/png", "data": "AQID"}
            })
        );

        let http_err = inline_image(&PartImage::Url {
            url: "https://example.com/a.png".into(),
        })
        .unwrap_err();
        assert!(
            http_err
                .to_string()
                .contains("Gemini takes no image URLs, only data URIs")
        );

        let no_comma_err = inline_image(&PartImage::Url {
            url: "data:image/png;base64".into(),
        })
        .unwrap_err();
        assert!(no_comma_err.to_string().contains("malformed data URI"));

        let non_base64_err = inline_image(&PartImage::Url {
            url: "data:image/svg+xml,<svg/>".into(),
        })
        .unwrap_err();
        assert!(
            non_base64_err
                .to_string()
                .contains("only base64 data URIs are supported")
        );
    }
}
