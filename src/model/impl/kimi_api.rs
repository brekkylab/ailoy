//! A language model that calls the Kimi (Moonshot AI) API directly over HTTP.
//!
//! The API is OpenAI-compatible Chat Completions. Every call is streamed
//! (`"stream": true`) and read as server-sent events; [`infer`](InferLangModel::infer)
//! accumulates the same stream.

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
    model::{InferLangModel, LangModelOptions, api_error},
    to_value,
    tool::ToolDesc,
};

const API_URL: &str = "https://api.moonshot.ai/v1/chat/completions";

/// Runs Kimi models through the Moonshot AI API.
///
/// - Thinking is on or off, not graded: any
///   [`ThinkingEffort`](crate::model::ThinkingEffort) turns it on, on the
///   models that can switch it. The thinking comes back as `reasoning_content`, and goes
///   back with its turn, as the API needs while tools are in use.
/// - The API takes no output schema it holds to, so the schema is put in the system prompt
///   and the output constrained to JSON.
#[derive(Clone)]
pub struct KimiApiModel {
    model: String,
    api_key: String,
}

// Hand-written so the key stays out of logs.
impl std::fmt::Debug for KimiApiModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KimiApiModel")
            .field("model", &self.model)
            .field("api_key", &"<redacted>")
            .finish()
    }
}

impl KimiApiModel {
    /// Runs `model`, an API model id (e.g. `"kimi-k2-thinking"`), with `api_key`.
    pub fn new(model: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            api_key: api_key.into(),
        }
    }

    /// Runs `model` with the key read from `KIMI_API_KEY`, or `MOONSHOT_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> anyhow::Result<Self> {
        let env = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let api_key = env("KIMI_API_KEY")
            .or_else(|| env("MOONSHOT_API_KEY"))
            .context("KIMI_API_KEY is not set")?;
        Ok(Self::new(model, api_key))
    }

    /// The streamed request body for one call.
    fn body(
        &self,
        messages: &[Message],
        tools: &[ToolDesc],
        options: &LangModelOptions,
    ) -> anyhow::Result<serde_json::Value> {
        let mut system = messages
            .iter()
            .filter(|m| m.role == Role::System)
            .flat_map(|m| m.contents.iter().filter_map(|p| p.as_text()))
            .collect::<Vec<_>>()
            .join("\n\n");
        if let Some(schema) = &options.output_schema {
            let schema: serde_json::Value = schema.clone().into();
            if !system.is_empty() {
                system.push_str("\n\n");
            }
            system.push_str(&format!(
                "Reply with a single JSON object that matches this JSON schema, and nothing \
                 else:\n{schema}"
            ));
        }

        let mut chat = Vec::new();
        if !system.is_empty() {
            chat.push(to_value!({"role": "system", "content": system}));
        }
        chat.extend(chat_messages(messages)?);

        let mut body = to_value!({
            "model": self.model.as_str(),
            "messages": chat,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        let obj = body.as_object_mut().unwrap();

        if !tools.is_empty() {
            let tools: Vec<Value> = tools
                .iter()
                .map(|tool| {
                    let mut function =
                        to_value!({"name": &tool.name, "parameters": tool.parameters.clone()});
                    if let Some(desc) = &tool.description {
                        function
                            .as_object_mut()
                            .unwrap()
                            .insert("description".into(), desc.into());
                    }
                    to_value!({"type": "function", "function": function})
                })
                .collect();
            obj.insert("tools".into(), Value::Array(tools));
            obj.insert("tool_choice".into(), "auto".into());
        }
        // Unset keeps the model's default.
        if options.thinking_effort.is_some() {
            obj.insert("thinking".into(), to_value!({"type": "enabled"}));
        }
        if options.output_schema.is_some() {
            obj.insert("response_format".into(), to_value!({"type": "json_object"}));
        }

        Ok(body.into())
    }
}

impl InferLangModel for KimiApiModel {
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
        let api_key = self.api_key.clone();

        Box::pin(async_stream::try_stream! {
            let response = send(&api_key, &body).await?;

            let mut saw_finish = false;
            let mut bytes = response.bytes_stream();
            let mut buf = Vec::new();
            // Network chunks don't align with events, so events are cut out of a buffer.
            // The stream goes on past the finish reason: the usage may come after it.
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
                Err(anyhow::anyhow!("the Kimi stream ended before the reply finished"))?;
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

/// POSTs `body`, retrying 429s and 5xx overloads with backoff, and returns the successful
/// response unread.
async fn send(api_key: &str, body: &serde_json::Value) -> anyhow::Result<reqwest::Response> {
    const MAX_RETRIES: u32 = 3;
    const MAX_WAIT_SECS: u64 = 10;
    // Rate limits, and the transient errors and overloads (529) servers recover from.
    const RETRY_STATUSES: [u16; 6] = [429, 500, 502, 503, 504, 529];

    for attempt in 0..=MAX_RETRIES {
        let response = CLIENT
            .post(API_URL)
            .bearer_auth(api_key)
            .header("accept", "text/event-stream")
            .json(body)
            .send()
            .await?;

        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        if RETRY_STATUSES.contains(&status.as_u16()) && attempt < MAX_RETRIES {
            let text = response.text().await.unwrap_or_default();
            // An exhausted balance does not pass with time.
            if text.contains("exceeded_current_quota") {
                return Err(api_error(
                    status.as_u16(),
                    format!("Kimi API request failed with status {status}: {text}"),
                ));
            }
            let wait_secs = (1u64 << attempt).min(MAX_WAIT_SECS);
            log::warn!(
                "Got {status}. Retrying after {wait_secs}s (attempt {}/{MAX_RETRIES})",
                attempt + 1
            );
            tokio::time::sleep(std::time::Duration::from_secs(wait_secs)).await;
            continue;
        }
        let text = response.text().await.unwrap_or_default();
        return Err(api_error(
            status.as_u16(),
            format!("Kimi API request failed with status {status}: {text}"),
        ));
    }
    unreachable!("retry loop returns or bails on every path")
}

/// Cuts the next complete SSE event out of `buf` and returns its joined `data:` lines;
/// `None` until a blank line ends one. Comments (keep-alives) and events without data come
/// back empty.
fn next_event(buf: &mut Vec<u8>) -> Option<String> {
    // A blank line is the `\n` that ends a line, then an empty line ended by `\n` or `\r\n`.
    // A stream may mix the two, so the earlier match ends the event.
    let lf = buf.windows(2).position(|w| w == b"\n\n").map(|p| (p, 2));
    let crlf = buf.windows(3).position(|w| w == b"\n\r\n").map(|p| (p, 3));
    let (pos, len) = [lf, crlf].into_iter().flatten().min_by_key(|&(p, _)| p)?;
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

/// Parses one stream chunk into a delta; chunks that carry nothing give `None`.
fn parse_chunk(data: &str) -> anyhow::Result<Option<MessageDeltaOutput>> {
    if data.is_empty() || data == "[DONE]" {
        return Ok(None);
    }
    let val: serde_json::Value = serde_json::from_str(data)?;
    if let Some(error) = val.get("error").filter(|e| !e.is_null()) {
        bail!(
            "Kimi stream error: {}",
            error["message"].as_str().unwrap_or("(no message)")
        );
    }

    let mut out = MessageDeltaOutput::new();
    // Every delta carries the role, so a reply of calls or usage alone still has one.
    out.delta.role = Some(Role::Assistant);
    let mut empty = true;

    if let Some(choice) = val.pointer("/choices/0") {
        let delta = &choice["delta"];
        if let Some(text) = delta["content"].as_str().filter(|t| !t.is_empty()) {
            out.delta.contents.push(PartDelta::Text {
                text: text.to_owned(),
            });
            empty = false;
        }
        if let Some(text) = delta["reasoning_content"]
            .as_str()
            .filter(|t| !t.is_empty())
        {
            out.delta.thinking = Some(text.to_owned());
            empty = false;
        }
        // A call's first piece has its id and name; the rest continue the last call.
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            out.delta.tool_calls.push(PartDelta::Function {
                id: call["id"]
                    .as_str()
                    .filter(|id| !id.is_empty())
                    .map(str::to_owned),
                function: PartDeltaFunction::WithStringArgs {
                    name: call["function"]["name"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned(),
                    arguments: call["function"]["arguments"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned(),
                },
            });
            empty = false;
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            out.finish_reason = Some(match reason {
                "stop" => FinishReason::Stop {},
                "tool_calls" => FinishReason::ToolCall {},
                "length" => FinishReason::Length {},
                other => FinishReason::Refusal {
                    reason: format!("reason: {other}"),
                },
            });
            empty = false;
        }
        // Kimi may put the usage in the finishing choice instead of the chunk.
        if let Some(usage) = choice.get("usage").filter(|u| u.is_object()) {
            out.usage = Some(parse_usage(usage));
            empty = false;
        }
    }
    if let Some(usage) = val.get("usage").filter(|u| u.is_object()) {
        out.usage = Some(parse_usage(usage));
        empty = false;
    }

    Ok((!empty).then_some(out))
}

fn parse_usage(usage: &serde_json::Value) -> TokenUsage {
    let count = |key: &str| usage[key].as_u64();
    TokenUsage {
        input_tokens: count("prompt_tokens").unwrap_or(0),
        output_tokens: count("completion_tokens").unwrap_or(0),
        cache_creation_input_tokens: usage["prompt_tokens_details"]["cache_write_tokens"].as_u64(),
        // The API documents the cache count both in `prompt_tokens_details` and as a flat
        // `cached_tokens`; the breakdown is the one that sums with the cache-write count.
        cache_read_input_tokens: usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .or_else(|| count("cached_tokens")),
    }
}

/// The conversation, system messages aside, as Chat Completions messages.
fn chat_messages(messages: &[Message]) -> anyhow::Result<Vec<Value>> {
    let mut out = Vec::new();
    for msg in messages {
        match msg.role {
            Role::System => {}
            Role::Tool => {
                let id = msg
                    .id
                    .as_deref()
                    .context("a tool message has no id to match its call")?;
                let text = msg
                    .contents
                    .iter()
                    .map(|p| match p {
                        Part::Text { text } => text.clone(),
                        Part::Value { value } => value_text(value),
                        // A tool result stays in the history, so rejecting its image would
                        // fail every later call; a label tells the model one was returned.
                        Part::Image {
                            image: PartImage::Embedded { mime_type, .. },
                        } => format!("[image: {mime_type}]"),
                        Part::Image {
                            image: PartImage::Url { url },
                        } => format!("[image at {url}]"),
                        Part::Function { .. } => String::new(),
                    })
                    .collect::<String>();
                out.push(to_value!({"role": "tool", "tool_call_id": id, "content": text}));
            }
            Role::User => {
                // Empty text parts are rejected, so they are left out.
                let content: Vec<Value> = msg
                    .contents
                    .iter()
                    .filter(|p| !matches!(p, Part::Text { text } if text.is_empty()))
                    .map(|p| match p {
                        Part::Text { text } => to_value!({"type": "text", "text": text}),
                        Part::Value { value } => {
                            to_value!({"type": "text", "text": value_text(value)})
                        }
                        Part::Image { image } => {
                            let url = match image {
                                PartImage::Embedded { mime_type, data } => {
                                    format!("data:{mime_type};base64,{}", data.base64())
                                }
                                PartImage::Url { url } => url.clone(),
                            };
                            to_value!({"type": "image_url", "image_url": {"url": url}})
                        }
                        Part::Function { .. } => to_value!({"type": "text", "text": ""}),
                    })
                    .collect();
                out.push(to_value!({"role": "user", "content": content}));
            }
            Role::Assistant => {
                let text = msg
                    .contents
                    .iter()
                    .filter_map(|p| p.as_text())
                    .collect::<String>();
                let mut turn = to_value!({"role": "assistant", "content": text});
                let obj = turn.as_object_mut().unwrap();
                if let Some(thinking) = msg.thinking.as_ref().filter(|t| !t.is_empty()) {
                    obj.insert("reasoning_content".into(), thinking.into());
                }
                let calls: Vec<Value> = msg
                    .tool_calls
                    .iter()
                    .flatten()
                    .filter_map(|call| match call {
                        Part::Function {
                            id,
                            function: PartFunction { name, arguments },
                        } => Some(to_value!({
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": serde_json::to_string(arguments).unwrap_or_default(),
                            },
                        })),
                        _ => None,
                    })
                    .collect();
                if !calls.is_empty() {
                    obj.insert("tool_calls".into(), Value::Array(calls));
                }
                out.push(turn);
            }
        }
    }
    Ok(out)
}

fn value_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_event_splits_mixed_line_endings() {
        let mut buf = b"data: one\r\n\r\ndata: two\n\n".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("one"));
        assert_eq!(next_event(&mut buf).as_deref(), Some("two"));
        assert_eq!(next_event(&mut buf), None);
    }

    #[test]
    fn next_event_splits_mixed_line_endings_lf_first() {
        let mut buf = b"data: one\n\ndata: two\r\n\r\n".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("one"));
        assert_eq!(next_event(&mut buf).as_deref(), Some("two"));
        assert_eq!(next_event(&mut buf), None);
    }

    #[test]
    fn next_event_waits_for_a_blank_line() {
        let mut buf = b"data: one\r\n".to_vec();
        assert_eq!(next_event(&mut buf), None);
        buf.extend_from_slice(b"\r\n");
        assert_eq!(next_event(&mut buf).as_deref(), Some("one"));
    }

    #[test]
    fn next_event_splits_a_lf_line_before_a_crlf_blank_line() {
        let mut buf = b"data: one\n\r\ndata: two\r\n\n".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("one"));
        assert_eq!(next_event(&mut buf).as_deref(), Some("two"));
        assert_eq!(next_event(&mut buf), None);
    }

    fn accumulate(chunks: &[&str]) -> anyhow::Result<MessageOutput> {
        let mut acc = MessageDeltaOutput::new();
        for chunk in chunks {
            if let Some(out) = parse_chunk(chunk)? {
                acc = acc.accumulate(out)?;
            }
        }
        acc.finish()
    }

    fn json(messages: Vec<Value>) -> serde_json::Value {
        Value::Array(messages).into()
    }

    #[test]
    fn next_event_leaves_the_start_of_the_next_event() {
        let mut buf = b"data: {\"a\":1}\n\ndata: {\"b\"".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("{\"a\":1}"));
        assert_eq!(buf, b"data: {\"b\"");
        assert_eq!(next_event(&mut buf), None);
        assert_eq!(buf, b"data: {\"b\"");

        buf.extend_from_slice(b":2}\n\n");
        assert_eq!(next_event(&mut buf).as_deref(), Some("{\"b\":2}"));
        assert!(buf.is_empty());
    }

    #[test]
    fn next_event_ends_an_event_at_crlf_crlf() {
        let mut buf = b"data: first\r\n\r\ndata: sec".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("first"));
        assert_eq!(buf, b"data: sec");
    }

    #[test]
    fn next_event_returns_a_comment_as_empty() {
        let mut buf = b": keep-alive\n\ndata: x\n\n".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some(""));
        assert_eq!(next_event(&mut buf).as_deref(), Some("x"));
        assert!(buf.is_empty());
    }

    #[test]
    fn next_event_joins_data_lines_with_or_without_a_space() {
        let mut buf = b"event: message\ndata: one\ndata:two\n\n".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("one\ntwo"));
    }

    #[test]
    fn parse_chunk_skips_done_and_empty() {
        assert!(parse_chunk("[DONE]").unwrap().is_none());
        assert!(parse_chunk("").unwrap().is_none());
    }

    #[test]
    fn parse_chunk_skips_chunks_that_carry_nothing() {
        let chunk = r#"{"choices":[{"delta":{"role":"assistant","content":""}}]}"#;
        assert!(parse_chunk(chunk).unwrap().is_none());
    }

    #[test]
    fn parse_chunk_fails_with_the_error_message() {
        let chunk = r#"{"error":{"message":"Invalid Authentication","type":"invalid_authentication_error"}}"#;
        let err = parse_chunk(chunk).unwrap_err();
        assert_eq!(err.to_string(), "Kimi stream error: Invalid Authentication");
    }

    #[test]
    fn parse_chunk_fails_on_an_error_without_a_message() {
        let err = parse_chunk(r#"{"error":{"type":"overloaded"}}"#).unwrap_err();
        assert_eq!(err.to_string(), "Kimi stream error: (no message)");
    }

    #[test]
    fn parse_chunk_ignores_null_error() {
        let out = parse_chunk(r#"{"error":null,"choices":[{"delta":{"content":"hi"}}]}"#)
            .unwrap()
            .expect("chunk with null error and content should parse");
        assert_eq!(out.delta.role, Some(Role::Assistant));
        assert_eq!(
            out.delta.contents,
            vec![PartDelta::Text { text: "hi".into() }]
        );

        assert!(
            parse_chunk(r#"{"error":null,"choices":[{"delta":{}}]}"#)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn text_deltas_accumulate_into_one_message() {
        let out = accumulate(&[
            r#"{"choices":[{"delta":{"role":"assistant","content":"Hel"}}]}"#,
            r#"{"choices":[{"delta":{"content":"lo, "}}]}"#,
            r#"{"choices":[{"delta":{"content":"world"}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            r#"{"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":3}}"#,
            "[DONE]",
        ])
        .unwrap();
        assert_eq!(out.message.role, Role::Assistant);
        assert_eq!(out.message.contents, vec![Part::text("Hello, world")]);
        assert_eq!(out.message.tool_calls, Some(vec![]));
        assert_eq!(out.finish_reason, FinishReason::Stop {});
        let usage = out.usage.unwrap();
        assert_eq!(usage.input_tokens, 11);
        assert_eq!(usage.output_tokens, 3);
    }

    #[test]
    fn reasoning_and_a_tool_call_accumulate_over_chunks() {
        let out = accumulate(&[
            r#"{"choices":[{"delta":{"role":"assistant","reasoning_content":"The user "}}]}"#,
            r#"{"choices":[{"delta":{"reasoning_content":"wants weather."}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Seoul\"}"}}]}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"tool_calls","usage":{"prompt_tokens":20,"completion_tokens":9,"cached_tokens":16}}]}"#,
            "[DONE]",
        ])
        .unwrap();
        assert_eq!(
            out.message.thinking.as_deref(),
            Some("The user wants weather.")
        );
        assert!(out.message.contents.is_empty());
        assert_eq!(
            out.message.tool_calls,
            Some(vec![Part::function(
                "call_1",
                "get_weather",
                to_value!({"city": "Seoul"})
            )])
        );
        assert_eq!(out.finish_reason, FinishReason::ToolCall {});
        assert_eq!(
            out.usage,
            Some(TokenUsage {
                input_tokens: 20,
                output_tokens: 9,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: Some(16),
            })
        );
    }

    #[test]
    fn two_tool_calls_stay_separate() {
        let out = accumulate(&[
            r#"{"choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"a","arguments":"{\"x\":\"y\"}"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_2","type":"function","function":{"name":"b","arguments":"{}"}}]}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        ])
        .unwrap();
        assert_eq!(
            out.message.tool_calls,
            Some(vec![
                Part::function("call_1", "a", to_value!({"x": "y"})),
                Part::function("call_2", "b", to_value!({})),
            ])
        );
    }

    #[test]
    fn an_empty_id_on_a_continuation_chunk_continues_the_call() {
        let out = accumulate(&[
            r#"{"choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"f","arguments":"{\"a\":"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"","function":{"arguments":"\"b\"}"}}]}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        ])
        .unwrap();
        assert_eq!(
            out.message.tool_calls,
            Some(vec![Part::function("call_1", "f", to_value!({"a": "b"}))])
        );
    }

    #[test]
    fn finish_reasons_map_to_the_message_finish_reasons() {
        let finish = |reason: &str| {
            let chunk = format!(r#"{{"choices":[{{"delta":{{}},"finish_reason":"{reason}"}}]}}"#);
            parse_chunk(&chunk).unwrap().unwrap().finish_reason
        };
        assert_eq!(finish("stop"), Some(FinishReason::Stop {}));
        assert_eq!(finish("tool_calls"), Some(FinishReason::ToolCall {}));
        assert_eq!(finish("length"), Some(FinishReason::Length {}));
        assert_eq!(
            finish("content_filter"),
            Some(FinishReason::Refusal {
                reason: "reason: content_filter".into()
            })
        );
    }

    #[test]
    fn parse_usage_maps_the_token_counts() {
        let usage = parse_usage(&serde_json::json!({
            "prompt_tokens": 120,
            "completion_tokens": 45,
            "total_tokens": 165,
            "cached_tokens": 100,
        }));
        assert_eq!(
            usage,
            TokenUsage {
                input_tokens: 120,
                output_tokens: 45,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: Some(100),
            }
        );
    }

    #[test]
    fn parse_usage_counts_missing_keys_as_zero() {
        let usage = parse_usage(&serde_json::json!({}));
        assert_eq!(usage.input_tokens, 0);
        assert_eq!(usage.output_tokens, 0);
        assert_eq!(usage.cache_creation_input_tokens, None);
        assert_eq!(usage.cache_read_input_tokens, None);
    }

    #[test]
    fn parse_usage_reads_cached_tokens_from_prompt_tokens_details() {
        let usage = parse_usage(&serde_json::json!({
            "prompt_tokens": 1000,
            "completion_tokens": 10,
            "prompt_tokens_details": { "cached_tokens": 800 }
        }));
        assert_eq!(usage.input_tokens, 1000);
        assert_eq!(usage.cache_read_input_tokens, Some(800));
    }

    #[test]
    fn parse_usage_prefers_the_breakdown_over_the_top_level_count() {
        let usage = parse_usage(&serde_json::json!({
            "prompt_tokens": 1000,
            "completion_tokens": 10,
            "cached_tokens": 300,
            "prompt_tokens_details": { "cached_tokens": 800 }
        }));
        assert_eq!(usage.cache_read_input_tokens, Some(800));
    }

    #[test]
    fn parse_usage_leaves_cache_reads_unset_when_no_count_is_sent() {
        let usage = parse_usage(&serde_json::json!({
            "prompt_tokens": 19,
            "completion_tokens": 13,
            "prompt_tokens_details": {}
        }));
        assert_eq!(usage.cache_read_input_tokens, None);
    }

    #[test]
    fn parse_usage_reads_cache_writes_from_prompt_tokens_details() {
        // The final chunk's usage in the streaming example of Kimi's Chat Completions docs.
        let usage = parse_usage(&serde_json::json!({
            "prompt_tokens": 373,
            "completion_tokens": 93,
            "total_tokens": 466,
            "completion_tokens_details": { "reasoning_tokens": 71 },
            "prompt_tokens_details": { "cache_write_tokens": 256 }
        }));
        assert_eq!(usage.input_tokens, 373);
        assert_eq!(usage.cache_creation_input_tokens, Some(256));
        assert_eq!(usage.cache_read_input_tokens, None);
    }

    #[test]
    fn chat_messages_orders_user_tool_call_and_tool_result() {
        let messages = [
            Message::new(Role::System).with_contents([Part::text("Be brief.")]),
            Message::new(Role::User).with_contents([Part::text("Weather in Seoul?")]),
            Message::new(Role::Assistant)
                .with_thinking("Look it up.")
                .with_tool_calls([Part::function(
                    "call_1",
                    "get_weather",
                    to_value!({"city": "Seoul"}),
                )]),
            Message::new(Role::Tool)
                .with_id("call_1")
                .with_contents([Part::text("Sunny, 21C")]),
        ];
        assert_eq!(
            json(chat_messages(&messages).unwrap()),
            serde_json::json!([
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Weather in Seoul?"}],
                },
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Look it up.",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"Seoul\"}",
                        },
                    }],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21C"},
            ])
        );
    }

    #[test]
    fn chat_messages_rejects_a_tool_message_without_an_id() {
        let messages = [Message::new(Role::Tool).with_contents([Part::text("result")])];
        let err = chat_messages(&messages).unwrap_err();
        assert_eq!(
            err.to_string(),
            "a tool message has no id to match its call"
        );
    }

    #[test]
    fn chat_messages_leaves_out_an_empty_user_text() {
        let messages = [Message::new(Role::User).with_contents([Part::text(""), Part::text("Hi")])];
        assert_eq!(
            json(chat_messages(&messages).unwrap()),
            serde_json::json!([{"role": "user", "content": [{"type": "text", "text": "Hi"}]}])
        );
    }
}
