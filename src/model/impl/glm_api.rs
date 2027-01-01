//! A language model that calls the GLM (Z.ai) API directly over HTTP.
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

use super::next_event;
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

const API_URL: &str = "https://api.z.ai/api/paas/v4/chat/completions";

/// Runs GLM models through the Z.ai API.
///
/// - Thinking is on or off, not graded: any
///   [`ThinkingEffort`](crate::model::ThinkingEffort) but `None` turns it on. The
///   thinking comes back as `reasoning_content`, and goes back with its turn.
/// - The API constrains output to JSON but takes no schema, so an output schema is put in
///   the system prompt for the model to follow.
#[derive(Clone)]
pub struct GlmApiModel {
    model: String,
    api_key: String,
}

// Hand-written so the key stays out of logs.
impl std::fmt::Debug for GlmApiModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlmApiModel")
            .field("model", &self.model)
            .field("api_key", &"<redacted>")
            .finish()
    }
}

impl GlmApiModel {
    /// Runs `model`, an API model id (e.g. `"glm-4.6"`), with `api_key`.
    pub fn new(model: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            api_key: api_key.into(),
        }
    }

    /// Runs `model` with the key read from `ZAI_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> anyhow::Result<Self> {
        let api_key = std::env::var("ZAI_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .context("ZAI_API_KEY is not set")?;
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
        if let Some(effort) = options.thinking_effort {
            let kind = match effort {
                ThinkingEffort::None => "disabled",
                _ => "enabled",
            };
            obj.insert("thinking".into(), to_value!({"type": kind}));
        }
        if options.output_schema.is_some() {
            obj.insert("response_format".into(), to_value!({"type": "json_object"}));
        }

        Ok(body.into())
    }
}

impl InferLangModel for GlmApiModel {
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
                Err(anyhow::anyhow!("the GLM stream ended before the reply finished"))?;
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
            format!("GLM API request failed with status {status}: {text}"),
        ));
    }
    unreachable!("retry loop returns or bails on every path")
}

/// Parses one stream chunk into a delta; chunks that carry nothing give `None`.
fn parse_chunk(data: &str) -> anyhow::Result<Option<MessageDeltaOutput>> {
    if data.is_empty() || data == "[DONE]" {
        return Ok(None);
    }
    let val: serde_json::Value = serde_json::from_str(data)?;
    if let Some(error) = val.get("error").filter(|e| !e.is_null()) {
        bail!(
            "GLM stream error: {}",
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
                "length" | "model_context_window_exceeded" => FinishReason::Length {},
                "sensitive" => FinishReason::Refusal {
                    reason: "the content was flagged as sensitive".to_owned(),
                },
                other => FinishReason::Refusal {
                    reason: format!("reason: {other}"),
                },
            });
            empty = false;
        }
    }

    if let Some(usage) = val.get("usage").filter(|u| u.is_object()) {
        let count = |ptr: &str| usage.pointer(ptr).and_then(|v| v.as_u64());
        out.usage = Some(TokenUsage {
            input_tokens: count("/prompt_tokens").unwrap_or(0),
            output_tokens: count("/completion_tokens").unwrap_or(0),
            cache_creation_input_tokens: None,
            cache_read_input_tokens: count("/prompt_tokens_details/cached_tokens"),
        });
        empty = false;
    }

    Ok((!empty).then_some(out))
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
                let content: Vec<Value> = msg
                    .contents
                    .iter()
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
    fn parse_chunk_fails_on_error_object() {
        let err = parse_chunk(r#"{"error":{"message":"boom"}}"#).unwrap_err();
        assert_eq!(err.to_string(), "GLM stream error: boom");

        let err = parse_chunk(r#"{"error":{}}"#).unwrap_err();
        assert_eq!(err.to_string(), "GLM stream error: (no message)");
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

    #[test]
    fn parse_chunk_skips_empty_and_done() {
        assert!(parse_chunk("").unwrap().is_none());
        assert!(parse_chunk("[DONE]").unwrap().is_none());
        assert!(
            parse_chunk(r#"{"choices":[{"delta":{"content":"","reasoning_content":""}}]}"#)
                .unwrap()
                .is_none()
        );
        assert!(parse_chunk("{invalid json").is_err());
    }

    #[test]
    fn parse_chunk_accumulates_text_thinking_and_tool_call_over_chunks() {
        let out = accumulate(&[
            r#"{"choices":[{"delta":{"role":"assistant","reasoning_content":"The user "}}]}"#,
            r#"{"choices":[{"delta":{"reasoning_content":"wants weather."}}]}"#,
            r#"{"choices":[{"delta":{"content":"Let me "}}]}"#,
            r#"{"choices":[{"delta":{"content":"check."}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Seoul\"}"}}]}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":4}}"#,
            "[DONE]",
        ])
        .unwrap();

        assert_eq!(out.finish_reason, FinishReason::ToolCall {});
        assert_eq!(
            out.message.thinking.as_deref(),
            Some("The user wants weather.")
        );
        assert_eq!(out.message.contents, vec![Part::text("Let me check.")]);
        assert_eq!(
            out.message.tool_calls,
            Some(vec![Part::function(
                "call_1",
                "get_weather",
                to_value!({"city": "Seoul"}),
            )])
        );
        assert_eq!(
            out.usage,
            Some(TokenUsage {
                input_tokens: 10,
                output_tokens: 4,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: None,
            })
        );
    }

    #[test]
    fn parse_chunk_continues_a_call_after_an_empty_id() {
        let out = accumulate(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"f","arguments":"{\"a\":"}}]}}]}"#,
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
    fn parse_chunk_maps_finish_reasons() {
        let cases = [
            ("stop", FinishReason::Stop {}),
            ("tool_calls", FinishReason::ToolCall {}),
            ("length", FinishReason::Length {}),
            ("model_context_window_exceeded", FinishReason::Length {}),
            (
                "sensitive",
                FinishReason::Refusal {
                    reason: "the content was flagged as sensitive".into(),
                },
            ),
            (
                "network_error",
                FinishReason::Refusal {
                    reason: "reason: network_error".into(),
                },
            ),
        ];

        for (raw, expected) in cases {
            let chunk = format!(r#"{{"choices":[{{"delta":{{}},"finish_reason":"{raw}"}}]}}"#);
            let out = parse_chunk(&chunk)
                .unwrap()
                .expect("finish_reason chunk should produce output");
            assert_eq!(out.finish_reason, Some(expected), "finish_reason {raw}");
        }
    }

    #[test]
    fn parse_chunk_parses_usage_with_cached_tokens() {
        let out = parse_chunk(
            r#"{"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":25,"prompt_tokens_details":{"cached_tokens":60}}}"#,
        )
        .unwrap()
        .expect("usage chunk should produce output");
        assert_eq!(
            out.usage,
            Some(TokenUsage {
                input_tokens: 100,
                output_tokens: 25,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: Some(60),
            })
        );

        assert!(
            parse_chunk(r#"{"choices":[],"usage":null}"#)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn chat_messages_serializes_conversation_in_order() {
        let messages = [
            Message::new(Role::System).with_contents([Part::text("be brief")]),
            Message::new(Role::User).with_contents([Part::text("weather in Seoul?")]),
            Message::new(Role::Assistant)
                .with_thinking("check weather tool")
                .with_contents([Part::text("Checking...")])
                .with_tool_calls([Part::function(
                    "call_1",
                    "get_weather",
                    to_value!({"city": "Seoul"}),
                )]),
            Message::new(Role::Tool)
                .with_id("call_1")
                .with_contents([Part::value(to_value!({"temp_c": 22}))]),
        ];

        assert_eq!(
            chat_messages(&messages).unwrap(),
            vec![
                to_value!({
                    "role": "user",
                    "content": [{"type": "text", "text": "weather in Seoul?"}],
                }),
                to_value!({
                    "role": "assistant",
                    "content": "Checking...",
                    "reasoning_content": "check weather tool",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"Seoul\"}",
                        },
                    }],
                }),
                to_value!({
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "{\"temp_c\":22}",
                }),
            ]
        );
    }

    #[test]
    fn chat_messages_sends_user_values_as_text_and_images_as_urls() {
        let messages = [Message::new(Role::User).with_contents([
            Part::value(to_value!({"k": 1})),
            Part::image_embedded("image/png", crate::datatype::Bytes::from(b"abc".to_vec()))
                .unwrap(),
            Part::image_url("https://example.com/pic.png".into()).unwrap(),
        ])];
        assert_eq!(
            chat_messages(&messages).unwrap(),
            vec![to_value!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "{\"k\":1}"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}},
                    {"type": "image_url", "image_url": {"url": "https://example.com/pic.png"}},
                ],
            })]
        );
    }

    #[test]
    fn chat_messages_omits_empty_reasoning_content() {
        let messages = [Message::new(Role::Assistant)
            .with_thinking("")
            .with_contents([Part::text("Hi")])];
        assert_eq!(
            chat_messages(&messages).unwrap(),
            vec![to_value!({"role": "assistant", "content": "Hi"})]
        );
    }

    #[test]
    fn chat_messages_writes_tool_result_parts_as_text() {
        let messages = [Message::new(Role::Tool).with_id("call_1").with_contents([
            Part::text("result: "),
            Part::value(to_value!("plain")),
            Part::text(" "),
            Part::image_embedded("image/png", crate::datatype::Bytes::from(vec![1, 2, 3])).unwrap(),
            Part::text(" "),
            Part::image_url("https://example.com/pic.png".into()).unwrap(),
        ])];
        assert_eq!(
            chat_messages(&messages).unwrap(),
            vec![to_value!({
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "result: plain [image: image/png] [image at https://example.com/pic.png]",
            })]
        );
    }

    #[test]
    fn chat_messages_rejects_tool_message_without_id() {
        let messages = [Message::new(Role::Tool).with_contents([Part::text("result")])];
        let err = chat_messages(&messages).unwrap_err().to_string();
        assert_eq!(err, "a tool message has no id to match its call");
    }

    #[test]
    fn no_thinking_is_sent_as_the_off_switch() {
        let options = LangModelOptions {
            thinking_effort: Some(ThinkingEffort::None),
            ..Default::default()
        };
        let messages = [Message::new(Role::User).with_contents([Part::text("hi")])];
        let body: serde_json::Value = GlmApiModel::new("glm-5", "k")
            .body(&messages, &[], &options)
            .unwrap();
        assert_eq!(body["thinking"], serde_json::json!({"type": "disabled"}));
    }
}
