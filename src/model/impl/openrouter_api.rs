//! A language model served by OpenRouter, called through its OpenAI-compatible Chat
//! Completions API.
//!
//! Every call is streamed (`"stream": true`) and read as server-sent events;
//! [`infer`](InferLangModel::infer) accumulates the same stream.
//!
//! Some models need their reasoning sent back with the turn it came from, Gemini's thought
//! signatures above all. OpenRouter returns it as `reasoning_details`, which is kept, as
//! JSON, in the message's [`signature`](Message::signature) and sent back from there.

use anyhow::{Context as _, bail};
use futures::{
    StreamExt as _,
    future::BoxFuture,
    stream::{self, BoxStream},
};

use super::{gpt_api::strict_schema, next_event};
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

/// A router serving this API: its name in errors, where it answers, and the app name it is
/// sent as `X-Title`, if it is sent one.
pub(super) struct Router {
    pub(super) name: &'static str,
    pub(super) url: &'static str,
    pub(super) title: Option<&'static str>,
}

static OPENROUTER: Router = Router {
    name: "OpenRouter",
    url: "https://openrouter.ai/api/v1/chat/completions",
    title: None,
};

/// Runs a model through OpenRouter.
#[derive(Clone)]
pub struct OpenRouterApiModel {
    pub(super) model: String,
    api_key: String,
    router: &'static Router,
}

// Hand-written so the key stays out of logs.
impl std::fmt::Debug for OpenRouterApiModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenRouterApiModel")
            .field("model", &self.model)
            .field("api_key", &"<redacted>")
            .finish()
    }
}

impl OpenRouterApiModel {
    /// Runs `model`, an OpenRouter model id (e.g. `"anthropic/claude-sonnet-5.5"`), with
    /// `api_key`.
    pub fn new(model: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self::on(&OPENROUTER, model, api_key)
    }

    /// Runs `model` on another `router` that serves the same API.
    pub(super) fn on(
        router: &'static Router,
        model: impl Into<String>,
        api_key: impl Into<String>,
    ) -> Self {
        Self {
            model: model.into(),
            api_key: api_key.into(),
            router,
        }
    }

    /// Runs `model` with the key read from `OPENROUTER_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> anyhow::Result<Self> {
        let api_key = std::env::var("OPENROUTER_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .context("OPENROUTER_API_KEY is not set")?;
        Ok(Self::new(model, api_key))
    }

    /// The POST of `body` to the router, unsent.
    pub(super) fn request(&self, body: &serde_json::Value) -> reqwest::RequestBuilder {
        let request = CLIENT
            .post(self.router.url)
            .bearer_auth(&self.api_key)
            .header("accept", "text/event-stream")
            .json(body);
        match self.router.title {
            Some(title) => request.header("x-title", title),
            None => request,
        }
    }

    /// The streamed request body for one call.
    fn body(
        &self,
        messages: &[Message],
        tools: &[ToolDesc],
        options: &LangModelOptions,
    ) -> anyhow::Result<serde_json::Value> {
        let mut body = to_value!({
            "model": self.model.as_str(),
            "messages": chat_messages(messages)?,
            "stream": true,
            "stream_options": {"include_usage": true},
            // Without it, OpenRouter holds the model's whole output limit against the
            // account's credit, and a low balance turns every call into a 402.
            "max_tokens": 32000,
        });
        let obj = body.as_object_mut().unwrap();

        if !tools.is_empty() {
            let tools: Vec<Value> = tools
                .iter()
                .map(|tool| {
                    let mut function = to_value!({
                        "name": &tool.name,
                        "parameters": tool.parameters.clone(),
                    });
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

        // Unset keeps the model's default. OpenRouter maps the effort to each model's own
        // control, a level or a token budget.
        if let Some(effort) = options.thinking_effort {
            let effort = match effort {
                ThinkingEffort::Low => "low",
                ThinkingEffort::Medium => "medium",
                ThinkingEffort::High => "high",
            };
            obj.insert("reasoning".into(), to_value!({"effort": effort}));
        }

        if let Some(schema) = &options.output_schema {
            // Strict mode, as OpenAI's models take it, needs every object closed and
            // fully required.
            obj.insert(
                "response_format".into(),
                to_value!({
                    "type": "json_schema",
                    "json_schema": {"name": "output", "strict": true, "schema": strict_schema(schema)},
                }),
            );
        }

        Ok(body.into())
    }
}

impl InferLangModel for OpenRouterApiModel {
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
        let model = self.clone();

        Box::pin(async_stream::try_stream! {
            let name = model.router.name;
            let response = send(&model, &body).await?;

            let mut saw_finish = false;
            // `reasoning_details` arrive in pieces, and are sent on whole at the end.
            let mut details: Vec<serde_json::Value> = Vec::new();
            let mut bytes = response.bytes_stream();
            let mut buf = Vec::new();
            // Network chunks don't align with events, so events are cut out of a buffer.
            // The stream goes on past the finish reason: the usage comes after it.
            loop {
                let chunk = bytes.next().await.transpose()?;
                let at_eof = chunk.is_none();
                match chunk {
                    Some(chunk) => buf.extend_from_slice(&chunk),
                    // A final event may lack its trailing blank line.
                    None => buf.extend_from_slice(b"\n\n"),
                }
                while let Some(data) = next_event(&mut buf) {
                    if let Some(out) = parse_chunk(name, &data, &mut details)? {
                        saw_finish |= out.finish_reason.is_some();
                        yield out;
                    }
                }
                if at_eof {
                    break;
                }
            }

            if !saw_finish {
                Err(anyhow::anyhow!("the {name} stream ended before the reply finished"))?;
            }
            if !details.is_empty() {
                let mut out = MessageDeltaOutput::new();
                out.delta.role = Some(Role::Assistant);
                out.delta.signature = Some(serde_json::to_string(&details)?);
                yield out;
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
async fn send(
    model: &OpenRouterApiModel,
    body: &serde_json::Value,
) -> anyhow::Result<reqwest::Response> {
    const MAX_RETRIES: u32 = 3;
    const MAX_WAIT_SECS: u64 = 10;
    // Rate limits, and the transient errors and overloads (529) servers recover from.
    const RETRY_STATUSES: [u16; 6] = [429, 500, 502, 503, 504, 529];

    for attempt in 0..=MAX_RETRIES {
        let response = model.request(body).send().await?;

        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        if RETRY_STATUSES.contains(&status.as_u16()) && attempt < MAX_RETRIES {
            let wait_secs = response
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(1u64 << attempt)
                .min(MAX_WAIT_SECS);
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
            format!(
                "{} request failed with status {status}: {text}",
                model.router.name
            ),
        ));
    }
    unreachable!("retry loop returns or bails on every path")
}

/// Parses one stream chunk into a delta, gathering its `reasoning_details` into `details`;
/// chunks that carry nothing else give `None`. `router` names the sender in an error.
fn parse_chunk(
    router: &str,
    data: &str,
    details: &mut Vec<serde_json::Value>,
) -> anyhow::Result<Option<MessageDeltaOutput>> {
    if data.is_empty() || data == "[DONE]" {
        return Ok(None);
    }
    let val: serde_json::Value = serde_json::from_str(data)?;
    if let Some(error) = val.get("error").filter(|e| !e.is_null()) {
        bail!(
            "{router} stream error: {}",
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
        if let Some(text) = delta["reasoning"].as_str().filter(|t| !t.is_empty()) {
            out.delta.thinking = Some(text.to_owned());
            empty = false;
        }
        for detail in delta["reasoning_details"].as_array().into_iter().flatten() {
            merge_detail(details, detail);
        }
        // A call's first piece has its id and name; the rest continue the last call.
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            out.delta.tool_calls.push(PartDelta::Function {
                id: call["id"].as_str().map(str::to_owned),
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
    }

    if let Some(usage) = val.get("usage").filter(|u| u.is_object()) {
        let count = |ptr: &str| usage.pointer(ptr).and_then(|v| v.as_u64());
        out.usage = Some(TokenUsage {
            input_tokens: count("/prompt_tokens").unwrap_or(0),
            output_tokens: count("/completion_tokens").unwrap_or(0),
            cache_creation_input_tokens: count("/prompt_tokens_details/cache_write_tokens"),
            cache_read_input_tokens: count("/prompt_tokens_details/cached_tokens"),
        });
        empty = false;
    }

    Ok((!empty).then_some(out))
}

/// Adds a streamed `reasoning_details` piece: a piece with the `index` of one already seen
/// continues it, its text fields appended and the rest taken as they come.
fn merge_detail(details: &mut Vec<serde_json::Value>, piece: &serde_json::Value) {
    let index = piece.get("index").and_then(|v| v.as_u64());
    let existing = index.and_then(|i| {
        details
            .iter_mut()
            .find(|d| d.get("index").and_then(|v| v.as_u64()) == Some(i))
    });
    let Some(existing) = existing.and_then(|d| d.as_object_mut()) else {
        details.push(piece.clone());
        return;
    };
    for (key, value) in piece.as_object().into_iter().flatten() {
        match (key.as_str(), existing.get_mut(key), value.as_str()) {
            ("text" | "summary" | "data", Some(serde_json::Value::String(acc)), Some(more)) => {
                acc.push_str(more)
            }
            _ => {
                existing.insert(key.clone(), value.clone());
            }
        }
    }
}

/// The conversation as Chat Completions messages.
fn chat_messages(messages: &[Message]) -> anyhow::Result<Value> {
    let mut out = Vec::new();
    for msg in messages {
        match msg.role {
            Role::System => {
                let text = msg
                    .contents
                    .iter()
                    .filter_map(|p| p.as_text())
                    .collect::<Vec<_>>()
                    .join("\n\n");
                out.push(to_value!({"role": "system", "content": text}));
            }
            Role::Tool => {
                let id = msg
                    .id
                    .as_deref()
                    .context("a tool message has no id to match its call")?;
                let content = msg
                    .contents
                    .iter()
                    .map(content_part)
                    .collect::<anyhow::Result<Vec<_>>>()?;
                out.push(to_value!({"role": "tool", "tool_call_id": id, "content": content}));
            }
            Role::User => {
                let content = msg
                    .contents
                    .iter()
                    .map(content_part)
                    .collect::<anyhow::Result<Vec<_>>>()?;
                out.push(to_value!({"role": "user", "content": content}));
            }
            Role::Assistant => {
                // Assistant content is text only.
                let text = msg
                    .contents
                    .iter()
                    .filter_map(|p| p.as_text())
                    .collect::<String>();
                let mut turn = to_value!({"role": "assistant", "content": text});
                let obj = turn.as_object_mut().unwrap();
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
                // The reasoning this turn came with, if it came through OpenRouter.
                if let Some(details) = msg
                    .signature
                    .as_deref()
                    .and_then(|s| serde_json::from_str::<Value>(s).ok())
                    .filter(|d| d.is_array())
                {
                    obj.insert("reasoning_details".into(), details);
                }
                out.push(turn);
            }
        }
    }
    Ok(Value::Array(out))
}

fn content_part(part: &Part) -> anyhow::Result<Value> {
    Ok(match part {
        Part::Text { text } => to_value!({"type": "text", "text": text}),
        Part::Image { image } => {
            let url = match image {
                PartImage::Embedded { mime_type, data } => {
                    format!("data:{mime_type};base64,{}", data.base64())
                }
                PartImage::Url { url } => url.clone(),
            };
            to_value!({"type": "image_url", "image_url": {"url": url}})
        }
        Part::Value { value } => to_value!({
            "type": "text",
            "text": match value {
                Value::String(s) => s.clone(),
                other => serde_json::to_string(other).unwrap_or_default(),
            },
        }),
        Part::Function { .. } => bail!("a function call cannot be message content"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datatype::Bytes;

    #[test]
    fn parse_chunk_ignores_null_error() {
        let out = parse_chunk(
            "OpenRouter",
            r#"{"error":null,"choices":[{"delta":{"content":"hi"}}]}"#,
            &mut Vec::new(),
        )
        .unwrap()
        .expect("chunk with null error and content should parse");
        assert_eq!(out.delta.role, Some(Role::Assistant));
        assert_eq!(
            out.delta.contents,
            vec![PartDelta::Text { text: "hi".into() }]
        );

        assert!(
            parse_chunk(
                "OpenRouter",
                r#"{"error":null,"choices":[{"delta":{}}]}"#,
                &mut Vec::new()
            )
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn parse_chunk_fails_on_error_object() {
        let err = parse_chunk(
            "OpenRouter",
            r#"{"error":{"message":"boom"}}"#,
            &mut Vec::new(),
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "OpenRouter stream error: boom");

        let err = parse_chunk("OpenRouter", r#"{"error":{}}"#, &mut Vec::new()).unwrap_err();
        assert_eq!(err.to_string(), "OpenRouter stream error: (no message)");
    }

    #[test]
    fn chunks_accumulate_into_text_calls_and_usage() {
        let chunks = [
            r#"{"choices":[{"delta":{"role":"assistant","content":"Hi"}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"f","arguments":"{\"a\""}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":":1}"}}]}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
            r#"{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#,
            "[DONE]",
        ];
        let mut details = Vec::new();
        let mut acc = MessageDeltaOutput::new();
        for chunk in chunks {
            if let Some(out) = parse_chunk("OpenRouter", chunk, &mut details).unwrap() {
                acc = acc.accumulate(out).unwrap();
            }
        }
        let out = acc.finish().unwrap();
        assert_eq!(out.message.contents[0].as_text(), Some("Hi"));
        assert_eq!(out.message.tool_calls.unwrap().len(), 1);
        assert_eq!(out.usage.unwrap().output_tokens, 5);
    }

    #[test]
    fn reasoning_details_merge_by_index() {
        let mut details = Vec::new();
        merge_detail(
            &mut details,
            &serde_json::json!({"type": "reasoning.text", "index": 0, "text": "a"}),
        );
        merge_detail(
            &mut details,
            &serde_json::json!({"index": 0, "text": "b", "signature": "s"}),
        );
        merge_detail(
            &mut details,
            &serde_json::json!({"type": "reasoning.encrypted", "index": 1, "data": "x"}),
        );
        assert_eq!(
            details,
            vec![
                serde_json::json!({"type": "reasoning.text", "index": 0, "text": "ab", "signature": "s"}),
                serde_json::json!({"type": "reasoning.encrypted", "index": 1, "data": "x"}),
            ]
        );
    }

    #[test]
    fn reasoning_details_go_back_with_their_turn() {
        let msg = Message::new(Role::Assistant)
            .with_contents([Part::text("ok")])
            .with_signatured_thinking("", r#"[{"type":"reasoning.encrypted","data":"x"}]"#);
        let out: serde_json::Value = chat_messages(&[msg]).unwrap().into();
        assert_eq!(out[0]["reasoning_details"][0]["data"], "x");
    }

    fn json(value: Value) -> serde_json::Value {
        value.into()
    }

    #[test]
    fn chat_messages_writes_each_role_of_a_tool_loop() {
        let messages = [
            Message::new(Role::System)
                .with_contents([Part::text("be brief"), Part::text("answer in English")]),
            Message::new(Role::User).with_contents([
                Part::text("What is in this picture?"),
                Part::image_url("https://example.com/sky.png".into()).unwrap(),
            ]),
            Message::new(Role::Assistant)
                .with_contents([Part::text("Let me check the weather.")])
                .with_tool_calls([Part::function(
                    "call_1",
                    "get_weather",
                    to_value!({"city": "Seoul"}),
                )]),
            Message::new(Role::Tool)
                .with_id("call_1")
                .with_contents([Part::value("sunny"), Part::value(to_value!({"temp_c": 21}))]),
        ];
        assert_eq!(
            json(chat_messages(&messages).unwrap()),
            serde_json::json!([
                {"role": "system", "content": "be brief\n\nanswer in English"},
                {"role": "user", "content": [
                    {"type": "text", "text": "What is in this picture?"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/sky.png"}}
                ]},
                {"role": "assistant", "content": "Let me check the weather.", "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Seoul\"}"}
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": [
                    {"type": "text", "text": "sunny"},
                    {"type": "text", "text": "{\"temp_c\":21}"}
                ]}
            ])
        );
    }

    #[test]
    fn an_assistant_turn_without_calls_has_no_tool_calls_key() {
        let messages = [Message::new(Role::Assistant).with_contents([Part::text("hello")])];
        assert_eq!(
            json(chat_messages(&messages).unwrap()),
            serde_json::json!([{"role": "assistant", "content": "hello"}])
        );
    }

    #[test]
    fn content_part_sends_an_embedded_image_as_a_data_url() {
        let part = Part::image_embedded("image/png", Bytes::from(vec![1, 2, 3])).unwrap();
        assert_eq!(
            json(content_part(&part).unwrap()),
            serde_json::json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AQID"}})
        );
    }

    #[test]
    fn chat_messages_fails_on_a_tool_message_without_an_id() {
        let messages = [Message::new(Role::Tool).with_contents([Part::text("sunny")])];
        assert_eq!(
            chat_messages(&messages).unwrap_err().to_string(),
            "a tool message has no id to match its call"
        );
    }

    #[test]
    fn chat_messages_fails_on_a_function_part_in_a_user_message() {
        let messages = [Message::new(Role::User).with_contents([Part::function(
            "call_1",
            "get_weather",
            to_value!({"city": "Seoul"}),
        )])];
        assert_eq!(
            chat_messages(&messages).unwrap_err().to_string(),
            "a function call cannot be message content"
        );
    }
}
