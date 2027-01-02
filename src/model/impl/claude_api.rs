//! A language model that calls the Anthropic Messages API directly over HTTP.
//!
//! Every call is streamed (`"stream": true`) and read as server-sent events;
//! [`infer`](InferLangModel::infer) accumulates the same stream.

use anyhow::{Context as _, bail};
use futures::{
    StreamExt as _,
    future::BoxFuture,
    stream::{self, BoxStream},
};

use super::{ThinkingReplay, has_earlier_thinking, next_event, send_either};
use crate::{
    datatype::Value,
    message::{
        Delta as _, FinishReason, Message, MessageDelta, MessageDeltaOutput, MessageOutput, Part,
        PartDelta, PartDeltaFunction, PartFunction, PartImage, Role, TokenUsage,
    },
    model::{InferLangModel, LangModelOptions, ThinkingEffort, api_error},
    to_value,
    tool::ToolDesc,
};

const API_URL: &str = "https://api.anthropic.com/v1/messages";
const API_VERSION: &str = "2023-06-01";

/// The API requires `max_tokens`; this is the one sent: the output cap of every current
/// Claude model, so it cuts nothing the model would not. Thinking counts against it.
const MAX_TOKENS: u64 = 128000;

/// The API's name for `effort`.
fn effort_str(effort: ThinkingEffort) -> &'static str {
    match effort {
        ThinkingEffort::None => "none",
        ThinkingEffort::Low => "low",
        ThinkingEffort::Medium => "medium",
        ThinkingEffort::High => "high",
    }
}

/// Thinking budget for models before Claude 4.6, which take one instead of an effort.
fn budget_tokens(effort: ThinkingEffort) -> u64 {
    match effort {
        ThinkingEffort::None => 0,
        ThinkingEffort::Low => 2048,
        ThinkingEffort::Medium => 8192,
        ThinkingEffort::High => 24576,
    }
}

/// Runs Claude through the Anthropic Messages API (`/v1/messages`).
///
/// Unlike [`ClaudeCliModel`](super::ClaudeCliModel), tools are declared to the API
/// and the full message history, images included, is sent as is.
#[derive(Clone)]
pub struct ClaudeApiModel {
    api_key: String,
    model: String,
}

impl std::fmt::Debug for ClaudeApiModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClaudeApiModel")
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .finish()
    }
}

impl ClaudeApiModel {
    /// Runs `model`, an API model id (e.g. "claude-opus-5-5"), with `api_key`.
    pub fn new(model: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            api_key: api_key.into(),
        }
    }

    /// Runs `model` with the key read from `ANTHROPIC_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> anyhow::Result<Self> {
        let api_key = std::env::var("ANTHROPIC_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .context("ANTHROPIC_API_KEY is not set")?;
        Ok(Self::new(model, api_key))
    }

    /// The [`body`](Self::body) for one call and, when it has thinking of earlier turns, the one
    /// without it for [`send_either`].
    fn bodies(
        &self,
        messages: &[Message],
        tools: &[ToolDesc],
        options: &LangModelOptions,
    ) -> (serde_json::Value, Option<serde_json::Value>) {
        let body = |replay| self.body(messages, tools, options, replay);
        let without = has_earlier_thinking(messages).then(|| body(ThinkingReplay::LatestTurn));
        (body(ThinkingReplay::EveryTurn), without)
    }

    /// The streamed request body for one call.
    fn body(
        &self,
        messages: &[Message],
        tools: &[ToolDesc],
        options: &LangModelOptions,
        replay: ThinkingReplay,
    ) -> serde_json::Value {
        let mut body = to_value!({
            "model": self.model.as_str(),
            "messages": marshal_messages(messages, replay),
            "stream": true,
            "cache_control": {"type": "ephemeral"},
        });
        let obj = body.as_object_mut().unwrap();

        let system = messages
            .iter()
            .filter(|m| m.role == Role::System)
            .flat_map(|m| m.contents.iter().filter_map(|p| p.as_text()))
            .collect::<Vec<_>>()
            .join("\n\n");
        if !system.is_empty() {
            obj.insert("system".into(), system.into());
        }

        if !tools.is_empty() {
            obj.insert(
                "tools".into(),
                Value::Array(tools.iter().map(marshal_tool).collect()),
            );
            obj.insert("tool_choice".into(), to_value!({"type": "auto"}));
        }

        let mut output_config = Value::object_empty();
        obj.insert("max_tokens".into(), (MAX_TOKENS as i64).into());
        // Without an effort, the model's default holds: older models do not think, newer
        // ones (e.g. claude-opus-5-5) think adaptively and send each thinking block with
        // its text omitted (empty) but signed.
        if let Some(effort) = options.thinking_effort {
            if effort == ThinkingEffort::None {
                obj.insert(
                    "thinking".into(),
                    to_value!({"type": thinking_off(&self.model)}),
                );
            } else if takes_thinking_budget(&self.model) {
                // The budget must be below max_tokens, which every level's is.
                let budget = budget_tokens(effort) as i64;
                obj.insert(
                    "thinking".into(),
                    to_value!({"type": "enabled", "budget_tokens": budget}),
                );
            } else {
                // Newer models omit the thinking text unless a summary is asked for.
                obj.insert(
                    "thinking".into(),
                    to_value!({"type": "adaptive", "display": "summarized"}),
                );
                output_config
                    .as_object_mut()
                    .unwrap()
                    .insert("effort".into(), effort_str(effort).into());
            }
        }

        if let Some(schema) = &options.output_schema {
            output_config.as_object_mut().unwrap().insert(
                "format".into(),
                to_value!({"type": "json_schema", "schema": closed_schema(schema)}),
            );
        }
        if !output_config.as_object().unwrap().is_empty() {
            obj.insert("output_config".into(), output_config);
        }

        body.into()
    }
}

impl InferLangModel for ClaudeApiModel {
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
        if messages
            .iter()
            .any(|m| m.role == Role::Tool && m.id.is_none())
        {
            let e = anyhow::anyhow!("a tool message has no id to match its call");
            return Box::pin(stream::once(async move { Err(e) }));
        }
        let (body, without) = self.bodies(messages, tools, options);
        let api_key = self.api_key.clone();

        Box::pin(async_stream::try_stream! {
            let send = |body| send(&api_key, body);
            let response = send_either(send, body, without).await?;

            let mut seen_role = None;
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
                    if let Some(out) = parse_event(&data)? {
                        if seen_role.is_none() {
                            seen_role = out.delta.role.clone();
                        }
                        saw_finish |= out.finish_reason.is_some();
                        yield out;
                    }
                }
                if at_eof {
                    break;
                }
            }

            // Every message ends with a finish_reason, even if the stream closed without one.
            // Not a let-chain: `try_stream!` rejects them.
            #[allow(clippy::collapsible_if)]
            if !saw_finish {
                if let Some(role) = seen_role {
                    let mut closer = MessageDeltaOutput::new();
                    closer.delta.role = Some(role);
                    closer.finish_reason = Some(FinishReason::Stop {});
                    yield closer;
                }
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
async fn send(api_key: &str, body: serde_json::Value) -> anyhow::Result<reqwest::Response> {
    const MAX_RETRIES: u32 = 3;
    const MAX_WAIT_SECS: u64 = 10;
    // Rate limits, and the transient errors and overloads (529) servers recover from.
    const RETRY_STATUSES: [u16; 6] = [429, 500, 502, 503, 504, 529];

    for attempt in 0..=MAX_RETRIES {
        let request = CLIENT
            .post(API_URL)
            .header("x-api-key", api_key)
            .header("anthropic-version", API_VERSION)
            .header("accept", "text/event-stream")
            .json(&body);
        #[cfg(target_arch = "wasm32")]
        let request = request.header("anthropic-dangerous-direct-browser-access", "true");
        let response = request.send().await?;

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
                "Request failed with status {status}. Retrying after {wait_secs}s (attempt {}/{MAX_RETRIES})",
                attempt + 1
            );
            tokio::time::sleep(std::time::Duration::from_secs(wait_secs)).await;
            continue;
        }
        let text = response.text().await.unwrap_or_default();
        return Err(api_error(
            status.as_u16(),
            format!("Anthropic API request failed with status {status}: {text}"),
        ));
    }
    unreachable!("retry loop returns or bails on every path")
}

/// Parses one stream event into a delta; control, empty and unknown events give `None`.
fn parse_event(data: &str) -> anyhow::Result<Option<MessageDeltaOutput>> {
    if data.is_empty() {
        return Ok(None);
    }
    let val: Value = serde_json::from_str(data)?;
    let str_at = |ptr: &str| val.pointer(ptr).and_then(|v| v.as_str());

    let mut out = MessageDeltaOutput::new();
    match str_at("/type").unwrap_or("") {
        "message_start" => {
            out.delta.role = Some(Role::Assistant);
            out.usage = val.pointer("/message/usage").and_then(parse_usage);
        }
        "content_block_start" => {
            if str_at("/content_block/type") != Some("tool_use") {
                return Ok(None);
            }
            out.delta = MessageDelta::new().with_tool_calls([PartDelta::Function {
                id: str_at("/content_block/id").map(str::to_owned),
                function: PartDeltaFunction::WithStringArgs {
                    name: str_at("/content_block/name").unwrap_or_default().to_owned(),
                    arguments: String::new(),
                },
            }]);
        }
        "content_block_delta" => match str_at("/delta/type").unwrap_or("") {
            "text_delta" => {
                out.delta = MessageDelta::new().with_contents([PartDelta::Text {
                    text: str_at("/delta/text").unwrap_or_default().to_owned(),
                }]);
            }
            "thinking_delta" => out.delta.thinking = str_at("/delta/thinking").map(str::to_owned),
            "signature_delta" => {
                out.delta.signature = str_at("/delta/signature").map(str::to_owned)
            }
            "input_json_delta" => {
                out.delta = MessageDelta::new().with_tool_calls([PartDelta::Function {
                    id: None,
                    function: PartDeltaFunction::WithStringArgs {
                        name: String::new(),
                        arguments: str_at("/delta/partial_json").unwrap_or_default().to_owned(),
                    },
                }]);
            }
            _ => return Ok(None),
        },
        "message_delta" => {
            out.finish_reason = str_at("/delta/stop_reason").map(parse_finish_reason);
            out.usage = val.pointer("/usage").and_then(parse_usage);
        }
        "error" => bail!(
            "Anthropic stream error ({}): {}",
            str_at("/error/type").unwrap_or("unknown"),
            str_at("/error/message").unwrap_or("(no message)"),
        ),
        // `ping`, `content_block_stop`, `message_stop`, and types added later.
        _ => return Ok(None),
    }
    Ok(Some(out))
}

fn parse_finish_reason(reason: &str) -> FinishReason {
    match reason {
        "end_turn" | "pause_turn" | "stop_sequence" => FinishReason::Stop {},
        "max_tokens" | "model_context_window_exceeded" => FinishReason::Length {},
        "tool_use" => FinishReason::ToolCall {},
        other => FinishReason::Refusal {
            reason: format!("reason: {other}"),
        },
    }
}

/// The API counts the input written to and read from the prompt cache apart from its
/// `input_tokens`; [`TokenUsage::input_tokens`] counts it in.
fn parse_usage(usage: &Value) -> Option<TokenUsage> {
    let u = usage.as_object()?;
    let count = |key: &str| u.get(key).and_then(|v| v.as_integer()).map(|v| v as u64);
    let cache_creation_input_tokens = count("cache_creation_input_tokens");
    let cache_read_input_tokens = count("cache_read_input_tokens");
    Some(TokenUsage {
        input_tokens: count("input_tokens").unwrap_or(0)
            + cache_creation_input_tokens.unwrap_or(0)
            + cache_read_input_tokens.unwrap_or(0),
        output_tokens: count("output_tokens").unwrap_or(0),
        cache_creation_input_tokens,
        cache_read_input_tokens,
    })
}

/// Messages in the API's form, with the thinking `replay` includes. System messages go in the
/// top-level `system` instead.
fn marshal_messages(messages: &[Message], replay: ThinkingReplay) -> Value {
    let last_user = messages
        .iter()
        .rposition(|m| m.role == Role::User)
        .unwrap_or(messages.len());
    Value::Array(
        messages
            .iter()
            .enumerate()
            .filter(|(_, m)| m.role != Role::System)
            .map(|(i, m)| marshal_message(m, replay.includes(m, i > last_user)))
            .collect(),
    )
}

fn marshal_message(msg: &Message, include_thinking: bool) -> Value {
    if msg.role == Role::Tool {
        // A tool result is sent as a user turn; ids were checked before marshaling.
        let content: Vec<Value> = msg
            .contents
            .iter()
            .map(|part| match part {
                Part::Value { value } => {
                    let text = match value {
                        Value::String(s) => s.clone(),
                        other => serde_json::to_string(other).unwrap_or_default(),
                    };
                    to_value!({"type": "text", "text": text})
                }
                other => marshal_part(other),
            })
            .collect();
        return to_value!({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": msg.id.clone().unwrap_or_default(),
                "content": content,
            }],
        });
    }

    let mut content = Vec::new();
    // Redacted thinking (`redacted_thinking`) is not kept: `Message` has no place for it.
    if include_thinking {
        let thinking = msg.thinking.as_deref().unwrap_or_default();
        let mut part = to_value!({"type": "thinking", "thinking": thinking});
        if let Some(sig) = &msg.signature {
            part.as_object_mut()
                .unwrap()
                .insert("signature".into(), sig.into());
        }
        content.push(part);
    }
    content.extend(msg.contents.iter().map(marshal_part));
    content.extend(msg.tool_calls.iter().flatten().map(marshal_part));
    to_value!({"role": msg.role.to_string(), "content": content})
}

fn marshal_part(part: &Part) -> Value {
    match part {
        Part::Text { text } => to_value!({"type": "text", "text": text}),
        Part::Function {
            id,
            function: PartFunction { name, arguments },
        } => to_value!({"type": "tool_use", "id": id, "name": name, "input": arguments.clone()}),
        Part::Value { value } => value.clone(),
        Part::Image { image } => image_block(image),
    }
}

/// An image as a content block.
pub(super) fn image_block(image: &PartImage) -> Value {
    match image {
        PartImage::Embedded { mime_type, data } => to_value!({
            "type": "image",
            "source": {"type": "base64", "media_type": mime_type, "data": data.base64()},
        }),
        PartImage::Url { url } => {
            to_value!({"type": "image", "source": {"type": "url", "url": url}})
        }
    }
}

fn marshal_tool(tool: &ToolDesc) -> Value {
    let mut out = to_value!({"name": &tool.name, "input_schema": tool.parameters.clone()});
    if let Some(desc) = &tool.description {
        out.as_object_mut()
            .unwrap()
            .insert("description".into(), desc.into());
    }
    out
}

/// Whether a model predates adaptive thinking (Claude 4.6) and thinks only on a
/// `budget_tokens` budget. Reads `claude-opus-5-5`, dated `claude-haiku-4-5-20251001` and
/// legacy `claude-3-7-sonnet-…` ids; an unreadable id counts as newer.
fn takes_thinking_budget(model: &str) -> bool {
    let Some((_, rest)) = model.split_once("claude-") else {
        return false;
    };
    let is_num = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let mut tokens = rest.split('-').skip_while(|t| !is_num(t));
    let Some(major) = tokens.next().and_then(|t| t.parse::<u32>().ok()) else {
        return false;
    };
    // A date (`20250514`) after the major version is no minor version.
    let minor = tokens
        .next()
        .filter(|t| is_num(t) && t.len() <= 2)
        .and_then(|t| t.parse::<u32>().ok())
        .unwrap_or(0);
    (major, minor) < (4, 6)
}

/// The `thinking` type that turns a Claude model's thinking off. Claude Sonnet 5.5 refuses
/// `disabled` and takes `between_tools`.
pub(super) fn thinking_off(model: &str) -> &'static str {
    if model.contains("claude-sonnet-5-5") {
        "between_tools"
    } else {
        "disabled"
    }
}

/// Schema keywords structured outputs refuse with a 400.
const UNSUPPORTED_KEYWORDS: &[&str] = &[
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "maxItems",
    "uniqueItems",
];

/// Adds `"additionalProperties": false` to every object sub-schema that omits it, as
/// structured outputs require; optional properties stay optional.
///
/// Drops the constraints structured outputs refuse ([`UNSUPPORTED_KEYWORDS`], and
/// `minItems` above 1), so the reply is not held to them.
fn closed_schema(schema: &Value) -> Value {
    let Value::Object(obj) = schema else {
        return schema.clone();
    };
    let map_values = |v: &Value| match v {
        Value::Object(inner) => Value::Object(
            inner
                .iter()
                .map(|(k, v)| (k.clone(), closed_schema(v)))
                .collect(),
        ),
        other => other.clone(),
    };
    let map_items = |v: &Value| match v {
        Value::Array(items) => Value::Array(items.iter().map(closed_schema).collect()),
        other => other.clone(),
    };
    let mut out: indexmap::IndexMap<String, Value> = obj
        .iter()
        .filter(|(k, v)| match k.as_str() {
            k if UNSUPPORTED_KEYWORDS.contains(&k) => false,
            "minItems" => v.as_unsigned().is_some_and(|n| n <= 1),
            _ => true,
        })
        .map(|(k, v)| {
            let v = match k.as_str() {
                "properties" | "$defs" | "definitions" => map_values(v),
                "items" | "not" => closed_schema(v),
                "prefixItems" | "anyOf" | "oneOf" | "allOf" => map_items(v),
                _ => v.clone(),
            };
            (k.clone(), v)
        })
        .collect();
    let is_object = out.get("type").and_then(|t| t.as_str()) == Some("object");
    if (is_object || out.contains_key("properties")) && !out.contains_key("additionalProperties") {
        out.insert("additionalProperties".into(), Value::Bool(false));
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datatype::Bytes;

    /// The counts of a call that read its history from the prompt cache, measured on
    /// 2026-10-22 with `claude-haiku-4-5`.
    #[test]
    fn input_tokens_counts_the_prompt_cache() {
        let usage = parse_usage(&to_value!({
            "input_tokens": 6,
            "cache_read_input_tokens": 10_434,
            "cache_creation_input_tokens": 3_276
        }));
        assert_eq!(usage.unwrap().input_tokens, 13_716);
    }

    #[test]
    fn every_request_carries_the_models_output_cap() {
        let model = ClaudeApiModel::new("claude-sonnet-5-5", "k");
        let messages = [Message::new(Role::User).with_contents([Part::text("hi")])];
        let options = LangModelOptions::default();
        let body = model.body(&messages, &[], &options, ThinkingReplay::EveryTurn);
        assert_eq!(body["max_tokens"], 128000);
    }

    #[test]
    fn closed_schema_drops_refused_constraints() {
        let schema = to_value!({
            "type": "object",
            "properties": {
                "minimum": {"type": "integer", "minimum": 0, "maximum": 9},
                "name": {"type": "string", "maxLength": 5},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
                "pair": {"type": "array", "minItems": 2},
            },
            "required": ["name"],
        });
        let expected = to_value!({
            "type": "object",
            "properties": {
                "minimum": {"type": "integer"},
                "name": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "pair": {"type": "array"},
            },
            "required": ["name"],
            "additionalProperties": false,
        });
        assert_eq!(closed_schema(&schema), expected);
    }

    fn json(value: Value) -> serde_json::Value {
        value.into()
    }

    fn accumulate(events: &[&str]) -> anyhow::Result<MessageOutput> {
        let mut acc = MessageDeltaOutput::new();
        for event in events {
            if let Some(out) = parse_event(event)? {
                acc = acc.accumulate(out)?;
            }
        }
        acc.finish()
    }

    // ---- parse_event ----

    #[test]
    fn parse_event_ignores_empty_ping_stop_and_unknown_events() {
        for event in [
            "",
            r#"{"type":"ping"}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"message_stop"}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"citations_delta"}}"#,
            r#"{"type":"some_future_event"}"#,
        ] {
            assert!(parse_event(event).unwrap().is_none(), "{event}");
        }
    }

    #[test]
    fn parse_event_rejects_invalid_json() {
        assert!(parse_event("{not valid json").is_err());
    }

    #[test]
    fn parse_event_message_start_sets_role_and_usage() {
        let out = parse_event(
            r#"{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-sonnet-5-5","stop_reason":null,"usage":{"input_tokens":25,"cache_creation_input_tokens":3,"cache_read_input_tokens":100,"output_tokens":1}}}"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.delta.role, Some(Role::Assistant));
        assert!(out.delta.contents.is_empty());
        assert!(out.finish_reason.is_none());
        assert_eq!(
            out.usage,
            Some(TokenUsage {
                input_tokens: 128,
                output_tokens: 1,
                cache_creation_input_tokens: Some(3),
                cache_read_input_tokens: Some(100),
            })
        );
    }

    #[test]
    fn parse_event_extracts_text_thinking_and_signature_deltas() {
        let text = parse_event(
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello"}}"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(text.delta.role, None);
        assert_eq!(
            text.delta.contents,
            vec![PartDelta::Text {
                text: "Hello".into()
            }]
        );
        assert_eq!(text.delta.thinking, None);
        assert!(text.delta.tool_calls.is_empty());
        assert!(text.finish_reason.is_none());
        assert_eq!(text.usage, None);

        let thinking = parse_event(
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me think"}}"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(thinking.delta.role, None);
        assert!(thinking.delta.contents.is_empty());
        assert_eq!(thinking.delta.thinking.as_deref(), Some("Let me think"));
        assert_eq!(thinking.delta.signature, None);
        assert!(thinking.delta.tool_calls.is_empty());
        assert!(thinking.finish_reason.is_none());
        assert_eq!(thinking.usage, None);

        let signature = parse_event(
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"EqQBCgIYAhIM"}}"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(signature.delta.role, None);
        assert!(signature.delta.contents.is_empty());
        assert_eq!(signature.delta.thinking, None);
        assert_eq!(signature.delta.signature.as_deref(), Some("EqQBCgIYAhIM"));
        assert!(signature.delta.tool_calls.is_empty());
        assert!(signature.finish_reason.is_none());
        assert_eq!(signature.usage, None);
    }

    #[test]
    fn parse_event_message_delta_sets_finish_reason_and_usage() {
        let out = parse_event(
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":15}}"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.delta.role, None);
        assert_eq!(out.finish_reason, Some(FinishReason::Stop {}));
        assert_eq!(
            out.usage,
            Some(TokenUsage {
                input_tokens: 0,
                output_tokens: 15,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: None,
            })
        );
    }

    #[test]
    fn parse_event_error_fails_with_type_and_message() {
        let err = parse_event(
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
        )
        .unwrap_err();
        assert_eq!(
            err.to_string(),
            "Anthropic stream error (overloaded_error): Overloaded"
        );

        let bare = parse_event(r#"{"type":"error"}"#).unwrap_err();
        assert_eq!(
            bare.to_string(),
            "Anthropic stream error (unknown): (no message)"
        );
    }

    // ---- stream accumulation ----

    #[test]
    fn stream_accumulates_thinking_text_and_a_tool_call() {
        let out = accumulate(&[
            r#"{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"usage":{"input_tokens":10,"output_tokens":1}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Need the "}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"weather."}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_1"}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Checking."}}"#,
            r#"{"type":"content_block_stop","index":1}"#,
            r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_01","name":"get_weather","input":{}}}"#,
            r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":""}}"#,
            r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}"#,
            r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"Seoul\"}"}}"#,
            r#"{"type":"content_block_stop","index":2}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":42}}"#,
            r#"{"type":"message_stop"}"#,
        ])
        .unwrap();
        assert_eq!(out.message.role, Role::Assistant);
        assert_eq!(out.message.thinking.as_deref(), Some("Need the weather."));
        assert_eq!(out.message.signature.as_deref(), Some("sig_1"));
        assert_eq!(out.message.contents, vec![Part::text("Checking.")]);
        assert_eq!(
            out.message.tool_calls,
            Some(vec![Part::function(
                "toolu_01",
                "get_weather",
                to_value!({"city": "Seoul"})
            )])
        );
        assert_eq!(out.finish_reason, FinishReason::ToolCall {});
        assert_eq!(
            out.usage,
            Some(TokenUsage {
                input_tokens: 10,
                output_tokens: 42,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: None,
            })
        );
    }

    // ---- parse_finish_reason ----

    #[test]
    fn parse_finish_reason_maps_every_stop_reason() {
        for (reason, expected) in [
            ("end_turn", FinishReason::Stop {}),
            ("pause_turn", FinishReason::Stop {}),
            ("stop_sequence", FinishReason::Stop {}),
            ("max_tokens", FinishReason::Length {}),
            ("model_context_window_exceeded", FinishReason::Length {}),
            ("tool_use", FinishReason::ToolCall {}),
            (
                "refusal",
                FinishReason::Refusal {
                    reason: "reason: refusal".into(),
                },
            ),
            (
                "some_future_reason",
                FinishReason::Refusal {
                    reason: "reason: some_future_reason".into(),
                },
            ),
        ] {
            assert_eq!(parse_finish_reason(reason), expected, "{reason}");
        }
    }

    // ---- bodies ----

    /// What the prompt cache needs: a new turn sends everything the one before sent as it was.
    #[test]
    fn a_new_turn_leaves_what_was_sent_before_it_as_it_was() {
        let mut messages = vec![
            Message::new(Role::User).with_contents([Part::text("q1")]),
            Message::new(Role::Assistant)
                .with_signatured_thinking("", "sig_1")
                .with_tool_calls([Part::function("c1", "f", to_value!({}))]),
            Message::new(Role::Tool)
                .with_id("c1")
                .with_contents([Part::text("r1")]),
        ];
        let model = ClaudeApiModel::new("claude-sonnet-5-6", "k");
        let bodies = |messages: &[Message]| {
            let (body, without) = model.bodies(messages, &[], &LangModelOptions::default());
            (body["messages"].as_array().unwrap().clone(), without)
        };
        let (before, without) = bodies(&messages);
        assert_eq!(without, None);

        messages.extend([
            Message::new(Role::Assistant)
                .with_signatured_thinking("", "sig_2")
                .with_contents([Part::text("a1")]),
            Message::new(Role::User).with_contents([Part::text("q2")]),
        ]);
        let (after, without) = bodies(&messages);
        assert_eq!(after[..before.len()], before);
        let without = without.unwrap().to_string();
        assert!(!without.contains("sig_"), "{without}");
    }

    // ---- marshal_messages ----

    #[test]
    fn marshal_messages_omits_system_messages() {
        let messages = [
            Message::new(Role::System).with_contents([Part::text("Be brief.")]),
            Message::new(Role::User).with_contents([Part::text("hi")]),
        ];
        assert_eq!(
            json(marshal_messages(&messages, ThinkingReplay::EveryTurn)),
            serde_json::json!([
                {"role": "user", "content": [{"type": "text", "text": "hi"}]}
            ])
        );
    }

    #[test]
    fn marshal_messages_sends_the_thinking_of_the_turns_asked_for() {
        let messages = [
            Message::new(Role::User).with_contents([Part::text("q1")]),
            Message::new(Role::Assistant)
                .with_signatured_thinking("old thought", "sig_old")
                .with_contents([Part::text("a1")]),
            Message::new(Role::User).with_contents([Part::text("q2")]),
            Message::new(Role::Assistant)
                .with_signatured_thinking("new thought", "sig_new")
                .with_contents([Part::text("a2")]),
        ];
        let mut sent = serde_json::json!([
            {"role": "user", "content": [{"type": "text", "text": "q1"}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "old thought", "signature": "sig_old"},
                {"type": "text", "text": "a1"}
            ]},
            {"role": "user", "content": [{"type": "text", "text": "q2"}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "new thought", "signature": "sig_new"},
                {"type": "text", "text": "a2"}
            ]}
        ]);
        let every = marshal_messages(&messages, ThinkingReplay::EveryTurn);
        assert_eq!(json(every), sent);
        sent[1]["content"].as_array_mut().unwrap().remove(0);
        let latest = marshal_messages(&messages, ThinkingReplay::LatestTurn);
        assert_eq!(json(latest), sent);
    }

    #[test]
    fn marshal_messages_sends_a_tool_result_as_a_user_turn() {
        let messages = [
            Message::new(Role::User).with_contents([Part::text("Weather in Seoul?")]),
            Message::new(Role::Assistant).with_tool_calls([Part::function(
                "toolu_1",
                "get_weather",
                to_value!({"city": "Seoul"}),
            )]),
            Message::new(Role::Tool).with_id("toolu_1").with_contents([
                Part::text("sunny"),
                Part::value("plain"),
                Part::value(to_value!({"temp_c": 21})),
                Part::image_url("https://example.com/sky.png".into()).unwrap(),
            ]),
        ];
        assert_eq!(
            json(marshal_messages(&messages, ThinkingReplay::EveryTurn)),
            serde_json::json!([
                {"role": "user", "content": [{"type": "text", "text": "Weather in Seoul?"}]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Seoul"}}
                ]},
                {"role": "user", "content": [{
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": [
                        {"type": "text", "text": "sunny"},
                        {"type": "text", "text": "plain"},
                        {"type": "text", "text": r#"{"temp_c":21}"#},
                        {"type": "image", "source": {"type": "url", "url": "https://example.com/sky.png"}}
                    ]
                }]}
            ])
        );
    }

    #[test]
    fn marshal_messages_keeps_thinking_across_a_tool_loop() {
        let messages = [
            Message::new(Role::User).with_contents([Part::text("Weather in Seoul?")]),
            Message::new(Role::Assistant)
                .with_signatured_thinking("I should call the tool.", "sig_1")
                .with_contents([Part::text("Checking the weather.")])
                .with_tool_calls([Part::function(
                    "toolu_1",
                    "get_weather",
                    to_value!({"city": "Seoul"}),
                )]),
            Message::new(Role::Tool)
                .with_id("toolu_1")
                .with_contents([Part::text("sunny")]),
            Message::new(Role::Assistant)
                .with_signatured_thinking("The tool says sunny.", "sig_2")
                .with_contents([Part::text("It is sunny.")]),
        ];
        assert_eq!(
            json(marshal_messages(&messages, ThinkingReplay::EveryTurn)),
            serde_json::json!([
                {"role": "user", "content": [{"type": "text", "text": "Weather in Seoul?"}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "I should call the tool.", "signature": "sig_1"},
                    {"type": "text", "text": "Checking the weather."},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Seoul"}}
                ]},
                {"role": "user", "content": [{
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": [{"type": "text", "text": "sunny"}]
                }]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "The tool says sunny.", "signature": "sig_2"},
                    {"type": "text", "text": "It is sunny."}
                ]}
            ])
        );
    }

    #[test]
    fn marshal_messages_sends_signed_thinking_with_empty_text() {
        let messages = [
            Message::new(Role::User).with_contents([Part::text("hi")]),
            Message::new(Role::Assistant)
                .with_signatured_thinking("", "sig")
                .with_contents([Part::text("hello")]),
        ];
        assert_eq!(
            json(marshal_messages(&messages, ThinkingReplay::EveryTurn)),
            serde_json::json!([
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "", "signature": "sig"},
                    {"type": "text", "text": "hello"}
                ]}
            ])
        );
    }

    // ---- image_block ----

    #[test]
    fn image_block_sends_a_url_as_a_url_source() {
        let image = PartImage::Url {
            url: "https://example.com/a.png".into(),
        };
        assert_eq!(
            json(image_block(&image)),
            serde_json::json!({
                "type": "image",
                "source": {"type": "url", "url": "https://example.com/a.png"}
            })
        );
    }

    #[test]
    fn image_block_sends_embedded_bytes_as_base64() {
        let image = PartImage::Embedded {
            mime_type: "image/png".into(),
            data: Bytes::from(b"abc".to_vec()),
        };
        assert_eq!(
            json(image_block(&image)),
            serde_json::json!({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": "YWJj"}
            })
        );
    }

    #[test]
    fn no_thinking_is_sent_as_the_off_switch() {
        let options = LangModelOptions {
            thinking_effort: Some(ThinkingEffort::None),
            ..Default::default()
        };
        let messages = [Message::new(Role::User).with_contents([Part::text("hi")])];
        for (model, off) in [
            ("claude-haiku-4-5", "disabled"),
            ("claude-opus-5", "disabled"),
            ("claude-sonnet-5-5", "between_tools"),
        ] {
            let body: serde_json::Value = ClaudeApiModel::new(model, "k").body(
                &messages,
                &[],
                &options,
                ThinkingReplay::EveryTurn,
            );
            assert_eq!(body["thinking"], serde_json::json!({"type": off}));
            assert!(body.get("output_config").is_none());
        }
    }
}
