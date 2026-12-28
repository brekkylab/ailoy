//! A language model served by Amazon Bedrock, called through the Converse API.
//!
//! Every call is streamed (`/converse-stream`), and the reply is read as Amazon's binary
//! event stream (`application/vnd.amazon.eventstream`); [`infer`](InferLangModel::infer)
//! accumulates the same stream. Requests carry a Bedrock API key as a bearer token, so no
//! request signing is needed.

use anyhow::{Context as _, bail};
use futures::{
    StreamExt as _,
    future::BoxFuture,
    stream::{self, BoxStream},
};

use crate::{
    datatype::Value,
    message::{
        Delta as _, FinishReason, Message, MessageDelta, MessageDeltaOutput, MessageOutput, Part,
        PartDelta, PartDeltaFunction, PartFunction, PartImage, Role, TokenUsage,
    },
    model::{InferLangModel, LangModelOptions, RequestRefused, ThinkingEffort, api_error},
    to_value,
    tool::ToolDesc,
};

/// Region used when none is set in the environment.
const DEFAULT_REGION: &str = "us-east-1";

/// The `maxTokens` sent to Claude models: Converse's default cuts the newest ones off at 4096
/// tokens. Thinking counts against it, and every thinking budget is below it.
///
/// It is not each model's own cap, up to 128000: Bedrock holds a call's `maxTokens` against the
/// account's tokens per minute as it begins, so many calls at once would be throttled.
const CLAUDE_MAX_TOKENS: i64 = 32000;

/// Whose thinking a request hands back to the model.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Replay {
    /// That of every assistant's message, of the turns before the latest only where signed.
    ///
    /// Claude keeps the thinking of earlier turns in its context, so a request without it has
    /// another prefix than the one before: everything since is written to the prompt cache
    /// anew, which costs more than plain input, each time a turn begins.
    All,
    /// That of the latest turn alone.
    LatestTurn,
    /// None: models other than Claude may echo it back as text.
    Nothing,
}

/// Runs a model on Amazon Bedrock through the Converse API.
///
/// Converse takes the same request for every model family; what it has no common field
/// for, the thinking effort, goes in as the family's own field (Claude and OpenAI models).
/// Image URLs are rejected, since Bedrock does not fetch them.
#[derive(Clone)]
pub struct BedrockApiModel {
    model: String,
    api_key: String,
    region: String,
}

impl std::fmt::Debug for BedrockApiModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BedrockApiModel")
            .field("model", &self.model)
            .field("api_key", &"<redacted>")
            .field("region", &self.region)
            .finish()
    }
}

impl BedrockApiModel {
    /// Runs `model`, a Bedrock model id or inference profile (e.g.
    /// `"us.anthropic.claude-sonnet-4-5-20250929-v1:0"`), in `region` with `api_key`.
    pub fn new(
        model: impl Into<String>,
        api_key: impl Into<String>,
        region: impl Into<String>,
    ) -> Self {
        Self {
            model: model.into(),
            api_key: api_key.into(),
            region: region.into(),
        }
    }

    /// Runs `model` with the key read from `AWS_BEARER_TOKEN_BEDROCK` and the region from
    /// `AWS_REGION` or `AWS_DEFAULT_REGION` (`us-east-1` if neither is set), as the AWS
    /// SDKs read them.
    pub fn from_env(model: impl Into<String>) -> anyhow::Result<Self> {
        let (api_key, region) = env_key_and_region()?;
        Ok(Self::new(model, api_key, region))
    }

    /// Whether the model id names `vendor`, as `<vendor>.…` or `<geo>.<vendor>.…`. An
    /// application inference profile ARN names none.
    fn is_vendor(&self, vendor: &str) -> bool {
        self.model.split('.').take(2).any(|s| s == vendor)
    }

    fn url(&self) -> String {
        // An ARN's `/` is escaped so the id stays one path segment.
        format!(
            "https://bedrock-runtime.{}.amazonaws.com/model/{}/converse-stream",
            self.region,
            self.model.replace('/', "%2F")
        )
    }

    /// The request body for one call, which hands thinking back to Claude as `replay` says.
    fn body(
        &self,
        messages: &[Message],
        tools: &[ToolDesc],
        options: &LangModelOptions,
        replay: Replay,
    ) -> anyhow::Result<serde_json::Value> {
        let replay = match self.is_vendor("anthropic") {
            true => replay,
            false => Replay::Nothing,
        };
        let mut body = to_value!({"messages": conversation(messages, replay)?});
        let obj = body.as_object_mut().unwrap();

        let system: Vec<Value> = messages
            .iter()
            .filter(|m| m.role == Role::System)
            .flat_map(|m| m.contents.iter().filter_map(|p| p.as_text()))
            .filter(|t| !t.is_empty())
            .map(|t| to_value!({"text": t}))
            .collect();
        if !system.is_empty() {
            obj.insert("system".into(), Value::Array(system));
        }

        if !tools.is_empty() {
            let specs: Vec<Value> = tools
                .iter()
                .map(|tool| {
                    let mut spec = to_value!({
                        "name": &tool.name,
                        "inputSchema": {"json": tool.parameters.clone()},
                    });
                    // Converse rejects an empty description.
                    if let Some(desc) = tool.description.as_deref().filter(|d| !d.is_empty()) {
                        spec.as_object_mut()
                            .unwrap()
                            .insert("description".into(), desc.into());
                    }
                    to_value!({"toolSpec": spec})
                })
                .collect();
            obj.insert(
                "toolConfig".into(),
                to_value!({"tools": specs, "toolChoice": {"auto": {}}}),
            );
        }

        if self.is_vendor("anthropic") {
            obj.insert(
                "inferenceConfig".into(),
                to_value!({"maxTokens": CLAUDE_MAX_TOKENS}),
            );
        }

        // Unset keeps the model's default.
        if let Some(effort) = &options.thinking_effort {
            if self.is_vendor("anthropic") {
                let thinking = if takes_thinking_budget(&self.model) {
                    let budget: i64 = match effort {
                        ThinkingEffort::Low => 2048,
                        ThinkingEffort::Medium => 8192,
                        ThinkingEffort::High => 24576,
                        // An effort this version does not know is taken as `Medium`.
                        _ => 8192,
                    };
                    to_value!({"thinking": {"type": "enabled", "budget_tokens": budget}})
                } else {
                    to_value!({
                        "thinking": {"type": "adaptive", "display": "summarized"},
                        "output_config": {"effort": effort.as_ref()},
                    })
                };
                obj.insert("additionalModelRequestFields".into(), thinking);
            } else if self.is_vendor("openai") {
                obj.insert(
                    "additionalModelRequestFields".into(),
                    to_value!({"reasoning_effort": effort.as_ref()}),
                );
            } else {
                log::warn!(
                    "{}: no thinking control known on Bedrock; ignored",
                    self.model
                );
            }
        }

        if let Some(schema) = &options.output_schema {
            // Converse takes the schema as a JSON string.
            let schema: serde_json::Value = closed_schema(schema).into();
            obj.insert(
                "outputConfig".into(),
                to_value!({
                    "textFormat": {
                        "type": "json_schema",
                        "structure": {"jsonSchema": {"name": "output", "schema": schema.to_string()}},
                    }
                }),
            );
        }

        if self.is_vendor("anthropic") {
            let cache_point = || to_value!({"cachePoint": {"type": "default"}});
            let prefix = if body.pointer("/system").is_some() {
                "/system"
            } else {
                "/toolConfig/tools"
            };
            if let Some(prefix) = body.pointer_mut(prefix).and_then(|v| v.as_array_mut()) {
                prefix.push(cache_point());
            }
            let latest = body
                .pointer_mut("/messages")
                .and_then(|v| v.as_array_mut())
                .and_then(|turns| turns.last_mut())
                .and_then(|turn| turn.pointer_mut("/content"))
                .and_then(|v| v.as_array_mut());
            if let Some(latest) = latest {
                latest.push(cache_point());
            }
        }

        Ok(body.into())
    }
}

impl InferLangModel for BedrockApiModel {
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
        // The second goes out if the first is refused: Claude refuses the thinking of an earlier
        // turn once the system prompt, the tools or a message before it has changed.
        let bodies = self
            .body(messages, tools, options, Replay::All)
            .and_then(|all| {
                let earlier = &messages[..crate::message::turn_start(messages)];
                let latest = (earlier.iter().any(|m| m.signature.is_some()))
                    .then(|| self.body(messages, tools, options, Replay::LatestTurn));
                Ok((all, latest.transpose()?))
            });
        let (body, latest) = match bodies {
            Ok(bodies) => bodies,
            Err(e) => return Box::pin(stream::once(async move { Err(e) })),
        };
        let url = self.url();
        let api_key = self.api_key.clone();

        Box::pin(async_stream::try_stream! {
            let response = send_either(&url, &api_key, &body, latest.as_ref()).await?;

            let mut saw_finish = false;
            let mut bytes = response.bytes_stream();
            let mut buf = Vec::new();
            // Frames don't align with network chunks, so they are cut out of a buffer.
            // The stream goes on past `messageStop`: the usage comes after it.
            while let Some(chunk) = bytes.next().await {
                buf.extend_from_slice(&chunk?);
                while let Some(frame) = next_frame(&mut buf)? {
                    if let Some(out) = parse_frame(&frame)? {
                        saw_finish |= out.finish_reason.is_some();
                        yield out;
                    }
                }
            }
            if !buf.is_empty() {
                Err(anyhow::anyhow!("the Bedrock stream ended inside a frame"))?;
            }
            if !saw_finish {
                Err(anyhow::anyhow!("the Bedrock stream ended before the message stopped"))?;
            }
        })
    }
}

/// The key from `AWS_BEARER_TOKEN_BEDROCK` and the region from `AWS_REGION` or
/// `AWS_DEFAULT_REGION` (`us-east-1` if neither is set), as the AWS SDKs read them.
pub(crate) fn env_key_and_region() -> anyhow::Result<(String, String)> {
    let env = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
    let api_key = env("AWS_BEARER_TOKEN_BEDROCK").context("AWS_BEARER_TOKEN_BEDROCK is not set")?;
    Ok((api_key, bedrock_region()))
}

/// The region the environment names: `AWS_REGION`, else `AWS_DEFAULT_REGION`, else
/// [`DEFAULT_REGION`].
pub(crate) fn bedrock_region() -> String {
    let env = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
    env("AWS_REGION")
        .or_else(|| env("AWS_DEFAULT_REGION"))
        .unwrap_or_else(|| DEFAULT_REGION.to_owned())
}

/// Whether a Claude model predates adaptive thinking (Claude 4.6) and thinks only on a
/// `budget_tokens` budget. Reads Bedrock ids such as
/// `us.anthropic.claude-haiku-4-5-20251001-v1:0` and `anthropic.claude-3-7-sonnet-…`; an
/// unreadable id counts as newer.
fn takes_thinking_budget(model: &str) -> bool {
    let Some((_, rest)) = model.split_once("claude-") else {
        return false;
    };
    let is_num = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let mut parts = rest.split('-').skip_while(|t| !is_num(t));
    let Some(major) = parts.next().and_then(|t| t.parse::<u32>().ok()) else {
        return false;
    };
    // A date (`20250514`) after the major version is no minor version.
    let minor = parts
        .next()
        .filter(|t| is_num(t) && t.len() <= 2)
        .and_then(|t| t.parse::<u32>().ok())
        .unwrap_or(0);
    (major, minor) < (4, 6)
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

/// POSTs `body`, retrying throttled requests (429) and 5xx overloads with backoff, and
/// returns the successful response unread.
async fn send(
    url: &str,
    api_key: &str,
    body: &serde_json::Value,
) -> anyhow::Result<reqwest::Response> {
    const MAX_RETRIES: u32 = 3;
    const MAX_WAIT_SECS: u64 = 10;
    // Throttling, and the transient errors and overloads (529) servers recover from.
    const RETRY_STATUSES: [u16; 6] = [429, 500, 502, 503, 504, 529];

    for attempt in 0..=MAX_RETRIES {
        let response = CLIENT
            .post(url)
            .bearer_auth(api_key)
            .header("accept", "application/vnd.amazon.eventstream")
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
                "Request failed with status {status}. Retrying after {wait_secs}s (attempt {}/{MAX_RETRIES})",
                attempt + 1
            );
            tokio::time::sleep(std::time::Duration::from_secs(wait_secs)).await;
            continue;
        }
        let text = response.text().await.unwrap_or_default();
        return Err(api_error(
            status.as_u16(),
            format!("Bedrock request failed with status {status}: {text}"),
        ));
    }
    unreachable!("retry loop returns or bails on every path")
}

/// [`send`]s `body`, and `other`, if there is one, once `body` is refused as a bad request.
async fn send_either(
    url: &str,
    api_key: &str,
    body: &serde_json::Value,
    other: Option<&serde_json::Value>,
) -> anyhow::Result<reqwest::Response> {
    match (send(url, api_key, body).await, other) {
        (Err(e), Some(other)) if e.is::<RequestRefused>() => {
            log::warn!("{e:#}. Trying once more without the thinking of earlier turns");
            send(url, api_key, other).await
        }
        (sent, _) => sent,
    }
}

/// One event stream frame: its string headers and its payload.
struct Frame {
    headers: Vec<(String, String)>,
    payload: Vec<u8>,
}

impl Frame {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Cuts the next complete frame out of `buf`; `None` until one has fully arrived.
///
/// A frame is a 12-byte prelude (total length, headers length, CRC of the two), the
/// headers, the payload and a CRC of everything before it; integers are big-endian and
/// both CRCs CRC-32. A bad CRC fails, since the stream cannot be picked up again after it.
fn next_frame(buf: &mut Vec<u8>) -> anyhow::Result<Option<Frame>> {
    const PRELUDE: usize = 12;
    const CRC: usize = 4;
    if buf.len() < PRELUDE {
        return Ok(None);
    }
    let be32 = |b: &[u8]| u32::from_be_bytes(b.try_into().unwrap());
    let total = be32(&buf[0..4]) as usize;
    let headers_len = be32(&buf[4..8]) as usize;
    if be32(&buf[8..12]) != crc32(&buf[0..8]) {
        bail!("Bedrock event stream: prelude CRC mismatch");
    }
    if total < PRELUDE + headers_len + CRC {
        bail!("Bedrock event stream: inconsistent frame lengths");
    }
    if buf.len() < total {
        return Ok(None);
    }
    let frame: Vec<u8> = buf.drain(..total).collect();
    if be32(&frame[total - CRC..]) != crc32(&frame[..total - CRC]) {
        bail!("Bedrock event stream: message CRC mismatch");
    }
    Ok(Some(Frame {
        headers: parse_headers(&frame[PRELUDE..PRELUDE + headers_len])?,
        payload: frame[PRELUDE + headers_len..total - CRC].to_vec(),
    }))
}

/// Headers are `name length (u8), name, value type (u8), value`; only string values
/// (type 7) are kept, which all the headers read here are.
fn parse_headers(mut raw: &[u8]) -> anyhow::Result<Vec<(String, String)>> {
    let mut headers = Vec::new();
    while let Some((&name_len, rest)) = raw.split_first() {
        let name = rest
            .get(..name_len as usize)
            .context("Bedrock event stream: truncated header")?;
        let name = String::from_utf8_lossy(name).into_owned();
        let rest = &rest[name_len as usize..];
        let (&ty, rest) = rest
            .split_first()
            .context("Bedrock event stream: truncated header")?;
        let (len, rest) = match ty {
            0 | 1 => (0, rest),
            2 => (1, rest),
            3 => (2, rest),
            4 => (4, rest),
            5 | 8 => (8, rest),
            9 => (16, rest),
            6 | 7 => {
                let len = rest
                    .get(..2)
                    .context("Bedrock event stream: truncated header")?;
                (u16::from_be_bytes([len[0], len[1]]) as usize, &rest[2..])
            }
            other => bail!("Bedrock event stream: unknown header type {other}"),
        };
        let value = rest
            .get(..len)
            .context("Bedrock event stream: truncated header")?;
        if ty == 7 {
            headers.push((name, String::from_utf8_lossy(value).into_owned()));
        }
        raw = &rest[len..];
    }
    Ok(headers)
}

/// CRC-32 (IEEE), bit by bit.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// Parses one frame into a delta; frames that carry none give `None`, and exception
/// frames fail.
fn parse_frame(frame: &Frame) -> anyhow::Result<Option<MessageDeltaOutput>> {
    let payload: Value = if frame.payload.is_empty() {
        Value::object_empty()
    } else {
        serde_json::from_slice(&frame.payload).context("Bedrock event payload is not JSON")?
    };
    let str_at = |ptr: &str| payload.pointer(ptr).and_then(|v| v.as_str());

    match frame.header(":message-type").unwrap_or("event") {
        "event" => {}
        "exception" => bail!(
            "Bedrock stream exception ({}): {}",
            frame.header(":exception-type").unwrap_or("unknown"),
            str_at("/message").unwrap_or("(no message)")
        ),
        other => bail!(
            "Bedrock stream error ({}): {}",
            frame.header(":error-code").unwrap_or(other),
            frame.header(":error-message").unwrap_or("(no message)")
        ),
    }

    let mut out = MessageDeltaOutput::new();
    // Every delta carries the role, so a reply of calls or usage alone still has one.
    out.delta.role = Some(Role::Assistant);
    match frame.header(":event-type").unwrap_or("") {
        "messageStart" => {}
        "contentBlockStart" => {
            let Some(tool) = payload.pointer("/start/toolUse") else {
                return Ok(None);
            };
            out.delta = MessageDelta::new()
                .with_role(Role::Assistant)
                .with_tool_calls([PartDelta::Function {
                    id: tool
                        .pointer("/toolUseId")
                        .and_then(|v| v.as_str())
                        .map(str::to_owned),
                    function: PartDeltaFunction::WithStringArgs {
                        name: tool
                            .pointer("/name")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default()
                            .to_owned(),
                        arguments: String::new(),
                    },
                }]);
        }
        "contentBlockDelta" => {
            if let Some(text) = str_at("/delta/text") {
                if text.is_empty() {
                    return Ok(None);
                }
                out.delta = out.delta.with_contents([PartDelta::Text {
                    text: text.to_owned(),
                }]);
            } else if let Some(args) = str_at("/delta/toolUse/input") {
                out.delta = out.delta.with_tool_calls([PartDelta::Function {
                    id: None,
                    function: PartDeltaFunction::WithStringArgs {
                        name: String::new(),
                        arguments: args.to_owned(),
                    },
                }]);
            } else if let Some(text) = str_at("/delta/reasoningContent/text") {
                out.delta.thinking = Some(text.to_owned());
            } else if let Some(sig) = str_at("/delta/reasoningContent/signature") {
                out.delta.signature = Some(sig.to_owned());
            } else {
                return Ok(None);
            }
        }
        "messageStop" => {
            out.finish_reason = Some(match str_at("/stopReason").unwrap_or("end_turn") {
                "end_turn" | "stop_sequence" => FinishReason::Stop {},
                "tool_use" => FinishReason::ToolCall {},
                "max_tokens" | "model_context_window_exceeded" => FinishReason::Length {},
                other => FinishReason::Refusal {
                    reason: format!("reason: {other}"),
                },
            });
        }
        "metadata" => {
            let Some(usage) = payload.pointer("/usage") else {
                return Ok(None);
            };
            let count = |key: &str| {
                usage
                    .pointer(key)
                    .and_then(|v| v.as_integer())
                    .map(|v| v as u64)
            };
            // Converse counts the prompt cache apart from `inputTokens`; `input_tokens`
            // counts it in.
            let cache_creation_input_tokens = count("/cacheWriteInputTokens");
            let cache_read_input_tokens = count("/cacheReadInputTokens");
            out.usage = Some(TokenUsage {
                input_tokens: count("/inputTokens").unwrap_or(0)
                    + cache_creation_input_tokens.unwrap_or(0)
                    + cache_read_input_tokens.unwrap_or(0),
                output_tokens: count("/outputTokens").unwrap_or(0),
                cache_creation_input_tokens,
                cache_read_input_tokens,
            });
        }
        // `contentBlockStop`, and event types added later.
        _ => return Ok(None),
    }
    Ok(Some(out))
}

/// The conversation as Converse `messages`. System messages go in `system` instead. Tool
/// results become user turns, and consecutive turns of one role are merged. Thinking goes back
/// as `replay` says. Redacted reasoning (`redactedContent`) is not kept, since `Message` has no
/// place for it.
fn conversation(messages: &[Message], replay: Replay) -> anyhow::Result<Value> {
    let turn = crate::message::turn_start(messages);
    let mut turns: Vec<(&'static str, Vec<Value>)> = Vec::new();
    for (i, msg) in messages.iter().enumerate() {
        let (role, blocks) = match msg.role {
            Role::System => continue,
            Role::Tool => {
                let id = msg
                    .id
                    .as_deref()
                    .context("a tool message has no id to match its call")?;
                let mut content = msg
                    .contents
                    .iter()
                    .map(tool_result_block)
                    .collect::<anyhow::Result<Vec<_>>>()?;
                if content.is_empty() {
                    // Converse rejects an empty result.
                    content.push(to_value!({"text": "(no output)"}));
                }
                (
                    "user",
                    vec![to_value!({"toolResult": {"toolUseId": id, "content": content}})],
                )
            }
            Role::User | Role::Assistant => {
                let mut blocks = Vec::new();
                // Thinking whose text was omitted comes back empty but signed, and goes
                // back as is.
                let thinking = msg.thinking.as_deref().unwrap_or_default();
                let replayed = match replay {
                    Replay::All if i < turn => msg.signature.is_some(),
                    Replay::LatestTurn if i < turn => false,
                    Replay::All | Replay::LatestTurn => {
                        !thinking.is_empty() || msg.signature.is_some()
                    }
                    Replay::Nothing => false,
                };
                if replayed {
                    let mut text = to_value!({"text": thinking});
                    if let Some(sig) = &msg.signature {
                        text.as_object_mut()
                            .unwrap()
                            .insert("signature".into(), sig.into());
                    }
                    blocks.push(to_value!({"reasoningContent": {"reasoningText": text}}));
                }
                for part in &msg.contents {
                    if let Some(block) = content_block(part)? {
                        blocks.push(block);
                    }
                }
                for call in msg.tool_calls.iter().flatten() {
                    if let Part::Function {
                        id,
                        function: PartFunction { name, arguments },
                    } = call
                    {
                        blocks.push(to_value!({
                            "toolUse": {"toolUseId": id, "name": name, "input": arguments.clone()}
                        }));
                    }
                }
                let role = if msg.role == Role::Assistant {
                    "assistant"
                } else {
                    "user"
                };
                (role, blocks)
            }
        };
        match turns.last_mut() {
            Some((last_role, last_blocks)) if *last_role == role => last_blocks.extend(blocks),
            _ => turns.push((role, blocks)),
        }
    }
    Ok(Value::Array(
        turns
            .into_iter()
            .filter(|(_, blocks)| !blocks.is_empty())
            .map(|(role, blocks)| to_value!({"role": role, "content": blocks}))
            .collect(),
    ))
}

/// A user or assistant content block; Converse rejects empty text, so that gives `None`.
fn content_block(part: &Part) -> anyhow::Result<Option<Value>> {
    Ok(match part {
        Part::Text { text } if text.is_empty() => None,
        Part::Text { text } => Some(to_value!({"text": text})),
        Part::Image { image } => Some(image_block(image)?),
        Part::Value { value } => Some(to_value!({
            "text": serde_json::to_string(value).unwrap_or_default()
        })),
        Part::Function {
            id,
            function: PartFunction { name, arguments },
        } => Some(to_value!({
            "toolUse": {"toolUseId": id, "name": name, "input": arguments.clone()}
        })),
    })
}

/// A `toolResult` content block, where JSON objects may go as they are.
fn tool_result_block(part: &Part) -> anyhow::Result<Value> {
    Ok(match part {
        Part::Text { text } => to_value!({"text": text}),
        Part::Image { image } => image_block(image)?,
        Part::Value { value } if value.is_object() => to_value!({"json": value.clone()}),
        Part::Value { value } => to_value!({
            "text": match value {
                Value::String(s) => s.clone(),
                other => serde_json::to_string(other).unwrap_or_default(),
            }
        }),
        Part::Function { .. } => to_value!({"text": ""}),
    })
}

fn image_block(image: &PartImage) -> anyhow::Result<Value> {
    match image {
        PartImage::Embedded { mime_type, data } => {
            let format = match mime_type.strip_prefix("image/").unwrap_or(mime_type) {
                "jpg" => "jpeg",
                other => other,
            };
            Ok(to_value!({"image": {"format": format, "source": {"bytes": data.base64()}}}))
        }
        PartImage::Url { url } => bail!("Bedrock takes no image URLs; embed the image: {url}"),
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

    /// A frame with string headers, the inverse of [`next_frame`].
    fn frame(event_type: &str, payload: &str) -> Vec<u8> {
        let mut headers = Vec::new();
        for (k, v) in [(":message-type", "event"), (":event-type", event_type)] {
            headers.push(k.len() as u8);
            headers.extend_from_slice(k.as_bytes());
            headers.push(7);
            headers.extend_from_slice(&(v.len() as u16).to_be_bytes());
            headers.extend_from_slice(v.as_bytes());
        }
        let total = 12 + headers.len() + payload.len() + 4;
        let mut out = Vec::new();
        out.extend_from_slice(&(total as u32).to_be_bytes());
        out.extend_from_slice(&(headers.len() as u32).to_be_bytes());
        out.extend_from_slice(&crc32(&out[..8]).to_be_bytes());
        out.extend_from_slice(&headers);
        out.extend_from_slice(payload.as_bytes());
        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    #[test]
    fn crc32_matches_the_reference() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn frames_split_across_chunks_parse_into_a_tool_call_and_its_usage() {
        let mut wire = frame(
            "contentBlockStart",
            r#"{"start":{"toolUse":{"toolUseId":"t1","name":"get_weather"}},"contentBlockIndex":0}"#,
        );
        wire.extend(frame(
            "contentBlockDelta",
            r#"{"delta":{"toolUse":{"input":"{\"city\":\"Seoul\"}"}},"contentBlockIndex":0}"#,
        ));
        wire.extend(frame("messageStop", r#"{"stopReason":"tool_use"}"#));
        wire.extend(frame(
            "metadata",
            r#"{"usage":{"inputTokens":13,"outputTokens":4,"cacheReadInputTokens":50,"cacheWriteInputTokens":20}}"#,
        ));

        let mut buf = wire[..7].to_vec();
        assert!(next_frame(&mut buf).unwrap().is_none());
        buf.extend_from_slice(&wire[7..]);
        let mut acc = MessageDeltaOutput::new();
        while let Some(f) = next_frame(&mut buf).unwrap() {
            if let Some(out) = parse_frame(&f).unwrap() {
                acc = acc.accumulate(out).unwrap();
            }
        }
        let out = acc.finish().unwrap();
        let calls = out.message.tool_calls.unwrap();
        assert_eq!(calls.len(), 1);
        assert!(matches!(out.finish_reason, FinishReason::ToolCall {}));
        assert_eq!(out.usage.unwrap().input_tokens, 13 + 20 + 50);
    }

    #[test]
    fn claude_is_sent_an_output_cap_above_any_thinking_budget() {
        let messages = [Message::new(Role::User).with_contents([Part::text("hi")])];
        let body = |model: &str, thinking_effort| {
            let options = LangModelOptions {
                thinking_effort,
                ..Default::default()
            };
            let model = BedrockApiModel::new(model, "k", "us-east-1");
            model.body(&messages, &[], &options, Replay::All).unwrap()
        };
        let cap = serde_json::json!({"maxTokens": CLAUDE_MAX_TOKENS});
        let unset = body("global.anthropic.claude-sonnet-5-6", None);
        assert_eq!(unset["inferenceConfig"], cap);

        let old = "us.anthropic.claude-haiku-4-5-20251001-v1:0";
        let body_old = body(old, Some(ThinkingEffort::High));
        assert_eq!(body_old["inferenceConfig"], cap);
        let thinking = &body_old["additionalModelRequestFields"]["thinking"];
        assert!(thinking["budget_tokens"].as_i64().unwrap() < CLAUDE_MAX_TOKENS);

        let nova = body("us.amazon.nova-pro-v1:0", None);
        assert!(nova.get("inferenceConfig").is_none());
    }

    #[test]
    fn claude_gets_cache_points_after_the_prefix_and_the_latest_turn() {
        let messages = [
            Message::new(Role::System).with_contents([Part::text("be brief")]),
            Message::new(Role::User).with_contents([Part::text("hi")]),
        ];
        let cache_point = serde_json::json!({"cachePoint": {"type": "default"}});

        let claude = BedrockApiModel::new("us.anthropic.claude-sonnet-4-5", "k", "us-east-1");
        let body = claude
            .body(&messages, &[], &LangModelOptions::default(), Replay::All)
            .unwrap();
        assert_eq!(
            body["system"].as_array().unwrap().last(),
            Some(&cache_point)
        );
        let turn = &body["messages"][0]["content"];
        assert_eq!(turn.as_array().unwrap().last(), Some(&cache_point));

        let nova = BedrockApiModel::new("us.amazon.nova-pro-v1:0", "k", "us-east-1");
        let body = nova
            .body(&messages, &[], &LangModelOptions::default(), Replay::All)
            .unwrap();
        assert!(!body.to_string().contains("cachePoint"));
    }

    fn json(value: Value) -> serde_json::Value {
        value.into()
    }

    /// An event frame as [`next_frame`] gives it.
    fn event(event_type: &str, payload: &str) -> Frame {
        Frame {
            headers: vec![
                (":message-type".into(), "event".into()),
                (":event-type".into(), event_type.into()),
            ],
            payload: payload.as_bytes().to_vec(),
        }
    }

    #[test]
    fn a_text_delta_gives_its_text_with_the_assistant_role() {
        let out = parse_frame(&event(
            "contentBlockDelta",
            r#"{"delta":{"text":"Hello"},"contentBlockIndex":0}"#,
        ))
        .unwrap()
        .unwrap();
        assert_eq!(out.delta.role, Some(Role::Assistant));
        assert_eq!(
            out.delta.contents,
            vec![PartDelta::Text {
                text: "Hello".into()
            }]
        );
        assert!(out.finish_reason.is_none());

        let empty = parse_frame(&event(
            "contentBlockDelta",
            r#"{"delta":{"text":""},"contentBlockIndex":0}"#,
        ))
        .unwrap();
        assert!(empty.is_none());
    }

    #[test]
    fn reasoning_deltas_fill_the_thinking_and_the_signature() {
        let thinking = parse_frame(&event(
            "contentBlockDelta",
            r#"{"delta":{"reasoningContent":{"text":"Let me think"}},"contentBlockIndex":0}"#,
        ))
        .unwrap()
        .unwrap();
        assert_eq!(thinking.delta.thinking.as_deref(), Some("Let me think"));
        assert_eq!(thinking.delta.signature, None);
        assert!(thinking.delta.contents.is_empty());

        let signature = parse_frame(&event(
            "contentBlockDelta",
            r#"{"delta":{"reasoningContent":{"signature":"sig_1"}},"contentBlockIndex":0}"#,
        ))
        .unwrap()
        .unwrap();
        assert_eq!(signature.delta.signature.as_deref(), Some("sig_1"));
        assert_eq!(signature.delta.thinking, None);
    }

    #[test]
    fn a_content_block_stop_gives_nothing() {
        let out = parse_frame(&event("contentBlockStop", r#"{"contentBlockIndex":0}"#)).unwrap();
        assert!(out.is_none());
    }

    #[test]
    fn message_stop_maps_every_stop_reason() {
        for (payload, expected) in [
            (r#"{"stopReason":"end_turn"}"#, FinishReason::Stop {}),
            (r#"{"stopReason":"stop_sequence"}"#, FinishReason::Stop {}),
            (r#"{"stopReason":"tool_use"}"#, FinishReason::ToolCall {}),
            (r#"{"stopReason":"max_tokens"}"#, FinishReason::Length {}),
            (
                r#"{"stopReason":"model_context_window_exceeded"}"#,
                FinishReason::Length {},
            ),
            (r#"{}"#, FinishReason::Stop {}),
            (
                r#"{"stopReason":"guardrail_intervened"}"#,
                FinishReason::Refusal {
                    reason: "reason: guardrail_intervened".into(),
                },
            ),
        ] {
            let out = parse_frame(&event("messageStop", payload))
                .unwrap()
                .unwrap();
            assert_eq!(out.finish_reason, Some(expected), "{payload}");
        }
    }

    #[test]
    fn an_exception_frame_fails_with_its_type_and_message() {
        let frame = Frame {
            headers: vec![
                (":message-type".into(), "exception".into()),
                (":exception-type".into(), "throttlingException".into()),
            ],
            payload: br#"{"message":"slow down"}"#.to_vec(),
        };
        assert_eq!(
            parse_frame(&frame).unwrap_err().to_string(),
            "Bedrock stream exception (throttlingException): slow down"
        );
    }

    #[test]
    fn conversation_leaves_out_the_system_message_and_empty_text() {
        let messages = [
            Message::new(Role::System).with_contents([Part::text("be brief")]),
            Message::new(Role::User).with_contents([Part::text(""), Part::text("hi")]),
        ];
        assert_eq!(
            json(conversation(&messages, Replay::Nothing).unwrap()),
            serde_json::json!([{"role": "user", "content": [{"text": "hi"}]}])
        );
    }

    #[test]
    fn conversation_sends_tool_results_as_one_user_turn_with_the_next_message() {
        let messages = [
            Message::new(Role::User).with_contents([Part::text("Weather in Seoul and Busan?")]),
            Message::new(Role::Assistant).with_tool_calls([
                Part::function("t1", "get_weather", to_value!({"city": "Seoul"})),
                Part::function("t2", "get_weather", to_value!({"city": "Busan"})),
            ]),
            Message::new(Role::Tool)
                .with_id("t1")
                .with_contents([Part::value(to_value!({"temp_c": 21}))]),
            Message::new(Role::Tool).with_id("t2"),
            Message::new(Role::User).with_contents([Part::text("and tomorrow?")]),
        ];
        assert_eq!(
            json(conversation(&messages, Replay::Nothing).unwrap()),
            serde_json::json!([
                {"role": "user", "content": [{"text": "Weather in Seoul and Busan?"}]},
                {"role": "assistant", "content": [
                    {"toolUse": {"toolUseId": "t1", "name": "get_weather", "input": {"city": "Seoul"}}},
                    {"toolUse": {"toolUseId": "t2", "name": "get_weather", "input": {"city": "Busan"}}}
                ]},
                {"role": "user", "content": [
                    {"toolResult": {"toolUseId": "t1", "content": [{"json": {"temp_c": 21}}]}},
                    {"toolResult": {"toolUseId": "t2", "content": [{"text": "(no output)"}]}},
                    {"text": "and tomorrow?"}
                ]}
            ])
        );
    }

    #[test]
    fn conversation_fails_on_a_tool_message_without_an_id() {
        let messages = [Message::new(Role::Tool).with_contents([Part::text("sunny")])];
        assert_eq!(
            conversation(&messages, Replay::Nothing)
                .unwrap_err()
                .to_string(),
            "a tool message has no id to match its call"
        );
    }

    #[test]
    fn conversation_replays_the_thinking_before_a_user_message_in_the_middle_of_a_turn() {
        let call = Part::function("c1", "f", Value::object_empty());
        let messages = [
            Message::new(Role::User).with_contents([Part::text("q1")]),
            Message::new(Role::Assistant)
                .with_signatured_thinking("a thought", "sig")
                .with_tool_calls([call]),
            Message::new(Role::Tool)
                .with_id("c1")
                .with_contents([Part::text("r1")]),
            Message::new(Role::User).with_contents([Part::text("q2")]),
        ];
        let sent = json(conversation(&messages, Replay::All).unwrap());
        assert!(
            sent[1]["content"][0]["reasoningContent"].is_object(),
            "{sent}"
        );
    }

    #[test]
    fn conversation_replays_the_thinking_of_the_turns_asked_for() {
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
        let sent = |replay| json(conversation(&messages, replay).unwrap());
        let all = serde_json::json!([
            {"role": "user", "content": [{"text": "q1"}]},
            {"role": "assistant", "content": [
                {"reasoningContent": {"reasoningText": {"text": "old thought", "signature": "sig_old"}}},
                {"text": "a1"}
            ]},
            {"role": "user", "content": [{"text": "q2"}]},
            {"role": "assistant", "content": [
                {"reasoningContent": {"reasoningText": {"text": "new thought", "signature": "sig_new"}}},
                {"text": "a2"}
            ]}
        ]);
        assert_eq!(sent(Replay::All), all);
        let mut latest = all;
        latest[1]["content"].as_array_mut().unwrap().remove(0);
        assert_eq!(sent(Replay::LatestTurn), latest);
        let nothing = sent(Replay::Nothing).to_string();
        assert!(!nothing.contains("reasoningContent"), "{nothing}");
    }

    #[test]
    fn conversation_leaves_out_the_unsigned_thinking_of_earlier_turns() {
        let thought = |text: &str| Message {
            thinking: Some(text.into()),
            ..Message::new(Role::Assistant).with_contents([Part::text("a")])
        };
        let messages = [
            Message::new(Role::User).with_contents([Part::text("q1")]),
            thought("old thought"),
            Message::new(Role::User).with_contents([Part::text("q2")]),
            thought("new thought"),
        ];
        let sent = json(conversation(&messages, Replay::All).unwrap()).to_string();
        assert!(!sent.contains("old thought"), "{sent}");
        assert!(sent.contains("new thought"), "{sent}");
    }

    /// What the prompt cache needs: a new turn sends everything the one before sent as it was.
    #[test]
    fn a_new_turn_leaves_what_was_sent_before_it_as_it_was() {
        let call = Part::function("c1", "f", Value::object_empty());
        let mut messages = vec![
            Message::new(Role::System).with_contents([Part::text("be brief")]),
            Message::new(Role::User).with_contents([Part::text("q1")]),
            Message::new(Role::Assistant)
                .with_signatured_thinking("", "sig_1")
                .with_tool_calls([call]),
            Message::new(Role::Tool)
                .with_id("c1")
                .with_contents([Part::text("r1")]),
        ];
        let claude = BedrockApiModel::new("global.anthropic.claude-sonnet-5-6", "k", "us-east-1");
        let sent = |messages: &[Message]| {
            let options = LangModelOptions::default();
            let mut body = claude.body(messages, &[], &options, Replay::All).unwrap();
            let latest = body["messages"].as_array_mut().unwrap().last_mut().unwrap();
            // The cache point moves on with the conversation.
            latest["content"].as_array_mut().unwrap().pop();
            body["messages"].as_array().unwrap().clone()
        };
        let before = sent(&messages);
        messages.extend([
            Message::new(Role::Assistant)
                .with_signatured_thinking("", "sig_2")
                .with_contents([Part::text("a1")]),
            Message::new(Role::User).with_contents([Part::text("q2")]),
        ]);
        assert_eq!(sent(&messages)[..before.len()], before);
    }

    /// A server that refuses a body that holds `refused`, and the bodies it was sent.
    async fn server(
        refused: &'static str,
    ) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = bodies.clone();
        let app = axum::Router::new().fallback(move |body: String| async move {
            let status = match body.contains(refused) {
                true => axum::http::StatusCode::BAD_REQUEST,
                false => axum::http::StatusCode::OK,
            };
            seen.lock().unwrap().push(body);
            status
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });
        (url, bodies)
    }

    #[tokio::test]
    async fn a_refused_body_is_followed_by_the_other_one_once() {
        let (url, bodies) = server("all").await;
        let (all, latest) = (serde_json::json!("all"), serde_json::json!("latest"));
        assert!(send_either(&url, "k", &all, Some(&latest)).await.is_ok());
        assert_eq!(*bodies.lock().unwrap(), [r#""all""#, r#""latest""#]);

        assert!(send_either(&url, "k", &latest, Some(&all)).await.is_ok());
        assert_eq!(bodies.lock().unwrap().len(), 3);

        for other in [None, Some(&all)] {
            let error = send_either(&url, "k", &all, other).await.unwrap_err();
            assert!(error.is::<RequestRefused>(), "{error:#}");
        }
        assert_eq!(bodies.lock().unwrap().len(), 6);
    }

    #[test]
    fn conversation_replays_signed_thinking_that_has_no_text() {
        let messages = [
            Message::new(Role::User).with_contents([Part::text("q")]),
            Message::new(Role::Assistant)
                .with_signatured_thinking("", "sig")
                .with_contents([Part::text("a")]),
        ];
        assert_eq!(
            json(conversation(&messages, Replay::All).unwrap()),
            serde_json::json!([
                {"role": "user", "content": [{"text": "q"}]},
                {"role": "assistant", "content": [
                    {"reasoningContent": {"reasoningText": {"text": "", "signature": "sig"}}},
                    {"text": "a"}
                ]}
            ])
        );
    }

    #[test]
    fn a_tool_result_that_is_no_object_goes_as_text() {
        for (value, text) in [
            (to_value!("sunny"), "sunny"),
            (to_value!([1, 2]), "[1,2]"),
            (to_value!(21), "21"),
        ] {
            assert_eq!(
                json(tool_result_block(&Part::value(value)).unwrap()),
                serde_json::json!({"text": text})
            );
        }
    }

    #[test]
    fn image_block_names_the_format_and_rejects_urls() {
        for (mime_type, format) in [("image/jpg", "jpeg"), ("image/png", "png")] {
            let image = PartImage::Embedded {
                mime_type: mime_type.into(),
                data: Bytes::from(vec![1, 2, 3]),
            };
            assert_eq!(
                json(image_block(&image).unwrap()),
                serde_json::json!({"image": {"format": format, "source": {"bytes": "AQID"}}}),
                "{mime_type}"
            );
        }

        let url = PartImage::Url {
            url: "https://example.com/a.png".into(),
        };
        assert_eq!(
            image_block(&url).unwrap_err().to_string(),
            "Bedrock takes no image URLs; embed the image: https://example.com/a.png"
        );
    }
}
