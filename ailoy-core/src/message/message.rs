use std::fmt;

use serde::{Deserialize, Serialize};

use crate::message::Part;

/// The author of a message (or streaming delta) in a chat.
#[derive(
    Clone,
    Debug,
    Serialize,
    Deserialize,
    PartialEq,
    Eq,
    strum::Display,
    strum::EnumString,
    schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum Role {
    /// System instructions and constraints provided to the assistant.
    System,
    /// Content authored by the end user.
    User,
    /// Content authored by the assistant/model.
    Assistant,
    /// Outputs produced by external tools/functions
    Tool,
}

/// A chat message from a user, model, or tool: content parts, plus optional
/// thinking (with its signature) and tool calls.
///
/// # Example
///
/// ## Rust
/// ```rust
/// # use ailoy_core::message::{Message, Part, Role};
/// let msg = Message::new(Role::User).with_contents([Part::text("hello")]);
/// assert_eq!(msg.role, Role::User);
/// assert_eq!(msg.contents.len(), 1);
/// ```
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Message {
    /// Author of the message.
    pub role: Role,

    /// Primary parts of the message (e.g., text, image, value, or function).
    pub contents: Vec<Part>,

    /// Internal “thinking” text used by some models before producing final output.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,

    /// Tool-call parts emitted alongside the main contents.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Part>>,

    /// Optional identifier for function calling.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,

    /// Optional signature for the `thinking` field.
    ///
    /// This is only applicable to certain LLM APIs that require a signature as part of the `thinking` payload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
}

/// A user message with `text` as its one part.
impl From<String> for Message {
    fn from(text: String) -> Self {
        Self::new(Role::User).with_contents([Part::text(text)])
    }
}

/// A user message with `text` as its one part.
impl From<&str> for Message {
    fn from(text: &str) -> Self {
        Self::from(text.to_owned())
    }
}

impl Message {
    pub fn new(role: Role) -> Self {
        Self {
            role,
            contents: Vec::new(),
            id: None,
            thinking: None,
            tool_calls: None,
            signature: None,
        }
    }

    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn with_thinking(mut self, thinking: impl Into<String>) -> Self {
        self.thinking = Some(thinking.into());
        self
    }

    pub fn with_signatured_thinking(
        mut self,
        thinking: impl Into<String>,
        signature: impl Into<String>,
    ) -> Self {
        self.thinking = Some(thinking.into());
        self.signature = Some(signature.into());
        self
    }

    pub fn with_contents(mut self, contents: impl IntoIterator<Item = impl Into<Part>>) -> Self {
        self.contents = contents.into_iter().map(|v| v.into()).collect();
        self
    }

    /// Whether it is the assistant's and calls no tool, which is what ends a turn.
    pub fn ends_turn(&self) -> bool {
        let calls = self.tool_calls.as_ref();
        self.role == Role::Assistant && calls.is_none_or(|calls| calls.is_empty())
    }

    pub fn with_tool_calls(
        mut self,
        tool_calls: impl IntoIterator<Item = impl Into<Part>>,
    ) -> Self {
        self.tool_calls = Some(tool_calls.into_iter().map(|v| v.into()).collect());
        self
    }
}

impl fmt::Display for Message {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = serde_json::to_string(self).map_err(|_| fmt::Error)?;
        write!(f, "Message {}", s)
    }
}

/// Explains why a language model's streamed generation finished.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FinishReason {
    /// The model stopped naturally (e.g., EOS token or stop sequence).
    Stop {},

    /// Hit the maximum token/length limit.
    Length {},

    /// Stopped because a tool call was produced, waiting for it's execution.
    ToolCall {},

    /// Content was refused/filtered; string provides reason.
    Refusal { reason: String },
}

impl Default for FinishReason {
    fn default() -> Self {
        Self::Stop {}
    }
}

impl fmt::Display for FinishReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = serde_json::to_string(self).map_err(|_| fmt::Error)?;
        write!(f, "FinishReason {}", s)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TokenUsage {
    /// Every token of input the call processed, cached or not.
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// The part of `input_tokens` written to a prompt cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u64>,
    /// The part of `input_tokens` read from a prompt cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read_input_tokens: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MessageOutput {
    pub message: Message,

    pub finish_reason: FinishReason,

    /// Token usage reported by the language model for this response.
    /// Only populated for top-level LM calls; tool results leave this as `None`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
}

impl fmt::Display for MessageOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = serde_json::to_string(self).map_err(|_| fmt::Error)?;
        write!(f, "MessageOutput {}", s)
    }
}

/// Where the latest turn begins in `messages`: after the last message of the assistant's that
/// calls no tool and has a message after it, which is what ends a turn before the latest, or
/// at the first message with none. A user message is no boundary, since one may come in the
/// middle of a turn.
pub fn turn_start(messages: &[Message]) -> usize {
    let before = &messages[..messages.len().saturating_sub(1)];
    (before.iter().rposition(Message::ends_turn)).map_or(0, |at| at + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::Part;

    fn roundtrip_message(json: serde_json::Value) -> Message {
        let msg: Message = serde_json::from_value(json.clone()).expect("parse message");
        let back = serde_json::to_value(&msg).expect("serialize message");
        assert_eq!(back, json);
        msg
    }

    /// User message example from docs/content/guides/message-format.mdx.
    #[test]
    fn guide_user_message_roundtrip() {
        let json = serde_json::json!({
            "role": "user",
            "contents": [
                { "type": "text", "text": "Can you explain how photosynthesis works?" }
            ]
        });
        let msg = roundtrip_message(json);
        assert_eq!(msg.role, Role::User);
    }

    /// Assistant message with tool_calls from docs/content/guides/message-format.mdx.
    #[test]
    fn guide_assistant_tool_call_roundtrip() {
        let json = serde_json::json!({
            "role": "assistant",
            "contents": [{ "type": "text", "text": "Let me check the weather." }],
            "tool_calls": [
                {
                    "type": "function",
                    "id": "call_01HZX2",
                    "function": { "name": "get_weather", "arguments": { "city": "Seoul" } }
                }
            ]
        });
        let msg = roundtrip_message(json);
        assert_eq!(msg.role, Role::Assistant);
        let calls = msg.tool_calls.as_ref().expect("tool_calls");
        let (id, name, args) = calls[0].as_function().expect("function part");
        assert_eq!(id, "call_01HZX2");
        assert_eq!(name, "get_weather");
        let city = args
            .as_object()
            .and_then(|o| o.get("city"))
            .and_then(|v| v.as_str());
        assert_eq!(city, Some("Seoul"));
    }

    /// `thinking` and `signature` fields from docs/content/guides/message-format.mdx.
    #[test]
    fn thinking_and_signature_roundtrip() {
        let json = serde_json::json!({
            "role": "assistant",
            "contents": [{ "type": "text", "text": "The answer is 42." }],
            "thinking": "Worked through the problem step by step.",
            "signature": "sig_from_provider"
        });
        let msg = roundtrip_message(json);
        assert_eq!(msg.role, Role::Assistant);
        assert_eq!(
            msg.thinking.as_deref(),
            Some("Worked through the problem step by step.")
        );
        assert_eq!(msg.signature.as_deref(), Some("sig_from_provider"));
    }

    /// Tool result message from docs/content/guides/message-format.mdx.
    #[test]
    fn guide_tool_message_roundtrip() {
        let json = serde_json::json!({
            "role": "tool",
            "id": "call_01HZX2",
            "contents": [{ "type": "value", "value": 12.3 }]
        });
        let msg = roundtrip_message(json);
        assert_eq!(msg.role, Role::Tool);
        assert_eq!(msg.id.as_deref(), Some("call_01HZX2"));
    }

    #[test]
    fn image_url_part_roundtrip() {
        let json = serde_json::json!({
            "type": "image",
            "image": { "type": "url", "url": "https://example.com/a.png" }
        });
        let part: Part = serde_json::from_value(json.clone()).expect("parse image part");
        let expected = Part::image_url("https://example.com/a.png".into()).expect("image_url");
        assert_eq!(part, expected);
        let back = serde_json::to_value(&part).expect("serialize part");
        assert_eq!(back, json);
    }

    #[test]
    fn embedded_image_part_keys() {
        let part = Part::image_embedded("image/png", vec![1, 2, 3].into()).unwrap();
        let value = serde_json::to_value(&part).expect("serialize part");
        assert_eq!(value.get("type").and_then(|v| v.as_str()), Some("image"));
        let image = value.get("image").expect("image object");
        assert_eq!(image.get("type").and_then(|v| v.as_str()), Some("embedded"));
        assert_eq!(
            image.get("mime_type").and_then(|v| v.as_str()),
            Some("image/png")
        );
        assert!(image.get("data").is_some());
        let back: Part = serde_json::from_value(value).expect("parse part");
        assert_eq!(back, part);
    }

    #[test]
    fn invalid_role_fails_to_parse() {
        let json = serde_json::json!({
            "role": "robot",
            "contents": [{ "type": "text", "text": "hello" }]
        });
        assert!(serde_json::from_value::<Message>(json).is_err());
    }

    #[test]
    fn part_without_type_fails_to_parse() {
        let json = serde_json::json!({ "text": "hello" });
        assert!(serde_json::from_value::<Part>(json).is_err());
    }

    /// A turn runs from after the answer that ended the one before to its own answer, whatever
    /// user messages come in between.
    #[test]
    fn test_a_turn_begins_after_the_answer_before_it() {
        let user = || Message::new(Role::User).with_contents([Part::text("u")]);
        let answer = || Message::new(Role::Assistant).with_contents([Part::text("a")]);
        let call = || {
            Message::new(Role::Assistant).with_tool_calls([Part::function(
                "c",
                "f",
                crate::datatype::Value::null(),
            )])
        };
        let result = || Message::new(Role::Tool).with_id("c");
        assert_eq!(turn_start(&[]), 0);
        assert_eq!(turn_start(&[user()]), 0);
        assert_eq!(turn_start(&[user(), answer()]), 0);
        assert_eq!(turn_start(&[user(), answer(), user()]), 2);
        // A user message in the middle of a turn, and after one cut short.
        let turn = [user(), answer(), user(), call(), result(), user(), call()];
        assert_eq!(turn_start(&turn), 2);
        assert_eq!(
            turn_start(&[turn.to_vec(), vec![result(), answer()]].concat()),
            2
        );
    }
}
