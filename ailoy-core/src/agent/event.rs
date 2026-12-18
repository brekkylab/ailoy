use serde_json::{Value, json};

use crate::message::MessageDeltaOutput;

/// What happens in a session, as one subscribed to it is told: over a server, an event of the
/// stream each, [`name`](Self::name)d but for a turn's output, with [`data`](Self::data).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum SessionEvent {
    /// A turn began, a request's or one the server started.
    TurnStarted,
    /// What a turn produced: the model's output as it is generated, and each tool's result and
    /// each message the turn took as it ran, whole.
    Output(MessageDeltaOutput),
    /// A turn ended on the assistant's answer.
    TurnEnded,
    /// A turn stopped short: `code` is `cancelled` or `turn_failed`.
    TurnFailed { code: String, message: String },
}

impl SessionEvent {
    /// The name of its event in the stream: none for a turn's output, as in a run's stream.
    pub fn name(&self) -> Option<&'static str> {
        match self {
            SessionEvent::TurnStarted => Some("turn_started"),
            SessionEvent::Output(_) => None,
            SessionEvent::TurnEnded => Some("turn_ended"),
            SessionEvent::TurnFailed { .. } => Some("error"),
        }
    }

    /// The data of its event in the stream.
    pub fn data(&self) -> Value {
        match self {
            SessionEvent::TurnStarted | SessionEvent::TurnEnded => json!({}),
            SessionEvent::Output(delta) => serde_json::to_value(delta).unwrap_or_default(),
            SessionEvent::TurnFailed { code, message } => {
                json!({"error": {"code": code, "message": message}})
            }
        }
    }

    /// The event of the name `name` with `data`: none for a name it has no event of.
    pub fn of(name: Option<&str>, data: Value) -> Option<SessionEvent> {
        Some(match name {
            Some("turn_started") => SessionEvent::TurnStarted,
            None | Some("message") => SessionEvent::Output(serde_json::from_value(data).ok()?),
            Some("turn_ended") => SessionEvent::TurnEnded,
            Some("error") => {
                let field = |name: &str| data.pointer(name)?.as_str().map(str::to_owned);
                SessionEvent::TurnFailed {
                    code: field("/error/code").unwrap_or_default(),
                    message: field("/error/message").unwrap_or_default(),
                }
            }
            Some(_) => return None,
        })
    }
}
