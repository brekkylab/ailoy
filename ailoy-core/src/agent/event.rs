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
    /// A call began waiting for an answer from outside.
    Waiting(super::OpenCall),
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
            SessionEvent::Waiting(_) => Some("waiting"),
            SessionEvent::TurnEnded => Some("turn_ended"),
            SessionEvent::TurnFailed { .. } => Some("error"),
        }
    }

    /// The data of its event in the stream.
    pub fn data(&self) -> Value {
        match self {
            SessionEvent::TurnStarted | SessionEvent::TurnEnded => json!({}),
            SessionEvent::Output(delta) => serde_json::to_value(delta).unwrap_or_default(),
            SessionEvent::Waiting(call) => json!({"call": call}),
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
            Some("waiting") => {
                SessionEvent::Waiting(serde_json::from_value(data["call"].clone()).ok()?)
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{FinishReason, Message, MessageOutput, Part, Role};

    /// Each event is read back from the name and data it is sent as.
    #[test]
    fn test_an_event_is_read_back_from_what_it_is_sent_as() {
        let output = MessageOutput {
            message: Message::new(Role::Assistant).with_contents([Part::text("pong")]),
            finish_reason: FinishReason::Stop {},
            usage: None,
        };
        let failed = SessionEvent::TurnFailed {
            code: "cancelled".to_owned(),
            message: "the turn was cancelled".to_owned(),
        };
        let events = [
            SessionEvent::TurnStarted,
            SessionEvent::Output(output.into()),
            SessionEvent::Waiting(crate::agent::OpenCall {
                id: "c1".to_owned(),
                name: "ask_user".to_owned(),
                arguments: crate::to_value!({"question": "where?"}),
            }),
            SessionEvent::TurnEnded,
            failed,
        ];
        for event in events {
            let back = SessionEvent::of(event.name(), event.data()).unwrap();
            assert_eq!((back.name(), back.data()), (event.name(), event.data()));
        }
        assert!(SessionEvent::of(Some("other"), json!({})).is_none());
    }
}
