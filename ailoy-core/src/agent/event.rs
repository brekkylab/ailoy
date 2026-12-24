use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::message::{Message, MessageDeltaOutput};

/// What happens in a session, as one subscribed to it is told: over a server, an event of the
/// stream each, [`name`](Self::name)d but for a turn's output, with [`data`](Self::data).
///
/// A message sent to a session is known by the request id it is sent with: the turn that
/// takes it names it, as it begins or as it takes the message while it runs.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum SessionEvent {
    /// The session as one subscribes, sent first: whether a turn runs, and the message its
    /// model is producing, as far as it is.
    Snapshot {
        running: bool,
        partial: Option<MessageDeltaOutput>,
    },
    /// A turn began, a request's or one the server started, on the messages of `requests`.
    TurnStarted { requests: Vec<String> },
    /// The turn running took the messages of `requests`, sent while it ran.
    Took { requests: Vec<String> },
    /// The history keeps `message` for good at `seq`, its position there, which stays its own.
    Kept { seq: u64, message: Message },
    /// What a turn produced: the model's output as it is generated, and each tool's result and
    /// each message the turn took as it ran, whole.
    Output(MessageDeltaOutput),
    /// A call began waiting for an answer from outside.
    Waiting(super::OpenCall),
    /// A turn ended on the assistant's answer.
    TurnEnded,
    /// A turn stopped short, or one could not begin: `code` is `cancelled` or `turn_failed`.
    /// `requests` are those of the messages it took or would have begun on; `waiting`, those
    /// of the messages left in the queue, which no turn takes until another message comes.
    TurnFailed {
        code: String,
        message: String,
        requests: Vec<String>,
        waiting: Vec<String>,
    },
    /// What happens in the session's subagent `id`.
    Subagent {
        id: String,
        event: Box<SessionEvent>,
    },
}

/// What a server answers a message sent to a session with, at once: the request id the
/// turn that takes it names, or none for an answer its call took where it waited.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Accepted {
    pub request: Option<String>,
}

impl SessionEvent {
    /// The name of its event in the stream: none for a turn's output, as in a run's stream.
    pub fn name(&self) -> Option<&'static str> {
        match self {
            SessionEvent::Snapshot { .. } => Some("snapshot"),
            SessionEvent::TurnStarted { .. } => Some("turn_started"),
            SessionEvent::Took { .. } => Some("took"),
            SessionEvent::Kept { .. } => Some("kept"),
            SessionEvent::Output(_) => None,
            SessionEvent::Waiting(_) => Some("waiting"),
            SessionEvent::TurnEnded => Some("turn_ended"),
            SessionEvent::TurnFailed { .. } => Some("error"),
            SessionEvent::Subagent { .. } => Some("subagent"),
        }
    }

    /// The data of its event in the stream.
    pub fn data(&self) -> Value {
        match self {
            SessionEvent::Snapshot { running, partial } => {
                json!({"running": running, "partial": partial})
            }
            SessionEvent::Kept { seq, message } => json!({"seq": seq, "message": message}),
            SessionEvent::TurnStarted { requests } | SessionEvent::Took { requests } => {
                json!({"requests": requests})
            }
            SessionEvent::TurnEnded => json!({}),
            SessionEvent::Output(delta) => serde_json::to_value(delta).unwrap_or_default(),
            SessionEvent::Waiting(call) => json!({"call": call}),
            SessionEvent::TurnFailed {
                code,
                message,
                requests,
                waiting,
            } => json!({
                "error": {"code": code, "message": message},
                "requests": requests,
                "waiting": waiting,
            }),
            SessionEvent::Subagent { id, event } => {
                json!({"subagent": id, "event": event.name(), "data": event.data()})
            }
        }
    }

    /// The event of the name `name` with `data`: none for a name it has no event of.
    pub fn of(name: Option<&str>, data: Value) -> Option<SessionEvent> {
        let requests = |field: &str| -> Vec<String> {
            serde_json::from_value(data[field].clone()).unwrap_or_default()
        };
        Some(match name {
            Some("snapshot") => SessionEvent::Snapshot {
                running: data["running"].as_bool().unwrap_or_default(),
                partial: serde_json::from_value(data["partial"].clone()).ok(),
            },
            Some("kept") => SessionEvent::Kept {
                seq: data["seq"].as_u64()?,
                message: serde_json::from_value(data["message"].clone()).ok()?,
            },
            Some("turn_started") => SessionEvent::TurnStarted {
                requests: requests("requests"),
            },
            Some("took") => SessionEvent::Took {
                requests: requests("requests"),
            },
            None | Some("message") => SessionEvent::Output(serde_json::from_value(data).ok()?),
            Some("waiting") => {
                SessionEvent::Waiting(serde_json::from_value(data["call"].clone()).ok()?)
            }
            Some("turn_ended") => SessionEvent::TurnEnded,
            Some("subagent") => SessionEvent::Subagent {
                id: data["subagent"].as_str()?.to_owned(),
                event: Box::new(SessionEvent::of(
                    data["event"].as_str(),
                    data["data"].clone(),
                )?),
            },
            Some("error") => {
                let field = |name: &str| data.pointer(name)?.as_str().map(str::to_owned);
                SessionEvent::TurnFailed {
                    code: field("/error/code").unwrap_or_default(),
                    message: field("/error/message").unwrap_or_default(),
                    requests: requests("requests"),
                    waiting: requests("waiting"),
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
            requests: vec!["r1".to_owned()],
            waiting: vec!["r2".to_owned()],
        };
        let events = [
            SessionEvent::Snapshot {
                running: true,
                partial: None,
            },
            SessionEvent::Kept {
                seq: 4,
                message: Message::new(Role::User).with_contents([Part::text("ping")]),
            },
            SessionEvent::TurnStarted {
                requests: vec!["r1".to_owned()],
            },
            SessionEvent::Took {
                requests: vec!["r2".to_owned()],
            },
            SessionEvent::Output(output.into()),
            SessionEvent::Waiting(crate::agent::OpenCall {
                id: "c1".to_owned(),
                name: "ask_user".to_owned(),
                arguments: crate::to_value!({"question": "where?"}),
            }),
            SessionEvent::TurnEnded,
            failed,
            SessionEvent::Subagent {
                id: "a1".to_owned(),
                event: Box::new(SessionEvent::TurnEnded),
            },
        ];
        for event in events {
            let back = SessionEvent::of(event.name(), event.data()).unwrap();
            assert_eq!((back.name(), back.data()), (event.name(), event.data()));
        }
        assert!(SessionEvent::of(Some("other"), json!({})).is_none());
    }
}
