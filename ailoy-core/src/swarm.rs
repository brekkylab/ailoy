//! A swarm, as data: several agents working on one job, each a member with a session of its
//! own, and the messages of the messenger they share.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::agent::SessionEvent;

/// What a swarm is made of: `PUT /swarms/{name}`'s body, kept to make swarms of by name.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SwarmSpec {
    /// Its members, which stay as given: at least one.
    pub members: Vec<MemberSpec>,

    /// The first message of its messenger, in place of the default guide.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guide: Option<String>,

    /// The tags a message may carry, beyond `guide`, which the app alone puts on: `note` and
    /// `result`, unless given. `{tags}` in the guide is them, one a line with what each means.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<TagSpec>>,
}

/// A swarm's spec a project keeps, as the server answers it.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SwarmSpecListOutputItem {
    /// The name it is kept under, and swarms are made of it by.
    pub name: String,

    pub spec: SwarmSpec,
}

/// A tag the messages of a swarm may carry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TagSpec {
    /// What it is written as: letters, digits, `-` and `_`, and neither `guide` nor `task`.
    pub name: String,

    /// What a message it is on is, for the guide to tell the members.
    #[serde(default)]
    pub means: String,
}

impl TagSpec {
    pub fn new(name: impl Into<String>, means: impl Into<String>) -> Self {
        TagSpec {
            name: name.into(),
            means: means.into(),
        }
    }

    /// `note` and `result`, which a swarm's messages carry unless it is given others.
    pub fn defaults() -> Vec<TagSpec> {
        vec![
            TagSpec::new(
                "note",
                "what you found, or an approach that failed and why, so that nobody walks the \
                 same dead end twice",
            ),
            TagSpec::new("result", "the overall result, once the work is done"),
        ]
    }
}

/// A member of a swarm to make.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MemberSpec {
    /// What the member writes and is named by in the swarm, as `@name`: letters, digits, `-`
    /// and `_`, and neither `all` nor `app`.
    pub name: String,

    /// The agent it runs as, by the name it is kept under.
    pub agent: String,
}

impl MemberSpec {
    /// The member `name`, running as the agent `agent`.
    pub fn new(name: impl Into<String>, agent: impl Into<String>) -> Self {
        MemberSpec {
            name: name.into(),
            agent: agent.into(),
        }
    }
}

/// A swarm, as the server answers it.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SwarmInfo {
    pub id: String,

    /// The name of the spec it is made of.
    pub spec: String,

    pub members: Vec<MemberInfo>,

    /// `idle` where no member is running.
    pub state: SwarmState,

    /// The tags its messages may carry, beyond `guide`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<TagSpec>,
}

/// A member of a swarm, and the session it runs in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Member {
    pub name: String,

    /// The agent it runs as.
    pub agent: String,

    /// The id of its session.
    pub session: String,
}

/// A swarm as it is kept: all of it but the messages of its messenger, which are kept one by
/// one as they are written.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SwarmRecord {
    pub id: String,

    /// The name of the spec it is made of.
    #[serde(default)]
    pub spec: String,

    pub members: Vec<Member>,

    /// The index of the last message each member has read, by its name.
    #[serde(default)]
    pub read: BTreeMap<String, u64>,

    /// Whether it was cancelled, and no member has been told of anything since.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped: bool,

    /// The tags its messages may carry, beyond `guide`.
    #[serde(default = "TagSpec::defaults")]
    pub tags: Vec<TagSpec>,
}

/// A member of a swarm, as the server answers it.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct MemberInfo {
    pub name: String,

    pub agent: String,

    /// The id of its session, of its agent.
    pub session: String,

    pub state: SwarmState,

    /// Why its turns failed, if it gave up on them and has ended none since.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Whether anything goes on with no further input.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SwarmState {
    /// A turn runs, or a message waits in a queue.
    Running,
    /// Nothing happens until the next input: not that the work is finished.
    Idle,
    /// One this version does not know.
    #[serde(untagged)]
    Other(String),
}

/// One message of a swarm's messenger. Whom it is for is in its text, as `@name`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SwarmMessage {
    /// Its place in the messenger, from 1, which names it: `#17` in a text.
    pub index: u64,

    /// When it was written, as RFC 3339 in UTC.
    pub time: String,

    /// Who wrote it: a member's name, or `app`.
    pub from: String,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<MessageTag>,

    pub text: String,
}

/// What a message of a messenger is marked as.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MessageTag {
    /// What every member follows, the newest one: the app's to write.
    Guide,
    /// What a member found, or an approach that failed and why.
    Note,
    /// The overall result, once every task has ended.
    Result,
    /// A change to a task, written by the task list alone.
    Task,
    /// One a swarm is made with, or one this version does not know. A messenger refuses a
    /// message marked with one its swarm was not made with.
    #[serde(untagged)]
    Other(String),
}

impl MessageTag {
    /// The tag written `name`.
    pub fn named(name: &str) -> MessageTag {
        serde_json::from_value(serde_json::Value::String(name.to_owned()))
            .unwrap_or_else(|_| MessageTag::Other(name.to_owned()))
    }
}

/// What writing to a messenger takes: `POST /swarms/{name}/sessions/{id}/messages`'s body, and the
/// `messenger_post` tool's arguments.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct MessengerPostArgs {
    pub text: String,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<MessageTag>,
}

/// Which messages of a messenger to read: `GET /swarms/{name}/sessions/{id}/messages`'s query, and the
/// `messenger_read` tool's arguments.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct MessengerReadArgs {
    /// Read from the message after this index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<u64>,

    /// How many messages at most.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,

    /// Only the messages marked with this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<MessageTag>,
}

/// What reading a messenger answers.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct MessengerReadOutput {
    pub messages: Vec<SwarmMessage>,

    /// Whether messages asked for are left after the last of these.
    pub more: bool,
}

/// What happens in a swarm, as one subscribed to it is told: over a server, an event of the
/// stream each, [`name`](Self::name)d as its member's session's is, with [`data`](Self::data).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum SwarmEvent {
    /// `event` happened in the session of the member `member`.
    Member {
        member: String,
        event: Box<SessionEvent>,
    },
    /// No member has a turn running, nor a message waiting for one: nothing goes on until the
    /// next input. The work may or may not be done.
    Idle,
}

impl SwarmEvent {
    /// The name of its event in the stream: none for a turn's output.
    pub fn name(&self) -> Option<&'static str> {
        match self {
            SwarmEvent::Member { event, .. } => event.name(),
            SwarmEvent::Idle => Some("idle"),
        }
    }

    /// The data of its event in the stream: its member's name, and with it a turn's output as
    /// `output`, or why a turn stopped short as `error`.
    pub fn data(&self) -> serde_json::Value {
        match self {
            SwarmEvent::Member { member, event } => match &**event {
                SessionEvent::Output(_) => {
                    serde_json::json!({"member": member, "output": event.data()})
                }
                _ => {
                    let mut data = event.data();
                    data["member"] = member.as_str().into();
                    data
                }
            },
            SwarmEvent::Idle => serde_json::json!({}),
        }
    }

    /// The event of the name `name` with `data`: none for what it has no event of.
    pub fn of(name: Option<&str>, mut data: serde_json::Value) -> Option<SwarmEvent> {
        if name == Some("idle") {
            return Some(SwarmEvent::Idle);
        }
        let member = data.get("member")?.as_str()?.to_owned();
        let inner = match data.get_mut("output") {
            Some(output) => output.take(),
            None => data,
        };
        let event = Box::new(SessionEvent::of(name, inner)?);
        Some(SwarmEvent::Member { member, event })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{FinishReason, Message, MessageOutput, Part, Role};

    /// Each event is read back, with its member, from the name and data it is sent as.
    #[test]
    fn test_a_swarm_s_event_is_read_back_from_what_it_is_sent_as() {
        let output = MessageOutput {
            message: Message::new(Role::Assistant).with_contents([Part::text("pong")]),
            finish_reason: FinishReason::Stop {},
            usage: None,
        };
        let failed = SessionEvent::TurnFailed {
            code: "turn_failed".to_owned(),
            message: "no words".to_owned(),
        };
        for event in [
            SessionEvent::TurnStarted,
            SessionEvent::Output(output.into()),
            SessionEvent::TurnEnded,
            failed,
        ] {
            let member = "coder-1".to_owned();
            let event = Box::new(event);
            let sent = SwarmEvent::Member { member, event };
            assert_eq!(sent.data()["member"], "coder-1");
            let back = SwarmEvent::of(sent.name(), sent.data()).unwrap();
            assert_eq!((back.name(), back.data()), (sent.name(), sent.data()));
        }
        assert!(SwarmEvent::of(Some("turn_ended"), serde_json::json!({})).is_none());
        let idle = SwarmEvent::Idle;
        let back = SwarmEvent::of(idle.name(), idle.data());
        assert!(matches!(back, Some(SwarmEvent::Idle)));
    }
}
