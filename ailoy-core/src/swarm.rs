//! A swarm, as data: several agents working on one job, each a member with a session of its
//! own, and the messages of the messenger they share.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What making a swarm takes: `POST /swarms/`'s body.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct SwarmCreateArgs {
    /// Its members, which stay as given: at least one.
    pub members: Vec<MemberSpec>,

    /// The first message of its messenger, in place of the default guide.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guide: Option<String>,
}

/// A member of a swarm to make.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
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

    pub members: Vec<MemberInfo>,

    /// `idle` where no member is running.
    pub state: SwarmState,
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

    pub members: Vec<Member>,

    /// The index of the last message each member has read, by its name.
    #[serde(default)]
    pub read: BTreeMap<String, u64>,

    /// Whether it was cancelled, and no member has been told of anything since.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped: bool,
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
    /// One this version does not know. A messenger refuses a message marked with one.
    #[serde(untagged)]
    Other(String),
}

/// What writing to a messenger takes: `POST /swarms/{id}/messages`'s body, and the
/// `messenger_post` tool's arguments.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct MessengerPostArgs {
    pub text: String,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<MessageTag>,
}

/// Which messages of a messenger to read: `GET /swarms/{id}/messages`'s query, and the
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
