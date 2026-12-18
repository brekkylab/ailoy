//! What the members of a swarm share, as data: the messages of its messenger.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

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
