use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{datatype::Value, message::Message};

/// What an agent carries from one turn to the next, as data: a session of an agent a server
/// keeps is one of these, kept there with it.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AgentState {
    /// What this state is known by, a UUID unless given another.
    pub id: String,

    pub history: Vec<Message>,

    /// The context's size in tokens as of the last model call, its input as the model
    /// reported it, which a [`TruncationPolicy`](super::TruncationPolicy) checks against its limit as a turn begins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_tokens: Option<u64>,

    /// The id of the sandbox the agent works in, on the virtx server where it runs; none, for an
    /// agent without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox_id: Option<String>,

    /// The messages waiting for the next turn, oldest first, which begins by adding them to the
    /// history.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queue: Vec<Message>,

    /// The files its file tools read or wrote, each by its path from the root, as it was
    /// then: a tool changes a file only as this remembers it.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub files: BTreeMap<String, SeenFile>,

    /// The version of its agent its turns run as, on a server that keeps versions: the
    /// latest as it started, or as its first turn began where it started before any was kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_version: Option<u64>,

    /// The calls in its history that wait for an answer from outside, as a server answers the
    /// session: found in the history each time, not kept.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub open_calls: Vec<OpenCall>,

    /// The subagents its turns spawned, as a server answers the session: not kept here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subagents: Vec<SubagentListOutputItem>,
}

/// A subagent of a session, as the session's state lists it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SubagentListOutputItem {
    /// What its session's calls name it by.
    pub id: String,
    /// The agent it runs as.
    pub agent: String,
    pub status: SubagentStatus,
}

/// Whether a subagent has a turn running.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SubagentStatus {
    Idle,
    Running,
}

/// A call that waits for an answer from outside the agent, which a [`Role::Tool`] message under
/// its id brings.
///
/// [`Role::Tool`]: crate::message::Role::Tool
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OpenCall {
    pub id: String,
    /// The tool it calls.
    pub name: String,
    pub arguments: Value,
}

impl Default for AgentState {
    fn default() -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            history: Vec::new(),
            context_tokens: None,
            sandbox_id: None,
            queue: Vec::new(),
            files: BTreeMap::new(),
            agent_version: None,
            open_calls: Vec::new(),
            subagents: Vec::new(),
        }
    }
}

/// A file as a session's file tools last read or wrote it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SeenFile {
    /// Its entity tag then, which a write goes only over.
    pub etag: String,

    /// The id of the call that read it, whose result holds what the model saw of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_by: Option<String>,
}

impl AgentState {
    /// A new state, with an empty history, a new id and no sandbox.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_history(mut self, history: impl IntoIterator<Item = Message>) -> Self {
        self.history = history.into_iter().collect();
        self
    }
}

/// What starting a session takes: `POST /agents/{name}/sessions/`'s body.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct SessionCreateArgs {
    /// The history the session's state starts with; empty, unless given.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<Message>,

    /// Who the session is of, whose volumes its sandbox mounts where the spec names one by
    /// `{user}`. A session of such an agent needs one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

impl SessionCreateArgs {
    /// A session that starts with an empty history.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn history(mut self, history: impl IntoIterator<Item = Message>) -> Self {
        self.history.extend(history);
        self
    }

    pub fn user(mut self, user: impl Into<String>) -> Self {
        self.user = Some(user.into());
        self
    }
}

/// What moving a session to another version of its agent takes:
/// `POST /agents/{name}/sessions/{id}/version`'s body.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SessionVersionArgs {
    /// The version its turns run as from its next.
    pub version: u64,
}

/// What an app starting a session takes: `POST /sessions/`'s body.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AppSessionCreateArgs {
    /// The agent the session is of, by the name it is kept under.
    pub agent: String,

    /// The history the session's state starts with; empty, unless given.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<Message>,
}

impl AppSessionCreateArgs {
    /// A session of the agent `agent` that starts with an empty history.
    pub fn new(agent: impl Into<String>) -> Self {
        Self {
            agent: agent.into(),
            history: Vec::new(),
        }
    }

    pub fn history(mut self, history: impl IntoIterator<Item = Message>) -> Self {
        self.history.extend(history);
        self
    }
}

/// A session of an agent, as the server lists it.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SessionListOutputItem {
    /// Its state's id.
    pub id: String,

    /// How many messages its history has.
    pub message_count: usize,
}

/// Which messages of a session's history to answer, by their positions in it, which stay
/// theirs: `GET /sessions/{id}/history`'s query.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct HistoryQuery {
    /// Those after this position; from the first, unless given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<u64>,

    /// Those before this position, the last of them: to page back from the latest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<u64>,

    /// How many at most: [`HistoryQuery::LIMIT`], unless given, and never more than
    /// [`HistoryQuery::MAX_LIMIT`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
}

impl HistoryQuery {
    pub const LIMIT: usize = 100;
    pub const MAX_LIMIT: usize = 1000;

    /// Those after the position `after`.
    pub fn after(after: u64) -> Self {
        Self {
            after: Some(after),
            ..Self::default()
        }
    }

    /// The last of them all.
    pub fn latest() -> Self {
        Self::before(u64::MAX)
    }

    /// The last of those before the position `before`.
    pub fn before(before: u64) -> Self {
        Self {
            before: Some(before),
            ..Self::default()
        }
    }

    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// The page of `history` this asks for.
    pub fn page(&self, history: &[Message]) -> HistoryPage {
        let limit = (self.limit.unwrap_or(Self::LIMIT)).clamp(1, Self::MAX_LIMIT);
        let at = |seq: u64| usize::try_from(seq).unwrap_or(usize::MAX);
        let low = self.after.map_or(0, |after| at(after).saturating_add(1));
        let high = self.before.map_or(history.len(), at).min(history.len());
        if low >= high {
            return HistoryPage::default();
        }
        let (from, to, next) = match self.before {
            Some(_) => {
                let from = high.saturating_sub(limit).max(low);
                (from, high, (from > low).then_some(from as u64))
            }
            None => {
                let to = (low + limit).min(high);
                (low, to, (to < high).then(|| to as u64 - 1))
            }
        };
        let messages = (history[from..to].iter().zip(from..))
            .map(|(message, seq)| KeptMessage {
                seq: seq as u64,
                message: message.clone(),
            })
            .collect();
        HistoryPage { messages, next }
    }
}

/// A message of a session's history, with its position there.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct KeptMessage {
    pub seq: u64,
    pub message: Message,
}

/// Messages of a session's history, as [`HistoryQuery`] asks for them, in order.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct HistoryPage {
    pub messages: Vec<KeptMessage>,

    /// Where more are, as the next query's `after`, or its `before` for one that paged back:
    /// none where no more are.
    pub next: Option<u64>,
}

#[cfg(test)]
mod history_tests {
    use super::*;

    fn seqs(page: &HistoryPage) -> Vec<u64> {
        page.messages.iter().map(|kept| kept.seq).collect()
    }

    #[test]
    fn test_pages_forward_and_back() {
        let history: Vec<_> = (0..5)
            .map(|i| {
                Message::new(crate::message::Role::User)
                    .with_contents([crate::message::Part::text(i.to_string())])
            })
            .collect();
        let page = HistoryQuery::default().limit(2).page(&history);
        assert_eq!((seqs(&page), page.next), (vec![0, 1], Some(1)));
        let page = HistoryQuery::after(1).limit(2).page(&history);
        assert_eq!((seqs(&page), page.next), (vec![2, 3], Some(3)));
        let page = HistoryQuery::after(3).limit(2).page(&history);
        assert_eq!((seqs(&page), page.next), (vec![4], None));
        let page = HistoryQuery::after(4).page(&history);
        assert_eq!((seqs(&page), page.next), (vec![], None));

        let page = HistoryQuery::before(5).limit(2).page(&history);
        assert_eq!((seqs(&page), page.next), (vec![3, 4], Some(3)));
        let page = HistoryQuery::before(1).limit(2).page(&history);
        assert_eq!((seqs(&page), page.next), (vec![0], None));
        let page = HistoryQuery {
            after: Some(0),
            before: Some(4),
            limit: Some(2),
        }
        .page(&history);
        assert_eq!((seqs(&page), page.next), (vec![2, 3], Some(2)));
        let page = HistoryQuery::latest().limit(2).page(&history);
        assert_eq!((seqs(&page), page.next), (vec![3, 4], Some(3)));
        let page = HistoryQuery::after(u64::MAX).page(&history);
        assert_eq!((seqs(&page), page.next), (vec![], None));
        let page = HistoryQuery::before(9).limit(0).page(&history);
        assert_eq!((seqs(&page), page.next), (vec![4], Some(4)));
    }
}
