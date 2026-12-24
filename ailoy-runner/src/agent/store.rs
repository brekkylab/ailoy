use std::sync::Mutex;

use futures::future::{BoxFuture, FutureExt as _};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use ailoy_core::{
    agent::{AgentPutArgs, AgentState},
    message::Message,
    tool::MCPServerPutArgs,
    webhook::WebhookPutArgs,
};

/// A session as it is kept: its state, and who it is of.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionRecord {
    pub state: AgentState,

    /// The user the session is of, who alone reaches it as an app's user; none for one the
    /// code managing the server started without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,

    /// The session whose subagent this is: such a session is listed with none of its agent's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<Parent>,
}

/// The session a subagent is of.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Parent {
    /// The agent the session is of.
    pub agent: String,
    /// The session's id.
    pub id: String,
}

impl SessionRecord {
    /// A session working from `state`, of `user`.
    pub fn new(state: AgentState, user: Option<String>) -> Self {
        SessionRecord {
            state,
            user,
            parent: None,
        }
    }
}

/// Where a project on a server keeps the agents put to it, by name,
/// each one's sessions, by id, the MCP servers it is given the tools of, by name, and the key
/// its models of each org are called with, by the org: in memory ([`MemoryStore`]), in files, or in a database, as
/// the server chooses. An `Err` is the store's own failure, not a refusal: what is not there is
/// `None`, or `false`.
pub trait AgentStore: Send + Sync {
    /// Keep the agent `args` describes under `name` as its next version, answered: 1 for a
    /// new name, one more than its latest otherwise. Its sessions and earlier versions stay.
    fn put_agent<'a>(&'a self, name: &'a str, args: &'a AgentPutArgs)
    -> BoxFuture<'a, Result<u64>>;

    /// The agent kept under `name`, as its latest version is.
    fn get_agent<'a>(&'a self, name: &'a str) -> BoxFuture<'a, Result<Option<AgentPutArgs>>>;

    /// The number of every version kept of the agent `name`, oldest first: `None` where there is
    /// no such agent.
    fn list_agent_versions<'a>(&'a self, name: &'a str) -> BoxFuture<'a, Result<Option<Vec<u64>>>>;

    /// The version `version` of the agent `name`.
    fn get_agent_version<'a>(
        &'a self,
        name: &'a str,
        version: u64,
    ) -> BoxFuture<'a, Result<Option<AgentPutArgs>>>;

    /// Every agent kept, in the order each name was first put.
    fn list_agents(&self) -> BoxFuture<'_, Result<Vec<(String, AgentPutArgs)>>>;

    /// Keep the agent `name` no longer, nor its versions and sessions, which are answered, for their
    /// sandboxes to be removed.
    fn remove_agent<'a>(&'a self, name: &'a str) -> BoxFuture<'a, Result<Vec<SessionRecord>>>;

    /// Keep `session` as a new session of the agent `agent`: `false`, keeping nothing, where
    /// there is no such agent.
    fn create_session<'a>(
        &'a self,
        agent: &'a str,
        session: &'a SessionRecord,
    ) -> BoxFuture<'a, Result<bool>>;

    /// Keep `session` in place of the session of its id of the agent `agent`, but for its
    /// queue, which stays as it is kept: `false`, keeping nothing, where there is no such
    /// session, as one removed while its turn ran.
    fn update_session<'a>(
        &'a self,
        agent: &'a str,
        session: &'a SessionRecord,
    ) -> BoxFuture<'a, Result<bool>>;

    /// Add `message` to the end of the queue of the session `id` of the agent `agent`: `false`
    /// where there is no such session.
    fn enqueue_message<'a>(
        &'a self,
        agent: &'a str,
        id: &'a str,
        message: &'a Message,
    ) -> BoxFuture<'a, Result<bool>>;

    /// Drop the `count` oldest messages of the queue of the session `id` of the agent `agent`:
    /// `false` where there is no such session.
    fn dequeue_messages<'a>(
        &'a self,
        agent: &'a str,
        id: &'a str,
        count: usize,
    ) -> BoxFuture<'a, Result<bool>>;

    /// The session `id` of the agent `agent`.
    fn get_session<'a>(
        &'a self,
        agent: &'a str,
        id: &'a str,
    ) -> BoxFuture<'a, Result<Option<SessionRecord>>>;

    /// Every session of the agent `agent`, in the order each was started: `None` where there
    /// is no such agent.
    fn list_sessions<'a>(
        &'a self,
        agent: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<SessionRecord>>>>;

    /// Keep the session `id` of the agent `agent` no longer, answering it, for its sandbox to
    /// be removed.
    fn remove_session<'a>(
        &'a self,
        agent: &'a str,
        id: &'a str,
    ) -> BoxFuture<'a, Result<Option<SessionRecord>>>;

    /// The session `id`, of whichever agent, with the name of its agent.
    fn find_session<'a>(
        &'a self,
        id: &'a str,
    ) -> BoxFuture<'a, Result<Option<(String, SessionRecord)>>>;

    /// Keep the MCP server `args` describes under `name`, in place of one already there.
    fn put_mcp_server<'a>(
        &'a self,
        name: &'a str,
        args: &'a MCPServerPutArgs,
    ) -> BoxFuture<'a, Result<()>>;

    /// Every MCP server kept, by name, in the order each name was first put.
    fn list_mcp_servers(&self) -> BoxFuture<'_, Result<Vec<(String, MCPServerPutArgs)>>>;

    /// Keep the MCP server `name` no longer: `false` where none is kept under it.
    fn remove_mcp_server<'a>(&'a self, name: &'a str) -> BoxFuture<'a, Result<bool>>;

    /// Keep `key` as the one the models of `org` are called with, in place of one there.
    fn put_model_key<'a>(&'a self, org: &'a str, key: &'a str) -> BoxFuture<'a, Result<()>>;

    /// Every model key kept, by its org.
    fn list_model_keys(&self) -> BoxFuture<'_, Result<Vec<(String, String)>>>;

    /// Keep the model key of `org` no longer: `false` where none is kept for it.
    fn remove_model_key<'a>(&'a self, org: &'a str) -> BoxFuture<'a, Result<bool>>;

    /// Keep the webhook `args` describes under `name`, in place of one already there.
    fn put_webhook<'a>(
        &'a self,
        name: &'a str,
        args: &'a WebhookPutArgs,
    ) -> BoxFuture<'a, Result<()>>;

    /// Every webhook kept, by name.
    fn list_webhooks(&self) -> BoxFuture<'_, Result<Vec<(String, WebhookPutArgs)>>>;

    /// Keep the webhook `name` no longer: `false` where none is kept under it.
    fn remove_webhook<'a>(&'a self, name: &'a str) -> BoxFuture<'a, Result<bool>>;
}

type Result<T> = anyhow::Result<T>;

/// Agents, sessions, MCP servers and model keys kept in memory, gone with the process.
#[derive(Default)]
pub struct MemoryStore {
    agents: Mutex<IndexMap<String, Kept>>,
    mcp_servers: Mutex<IndexMap<String, MCPServerPutArgs>>,
    model_keys: Mutex<IndexMap<String, String>>,
    webhooks: Mutex<IndexMap<String, WebhookPutArgs>>,
}

/// An agent kept in memory: its versions, version `n` at `n - 1`, and its sessions by id.
struct Kept {
    versions: Vec<AgentPutArgs>,
    sessions: IndexMap<String, SessionRecord>,
}

impl Kept {
    fn latest(&self) -> &AgentPutArgs {
        self.versions
            .last()
            .expect("an agent has a version once put")
    }
}

impl MemoryStore {
    /// Answer `f` of the agents, as a future that is ready.
    fn with<'a, T: Send + 'a>(
        &'a self,
        f: impl FnOnce(&mut IndexMap<String, Kept>) -> T,
    ) -> BoxFuture<'a, Result<T>> {
        let answer = f(&mut self.agents.lock().unwrap());
        futures::future::ready(Ok(answer)).boxed()
    }
}

impl AgentStore for MemoryStore {
    fn put_agent<'a>(
        &'a self,
        name: &'a str,
        args: &'a AgentPutArgs,
    ) -> BoxFuture<'a, Result<u64>> {
        self.with(|agents| {
            let kept = agents.entry(name.to_owned()).or_insert_with(|| Kept {
                versions: Vec::new(),
                sessions: IndexMap::new(),
            });
            kept.versions.push(args.clone());
            kept.versions.len() as u64
        })
    }

    fn get_agent<'a>(&'a self, name: &'a str) -> BoxFuture<'a, Result<Option<AgentPutArgs>>> {
        self.with(|agents| agents.get(name).map(|kept| kept.latest().clone()))
    }

    fn list_agent_versions<'a>(&'a self, name: &'a str) -> BoxFuture<'a, Result<Option<Vec<u64>>>> {
        self.with(|agents| Some((1..=agents.get(name)?.versions.len() as u64).collect()))
    }

    fn get_agent_version<'a>(
        &'a self,
        name: &'a str,
        version: u64,
    ) -> BoxFuture<'a, Result<Option<AgentPutArgs>>> {
        self.with(|agents| {
            let at = usize::try_from(version.checked_sub(1)?).ok()?;
            agents.get(name)?.versions.get(at).cloned()
        })
    }

    fn list_agents(&self) -> BoxFuture<'_, Result<Vec<(String, AgentPutArgs)>>> {
        self.with(|agents| {
            (agents.iter())
                .map(|(name, kept)| (name.clone(), kept.latest().clone()))
                .collect()
        })
    }

    fn remove_agent<'a>(&'a self, name: &'a str) -> BoxFuture<'a, Result<Vec<SessionRecord>>> {
        self.with(|agents| match agents.shift_remove(name) {
            Some(kept) => kept.sessions.into_values().collect(),
            None => Vec::new(),
        })
    }

    fn create_session<'a>(
        &'a self,
        agent: &'a str,
        session: &'a SessionRecord,
    ) -> BoxFuture<'a, Result<bool>> {
        self.with(|agents| match agents.get_mut(agent) {
            Some(kept) => {
                kept.sessions
                    .insert(session.state.id.clone(), session.clone());
                true
            }
            None => false,
        })
    }

    fn update_session<'a>(
        &'a self,
        agent: &'a str,
        session: &'a SessionRecord,
    ) -> BoxFuture<'a, Result<bool>> {
        self.with(|agents| {
            let kept =
                (agents.get_mut(agent)).and_then(|kept| kept.sessions.get_mut(&session.state.id));
            match kept {
                Some(kept) => {
                    let queue = std::mem::take(&mut kept.state.queue);
                    *kept = session.clone();
                    kept.state.queue = queue;
                    true
                }
                None => false,
            }
        })
    }

    fn enqueue_message<'a>(
        &'a self,
        agent: &'a str,
        id: &'a str,
        message: &'a Message,
    ) -> BoxFuture<'a, Result<bool>> {
        self.with(|agents| {
            let kept = agents
                .get_mut(agent)
                .and_then(|kept| kept.sessions.get_mut(id));
            kept.map(|kept| kept.state.queue.push(message.clone()))
                .is_some()
        })
    }

    fn dequeue_messages<'a>(
        &'a self,
        agent: &'a str,
        id: &'a str,
        count: usize,
    ) -> BoxFuture<'a, Result<bool>> {
        self.with(|agents| {
            let kept = agents
                .get_mut(agent)
                .and_then(|kept| kept.sessions.get_mut(id));
            kept.map(|kept| drop(kept.state.queue.drain(..count.min(kept.state.queue.len()))))
                .is_some()
        })
    }

    fn get_session<'a>(
        &'a self,
        agent: &'a str,
        id: &'a str,
    ) -> BoxFuture<'a, Result<Option<SessionRecord>>> {
        self.with(|agents| agents.get(agent)?.sessions.get(id).cloned())
    }

    fn list_sessions<'a>(
        &'a self,
        agent: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<SessionRecord>>>> {
        self.with(|agents| Some(agents.get(agent)?.sessions.values().cloned().collect()))
    }

    fn remove_session<'a>(
        &'a self,
        agent: &'a str,
        id: &'a str,
    ) -> BoxFuture<'a, Result<Option<SessionRecord>>> {
        self.with(|agents| agents.get_mut(agent)?.sessions.shift_remove(id))
    }

    fn find_session<'a>(
        &'a self,
        id: &'a str,
    ) -> BoxFuture<'a, Result<Option<(String, SessionRecord)>>> {
        self.with(|agents| {
            agents.iter().find_map(|(name, kept)| {
                let session = kept.sessions.get(id)?;
                Some((name.clone(), session.clone()))
            })
        })
    }

    fn put_mcp_server<'a>(
        &'a self,
        name: &'a str,
        args: &'a MCPServerPutArgs,
    ) -> BoxFuture<'a, Result<()>> {
        let mut servers = self.mcp_servers.lock().unwrap();
        servers.insert(name.to_owned(), args.clone());
        futures::future::ready(Ok(())).boxed()
    }

    fn list_mcp_servers(&self) -> BoxFuture<'_, Result<Vec<(String, MCPServerPutArgs)>>> {
        let servers = self.mcp_servers.lock().unwrap();
        let listed = servers
            .iter()
            .map(|(name, args)| (name.clone(), args.clone()));
        futures::future::ready(Ok(listed.collect())).boxed()
    }

    fn remove_mcp_server<'a>(&'a self, name: &'a str) -> BoxFuture<'a, Result<bool>> {
        let removed = self.mcp_servers.lock().unwrap().shift_remove(name);
        futures::future::ready(Ok(removed.is_some())).boxed()
    }

    fn put_model_key<'a>(&'a self, org: &'a str, key: &'a str) -> BoxFuture<'a, Result<()>> {
        let mut keys = self.model_keys.lock().unwrap();
        keys.insert(org.to_owned(), key.to_owned());
        futures::future::ready(Ok(())).boxed()
    }

    fn list_model_keys(&self) -> BoxFuture<'_, Result<Vec<(String, String)>>> {
        let keys = self.model_keys.lock().unwrap();
        let listed = keys.iter().map(|(org, key)| (org.clone(), key.clone()));
        futures::future::ready(Ok(listed.collect())).boxed()
    }

    fn remove_model_key<'a>(&'a self, org: &'a str) -> BoxFuture<'a, Result<bool>> {
        let removed = self.model_keys.lock().unwrap().shift_remove(org);
        futures::future::ready(Ok(removed.is_some())).boxed()
    }

    fn put_webhook<'a>(
        &'a self,
        name: &'a str,
        args: &'a WebhookPutArgs,
    ) -> BoxFuture<'a, Result<()>> {
        let mut webhooks = self.webhooks.lock().unwrap();
        webhooks.insert(name.to_owned(), args.clone());
        futures::future::ready(Ok(())).boxed()
    }

    fn list_webhooks(&self) -> BoxFuture<'_, Result<Vec<(String, WebhookPutArgs)>>> {
        let webhooks = self.webhooks.lock().unwrap();
        let listed = webhooks
            .iter()
            .map(|(name, args)| (name.clone(), args.clone()));
        futures::future::ready(Ok(listed.collect())).boxed()
    }

    fn remove_webhook<'a>(&'a self, name: &'a str) -> BoxFuture<'a, Result<bool>> {
        let removed = self.webhooks.lock().unwrap().shift_remove(name);
        futures::future::ready(Ok(removed.is_some())).boxed()
    }
}
