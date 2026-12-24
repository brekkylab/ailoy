//! [`FileStore`]: the agents and their sessions as JSON files under one directory.
//!
//! ```text
//! <root>/agents/<name>/agent.json
//! <root>/agents/<name>/sessions/<id>.json
//! <root>/mcp-servers/<name>.json
//! <root>/model-keys/<org>.json
//! <root>/webhooks/<name>.json
//! <root>/swarms/<name>/spec.json
//! <root>/swarms/<name>/sessions/<id>/swarm.json
//! <root>/swarms/<name>/sessions/<id>/messages.jsonl
//! ```
//!
//! A swarm's spec removed leaves the swarms made of it.
//!
//! A name or an id is a path segment as it is, but for each byte other than an ASCII letter, a
//! digit, `-` or `_`, written `%XX`: none is `.` or `..`, nor holds a separator. A file is
//! written whole, to a file beside it that is then renamed over it; but a swarm's messages are
//! one JSON object a line, each added at the end.

use std::{
    io::{self, Write as _},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use ailoy_core::{
    agent::AgentPutArgs,
    message::Message,
    swarm::{SwarmMessage, SwarmRecord, SwarmSpec},
    tool::MCPServerPutArgs,
    webhook::WebhookPutArgs,
};
use ailoy_runner::agent::{AgentStore, KeptSwarm, SessionRecord};
use anyhow::Context as _;
use futures::future::{BoxFuture, FutureExt as _};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use tokio::sync::Mutex;

/// The agents and their sessions, kept as files under a directory, one writer at a time.
pub struct FileStore {
    root: PathBuf,
    /// Held by each change, so that none sees another's half done, as a session kept for an
    /// agent being removed.
    writing: Mutex<()>,
}

/// An agent as its file holds it.
#[derive(Serialize, Deserialize)]
struct AgentFile {
    name: String,
    /// When it was first put, in nanoseconds since the Unix epoch: the agents are listed so.
    created: u128,
    args: AgentPutArgs,
}

/// An MCP server as its file holds it.
#[derive(Serialize, Deserialize)]
struct MCPServerFile {
    name: String,
    /// When it was first put, as [`AgentFile::created`]: the servers are listed so.
    created: u128,
    args: MCPServerPutArgs,
}

/// A webhook as its file holds it.
#[derive(Serialize, Deserialize)]
struct WebhookFile {
    name: String,
    args: WebhookPutArgs,
}

/// A swarm's spec as its file holds it.
#[derive(Serialize, Deserialize)]
struct SwarmSpecFile {
    name: String,
    spec: SwarmSpec,
}

/// A model key as its file holds it.
#[derive(Serialize, Deserialize)]
struct ModelKeyFile {
    org: String,
    key: String,
}

/// A session as its file holds it.
#[derive(Serialize, Deserialize)]
struct SessionFile {
    /// When it was started, as [`AgentFile::created`]: an agent's sessions are listed so.
    created: u128,
    session: SessionRecord,
}

impl FileStore {
    /// The store under `root`, made as it is first written.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        FileStore {
            root: root.into(),
            writing: Mutex::new(()),
        }
    }

    /// `f` of the root, on a thread that may block, holding the writer's lock if `writes`.
    fn run<'a, T: Send + 'static>(
        &'a self,
        writes: bool,
        f: impl FnOnce(&Path) -> anyhow::Result<T> + Send + 'static,
    ) -> BoxFuture<'a, anyhow::Result<T>> {
        let root = self.root.clone();
        async move {
            let _writing = match writes {
                true => Some(self.writing.lock().await),
                false => None,
            };
            tokio::task::spawn_blocking(move || f(&root)).await?
        }
        .boxed()
    }
}

/// `segment` as a path segment, as the module's docs say.
fn encode(segment: &str) -> String {
    let mut encoded = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' => encoded.push(byte as char),
            _ => encoded.push_str(&format!("%{byte:02X}")),
        }
    }
    encoded
}

fn agent_dir(root: &Path, name: &str) -> PathBuf {
    root.join("agents").join(encode(name))
}

fn agent_path(root: &Path, name: &str) -> PathBuf {
    agent_dir(root, name).join("agent.json")
}

fn sessions_dir(root: &Path, agent: &str) -> PathBuf {
    agent_dir(root, agent).join("sessions")
}

fn session_path(root: &Path, agent: &str, id: &str) -> PathBuf {
    sessions_dir(root, agent).join(format!("{}.json", encode(id)))
}

fn mcp_server_path(root: &Path, name: &str) -> PathBuf {
    root.join("mcp-servers")
        .join(format!("{}.json", encode(name)))
}

fn model_key_path(root: &Path, org: &str) -> PathBuf {
    root.join("model-keys")
        .join(format!("{}.json", encode(org)))
}

fn webhook_path(root: &Path, name: &str) -> PathBuf {
    root.join("webhooks").join(format!("{}.json", encode(name)))
}

fn swarm_spec_dir(root: &Path, name: &str) -> PathBuf {
    root.join("swarms").join(encode(name))
}

fn swarm_spec_path(root: &Path, name: &str) -> PathBuf {
    swarm_spec_dir(root, name).join("spec.json")
}

fn swarm_dir(root: &Path, spec: &str, id: &str) -> PathBuf {
    swarm_spec_dir(root, spec).join("sessions").join(encode(id))
}

fn swarm_path(root: &Path, spec: &str, id: &str) -> PathBuf {
    swarm_dir(root, spec, id).join("swarm.json")
}

fn swarm_messages_path(root: &Path, spec: &str, id: &str) -> PathBuf {
    swarm_dir(root, spec, id).join("messages.jsonl")
}

/// The directories in `dir`; none where there is no `dir`.
fn subdirs(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", dir.display())),
    };
    let mut dirs = Vec::new();
    for entry in entries {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            dirs.push(entry.path());
        }
    }
    Ok(dirs)
}

/// Remove `dir` and the directories above it up to `root`, each where it is left empty.
fn prune(root: &Path, dir: &Path) {
    let mut dir = Some(dir);
    while let Some(at) = dir.filter(|at| *at != root && at.starts_with(root)) {
        if std::fs::remove_dir(at).is_err() {
            break;
        }
        dir = at.parent();
    }
}

/// The messages the file at `path` holds, one a line; none where there is no file. A last
/// line cut short, as by a write that did not end, is left out.
fn read_messages(path: &Path) -> anyhow::Result<Vec<SwarmMessage>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let lines: Vec<&str> = text.lines().filter(|line| !line.is_empty()).collect();
    let mut messages = Vec::with_capacity(lines.len());
    for (at, line) in lines.iter().enumerate() {
        match serde_json::from_str(line) {
            Ok(message) => messages.push(message),
            Err(_) if at + 1 == lines.len() => {}
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }
    Ok(messages)
}

fn now() -> u128 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |since| since.as_nanos())
}

/// What the file at `path` holds; `None` where there is none.
fn read<T: DeserializeOwned>(path: &Path) -> anyhow::Result<Option<T>> {
    match std::fs::read(path) {
        Ok(bytes) => {
            let value = serde_json::from_slice(&bytes);
            Ok(Some(
                value.with_context(|| format!("reading {}", path.display()))?,
            ))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

/// Write `value` to the file at `path` whole, its directory made if it is not there.
fn write(path: &Path, value: &impl Serialize) -> anyhow::Result<()> {
    let written = || -> io::Result<()> {
        let dir = path.parent().expect("a file is in a directory");
        std::fs::create_dir_all(dir)?;
        let name = path
            .file_name()
            .expect("a file has a name")
            .to_string_lossy();
        let beside = dir.join(format!(".{name}.tmp"));
        std::fs::write(&beside, serde_json::to_vec_pretty(value)?)?;
        std::fs::rename(&beside, path)
    };
    written().with_context(|| format!("writing {}", path.display()))
}

/// Remove the file at `path`: `false` where there is none.
fn remove(path: &Path) -> anyhow::Result<bool> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| format!("removing {}", path.display())),
    }
}

/// What each `.json` file in `dir` holds; none, where there is no `dir`.
fn read_all<T: DeserializeOwned>(dir: &Path) -> anyhow::Result<Vec<T>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", dir.display())),
    };
    let mut all = Vec::new();
    for entry in entries {
        let path = entry?.path();
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned());
        if name.is_some_and(|name| name.ends_with(".json") && !name.starts_with('.'))
            && let Some(value) = read(&path)?
        {
            all.push(value);
        }
    }
    Ok(all)
}

fn sessions(root: &Path, agent: &str) -> anyhow::Result<Vec<SessionRecord>> {
    let mut files: Vec<SessionFile> = read_all(&sessions_dir(root, agent))?;
    files.sort_by_key(|file| file.created);
    Ok(files.into_iter().map(|file| file.session).collect())
}

fn agents(root: &Path) -> anyhow::Result<Vec<AgentFile>> {
    let dir = root.join("agents");
    let names = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", dir.display())),
    };
    let mut agents = Vec::new();
    for entry in names {
        if let Some(agent) = read::<AgentFile>(&entry?.path().join("agent.json"))? {
            agents.push(agent);
        }
    }
    agents.sort_by_key(|agent| agent.created);
    Ok(agents)
}

impl AgentStore for FileStore {
    fn put_agent<'a>(
        &'a self,
        name: &'a str,
        args: &'a AgentPutArgs,
    ) -> BoxFuture<'a, anyhow::Result<()>> {
        let (name, args) = (name.to_owned(), args.clone());
        self.run(true, move |root| {
            let path = agent_path(root, &name);
            let created = read::<AgentFile>(&path)?.map_or_else(now, |kept| kept.created);
            write(
                &path,
                &AgentFile {
                    name,
                    created,
                    args,
                },
            )
        })
    }

    fn get_agent<'a>(
        &'a self,
        name: &'a str,
    ) -> BoxFuture<'a, anyhow::Result<Option<AgentPutArgs>>> {
        let name = name.to_owned();
        self.run(false, move |root| {
            let kept = read::<AgentFile>(&agent_path(root, &name))?;
            Ok(kept.map(|kept| kept.args))
        })
    }

    fn list_agents(&self) -> BoxFuture<'_, anyhow::Result<Vec<(String, AgentPutArgs)>>> {
        self.run(false, |root| {
            let agents = agents(root)?.into_iter();
            Ok(agents.map(|agent| (agent.name, agent.args)).collect())
        })
    }

    fn remove_agent<'a>(
        &'a self,
        name: &'a str,
    ) -> BoxFuture<'a, anyhow::Result<Vec<SessionRecord>>> {
        let name = name.to_owned();
        self.run(true, move |root| {
            let removed = sessions(root, &name)?;
            let dir = agent_dir(root, &name);
            match std::fs::remove_dir_all(&dir) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => {
                    Err(e).with_context(|| format!("removing {}", dir.display()))?
                }
                _ => Ok(removed),
            }
        })
    }

    fn create_session<'a>(
        &'a self,
        agent: &'a str,
        session: &'a SessionRecord,
    ) -> BoxFuture<'a, anyhow::Result<bool>> {
        let (agent, session) = (agent.to_owned(), session.clone());
        self.run(true, move |root| {
            if read::<AgentFile>(&agent_path(root, &agent))?.is_none() {
                return Ok(false);
            }
            let path = session_path(root, &agent, &session.state.id);
            let created = now();
            write(&path, &SessionFile { created, session })?;
            Ok(true)
        })
    }

    fn update_session<'a>(
        &'a self,
        agent: &'a str,
        session: &'a SessionRecord,
    ) -> BoxFuture<'a, anyhow::Result<bool>> {
        let (agent, session) = (agent.to_owned(), session.clone());
        self.run(true, move |root| {
            let path = session_path(root, &agent, &session.state.id);
            let Some(kept) = read::<SessionFile>(&path)? else {
                return Ok(false);
            };
            let (created, mut session) = (kept.created, session);
            session.state.queue = kept.session.state.queue;
            write(&path, &SessionFile { created, session })?;
            Ok(true)
        })
    }

    fn enqueue_message<'a>(
        &'a self,
        agent: &'a str,
        id: &'a str,
        message: &'a Message,
    ) -> BoxFuture<'a, anyhow::Result<bool>> {
        let (path, message) = (session_path(&self.root, agent, id), message.clone());
        self.run(true, move |_| {
            let Some(mut kept) = read::<SessionFile>(&path)? else {
                return Ok(false);
            };
            kept.session.state.queue.push(message);
            write(&path, &kept)?;
            Ok(true)
        })
    }

    fn dequeue_messages<'a>(
        &'a self,
        agent: &'a str,
        id: &'a str,
        count: usize,
    ) -> BoxFuture<'a, anyhow::Result<bool>> {
        let path = session_path(&self.root, agent, id);
        self.run(true, move |_| {
            let Some(mut kept) = read::<SessionFile>(&path)? else {
                return Ok(false);
            };
            let queue = &mut kept.session.state.queue;
            queue.drain(..count.min(queue.len()));
            write(&path, &kept)?;
            Ok(true)
        })
    }

    fn get_session<'a>(
        &'a self,
        agent: &'a str,
        id: &'a str,
    ) -> BoxFuture<'a, anyhow::Result<Option<SessionRecord>>> {
        let path = session_path(&self.root, agent, id);
        self.run(false, move |_| {
            Ok(read::<SessionFile>(&path)?.map(|kept| kept.session))
        })
    }

    fn list_sessions<'a>(
        &'a self,
        agent: &'a str,
    ) -> BoxFuture<'a, anyhow::Result<Option<Vec<SessionRecord>>>> {
        let agent = agent.to_owned();
        self.run(false, move |root| {
            if read::<AgentFile>(&agent_path(root, &agent))?.is_none() {
                return Ok(None);
            }
            Ok(Some(sessions(root, &agent)?))
        })
    }

    fn remove_session<'a>(
        &'a self,
        agent: &'a str,
        id: &'a str,
    ) -> BoxFuture<'a, anyhow::Result<Option<SessionRecord>>> {
        let path = session_path(&self.root, agent, id);
        self.run(true, move |_| {
            let Some(kept) = read::<SessionFile>(&path)? else {
                return Ok(None);
            };
            std::fs::remove_file(&path).with_context(|| format!("removing {}", path.display()))?;
            Ok(Some(kept.session))
        })
    }

    fn find_session<'a>(
        &'a self,
        id: &'a str,
    ) -> BoxFuture<'a, anyhow::Result<Option<(String, SessionRecord)>>> {
        let id = id.to_owned();
        self.run(false, move |root| {
            for agent in agents(root)? {
                let path = session_path(root, &agent.name, &id);
                if let Some(kept) = read::<SessionFile>(&path)? {
                    return Ok(Some((agent.name, kept.session)));
                }
            }
            Ok(None)
        })
    }

    fn put_mcp_server<'a>(
        &'a self,
        name: &'a str,
        args: &'a MCPServerPutArgs,
    ) -> BoxFuture<'a, anyhow::Result<()>> {
        let path = mcp_server_path(&self.root, name);
        let (name, args) = (name.to_owned(), args.clone());
        self.run(true, move |_| {
            let created = read::<MCPServerFile>(&path)?.map_or_else(now, |kept| kept.created);
            write(
                &path,
                &MCPServerFile {
                    name,
                    created,
                    args,
                },
            )
        })
    }

    fn list_mcp_servers(&self) -> BoxFuture<'_, anyhow::Result<Vec<(String, MCPServerPutArgs)>>> {
        self.run(false, |root| {
            let mut files: Vec<MCPServerFile> = read_all(&root.join("mcp-servers"))?;
            files.sort_by_key(|file| file.created);
            Ok(files
                .into_iter()
                .map(|file| (file.name, file.args))
                .collect())
        })
    }

    fn remove_mcp_server<'a>(&'a self, name: &'a str) -> BoxFuture<'a, anyhow::Result<bool>> {
        let path = mcp_server_path(&self.root, name);
        self.run(true, move |_| remove(&path))
    }

    fn put_model_key<'a>(
        &'a self,
        org: &'a str,
        key: &'a str,
    ) -> BoxFuture<'a, anyhow::Result<()>> {
        let path = model_key_path(&self.root, org);
        let file = ModelKeyFile {
            org: org.to_owned(),
            key: key.to_owned(),
        };
        self.run(true, move |_| write(&path, &file))
    }

    fn list_model_keys(&self) -> BoxFuture<'_, anyhow::Result<Vec<(String, String)>>> {
        self.run(false, |root| {
            let files: Vec<ModelKeyFile> = read_all(&root.join("model-keys"))?;
            Ok(files.into_iter().map(|file| (file.org, file.key)).collect())
        })
    }

    fn remove_model_key<'a>(&'a self, org: &'a str) -> BoxFuture<'a, anyhow::Result<bool>> {
        let path = model_key_path(&self.root, org);
        self.run(true, move |_| remove(&path))
    }

    fn put_webhook<'a>(
        &'a self,
        name: &'a str,
        args: &'a WebhookPutArgs,
    ) -> BoxFuture<'a, anyhow::Result<()>> {
        let path = webhook_path(&self.root, name);
        let file = WebhookFile {
            name: name.to_owned(),
            args: args.clone(),
        };
        self.run(true, move |_| write(&path, &file))
    }

    fn list_webhooks(&self) -> BoxFuture<'_, anyhow::Result<Vec<(String, WebhookPutArgs)>>> {
        self.run(false, |root| {
            let mut files: Vec<WebhookFile> = read_all(&root.join("webhooks"))?;
            files.sort_by(|a, b| a.name.cmp(&b.name));
            Ok(files
                .into_iter()
                .map(|file| (file.name, file.args))
                .collect())
        })
    }

    fn remove_webhook<'a>(&'a self, name: &'a str) -> BoxFuture<'a, anyhow::Result<bool>> {
        let path = webhook_path(&self.root, name);
        self.run(true, move |_| remove(&path))
    }

    fn put_swarm<'a>(&'a self, swarm: &'a SwarmRecord) -> BoxFuture<'a, anyhow::Result<()>> {
        let path = swarm_path(&self.root, &swarm.spec, &swarm.id);
        let swarm = swarm.clone();
        self.run(true, move |_| write(&path, &swarm))
    }

    fn append_swarm_message<'a>(
        &'a self,
        spec: &'a str,
        id: &'a str,
        message: &'a SwarmMessage,
    ) -> BoxFuture<'a, anyhow::Result<()>> {
        let path = swarm_messages_path(&self.root, spec, id);
        let line = serde_json::to_string(message);
        self.run(true, move |_| {
            let appended = || -> io::Result<()> {
                std::fs::create_dir_all(path.parent().expect("a file is in a directory"))?;
                let mut file =
                    (std::fs::OpenOptions::new().create(true).append(true)).open(&path)?;
                file.write_all(format!("{}\n", line?).as_bytes())
            };
            appended().with_context(|| format!("writing {}", path.display()))
        })
    }

    fn get_swarm<'a>(
        &'a self,
        spec: &'a str,
        id: &'a str,
    ) -> BoxFuture<'a, anyhow::Result<Option<KeptSwarm>>> {
        let (spec, id) = (spec.to_owned(), id.to_owned());
        self.run(false, move |root| {
            let Some(swarm) = read::<SwarmRecord>(&swarm_path(root, &spec, &id))? else {
                return Ok(None);
            };
            let messages = read_messages(&swarm_messages_path(root, &spec, &id))?;
            Ok(Some((swarm, messages)))
        })
    }

    fn list_swarms(&self) -> BoxFuture<'_, anyhow::Result<Vec<(String, String)>>> {
        self.run(false, |root| {
            let mut keys = Vec::new();
            for spec in subdirs(&root.join("swarms"))? {
                for dir in subdirs(&spec.join("sessions"))? {
                    if let Some(swarm) = read::<SwarmRecord>(&dir.join("swarm.json"))? {
                        keys.push((swarm.spec, swarm.id));
                    }
                }
            }
            keys.sort();
            Ok(keys)
        })
    }

    fn remove_swarm<'a>(
        &'a self,
        spec: &'a str,
        id: &'a str,
    ) -> BoxFuture<'a, anyhow::Result<bool>> {
        let dir = swarm_dir(&self.root, spec, id);
        self.run(true, move |root| {
            let removed = match std::fs::remove_dir_all(&dir) {
                Ok(()) => true,
                Err(e) if e.kind() == io::ErrorKind::NotFound => false,
                Err(e) => return Err(e).with_context(|| format!("removing {}", dir.display())),
            };
            prune(
                &root.join("swarms"),
                dir.parent().expect("a swarm is in its spec's"),
            );
            Ok(removed)
        })
    }

    fn put_swarm_spec<'a>(
        &'a self,
        name: &'a str,
        spec: &'a SwarmSpec,
    ) -> BoxFuture<'a, anyhow::Result<()>> {
        let path = swarm_spec_path(&self.root, name);
        let file = SwarmSpecFile {
            name: name.to_owned(),
            spec: spec.clone(),
        };
        self.run(true, move |_| write(&path, &file))
    }

    fn get_swarm_spec<'a>(
        &'a self,
        name: &'a str,
    ) -> BoxFuture<'a, anyhow::Result<Option<SwarmSpec>>> {
        let path = swarm_spec_path(&self.root, name);
        self.run(false, move |_| {
            Ok(read::<SwarmSpecFile>(&path)?.map(|file| file.spec))
        })
    }

    fn list_swarm_specs(&self) -> BoxFuture<'_, anyhow::Result<Vec<(String, SwarmSpec)>>> {
        self.run(false, |root| {
            let mut files = Vec::new();
            for dir in subdirs(&root.join("swarms"))? {
                files.extend(read::<SwarmSpecFile>(&dir.join("spec.json"))?);
            }
            files.sort_by(|a, b| a.name.cmp(&b.name));
            Ok(files
                .into_iter()
                .map(|file| (file.name, file.spec))
                .collect())
        })
    }

    fn remove_swarm_spec<'a>(&'a self, name: &'a str) -> BoxFuture<'a, anyhow::Result<bool>> {
        let path = swarm_spec_path(&self.root, name);
        self.run(true, move |root| {
            let removed = remove(&path)?;
            prune(
                &root.join("swarms"),
                path.parent().expect("a file is in a directory"),
            );
            Ok(removed)
        })
    }
}

#[cfg(test)]
mod tests {
    use ailoy_core::{
        agent::{AgentSpec, AgentState},
        message::{Part, Role},
    };

    use super::*;

    fn store() -> (tempfile::TempDir, FileStore) {
        let dir = tempfile::tempdir().unwrap();
        let store = FileStore::new(dir.path());
        (dir, store)
    }

    #[tokio::test]
    async fn test_agents_are_kept_in_the_order_first_put_and_go_with_their_sessions() {
        let (_dir, store) = store();
        for (name, model) in [("b", "openai"), ("a/../x", "anthropic"), ("b", "google")] {
            let args = AgentPutArgs::new(AgentSpec::new(model));
            store.put_agent(name, &args).await.unwrap();
        }
        let agents = store.list_agents().await.unwrap();
        let listed: Vec<_> = (agents.iter())
            .map(|(name, args)| (name.as_str(), args.spec.model.as_str()))
            .collect();
        assert_eq!(listed, [("b", "google"), ("a/../x", "anthropic")]);

        let session = SessionRecord::new(AgentState::new(), None);
        assert!(store.create_session("a/../x", &session).await.unwrap());
        let removed = store.remove_agent("a/../x").await.unwrap();
        assert_eq!(removed[0].state.id, session.state.id);
        assert!(store.get_agent("a/../x").await.unwrap().is_none());
        assert!(store.list_sessions("a/../x").await.unwrap().is_none());
    }

    /// An MCP server is kept with its headers, in place of one under its name, until removed.
    #[tokio::test]
    async fn test_an_mcp_server_is_kept_until_removed() {
        let (_dir, store) = store();
        let first = MCPServerPutArgs::new("https://a.example/mcp");
        let second = MCPServerPutArgs::new("https://b.example/mcp").header("x-key", "k");
        store.put_mcp_server("a", &first).await.unwrap();
        store.put_mcp_server("b/../c", &first).await.unwrap();
        store.put_mcp_server("a", &second).await.unwrap();
        let listed = store.list_mcp_servers().await.unwrap();
        assert_eq!(
            listed,
            [("a".to_owned(), second), ("b/../c".to_owned(), first)]
        );

        assert!(store.remove_mcp_server("a").await.unwrap());
        assert!(!store.remove_mcp_server("a").await.unwrap());
        assert_eq!(store.list_mcp_servers().await.unwrap().len(), 1);
    }

    /// A model key is kept by its org, in place of one there, until removed.
    #[tokio::test]
    async fn test_a_model_key_is_kept_until_removed() {
        let (_dir, store) = store();
        store.put_model_key("anthropic", "sk-1").await.unwrap();
        store.put_model_key("anthropic", "sk-2").await.unwrap();
        let listed = store.list_model_keys().await.unwrap();
        assert_eq!(listed, [("anthropic".to_owned(), "sk-2".to_owned())]);
        assert!(store.remove_model_key("anthropic").await.unwrap());
        assert!(!store.remove_model_key("anthropic").await.unwrap());
    }

    #[tokio::test]
    async fn test_a_session_is_kept_only_where_its_agent_and_it_are() {
        let (_dir, store) = store();
        let session = SessionRecord::new(AgentState::new(), Some("u1".to_owned()));
        assert!(!store.create_session("a", &session).await.unwrap());
        assert!(!store.update_session("a", &session).await.unwrap());

        let args = AgentPutArgs::new(AgentSpec::new("openai"));
        store.put_agent("a", &args).await.unwrap();
        assert!(store.create_session("a", &session).await.unwrap());
        assert!(store.update_session("a", &session).await.unwrap());

        let id = session.state.id.clone();
        let (agent, found) = store.find_session(&id).await.unwrap().unwrap();
        assert_eq!((agent.as_str(), found.user.as_deref()), ("a", Some("u1")));
        assert!(store.remove_session("a", &id).await.unwrap().is_some());
        assert!(!store.update_session("a", &session).await.unwrap());
        assert!(store.find_session(&id).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_a_swarm_spec_is_kept_until_removed() {
        use ailoy_core::swarm::{MemberSpec, SwarmSpec};

        let (_dir, store) = store();
        let spec = |agent: &str| SwarmSpec {
            members: vec![MemberSpec::new("a", agent)],
            guide: Some("go".to_owned()),
            tags: None,
        };
        assert!(store.get_swarm_spec("pair").await.unwrap().is_none());
        store.put_swarm_spec("pair", &spec("p")).await.unwrap();
        store.put_swarm_spec("pair", &spec("q")).await.unwrap();
        store.put_swarm_spec("a b", &spec("p")).await.unwrap();
        let listed = store.list_swarm_specs().await.unwrap();
        assert_eq!(
            listed,
            [
                ("a b".to_owned(), spec("p")),
                ("pair".to_owned(), spec("q"))
            ]
        );
        assert_eq!(store.get_swarm_spec("pair").await.unwrap(), Some(spec("q")));
        assert!(store.list_swarms().await.unwrap().is_empty());

        // Removed, it leaves the swarms made of it.
        let swarm = SwarmRecord {
            id: "s1".to_owned(),
            spec: "pair".to_owned(),
            ..Default::default()
        };
        store.put_swarm(&swarm).await.unwrap();
        assert!(store.remove_swarm_spec("pair").await.unwrap());
        assert!(!store.remove_swarm_spec("pair").await.unwrap());
        assert_eq!(store.list_swarm_specs().await.unwrap().len(), 1);
        let kept = store.list_swarms().await.unwrap();
        assert_eq!(kept, [("pair".to_owned(), "s1".to_owned())]);
    }

    #[tokio::test]
    async fn test_a_webhook_is_kept_until_removed() {
        let (_dir, store) = store();
        let args = WebhookPutArgs::new("https://hooks.example.com/a", "s1").events(["x"]);
        store.put_webhook("ops", &args).await.unwrap();
        let again = WebhookPutArgs::new("https://hooks.example.com/b", "s2");
        store.put_webhook("ops", &again).await.unwrap();
        store.put_webhook("audit", &args).await.unwrap();
        let kept = store.list_webhooks().await.unwrap();
        let names: Vec<_> = kept.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["audit", "ops"]);
        assert_eq!(
            (kept[1].1.url.as_str(), kept[1].1.secret.as_str()),
            (again.url.as_str(), "s2")
        );

        assert!(store.remove_webhook("ops").await.unwrap());
        assert!(!store.remove_webhook("ops").await.unwrap());
        assert_eq!(store.list_webhooks().await.unwrap().len(), 1);
    }

    /// A swarm is kept whole but for its messages, which are added one by one, until it is
    /// removed with them; a message cut short at the end is left out.
    #[tokio::test]
    async fn test_a_swarm_is_kept_with_its_messages_until_removed() {
        let (dir, store) = store();
        let message = |index: u64| SwarmMessage {
            index,
            time: "2026-01-01T00:00:00Z".to_owned(),
            from: "app".to_owned(),
            tags: Vec::new(),
            text: format!("message {index}\nof two lines"),
        };
        store
            .append_swarm_message("pair", "s1", &message(1))
            .await
            .unwrap();
        assert!(store.get_swarm("pair", "s1").await.unwrap().is_none());
        assert!(store.list_swarms().await.unwrap().is_empty());

        let mut swarm = SwarmRecord {
            id: "s1".to_owned(),
            spec: "pair".to_owned(),
            ..Default::default()
        };
        store.put_swarm(&swarm).await.unwrap();
        store
            .append_swarm_message("pair", "s1", &message(2))
            .await
            .unwrap();
        swarm.read.insert("a".to_owned(), 2);
        store.put_swarm(&swarm).await.unwrap();
        let (kept, messages) = store.get_swarm("pair", "s1").await.unwrap().unwrap();
        assert_eq!((kept.spec.as_str(), kept.read.get("a")), ("pair", Some(&2)));
        assert_eq!(messages, [message(1), message(2)]);
        let kept = store.list_swarms().await.unwrap();
        assert_eq!(kept, [("pair".to_owned(), "s1".to_owned())]);
        assert!(store.get_swarm("other", "s1").await.unwrap().is_none());

        let path = dir.path().join("swarms/pair/sessions/s1/messages.jsonl");
        let mut file = std::fs::OpenOptions::new().append(true).open(path).unwrap();
        file.write_all(b"{\"index\": 3, \"ti").unwrap();
        let (_, messages) = store.get_swarm("pair", "s1").await.unwrap().unwrap();
        assert_eq!(messages.len(), 2);

        assert!(store.remove_swarm("pair", "s1").await.unwrap());
        assert!(!store.remove_swarm("pair", "s1").await.unwrap());
        assert!(store.get_swarm("pair", "s1").await.unwrap().is_none());
        // Nothing is left of a spec with no file and no swarm.
        assert!(!dir.path().join("swarms/pair").exists());
    }

    /// A session's queue is added to and dropped from on its own: keeping the session leaves it.
    #[tokio::test]
    async fn test_a_session_s_queue_is_kept_apart_from_its_state() {
        let (_dir, store) = store();
        let args = AgentPutArgs::new(AgentSpec::new("openai"));
        store.put_agent("a", &args).await.unwrap();
        let session = SessionRecord::new(AgentState::new(), None);
        let id = session.state.id.clone();
        let said = |text: &str| Message::new(Role::User).with_contents([Part::text(text)]);
        assert!(!store.enqueue_message("a", &id, &said("x")).await.unwrap());
        assert!(!store.dequeue_messages("a", &id, 1).await.unwrap());

        store.create_session("a", &session).await.unwrap();
        for text in ["one", "two", "three"] {
            assert!(store.enqueue_message("a", &id, &said(text)).await.unwrap());
        }
        assert!(store.update_session("a", &session).await.unwrap());
        assert!(store.dequeue_messages("a", &id, 2).await.unwrap());
        let kept = store.get_session("a", &id).await.unwrap().unwrap();
        let queued: Vec<_> = (kept.state.queue.iter())
            .map(|message| message.contents[0].as_text())
            .collect();
        assert_eq!(queued, [Some("three")]);
        assert!(store.dequeue_messages("a", &id, 5).await.unwrap());
        let kept = store.get_session("a", &id).await.unwrap().unwrap();
        assert!(kept.state.queue.is_empty());
    }
}
