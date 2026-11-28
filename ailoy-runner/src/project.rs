//! Projects: what a server keeps, each an [`AgentProvider`] of its own, with its own agents,
//! sessions, tools, models and app users. [`Projects`] holds them, each made as it is first
//! reached, and a request reaches the one it names in `ailoy-project`, as a [`Project`]: what
//! keeps its agents, and starts, runs and removes their sessions, each with its sandbox.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, RwLock},
};

use ailoy_core::{
    agent::{
        AgentListOutputItem, AgentProvider, AgentPutArgs, AgentState, AgentStore, DEFAULT_PROJECT,
        Refusal, SessionListOutputItem, SessionRecord,
    },
    message::{Message, MessageDeltaOutput},
    model::ModelKeyProvider,
};
use futures::{Stream, StreamExt as _};

use crate::agent::AgentRuntime;

/// Why a [`Project`] did not do what was asked.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Refused(#[from] Refusal),
    /// No app's user is let in as asked, for the reason given.
    #[error("{0}")]
    Unauthorized(&'static str),
    /// The project's sign-in failed, as its keys not fetched.
    #[error("the sign-in: {0:#}")]
    SignIn(anyhow::Error),
    /// The agent's model is called with the client's key, and none is given.
    #[error("the agent's model is called with the client's key, and none is sent")]
    NoModelKey,
    /// What the session needs is not here, as a virtx to make its sandbox on, or its agent
    /// cannot be made.
    #[error("{0}")]
    Unusable(String),
    #[error("virtx: {0}")]
    Virtx(#[from] virtx::Error),
    /// The store's own failure.
    #[error("the store: {0:#}")]
    Store(anyhow::Error),
}

/// What makes the provider of a project as it is first reached, as a server sets it up: its
/// store, its sign-in, its tools and models. A function of the project's name is one.
pub trait ProjectMaker: Send + Sync {
    /// The provider of the project `name`: none, for a name no project here has.
    fn make(&self, name: &str) -> anyhow::Result<Option<AgentProvider>>;
}

impl<F: Fn(&str) -> anyhow::Result<Option<AgentProvider>> + Send + Sync> ProjectMaker for F {
    fn make(&self, name: &str) -> anyhow::Result<Option<AgentProvider>> {
        self(name)
    }
}

/// The projects a server keeps, each made by its [`ProjectMaker`] as it is first reached, and
/// held from then on.
pub struct Projects {
    reached: Mutex<HashMap<String, Project>>,
    maker: Box<dyn ProjectMaker>,
}

impl Projects {
    /// The projects `maker` makes the provider of.
    pub fn new(maker: impl ProjectMaker + 'static) -> Projects {
        Projects {
            reached: Mutex::new(HashMap::new()),
            maker: Box::new(maker),
        }
    }

    /// The default project alone, of `provider`: what a program serves of its own provider.
    pub fn one(provider: Arc<RwLock<AgentProvider>>) -> Projects {
        let project = Project {
            name: DEFAULT_PROJECT.into(),
            provider,
        };
        Projects {
            reached: Mutex::new(HashMap::from([(DEFAULT_PROJECT.to_owned(), project)])),
            maker: Box::new(|_: &str| Ok(None)),
        }
    }

    /// The project `name`, made as it is first reached: none, for a name no project here has.
    pub fn get(&self, name: &str) -> anyhow::Result<Option<Project>> {
        let mut reached = self.reached.lock().unwrap();
        if let Some(project) = reached.get(name) {
            return Ok(Some(project.clone()));
        }
        let Some(provider) = self.maker.make(name)? else {
            return Ok(None);
        };
        let project = Project {
            name: name.into(),
            provider: Arc::new(RwLock::new(provider)),
        };
        reached.insert(name.to_owned(), project.clone());
        Ok(Some(project))
    }
}

/// One project, as a request reaches it: its provider, whose store keeps its agents and their
/// sessions, whose virtx makes each session's sandbox, and whose sign-in names its app's users.
#[derive(Clone)]
pub struct Project {
    name: Arc<str>,
    provider: Arc<RwLock<AgentProvider>>,
}

impl Project {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// What its agents run with.
    pub fn provider(&self) -> &Arc<RwLock<AgentProvider>> {
        &self.provider
    }

    /// Every agent it keeps.
    pub async fn list_agents(&self) -> Result<Vec<AgentListOutputItem>, Error> {
        let agents = self.store().list_agents().await.map_err(Error::Store)?;
        let agents = agents.into_iter();
        Ok(agents
            .map(|(name, args)| AgentListOutputItem::new(name, args))
            .collect())
    }

    /// Keep the agent `args` describes under `name`: refused where it names a model or a tool
    /// this project is not provided.
    pub async fn put_agent(&self, name: &str, args: &AgentPutArgs) -> Result<(), Error> {
        self.provider.read().unwrap().check_agent(args)?;
        self.store()
            .put_agent(name, args)
            .await
            .map_err(Error::Store)
    }

    pub async fn get_agent(&self, name: &str) -> Result<AgentPutArgs, Error> {
        let args = self.store().get_agent(name).await.map_err(Error::Store)?;
        Ok(args.ok_or_else(|| Refusal::NoAgent(name.to_owned()))?)
    }

    /// Keep the agent `name` no longer, nor its sessions, removing their sandboxes.
    pub async fn remove_agent(&self, name: &str) -> Result<(), Error> {
        let sessions = self
            .store()
            .remove_agent(name)
            .await
            .map_err(Error::Store)?;
        for session in sessions {
            self.remove_sandbox(&session).await;
        }
        Ok(())
    }

    /// Start a session of the agent `agent`, of `user`, with `history`, working in the sandbox
    /// its spec names, made on the provider's virtx with each volume it mounts made first where
    /// virtx has none.
    pub async fn create_session(
        &self,
        agent: &str,
        history: Vec<Message>,
        user: Option<String>,
    ) -> Result<AgentState, Error> {
        let spec = self.get_agent(agent).await?.spec;
        let sandbox = match spec.sandbox_of(&self.name, user.as_deref())? {
            Some(args) => {
                let virtx = self.virtx()?;
                for volume in &args.volumes {
                    let Err(missing) = virtx.get_volume(&volume.volume).await else {
                        continue;
                    };
                    if missing.status() != Some(404) {
                        return Err(missing.into());
                    }
                    match virtx.create_volume(Some(&volume.volume)).await {
                        // Made by another session meanwhile.
                        Err(e) if e.status() == Some(409) => {}
                        made => drop(made?),
                    }
                }
                Some(virtx.create_sandbox(&args).await?)
            }
            None => None,
        };

        let mut state = AgentState::new().with_history(history);
        state.sandbox_id = sandbox.as_ref().map(|sandbox| sandbox.id().to_owned());
        let session = SessionRecord::new(state, user);
        let kept = self.store().create_session(agent, &session).await;
        match (&kept, sandbox) {
            (Ok(true), Some(sandbox)) => {
                (self.provider.write().unwrap()).hold_sandbox(&session.state.id, sandbox)
            }
            (_, Some(sandbox)) => drop(sandbox.remove().await),
            (_, None) => {}
        }
        match kept.map_err(Error::Store)? {
            true => Ok(session.state),
            false => Err(Refusal::NoAgent(agent.to_owned()).into()),
        }
    }

    /// Every session of the agent `agent`.
    pub async fn list_sessions(&self, agent: &str) -> Result<Vec<SessionListOutputItem>, Error> {
        let sessions = self
            .store()
            .list_sessions(agent)
            .await
            .map_err(Error::Store)?;
        let sessions = sessions.ok_or_else(|| Refusal::NoAgent(agent.to_owned()))?;
        let sessions = sessions.into_iter().map(|session| SessionListOutputItem {
            message_count: session.state.history.len(),
            id: session.state.id,
        });
        Ok(sessions.collect())
    }

    /// The session `id` of the agent `agent`.
    pub async fn get_session(&self, agent: &str, id: &str) -> Result<SessionRecord, Error> {
        let session = self
            .store()
            .get_session(agent, id)
            .await
            .map_err(Error::Store)?;
        Ok(session.ok_or_else(|| Refusal::NoSession(id.to_owned()))?)
    }

    /// Keep the session `id` of the agent `agent` no longer, and remove its sandbox.
    pub async fn remove_session(&self, agent: &str, id: &str) -> Result<(), Error> {
        let removed = self.store().remove_session(agent, id).await;
        if let Some(session) = removed.map_err(Error::Store)? {
            self.remove_sandbox(&session).await;
        }
        Ok(())
    }

    /// The app's user `token` names, by the project's sign-in.
    pub async fn app_user(&self, token: Option<&str>) -> Result<String, Error> {
        let users = self.provider.read().unwrap().app_users.clone();
        let users = users.ok_or(Error::Unauthorized("this project lets no app's user in"))?;
        let token = token.ok_or(Error::Unauthorized("no bearer token is sent"))?;
        match users.user(token).await.map_err(Error::SignIn)? {
            Some(user) => Ok(user),
            None => Err(Error::Unauthorized(
                "the token names no user of this project",
            )),
        }
    }

    /// The agent of the session `id`, where it is `user`'s: refused as for one not kept where it
    /// is anyone else's.
    pub async fn agent_of(&self, user: &str, id: &str) -> Result<String, Error> {
        match self.store().find_session(id).await.map_err(Error::Store)? {
            Some((agent, session)) if session.user.as_deref() == Some(user) => Ok(agent),
            _ => Err(Refusal::NoSession(id.to_owned()).into()),
        }
    }

    /// Run one turn of the session `id` of the agent `agent` on `query`, its model called with
    /// `model_key` where the agent's is the client's, and stream what it produces. The turn runs
    /// on a task of its own, so it ends, and the session keeps its history, whether or not the
    /// stream is read to its end: the history is kept as each message is added to it, and once
    /// more as the turn ends. A turn that fails partway ends the stream on its error, once the
    /// session is free for the next. Refused while the session has a turn running.
    pub async fn run_stream(
        &self,
        agent: &str,
        id: &str,
        query: Message,
        model_key: Option<&str>,
    ) -> Result<impl Stream<Item = anyhow::Result<MessageDeltaOutput>> + use<>, Error> {
        self.provider.write().unwrap().begin_turn(id)?;
        let (mut runtime, mut session) = match self.runtime(agent, id, model_key).await {
            Ok(begun) => begun,
            Err(e) => {
                self.provider.write().unwrap().end_turn(id);
                return Err(e);
            }
        };

        // Each state to keep, kept in order on a task of its own, as the turn does not wait on it.
        let (keeps, mut kept) = futures::channel::mpsc::unbounded::<AgentState>();
        let keeper = {
            let (store, agent) = (self.store(), agent.to_owned());
            tokio::spawn(async move {
                while let Some(state) = kept.next().await {
                    session.state = state;
                    match store.update_session(&agent, &session).await {
                        Ok(true) => {}
                        // Removed while its turn ran: it stays removed.
                        Ok(false) => break,
                        Err(e) => log::warn!("keeping the session '{}': {e:#}", session.state.id),
                    }
                }
            })
        };
        let noted = keeps.clone();
        runtime.on_message(move |state| {
            let _ = noted.unbounded_send(state.clone());
        });

        let (deltas, stream) = futures::channel::mpsc::unbounded();
        let (provider, id) = (self.provider.clone(), id.to_owned());
        tokio::spawn(async move {
            let mut failed = None;
            {
                let mut turn = runtime.run_stream(query);
                while let Some(delta) = turn.next().await {
                    match delta {
                        // A reader gone leaves the turn to finish.
                        Ok(delta) => drop(deltas.unbounded_send(Ok(delta))),
                        Err(e) => failed = Some(e),
                    }
                }
            }
            let _ = keeps.unbounded_send(runtime.state.clone());
            drop((keeps, runtime));
            let _ = keeper.await;
            provider.write().unwrap().end_turn(&id);
            if let Some(failed) = failed {
                let _ = deltas.unbounded_send(Err(failed));
            }
        });
        Ok(stream)
    }

    /// The runtime of a turn of the session `id` of the agent `agent`, with the session as it is
    /// kept.
    async fn runtime(
        &self,
        agent: &str,
        id: &str,
        model_key: Option<&str>,
    ) -> Result<(AgentRuntime, SessionRecord), Error> {
        let args = self.get_agent(agent).await?;
        let model_key = match args.model_key_provider {
            ModelKeyProvider::Server => None,
            ModelKeyProvider::Client => Some(model_key.ok_or(Error::NoModelKey)?),
        };
        let session = self.get_session(agent, id).await?;
        let sandbox = self.reach_sandbox(&session).await?;
        let state = session.state.clone();
        let made = AgentRuntime::try_in(&self.provider, args.spec, state, sandbox, model_key).await;
        let runtime = made.map_err(|e| Error::Unusable(format!("{e:#}")))?;
        Ok((runtime, session))
    }

    /// Where its agents and sessions are kept, taken out of the lock to be awaited.
    fn store(&self) -> Arc<dyn AgentStore> {
        self.provider.read().unwrap().store.clone()
    }

    /// The virtx its sandboxes are made on.
    fn virtx(&self) -> Result<virtx::Client, Error> {
        let virtx = self.provider.read().unwrap().virtx.clone();
        virtx
            .ok_or_else(|| Error::Unusable("this project has no virtx to make a sandbox on".into()))
    }

    /// The sandbox of `session`, if it has one: the one held for it, or, since this process began
    /// without it, reached again on virtx.
    async fn reach_sandbox(
        &self,
        session: &SessionRecord,
    ) -> Result<Option<virtx::Sandbox>, Error> {
        let Some(sandbox_id) = &session.state.sandbox_id else {
            return Ok(None);
        };
        let id = &session.state.id;
        if let Some(held) = self.provider.read().unwrap().sandbox(id) {
            return Ok(Some(held));
        }
        let sandbox = self.virtx()?.get_sandbox(sandbox_id).await?;
        self.provider
            .write()
            .unwrap()
            .hold_sandbox(id, sandbox.clone());
        Ok(Some(sandbox))
    }

    /// Remove the sandbox of `session`, if it has one. One already gone, or not reached, is as
    /// good as removed.
    async fn remove_sandbox(&self, session: &SessionRecord) {
        let held = self
            .provider
            .write()
            .unwrap()
            .release_sandbox(&session.state.id);
        let sandbox = match held {
            Some(held) => Some(held),
            None => self.reach_sandbox(session).await.ok().flatten(),
        };
        self.provider
            .write()
            .unwrap()
            .release_sandbox(&session.state.id);
        if let Some(sandbox) = sandbox {
            let _ = sandbox.remove().await;
        }
    }
}
