//! Projects: what a server keeps, each with an [`AgentProvider`] of its own, its tools and
//! models, and its own store of agents and sessions, and authenticator of app users. [`Projects`] holds them, those its [`Membership`] has,
//! each made as it is first reached; makes and removes them, and gives and takes their members'
//! roles, as the caller's own role lets. A request reaches the one it names in `ailoy-project`,
//! as a [`Project`]: what
//! keeps its agents, the MCP servers it is given the tools of and the keys its models are called
//! with, and starts, runs and removes their sessions, each with its sandbox.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, RwLock},
};

use ailoy_core::{
    agent::{
        AgentListOutputItem, AgentPutArgs, AgentState, AgentVersionListOutputItem, HistoryPage,
        HistoryQuery, Refusal, SandboxBrowser, SandboxSpec, SessionEvent, SessionListOutputItem,
        SubagentListOutputItem, SubagentStatus,
    },
    message::{Message, MessageDeltaOutput, Part, Role as MessageRole},
    model::{ModelKeyProvider, ModelListOutputItem, ThinkingEffort},
    project::{AppAuth, ProjectListOutputItem, ProjectMemberListOutputItem, Role, is_project_name},
    tool::{MCPServerListOutputItem, MCPServerPutArgs, ToolDesc},
    webhook::{
        CALL_COMPLETED, CALL_WAITING, TURN_ENDED, TURN_FAILED, WebhookListOutputItem,
        WebhookPutArgs,
    },
};
use futures::{FutureExt as _, Stream, StreamExt as _, future::BoxFuture};
use sha2::{Digest as _, Sha256};
use tokio::sync::{Notify, watch};
use tracing::{Instrument as _, Span, field::Empty};

use crate::{
    agent::{
        AgentProvider, AgentRuntime, AgentStore, Detached, MemoryStore, Parent, SessionRecord,
        close_dangling_calls, completion_message, open_calls,
    },
    events::Events,
    membership::{Caller, Membership, MemoryMembership, ProjectRecord},
    serve::{AppAuthenticator, Jwt},
    tool::{
        MCPServer, MCPTransport, SPAWN_AGENT, SubagentHost, answered_by_subagent,
        answered_from_outside, subagent_tool_names, to_parent,
    },
    user_browser::{BrowserKeys, UserBrowser},
    webhook::Webhooks,
};

/// Why a [`Project`] did not do what was asked.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error(transparent)]
    Refused(#[from] Refusal),
    /// No app's user is let in as asked, for the reason given.
    #[error("{0}")]
    Unauthorized(&'static str),
    /// The project's sign-in failed, as its keys not fetched.
    #[error("the sign-in: {0:#}")]
    SignIn(anyhow::Error),
    /// Args no change may be made with, for the reason given, as a name nothing may be kept
    /// under.
    #[error("{0}")]
    InvalidArgs(String),
    /// The caller has no role in the project, or not the one asked for: a project that is not
    /// here is refused so too, not told apart.
    #[error("{0}")]
    Forbidden(String),
    /// A project of this name is here already.
    #[error("a project named {0:?} is here already")]
    Conflict(String),
    /// The change would leave the project with no owner.
    #[error("the project {0:?} would be left with no owner")]
    NoOwner(String),
    /// The MCP server was not reached, or did not answer as one.
    #[error("the MCP server: {0:#}")]
    MCP(anyhow::Error),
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

/// What makes a project as it is first reached, as a server sets it up: its store, its tools
/// and models, its app auth set from its record then; and removes what it kept, as the project is. A function of the
/// project's name is one, which keeps nothing to remove.
pub trait ProjectMaker: Send + Sync {
    /// The project `name`, which its [`Membership`] has.
    fn make(&self, name: &str) -> anyhow::Result<Project>;

    /// Remove what the project `name` kept, as its store's files: it is no longer reached.
    fn remove(&self, _name: &str) -> anyhow::Result<()> {
        Ok(())
    }
}

impl<F: Fn(&str) -> anyhow::Result<Project> + Send + Sync> ProjectMaker for F {
    fn make(&self, name: &str) -> anyhow::Result<Project> {
        self(name)
    }
}

/// The projects a server has, as its [`Membership`] keeps them, each made by its
/// [`ProjectMaker`] as it is first reached, and held from then on.
pub struct Projects {
    membership: Arc<dyn Membership>,
    reached: Mutex<HashMap<String, Project>>,
    /// Held while a project is made, so that one is made once.
    making: tokio::sync::Mutex<()>,
    maker: Box<dyn ProjectMaker>,
    /// What the Ailoy extension connects to its projects' sessions by.
    browser_keys: Mutex<BrowserKeys>,
}

impl Projects {
    /// The projects `membership` has, which `maker` makes.
    pub fn new(membership: Arc<dyn Membership>, maker: impl ProjectMaker + 'static) -> Projects {
        Projects {
            membership,
            reached: Mutex::new(HashMap::new()),
            making: tokio::sync::Mutex::new(()),
            maker: Box::new(maker),
            browser_keys: Default::default(),
        }
    }

    /// `project` alone, with no members: what a program serves of its own project, to itself
    /// as the admin, the default project as its name is
    /// [`DEFAULT_PROJECT`](ailoy_core::agent::DEFAULT_PROJECT).
    pub fn one(project: Project) -> Projects {
        let name = project.name().to_owned();
        Projects {
            membership: Arc::new(MemoryMembership::of([name.as_str()])),
            reached: Mutex::new(HashMap::from([(name, project)])),
            making: tokio::sync::Mutex::new(()),
            maker: Box::new(|name: &str| anyhow::bail!("no project {name:?} is made here")),
            browser_keys: Default::default(),
        }
    }

    /// The project `name`, where `caller` may do there what takes `role`.
    pub async fn get(&self, caller: &Caller, name: &str, role: Role) -> Result<Project, Error> {
        self.record(caller, name, role).await?;
        let project = self.reach(name).await.map_err(Error::Store)?;
        project.ok_or_else(|| Error::Forbidden(format!("no project here is {name:?}")))
    }

    /// Every project `caller` has a role in, with that role; every one, for the admin.
    pub async fn list(&self, caller: &Caller) -> Result<Vec<ProjectListOutputItem>, Error> {
        let all = self.membership.projects().await.map_err(Error::Store)?;
        let listed = all.into_iter().filter_map(|project| {
            let role = match caller {
                Caller::Admin => None,
                Caller::User(user) => Some(project.members.get(user)?.clone()),
            };
            Some(ProjectListOutputItem {
                name: project.name,
                role,
            })
        });
        Ok(listed.collect())
    }

    /// Make the project `name`, `caller` its owner where they are a user: refused for a name
    /// no project may have, or one here has.
    pub async fn create(
        &self,
        caller: &Caller,
        name: &str,
    ) -> Result<ProjectListOutputItem, Error> {
        if !is_project_name(name) {
            let why = format!(
                "{name:?} is not a project's name: lower-case letters, digits, '.', '_' and '-', \
                 starting with neither '.' nor '-'"
            );
            return Err(Error::InvalidArgs(why));
        }
        let (members, role) = match caller {
            Caller::Admin => (Default::default(), None),
            Caller::User(user) => ([(user.clone(), Role::Owner)].into(), Some(Role::Owner)),
        };
        let project = ProjectRecord {
            name: name.to_owned(),
            members,
            app_auth: None,
        };
        match self
            .membership
            .create(&project)
            .await
            .map_err(Error::Store)?
        {
            true => Ok(ProjectListOutputItem {
                name: project.name,
                role,
            }),
            false => Err(Error::Conflict(name.to_owned())),
        }
    }

    /// Remove the project `name`, where `caller` owns it, with its agents, their sessions and
    /// sandboxes, and what it kept.
    pub async fn remove(&self, caller: &Caller, name: &str) -> Result<(), Error> {
        self.record(caller, name, Role::Owner).await?;
        if let Some(project) = self.reach(name).await.map_err(Error::Store)? {
            for agent in project.list_agents().await? {
                project.remove_agent(&agent.name).await?;
            }
        }
        self.membership.remove(name).await.map_err(Error::Store)?;
        self.reached.lock().unwrap().remove(name);
        self.maker.remove(name).map_err(Error::Store)
    }

    /// The members of the project `name`, where `caller` is one.
    pub async fn members(
        &self,
        caller: &Caller,
        name: &str,
    ) -> Result<Vec<ProjectMemberListOutputItem>, Error> {
        let project = self.record(caller, name, Role::Member).await?;
        let members = (project.members.into_iter())
            .map(|(user, role)| ProjectMemberListOutputItem { user, role });
        Ok(members.collect())
    }

    /// Give `user` `role` in the project `name`, or with `None` take theirs away, where
    /// `caller` owns it: refused where it would leave a project that had an owner with none.
    pub async fn set_member(
        &self,
        caller: &Caller,
        name: &str,
        user: &str,
        role: Option<Role>,
    ) -> Result<(), Error> {
        if let Some(Role::Other(role)) = &role {
            return Err(Error::InvalidArgs(format!("no role is {role:?}")));
        }
        let mut project = self.record(caller, name, Role::Owner).await?;
        let owned = project.members.values().any(|had| *had == Role::Owner);
        match role {
            Some(role) => project.members.insert(user.to_owned(), role),
            None => project.members.remove(user),
        };
        if owned && !project.members.values().any(|had| *had == Role::Owner) {
            return Err(Error::NoOwner(name.to_owned()));
        }
        match self
            .membership
            .update(&project)
            .await
            .map_err(Error::Store)?
        {
            true => Ok(()),
            false => Err(Error::Forbidden(format!("no project here is {name:?}"))),
        }
    }

    /// How the app users of the project `name` sign in, where `caller` is a member of it.
    pub async fn app_auth(&self, caller: &Caller, name: &str) -> Result<Option<AppAuth>, Error> {
        Ok(self.record(caller, name, Role::Member).await?.app_auth)
    }

    /// Let the app users of the project `name` sign in as `auth` says, or with `None` let none
    /// in, where `caller` owns it: refused for an issuer or a key set at no `https` URL, as the
    /// server fetches its keys from there, but on this machine's loopback; and where its keys
    /// are not fetched now, as the issuer is not reached or its discovery document names another.
    pub async fn set_app_auth(
        &self,
        caller: &Caller,
        name: &str,
        auth: Option<AppAuth>,
    ) -> Result<(), Error> {
        let users = match &auth {
            Some(auth) => {
                let fetched_safely = |url: &str| match url::Url::parse(url) {
                    Ok(url) if url.scheme() == "https" => true,
                    Ok(url) if url.scheme() == "http" => match url.host() {
                        Some(url::Host::Domain(domain)) => domain == "localhost",
                        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
                        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
                        None => false,
                    },
                    _ => false,
                };
                let urls = std::iter::once(&auth.issuer).chain(&auth.jwks_uri);
                if let Some(url) = urls.into_iter().find(|url| !fetched_safely(url)) {
                    let why = format!(
                        "{url:?} is no https URL, as an issuer's keys are fetched from, nor one on \
                         this machine's loopback"
                    );
                    return Err(Error::InvalidArgs(why));
                }
                // Its owner alone has the server reach the issuer.
                self.record(caller, name, Role::Owner).await?;
                let users = Jwt::from(auth);
                let checked = users.check().await;
                checked.map_err(|e| Error::InvalidArgs(format!("the issuer's keys: {e:#}")))?;
                Some(users)
            }
            None => None,
        };
        // Held so that a project being made meanwhile is made with the record as it is updated.
        let _making = self.making.lock().await;
        let mut project = self.record(caller, name, Role::Owner).await?;
        project.app_auth = auth;
        if !self
            .membership
            .update(&project)
            .await
            .map_err(Error::Store)?
        {
            return Err(Error::Forbidden(format!("no project here is {name:?}")));
        }
        if let Some(reached) = self.reached.lock().unwrap().get(name) {
            reached.let_in(users);
        }
        Ok(())
    }

    /// The project `name` as the membership keeps it, where `caller` may do there what takes
    /// `role`: one that is not here is refused as one they may not reach.
    async fn record(
        &self,
        caller: &Caller,
        name: &str,
        role: Role,
    ) -> Result<ProjectRecord, Error> {
        let project = self.membership.project(name).await.map_err(Error::Store)?;
        match project {
            Some(project) if caller.may(&project, role) => Ok(project),
            _ => Err(Error::Forbidden(format!(
                "no project here is {name:?} that this caller may reach so"
            ))),
        }
    }

    /// What the Ailoy extension connects to its projects' sessions by.
    pub(crate) fn browser_keys(&self) -> std::sync::MutexGuard<'_, BrowserKeys> {
        self.browser_keys.lock().unwrap()
    }

    /// The project `name`, made as it is first reached, its app auth, model keys and MCP
    /// servers set and reached again then: none, for a name the membership has no project of. An app's
    /// request reaches it so, its user signed in by the project.
    pub async fn reach(&self, name: &str) -> anyhow::Result<Option<Project>> {
        if let Some(project) = self.reached.lock().unwrap().get(name) {
            return Ok(Some(project.clone()));
        }
        let _making = self.making.lock().await;
        if let Some(project) = self.reached.lock().unwrap().get(name) {
            return Ok(Some(project.clone()));
        }
        let Some(record) = self.membership.project(name).await? else {
            return Ok(None);
        };
        let project = self.maker.make(name)?;
        project.let_in(record.app_auth.as_ref().map(Jwt::from));
        for (org, key) in project.store().list_model_keys().await? {
            if let Err(e) = project.provider.write().unwrap().models.set_key(&org, key) {
                log::warn!("setting the key of '{org}' of the project '{name}': {e:#}");
            }
        }
        for (server, args) in project.store().list_mcp_servers().await? {
            if let Err(e) = project.connect_mcp_server(&server, &args).await {
                log::warn!("reaching the MCP server '{server}' of the project '{name}': {e:#}");
            }
        }
        project.restore_webhooks().await;
        let mut reached = self.reached.lock().unwrap();
        reached.insert(name.to_owned(), project.clone());
        Ok(Some(project))
    }
}

/// One project, as a request reaches it: its provider, which its agents run with, its store,
/// which keeps its agents and their sessions, and its authenticator, which names its app's
/// users; with the sessions that have a turn running, and the sandboxes held for them, while
/// this process runs.
#[derive(Clone)]
pub struct Project {
    name: Arc<str>,
    provider: Arc<RwLock<AgentProvider>>,
    store: Arc<dyn AgentStore>,
    /// Who an app's user is: none lets no app's user in.
    app_authenticator: Arc<RwLock<Option<Arc<dyn AppAuthenticator>>>>,
    /// The sessions with a turn running, by id, each with those waiting for its next turn. Held
    /// while a session's queue is added to or read to begin a turn, so the turn that takes a
    /// message has who waits for it.
    turns: Arc<tokio::sync::Mutex<HashMap<String, Running>>>,
    /// The sandboxes of the sessions reached since this process began, by session id.
    sandboxes: Arc<Mutex<HashMap<String, virtx::Sandbox>>>,
    /// The calls its sessions' turns detached, running while this process runs, by session id
    /// and then call id: each goes on past its turn, and ends with its session.
    detached: Arc<Mutex<HashMap<String, HashMap<String, tokio::task::AbortHandle>>>>,
    /// Where the calls its sessions' turns wait on for an answer from outside wait, by session
    /// id, while this process runs.
    answers: Arc<Mutex<HashMap<String, crate::tool::Answers>>>,
    /// Its sessions' user browsers, by session id, while this process runs.
    user_browsers: Arc<Mutex<HashMap<String, Arc<UserBrowser>>>>,
    /// What happens in its sessions, told to those subscribed to each.
    events: Arc<Events>,
    /// Where it is told of what happens with no one connected.
    webhooks: Arc<Webhooks>,
}

/// A request whose message waits in a session's queue for the turn that takes it.
struct Waiter {
    /// What the turn that takes it names it by, in the session's events.
    request: String,
    /// The model key the request carries.
    model_key: Option<String>,
}

/// A request id of a message sent to a session, where its sender gave none.
pub(crate) fn new_request() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}

/// What the turn that takes the message of `request` produces, of a session's `events`,
/// subscribed to before the message was sent: ending on the turn's end, or on its error, a
/// [`Cancelled`] one where it was cancelled. A message left waiting by a turn that stopped
/// short ends it on that turn's error.
fn turn_of(
    events: impl Stream<Item = SessionEvent> + Send + 'static,
    request: String,
) -> impl Stream<Item = anyhow::Result<MessageDeltaOutput>> + Send + 'static {
    async_stream::try_stream! {
        let mut events = std::pin::pin!(events);
        let mut mine = false;
        let mut ended = false;
        while let Some(event) = events.next().await {
            match event {
                SessionEvent::TurnStarted { requests } | SessionEvent::Took { requests }
                    if requests.contains(&request) =>
                {
                    mine = true
                }
                SessionEvent::Output(delta) if mine => yield delta,
                SessionEvent::TurnEnded if mine => {
                    ended = true;
                    break;
                }
                SessionEvent::TurnFailed { code, message, requests, waiting } => {
                    let cancelled = code == Stopped::Cancelled.code();
                    if mine || requests.contains(&request) {
                        Err(match cancelled {
                            true => Cancelled.into(),
                            false => anyhow::anyhow!("{message}"),
                        })?;
                    }
                    if waiting.contains(&request) {
                        Err(match cancelled {
                            true => Cancelled.into(),
                            false => anyhow::anyhow!("the turn before this one did not end: {message}"),
                        })?;
                    }
                }
                _ => {}
            }
        }
        if !ended {
            Err(anyhow::anyhow!("the session's events ended before its turn did"))?;
        }
    }
}

/// Where a message that comes for a session is sent on to the turn it has running: set while
/// one runs.
type Steer = Arc<Mutex<Option<futures::channel::mpsc::UnboundedSender<Message>>>>;

/// What a turn is stopped and steered by.
type Handles = (Arc<Notify>, Steer);

/// What a turn's keeper is told, in order.
enum Keep {
    /// The session's state, to keep.
    State(AgentState),
    /// The turn took this many messages that came while it ran: they leave the queue.
    Steered(usize),
}

/// A session with a turn running.
struct Running {
    /// Each message that came since its turn began, in order: the request that waits for the
    /// turn that takes it, if one sent it.
    waiting: Vec<Option<Waiter>>,
    steer: Steer,
    /// Notified to cancel the turn.
    cancel: Arc<Notify>,
    /// Dropped with this, as the session has no turn running: what a cancel waits on.
    ended: watch::Sender<()>,
}

impl Running {
    fn handles(&self) -> Handles {
        (self.cancel.clone(), self.steer.clone())
    }

    /// `message` came for the session, from the request `waiter` if one sent it: it is sent
    /// on to the turn running, which takes it where it next calls its model.
    fn came(&mut self, message: Message, waiter: Option<Waiter>) {
        self.waiting.push(waiter);
        if let Some(steer) = &*self.steer.lock().unwrap() {
            let _ = steer.unbounded_send(message);
        }
    }
}

impl Default for Running {
    fn default() -> Self {
        Running {
            waiting: Vec::new(),
            steer: Default::default(),
            cancel: Default::default(),
            ended: watch::channel(()).0,
        }
    }
}

/// Why a session's turns stopped short.
#[derive(Debug, thiserror::Error)]
enum Stopped {
    #[error("the turn was cancelled")]
    Cancelled,
    #[error("{0}")]
    Failed(String),
}

impl Stopped {
    /// What a stream says of it: `cancelled` or `turn_failed`.
    fn code(&self) -> &'static str {
        match self {
            Stopped::Cancelled => "cancelled",
            Stopped::Failed(_) => "turn_failed",
        }
    }
}

/// What a turn that was cancelled ends its stream on.
#[derive(Debug, thiserror::Error)]
#[error("the turn was cancelled")]
pub struct Cancelled;

/// A turn about to run: its runtime, the session as kept, and its span.
struct Turn {
    runtime: AgentRuntime,
    session: SessionRecord,
    span: Span,
}

impl Project {
    /// The project `name`, its agents run with `provider` and kept in memory, which lets no
    /// app's user in.
    pub fn new(name: &str, provider: Arc<RwLock<AgentProvider>>) -> Project {
        Project {
            name: name.into(),
            provider,
            store: Arc::new(MemoryStore::default()),
            app_authenticator: Default::default(),
            turns: Default::default(),
            sandboxes: Default::default(),
            detached: Default::default(),
            answers: Default::default(),
            user_browsers: Default::default(),
            events: Default::default(),
            webhooks: Arc::new(Webhooks::new(name)),
        }
    }

    /// Take a webhook anywhere: for tests, which serve one on the loopback.
    #[cfg(test)]
    pub(crate) fn with_webhooks_anywhere(mut self) -> Project {
        self.webhooks = Arc::new(Webhooks::unguarded(&self.name));
        self
    }

    /// Keep its agents and their sessions in `store`.
    pub fn with_store(mut self, store: Arc<dyn AgentStore>) -> Project {
        self.store = store;
        self
    }

    /// Let in the app users `authenticator` names: a sign-in for tests, which need no issuer
    /// of JSON Web Tokens. A server's project lets in those its app auth names alone.
    #[cfg(test)]
    pub(crate) fn with_app_authenticator(
        self,
        authenticator: Arc<dyn AppAuthenticator>,
    ) -> Project {
        *self.app_authenticator.write().unwrap() = Some(authenticator);
        self
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// What its agents run with.
    pub fn provider(&self) -> &Arc<RwLock<AgentProvider>> {
        &self.provider
    }

    /// Where its agents and sessions are kept.
    pub fn store(&self) -> &Arc<dyn AgentStore> {
        &self.store
    }

    /// Let in the app users `users` names, or with none let none in.
    fn let_in(&self, users: Option<Jwt>) {
        let users = users.map(|users| Arc::new(users) as Arc<dyn AppAuthenticator>);
        *self.app_authenticator.write().unwrap() = users;
    }

    /// Every agent it keeps.
    pub async fn list_agents(&self) -> Result<Vec<AgentListOutputItem>, Error> {
        let agents = self.store().list_agents().await.map_err(Error::Store)?;
        let agents = agents.into_iter();
        Ok(agents
            .map(|(name, args)| AgentListOutputItem::new(name, args))
            .collect())
    }

    /// Keep the agent `args` describes under `name` as its next version, answered: refused where
    /// it names a model or a tool this project is not provided, or a thinking effort this
    /// version does not know.
    pub async fn put_agent(&self, name: &str, args: &AgentPutArgs) -> Result<u64, Error> {
        let options = args.spec.model_options.as_ref();
        if let Some(ThinkingEffort::Other(effort)) =
            options.and_then(|o| o.thinking_effort.as_ref())
        {
            return Err(Error::InvalidArgs(format!(
                "no thinking effort is {effort:?}"
            )));
        }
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

    /// Every version kept of the agent `name`, oldest first.
    pub async fn list_agent_versions(
        &self,
        name: &str,
    ) -> Result<Vec<AgentVersionListOutputItem>, Error> {
        let versions = self.store().list_agent_versions(name).await;
        let versions = versions.map_err(Error::Store)?;
        let versions = versions.ok_or_else(|| Refusal::NoAgent(name.to_owned()))?;
        let versions = versions.into_iter();
        Ok(versions
            .map(|version| AgentVersionListOutputItem { version })
            .collect())
    }

    /// The agent `name` as its version `version` is.
    pub async fn get_agent_version(&self, name: &str, version: u64) -> Result<AgentPutArgs, Error> {
        let args = self.store().get_agent_version(name, version).await;
        match args.map_err(Error::Store)? {
            Some(args) => Ok(args),
            None => {
                self.get_agent(name).await?;
                Err(Refusal::NoAgentVersion(name.to_owned(), version).into())
            }
        }
    }

    /// The agent `name` as its version `version` is, or its latest with none: with the number of
    /// the version answered.
    async fn agent_as(
        &self,
        name: &str,
        version: Option<u64>,
    ) -> Result<(u64, AgentPutArgs), Error> {
        let version = match version {
            Some(version) => version,
            None => {
                let versions = self.store().list_agent_versions(name).await;
                let versions = versions.map_err(Error::Store)?.unwrap_or_default();
                let latest = versions.last().copied();
                latest.ok_or_else(|| Refusal::NoAgent(name.to_owned()))?
            }
        };
        Ok((version, self.get_agent_version(name, version).await?))
    }

    /// Keep the agent `name` no longer, nor its versions and sessions, removing their sandboxes.
    pub async fn remove_agent(&self, name: &str) -> Result<(), Error> {
        let sessions = self
            .store()
            .remove_agent(name)
            .await
            .map_err(Error::Store)?;
        for session in sessions {
            for (sub_agent, sub) in self.subagents_of(name, &session.state.id).await? {
                self.cancel(&sub_agent, &sub.state.id).await?;
                self.remove_kept(&sub_agent, &sub.state.id).await?;
            }
            self.end_detached(&session.state.id);
            self.answers.lock().unwrap().remove(&session.state.id);
            self.remove_sandbox(&session).await;
        }
        Ok(())
    }

    /// Every tool it is provided, as each is described to a model.
    pub fn list_tools(&self) -> Vec<ToolDesc> {
        self.provider.read().unwrap().tools.descs()
    }

    /// Every org whose models it is provided.
    pub fn list_models(&self) -> Vec<ModelListOutputItem> {
        let provider = self.provider.read().unwrap();
        let models = (provider.models.list()).map(|(org, set)| ModelListOutputItem {
            org: org.to_owned(),
            backend: set.name(),
            takes_key: set.takes_key(org),
            key_set: provider.models.has_key(org),
        });
        models.collect()
    }

    /// Call its models of `org` with `key`, in place of one it had, and keep it, to set it again
    /// as the project is reached: refused where they are not made with a key given them.
    /// Answers with the org, as [`list_models`](Self::list_models) does.
    pub async fn put_model_key(&self, org: &str, key: &str) -> Result<ModelListOutputItem, Error> {
        let set = self.provider.write().unwrap().models.set_key(org, key);
        set.map_err(|_| Refusal::NoClientKey(org.to_owned()))?;
        self.store()
            .put_model_key(org, key)
            .await
            .map_err(Error::Store)?;
        let listed = self
            .list_models()
            .into_iter()
            .find(|model| model.org == org);
        Ok(listed.expect("an org a key is set for is listed"))
    }

    /// Keep no key for its models of `org`, nor call them with one.
    pub async fn remove_model_key(&self, org: &str) -> Result<(), Error> {
        self.store()
            .remove_model_key(org)
            .await
            .map_err(Error::Store)?;
        self.provider.write().unwrap().models.remove_key(org);
        Ok(())
    }

    /// Every MCP server it is given the tools of.
    pub async fn list_mcp_servers(&self) -> Result<Vec<MCPServerListOutputItem>, Error> {
        let servers = self
            .store()
            .list_mcp_servers()
            .await
            .map_err(Error::Store)?;
        let descs = self.provider.read().unwrap().tools.descs();
        let listed = servers.into_iter().map(|(name, args)| {
            let prefix = MCPServer::name_prefix(&name);
            let tools = (descs.iter())
                .filter(|desc| desc.name.starts_with(&prefix))
                .map(|desc| desc.name.clone());
            MCPServerListOutputItem {
                tools: tools.collect(),
                url: args.url,
                name,
            }
        });
        Ok(listed.collect())
    }

    /// Be given the tools of the MCP server `args` describes, as `{name}__{tool}`, in place of
    /// one kept under `name`; and keep it, to reach it again as the project is.
    pub async fn put_mcp_server(
        &self,
        name: &str,
        args: &MCPServerPutArgs,
    ) -> Result<MCPServerListOutputItem, Error> {
        let named =
            !name.is_empty() && (name.bytes()).all(|b| b.is_ascii_alphanumeric() || b == b'-');
        if !named {
            let why =
                format!("{name:?} is not an MCP server's name: letters, digits and '-' alone");
            return Err(Error::InvalidArgs(why));
        }
        let tools = self
            .connect_mcp_server(name, args)
            .await
            .map_err(Error::MCP)?;
        self.store()
            .put_mcp_server(name, args)
            .await
            .map_err(Error::Store)?;
        Ok(MCPServerListOutputItem {
            name: name.to_owned(),
            url: args.url.clone(),
            tools,
        })
    }

    /// Every webhook it keeps, by name, none with its secret.
    pub fn list_webhooks(&self) -> Vec<WebhookListOutputItem> {
        self.webhooks.list()
    }

    /// Keep the webhook `args` describes under `name`, in place of one already there, and send
    /// it the events it takes from now. Refused for a name that is not letters, digits and
    /// `-`, a URL that is not `https` at a public address, or no secret.
    pub async fn put_webhook(
        &self,
        name: &str,
        args: &WebhookPutArgs,
    ) -> Result<WebhookListOutputItem, Error> {
        let named =
            !name.is_empty() && (name.bytes()).all(|b| b.is_ascii_alphanumeric() || b == b'-');
        if !named {
            let why = format!("{name:?} is not a webhook's name: letters, digits and '-' alone");
            return Err(Error::InvalidArgs(why));
        }
        self.webhooks.check(args).map_err(Error::InvalidArgs)?;
        (self.store().put_webhook(name, args).await).map_err(Error::Store)?;
        self.webhooks.set(name, args.clone());
        Ok(WebhookListOutputItem {
            name: name.to_owned(),
            url: args.url.clone(),
            events: args.events.clone(),
        })
    }

    /// Send the webhook `name` nothing more, nor keep it.
    pub async fn remove_webhook(&self, name: &str) -> Result<(), Error> {
        (self.store().remove_webhook(name).await).map_err(Error::Store)?;
        self.webhooks.remove(name);
        Ok(())
    }

    /// Send the webhooks the store keeps their events again, as the project is reached.
    pub(crate) async fn restore_webhooks(&self) {
        let kept = self.store().list_webhooks().await.unwrap_or_else(|e| {
            log::warn!("listing the webhooks of the project '{}': {e:#}", self.name);
            Vec::new()
        });
        for (name, args) in kept {
            self.webhooks.set(&name, args);
        }
    }

    /// Be given the tools of the MCP server `name` no longer, nor keep it.
    pub async fn remove_mcp_server(&self, name: &str) -> Result<(), Error> {
        self.store()
            .remove_mcp_server(name)
            .await
            .map_err(Error::Store)?;
        let prefix = MCPServer::name_prefix(name);
        self.provider
            .write()
            .unwrap()
            .tools
            .remove_by_prefix(&prefix);
        Ok(())
    }

    /// Start a session of the agent `agent`, of `user`, with `history`, its turns run as the
    /// agent's latest version, working in the sandbox its spec names, made as
    /// [`make_sandbox`](Self::make_sandbox) makes it.
    pub async fn create_session(
        &self,
        agent: &str,
        history: Vec<Message>,
        user: Option<String>,
    ) -> Result<AgentState, Error> {
        let state = AgentState::new().with_history(history);
        self.start_session(agent, state, user, None).await
    }

    /// Keep `state` as a session of the agent `agent`, of `user`, and of `parent` where it is
    /// a subagent: run as the agent's latest version, in the sandbox its spec names, made as
    /// [`make_sandbox`](Self::make_sandbox) makes it. A subagent's browser is its sandbox's.
    async fn start_session(
        &self,
        agent: &str,
        mut state: AgentState,
        user: Option<String>,
        parent: Option<Parent>,
    ) -> Result<AgentState, Error> {
        let (version, mut args) = self.agent_as(agent, None).await?;
        if let Some(sandbox) = args.spec.sandbox.as_mut().filter(|_| parent.is_some()) {
            sandbox.browser = SandboxBrowser::Sandbox;
        }
        let sandbox = match args.spec.sandbox_of(&self.name, user.as_deref())? {
            Some(sandbox) => Some(self.make_sandbox(&sandbox).await?),
            None => None,
        };

        state.sandbox_id = sandbox.as_ref().map(|sandbox| sandbox.id().to_owned());
        state.agent_version = Some(version);
        let mut session = SessionRecord::new(state, user);
        session.parent = parent;
        let kept = self.store().create_session(agent, &session).await;
        match (&kept, sandbox) {
            (Ok(true), Some(sandbox)) => self.hold_sandbox(&session.state.id, sandbox),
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
        let sessions = sessions
            .into_iter()
            .filter(|session| session.parent.is_none());
        let sessions = sessions.map(|session| SessionListOutputItem {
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

    /// The messages of the session `id`'s history, of the agent `agent`, that `query` asks for:
    /// those kept, which a subscriber is told of by [`SessionEvent::Kept`].
    pub async fn get_history(
        &self,
        agent: &str,
        id: &str,
        query: &HistoryQuery,
    ) -> Result<HistoryPage, Error> {
        let session = self.get_session(agent, id).await?;
        Ok(query.page(&session.state.history))
    }

    /// Run the session `id` of the agent `agent` as the agent's version `version` from its next
    /// turn on, answering its state: refused while it has a turn running. Its sandbox stays as
    /// it was made.
    pub async fn set_session_version(
        &self,
        agent: &str,
        id: &str,
        version: u64,
    ) -> Result<AgentState, Error> {
        // Held so that no turn begins as the session's version is changed.
        let turns = self.turns.lock().await;
        if turns.contains_key(id) {
            return Err(Refusal::Running(id.to_owned()).into());
        }
        let mut session = self.get_session(agent, id).await?;
        let args = self.get_agent_version(agent, version).await?;
        // An open call's answer comes to its tool, which the version has to have.
        for call in open_calls(&session.state) {
            let spawns = answered_by_subagent(&call.name) && !args.spec.subagents.is_empty();
            if !spawns && !args.spec.tools.contains(&call.name) {
                return Err(Refusal::NoTool(call.name).into());
            }
        }
        session.state.agent_version = Some(version);
        let kept = self.store().update_session(agent, &session).await;
        match kept.map_err(Error::Store)? {
            true => Ok(session.state),
            false => Err(Refusal::NoSession(id.to_owned()).into()),
        }
    }

    /// Keep the session `id` of the agent `agent` no longer, with its subagents, and remove its
    /// sandbox.
    pub async fn remove_session(&self, agent: &str, id: &str) -> Result<(), Error> {
        for (sub_agent, sub) in self.subagents_of(agent, id).await? {
            self.cancel(&sub_agent, &sub.state.id).await?;
            self.remove_kept(&sub_agent, &sub.state.id).await?;
        }
        self.remove_kept(agent, id).await
    }

    /// Keep the session `id` of the agent `agent` no longer, and remove its sandbox.
    async fn remove_kept(&self, agent: &str, id: &str) -> Result<(), Error> {
        let removed = self.store().remove_session(agent, id).await;
        if let Some(session) = removed.map_err(Error::Store)? {
            self.end_detached(id);
            self.answers.lock().unwrap().remove(id);
            let browser = self.user_browsers.lock().unwrap().remove(id);
            if let Some(browser) = browser {
                browser.end().await;
            }
            self.remove_sandbox(&session).await;
        }
        self.events.close(id);
        Ok(())
    }

    /// The user's browser of the session `id` of the agent `agent`. Refused for a session whose
    /// spec drives the sandbox's browser.
    pub(crate) async fn user_browser_of(
        &self,
        agent: &str,
        id: &str,
    ) -> Result<Arc<UserBrowser>, Error> {
        let session = self.get_session(agent, id).await?;
        let (_, args) = self.agent_as(agent, session.state.agent_version).await?;
        if !drives_user_browser(&args.spec) {
            return Err(Refusal::NoUserBrowser(id.to_owned()).into());
        }
        Ok(self.user_browser(id))
    }

    /// The user's browser of the session `id`, kept while this process runs.
    fn user_browser(&self, id: &str) -> Arc<UserBrowser> {
        let mut browsers = self.user_browsers.lock().unwrap();
        browsers.entry(id.to_owned()).or_default().clone()
    }

    /// The subagents of the session `id` of the agent `agent`, each with the agent it runs as.
    async fn subagents_of(
        &self,
        agent: &str,
        id: &str,
    ) -> Result<Vec<(String, SessionRecord)>, Error> {
        let parent = Parent {
            agent: agent.to_owned(),
            id: id.to_owned(),
        };
        let agents = self.store().list_agents().await.map_err(Error::Store)?;
        let mut subs = Vec::new();
        for (name, _) in agents {
            let sessions = self.store().list_sessions(&name).await;
            for session in sessions.map_err(Error::Store)?.unwrap_or_default() {
                if session.parent.as_ref() == Some(&parent) {
                    subs.push((name.clone(), session));
                }
            }
        }
        Ok(subs)
    }

    /// The subagent `name` of the session `id` of the agent `agent`, with the agent it runs as.
    async fn subagent(
        &self,
        agent: &str,
        id: &str,
        name: &str,
    ) -> Result<(String, SessionRecord), Error> {
        let found = self.store().find_session(&subagent_id(id, name)).await;
        match found.map_err(Error::Store)? {
            Some((sub_agent, kept))
                if (kept.parent.as_ref()).is_some_and(|p| p.agent == agent && p.id == id) =>
            {
                Ok((sub_agent, kept))
            }
            _ => Err(Refusal::NoSession(name.to_owned()).into()),
        }
    }

    /// Each subagent of the session `id` of the agent `agent`, and whether it has a turn
    /// running.
    pub async fn list_subagents(
        &self,
        agent: &str,
        id: &str,
    ) -> Result<Vec<SubagentListOutputItem>, Error> {
        let subs = self.subagents_of(agent, id).await?;
        let turns = self.turns.lock().await;
        let prefix = format!("{id}.");
        let listed = subs.into_iter().map(|(sub_agent, sub)| SubagentListOutputItem {
            status: match turns.contains_key(&sub.state.id) {
                true => SubagentStatus::Running,
                false => SubagentStatus::Idle,
            },
            id: (sub.state.id.strip_prefix(&prefix))
                .unwrap_or(&sub.state.id)
                .to_owned(),
            agent: sub_agent,
        });
        Ok(listed.collect())
    }

    /// The state of the subagent `sub` of the session `id` of the agent `agent`.
    pub async fn get_subagent(
        &self,
        agent: &str,
        id: &str,
        sub: &str,
    ) -> Result<AgentState, Error> {
        Ok(self.subagent(agent, id, sub).await?.1.state)
    }

    /// Spawn the agent `sub_agent` as the subagent `name` of the session `id` of the agent
    /// `agent`, in a sandbox of its own where its spec has one, and send it `message`, of the
    /// session's call `call`, its model called with `model_key` where given. Its browser is
    /// its sandbox's, never the user's.
    #[allow(clippy::too_many_arguments)]
    async fn spawn_subagent(
        &self,
        agent: &str,
        id: &str,
        call: &str,
        sub_agent: &str,
        name: &str,
        message: String,
        model_key: Option<&str>,
    ) -> Result<(), String> {
        let parent = self.get_session(agent, id).await.map_err(|e| e.to_string())?;
        let (_, args) = (self.agent_as(agent, parent.state.agent_version).await)
            .map_err(|e| e.to_string())?;
        if !args.spec.subagents.iter().any(|a| a == sub_agent) {
            return Err(format!("'{sub_agent}' is not an agent you can spawn"));
        }
        if name.is_empty() || name.contains(['.', '/']) {
            return Err(format!("'{name}' is not a name: give one without '.' or '/'"));
        }
        let sub_id = subagent_id(id, name);
        let found = self.store().find_session(&sub_id).await;
        if found.map_err(|e| format!("{e:#}"))?.is_some() {
            return Err(format!("there is a subagent '{name}' already"));
        }
        let mut state = AgentState::new();
        state.id = sub_id.clone();
        let parent_is = Parent {
            agent: agent.to_owned(),
            id: id.to_owned(),
        };
        (self.start_session(sub_agent, state, parent.user, Some(parent_is)).await)
            .map_err(|e| e.to_string())?;
        self.send_subagent(sub_agent, &sub_id, call, message, model_key)
            .await
    }

    /// Send `message`, of its session's call `call`, to the subagent `sub_id` of the agent
    /// `sub_agent`, under the call's id, by which its answer finds the call.
    async fn send_subagent(
        &self,
        sub_agent: &str,
        sub_id: &str,
        call: &str,
        message: String,
        model_key: Option<&str>,
    ) -> Result<(), String> {
        let message = Message::new(MessageRole::User)
            .with_contents([Part::text(message)])
            .with_id(call);
        (self.send(sub_agent, sub_id, message, model_key, false, call).await)
            .map_err(|e| e.to_string())
    }

    /// Whether the session `id` has a turn running.
    async fn running(&self, id: &str) -> bool {
        self.turns.lock().await.contains_key(id)
    }

    /// The calls of its session the subagent `state`, of the session `parent`, took: the open
    /// ones whose ids its history's messages carry, in the order it took them, and, where its
    /// turn `stopped`, those its queue carries.
    async fn taken_calls(
        &self,
        parent: &Parent,
        state: &AgentState,
        stopped: bool,
    ) -> Vec<ailoy_core::agent::OpenCall> {
        let Ok(session) = self.get_session(&parent.agent, &parent.id).await else {
            return Vec::new();
        };
        let mut open = open_calls(&session.state);
        let queued = state.queue.iter().filter(|_| stopped);
        let carried = (state.history.iter().chain(queued))
            .filter(|m| m.role == MessageRole::User)
            .filter_map(|m| m.id.as_deref());
        let mut taken = Vec::new();
        for id in carried {
            if let Some(at) = open.iter().position(|call| call.id == id) {
                taken.push(open.remove(at));
            }
        }
        taken
    }

    /// Answer the calls of its session the turn of the subagent `id`, of the session `parent`,
    /// took, as the turn ended with `state`: the last taken with the last message the turn's
    /// model said, each before it as answered together with that one; where the turn
    /// `stopped`, each with why.
    async fn answer_parent(
        &self,
        parent: &Parent,
        id: &str,
        state: &AgentState,
        stopped: Option<&Stopped>,
    ) {
        let name = id.strip_prefix(&format!("{}.", parent.id)).unwrap_or(id);
        let taken = self.taken_calls(parent, state, stopped.is_some()).await;
        let Some(last) = taken.last() else {
            return;
        };
        let said = match stopped {
            Some(stopped) => format!("error: the subagent '{name}' stopped: {stopped}"),
            None => {
                let answer = (state.history.iter())
                    .rfind(|m| m.role == MessageRole::Assistant)
                    .map(|m| m.contents.iter().filter_map(Part::as_text).collect::<Vec<_>>())
                    .unwrap_or_default();
                format!("The subagent '{name}' answers:\n{}", answer.join("\n"))
            }
        };
        for call in &taken {
            let text = match stopped.is_none() && call.id != last.id {
                true => format!(
                    "The subagent '{name}' took this together with the call {}, whose result \
                     is its answer to both.",
                    last.id
                ),
                false => said.clone(),
            };
            let result = Message::new(MessageRole::Tool).with_contents([Part::text(text)]);
            let message = completion_message(&call.id, &call.name, result);
            self.completed(&parent.agent, &parent.id, &call.name, message)
                .await;
        }
    }

    /// Tell those subscribed to the session `id` of `event`, and, for a subagent, those of its
    /// session `parent`, as the subagent's.
    fn tell(&self, parent: Option<&Parent>, id: &str, event: SessionEvent) {
        if let Some(parent) = parent {
            let sub = id.strip_prefix(&format!("{}.", parent.id)).unwrap_or(id);
            let wrapped = SessionEvent::Subagent {
                id: sub.to_owned(),
                event: Box::new(event.clone()),
            };
            self.events.publish(&parent.id, wrapped);
        }
        self.events.publish(id, event);
    }

    /// Tell of each message of `history`, the session `id`'s as stored, from the position `from`.
    fn tell_kept(&self, id: &str, history: &[Message], from: usize) {
        for (seq, message) in history.iter().enumerate().skip(from) {
            let kept = SessionEvent::Kept {
                seq: seq as u64,
                message: message.clone(),
            };
            self.events.publish(id, kept);
        }
    }

    /// What happens in the session `id` of the agent `agent` from now, whoever begins its
    /// turns: each turn's start, what it produces, and its end. Nothing before is sent again,
    /// and the stream ends as the session is removed.
    pub async fn subscribe(
        &self,
        agent: &str,
        id: &str,
    ) -> Result<impl Stream<Item = SessionEvent> + Send + use<>, Error> {
        self.get_session(agent, id).await?;
        Ok(self.events.subscribe(id))
    }

    /// The app's user `token` names, by the project's sign-in.
    pub async fn app_user(&self, token: Option<&str>) -> Result<String, Error> {
        let users = self.app_authenticator.read().unwrap().clone();
        let users = users.ok_or(Error::Unauthorized("this project lets no app's user in"))?;
        let token = token.ok_or(Error::Unauthorized("no bearer token is sent"))?;
        match users.authenticate(token).await.map_err(Error::SignIn)? {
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
    /// session is free for the next. While the session has a turn running, `query` waits in its
    /// queue, and what is streamed is the turn that takes it.
    pub async fn run_stream(
        &self,
        agent: &str,
        id: &str,
        query: Message,
        model_key: Option<&str>,
    ) -> Result<impl Stream<Item = anyhow::Result<MessageDeltaOutput>> + use<>, Error> {
        self.start_stream(agent, id, query, model_key, false).await
    }

    /// [`run_stream`](Self::run_stream), the turn the session has running cancelled first: the
    /// turn `query` begins takes its place, with what waited in the session's queue before
    /// `query`.
    pub async fn interrupt_stream(
        &self,
        agent: &str,
        id: &str,
        query: Message,
        model_key: Option<&str>,
    ) -> Result<impl Stream<Item = anyhow::Result<MessageDeltaOutput>> + use<>, Error> {
        self.start_stream(agent, id, query, model_key, true).await
    }

    /// [`run_stream`](Self::run_stream), or, if `interrupt`,
    /// [`interrupt_stream`](Self::interrupt_stream): [`send`](Self::send), and the session's
    /// events, from the turn that takes `query` to its end.
    pub(crate) async fn start_stream(
        &self,
        agent: &str,
        id: &str,
        query: Message,
        model_key: Option<&str>,
        interrupt: bool,
    ) -> Result<impl Stream<Item = anyhow::Result<MessageDeltaOutput>> + use<>, Error> {
        let request = new_request();
        // Subscribed first, so that no event of the turn is missed.
        let events = self.events.subscribe(id);
        self.send(agent, id, query, model_key, interrupt, &request)
            .await?;
        Ok(turn_of(events, request))
    }

    /// Send `query` to the session `id` of the agent `agent` as the request `request`, its
    /// model called with `model_key` where the agent's is the client's: a turn begins on it,
    /// or, while one runs, it waits in the queue for the turn that takes it. If `interrupt`,
    /// the turn running is cancelled first. What the turn produces is told to the session's
    /// subscribers, its start and the taking of `query` naming `request`.
    pub(crate) async fn send(
        &self,
        agent: &str,
        id: &str,
        query: Message,
        model_key: Option<&str>,
        interrupt: bool,
        request: &str,
    ) -> Result<(), Error> {
        if interrupt {
            self.cancel(agent, id).await?;
        }
        let (session, cancel) = {
            let mut turns = self.turns.lock().await;
            if let Some(running) = turns.get_mut(id) {
                self.enqueue_message(agent, id, &query).await?;
                running.came(
                    query,
                    Some(Waiter {
                        request: request.to_owned(),
                        model_key: model_key.map(str::to_owned),
                    }),
                );
                return Ok(());
            }
            let session = self.store().get_session(agent, id).await;
            let Some(session) = session.map_err(Error::Store)? else {
                drop(turns);
                self.get_agent(agent).await?;
                return Err(Refusal::NoSession(id.to_owned()).into());
            };
            let running = Running::default();
            let cancel = running.handles();
            turns.insert(id.to_owned(), running);
            (session, cancel)
        };
        let parent = session.parent.clone();
        match self.begin_turn(agent, session, model_key).await {
            Ok(turn) => {
                let requests = vec![request.to_owned()];
                self.spawn_turn(agent, turn, Some(query), requests, cancel);
                Ok(())
            }
            Err(e) => {
                let stopped = Stopped::Failed(e.to_string());
                self.stop_turns(parent.as_ref(), id, Vec::new(), &stopped)
                    .await;
                Err(e)
            }
        }
    }

    /// Add `message` to the queue of the session `id` of the agent `agent`, for its next turn
    /// to begin with: one that starts now, on the queue alone, where the session has none
    /// running. What that turn produces is kept in the session's history, and streamed to no
    /// one.
    pub async fn enqueue(&self, agent: &str, id: &str, message: Message) -> Result<(), Error> {
        let mut turns = self.turns.lock().await;
        self.enqueue_message(agent, id, &message).await?;
        match turns.get_mut(id) {
            Some(running) => running.came(message, None),
            None => {
                turns.insert(id.to_owned(), Running::default());
                tokio::spawn(self.next_turn(agent.to_owned(), id.to_owned()));
            }
        }
        Ok(())
    }

    /// Cancel the turn running in the session `id` of the agent `agent`, and answer once the
    /// session has none running: the turn stops where it is, its tools' calls given up, each
    /// call without a result closed with one saying so, and its stream ends on [`Cancelled`].
    /// What waits in the session's queue stays there, and starts no turn.
    pub async fn cancel(&self, agent: &str, id: &str) -> Result<(), Error> {
        self.get_session(agent, id).await?;
        let mut ended = match self.turns.lock().await.get(id) {
            Some(running) => {
                running.cancel.notify_one();
                running.ended.subscribe()
            }
            None => return Ok(()),
        };
        // Fails as the session's `Running` is dropped.
        let _ = ended.changed().await;
        Ok(())
    }

    /// Keep `message` at the end of the queue of the session `id` of the agent `agent`.
    async fn enqueue_message(&self, agent: &str, id: &str, message: &Message) -> Result<(), Error> {
        let kept = self.store().enqueue_message(agent, id, message).await;
        match kept.map_err(Error::Store)? {
            true => Ok(()),
            false => Err(Refusal::NoSession(id.to_owned()).into()),
        }
    }

    /// A turn of `session`, of the agent `agent`, about to run: its runtime made in its span.
    async fn begin_turn(
        &self,
        agent: &str,
        mut session: SessionRecord,
        model_key: Option<&str>,
    ) -> Result<Turn, Error> {
        // The turn's span, its sandbox reached and its runtime made in it, then its model's
        // calls and tools'.
        let span = tracing::info_span!(
            "invoke_agent",
            otel.name = %format!("invoke_agent {agent}"),
            otel.status_code = Empty,
            otel.status_description = Empty,
            gen_ai.operation.name = "invoke_agent",
            gen_ai.agent.name = agent,
            gen_ai.conversation.id = session.state.id,
            ailoy.project = %self.name,
            enduser.id = Empty,
        );
        if let Some(user) = &session.user {
            span.record("enduser.id", user.as_str());
        }
        let made = self
            .runtime(agent, &mut session, model_key)
            .instrument(span.clone())
            .await;
        match made {
            Ok(runtime) => Ok(Turn {
                runtime,
                session,
                span,
            }),
            Err(e) => {
                span.record("otel.status_code", "ERROR");
                span.record("otel.status_description", e.to_string());
                Err(e)
            }
        }
    }

    /// Run `turn`, of the agent `agent`, on a task of its own: on the session's queue, then on
    /// `query` where given, the messages of `requests`, each delta told to the session's
    /// subscribers, until `cancel` is notified. As it ends, the next turn begins where the queue has messages; a turn that
    /// failed or was cancelled begins none.
    fn spawn_turn(
        &self,
        agent: &str,
        turn: Turn,
        query: Option<Message>,
        mut requests: Vec<String>,
        (cancel, steer): Handles,
    ) {
        let Turn {
            mut runtime,
            mut session,
            span,
        } = turn;
        let id = session.state.id.clone();
        let parent = session.parent.clone();

        // Each state to keep, kept in order on a task of its own, as the turn does not wait on it.
        let (keeps, mut kept) = futures::channel::mpsc::unbounded::<Keep>();
        let keeper = {
            let (store, agent, id) = (self.store.clone(), agent.to_owned(), id.clone());
            let project = self.clone();
            let mut queued = session.state.queue.len();
            // How much of the history is told kept.
            let mut told = session.state.history.len();
            tokio::spawn(async move {
                while let Some(keep) = kept.next().await {
                    let state = match keep {
                        Keep::State(state) => state,
                        Keep::Steered(taken) => {
                            let left = store.dequeue_messages(&agent, &id, taken).await;
                            if let Err(e) = left {
                                log::warn!("keeping the queue of the session '{id}': {e:#}");
                            }
                            continue;
                        }
                    };
                    // The queue's messages are in the history, unless the turn took them back.
                    let taken = match state.queue.is_empty() {
                        true => std::mem::take(&mut queued),
                        false => 0,
                    };
                    session.state = state;
                    match store.update_session(&agent, &session).await {
                        Ok(true) => {
                            let history = &session.state.history;
                            project.tell_kept(&id, history, told);
                            told = history.len();
                        }
                        // Removed while its turn ran: it stays removed.
                        Ok(false) => break,
                        Err(e) => log::warn!("keeping the session '{id}': {e:#}"),
                    }
                    if taken > 0
                        && let Err(e) = store.dequeue_messages(&agent, &id, taken).await
                    {
                        log::warn!("keeping the queue of the session '{id}': {e:#}");
                    }
                }
            })
        };
        let noted = keeps.clone();
        runtime.on_message(move |state| {
            let _ = noted.unbounded_send(Keep::State(state.clone()));
        });
        let (steering, steered) = futures::channel::mpsc::unbounded();
        runtime.on_steer(steered);
        *steer.lock().unwrap() = Some(steering);

        let (project, agent) = (self.clone(), agent.to_owned());
        tokio::spawn(
            async move {
                let mut stopped = None;
                let parent = parent.as_ref();
                let started = SessionEvent::TurnStarted {
                    requests: requests.clone(),
                };
                project.tell(parent, &id, started);
                {
                    let mut turn = match query {
                        Some(query) => runtime.run_stream(query),
                        None => runtime.run_queue_stream(),
                    };
                    loop {
                        let delta = tokio::select! {
                            biased;
                            _ = cancel.notified() => {
                                stopped = Some(Stopped::Cancelled);
                                break;
                            }
                            delta = turn.next() => delta,
                        };
                        match delta {
                            Some(Ok(delta)) => {
                                // A message the turn took as it ran: kept in the history by
                                // now, it leaves the queue, and the turn names its request.
                                if delta.delta.role == Some(MessageRole::User) {
                                    let _ = keeps.unbounded_send(Keep::Steered(1));
                                    let mut turns = project.turns.lock().await;
                                    let waiting = turns.get_mut(&id).map(|running| {
                                        (!running.waiting.is_empty())
                                            .then(|| running.waiting.remove(0))
                                    });
                                    drop(turns);
                                    if let Some(Some(Some(waiter))) = waiting {
                                        requests.push(waiter.request.clone());
                                        let took = SessionEvent::Took {
                                            requests: vec![waiter.request],
                                        };
                                        project.tell(parent, &id, took);
                                    }
                                }
                                project.tell(parent, &id, SessionEvent::Output(delta))
                            }
                            Some(Err(e)) => stopped = Some(Stopped::Failed(format!("{e:#}"))),
                            None => break,
                        }
                    }
                }
                // What comes from now waits for the next turn.
                *steer.lock().unwrap() = None;
                if let Some(Stopped::Cancelled) = stopped {
                    runtime.close_calls();
                }
                let state = runtime.state.clone();
                let _ = keeps.unbounded_send(Keep::State(state.clone()));
                drop((keeps, runtime));
                let _ = keeper.await;
                if let Some(parent) = parent {
                    (project.answer_parent(parent, &id, &state, stopped.as_ref())).await;
                }
                let about = serde_json::json!({"agent": agent, "session": id});
                match &stopped {
                    // A subagent's turns are told to its session alone.
                    _ if parent.is_some() => {}
                    None => project.webhooks.send(TURN_ENDED, about),
                    Some(stopped) => {
                        let mut about = about;
                        about["error"] = serde_json::json!({
                            "code": stopped.code(),
                            "message": stopped.to_string(),
                        });
                        project.webhooks.send(TURN_FAILED, about);
                    }
                }
                match stopped {
                    Some(stopped) => {
                        let span = Span::current();
                        span.record("otel.status_code", "ERROR");
                        span.record("otel.status_description", stopped.to_string());
                        project.stop_turns(parent, &id, requests, &stopped).await;
                    }
                    None => {
                        project.tell(parent, &id, SessionEvent::TurnEnded);
                        project.next_turn(agent, id).await;
                    }
                }
            }
            .instrument(span),
        );
    }

    /// Begin the next turn of the session `id` of the agent `agent`, which has one running, on
    /// its queue, naming the requests of those waiting for it; with an empty queue, the session has no
    /// turn running. A turn that cannot begin leaves the queue as it is.
    fn next_turn(&self, agent: String, id: String) -> BoxFuture<'static, ()> {
        let project = self.clone();
        async move {
            let (session, waiting, cancel) = {
                let mut turns = project.turns.lock().await;
                let session = project.store().get_session(&agent, &id).await;
                let session = session.unwrap_or_else(|e| {
                    log::warn!("reading the session '{id}': {e:#}");
                    None
                });
                match (session, turns.get_mut(&id)) {
                    (Some(session), Some(running)) if !session.state.queue.is_empty() => {
                        let waiting = std::mem::take(&mut running.waiting);
                        let waiting: Vec<Waiter> = waiting.into_iter().flatten().collect();
                        (session, waiting, running.handles())
                    }
                    _ => {
                        turns.remove(&id);
                        return;
                    }
                }
            };
            let parent = session.parent.clone();
            let model_key = waiting.iter().find_map(|waiter| waiter.model_key.clone());
            let requests = waiting.into_iter().map(|waiter| waiter.request).collect();
            match (project.begin_turn(&agent, session, model_key.as_deref())).await {
                Ok(turn) => project.spawn_turn(&agent, turn, None, requests, cancel),
                Err(e) => {
                    log::warn!("beginning a turn of the session '{id}': {e}");
                    let stopped = Stopped::Failed(e.to_string());
                    (project.stop_turns(parent.as_ref(), &id, requests, &stopped)).await;
                }
            }
        }
        .boxed()
    }

    /// The session `id` has no turn running:
    /// its subscribers are told `why`, with `requests`, those of the messages the turn took or
    /// would have begun on, and those of the messages left waiting in its queue.
    async fn stop_turns(
        &self,
        parent: Option<&Parent>,
        id: &str,
        requests: Vec<String>,
        why: &Stopped,
    ) {
        let running = self.turns.lock().await.remove(id);
        let waiting = running.map(|running| running.waiting).unwrap_or_default();
        let waiting = waiting.into_iter().flatten().map(|waiter| waiter.request);
        let failed = SessionEvent::TurnFailed {
            code: why.code().to_owned(),
            message: why.to_string(),
            requests,
            waiting: waiting.collect(),
        };
        self.tell(parent, id, failed);
    }

    /// The runtime of a turn of `session`, of the agent `agent`, as the version the session
    /// runs as: the latest, kept as the session's, where it has none.
    async fn runtime(
        &self,
        agent: &str,
        session: &mut SessionRecord,
        model_key: Option<&str>,
    ) -> Result<AgentRuntime, Error> {
        let (version, mut args) = self.agent_as(agent, session.state.agent_version).await?;
        session.state.agent_version = Some(version);
        let model_key = match args.model_key_provider {
            ModelKeyProvider::Project => None,
            ModelKeyProvider::Client => Some(model_key.ok_or(Error::NoModelKey)?),
        };
        let user_browser = drives_user_browser(&args.spec) && session.parent.is_none();
        // A subagent spawns none, asks no one, and writes to its session by `message_parent`.
        let spawnable = std::mem::take(&mut args.spec.subagents);
        let hosts = !spawnable.is_empty() && session.parent.is_none();
        match &session.parent {
            Some(_) => (args.spec.tools).retain(|name| {
                !answered_from_outside(name) && !subagent_tool_names().contains(&name.as_str())
            }),
            None => args.spec.subagents = spawnable.clone(),
        }
        let sandbox = self.reach_sandbox(session).await?;
        let state = session.state.clone();
        let made = AgentRuntime::try_in(&self.provider, args.spec, state, sandbox, model_key).await;
        let mut runtime = made.map_err(|e| Error::Unusable(format!("{e:#}")))?;
        let id = &session.state.id;
        // A subagent asks no one, detaches nothing, and never reaches the user's browser.
        if session.parent.is_none() {
            runtime.on_detach(self.detacher(agent, id));
            runtime.answered_by(self.answers_of(agent, id));
            if user_browser {
                runtime.drives_user_browser(Arc::new(self.user_browser(id)));
            }
        }
        if hosts {
            runtime.hosts_subagents(Arc::new(SubagentsOf {
                project: self.clone(),
                agent: agent.to_owned(),
                id: id.clone(),
                model_key: model_key.map(str::to_owned),
            }));
            let mut listed = String::from("\n\nThe agents you can spawn:");
            for name in &spawnable {
                let about = self.agent_as(name, None).await.ok();
                let about = about.and_then(|(_, args)| args.spec.description);
                listed += &format!("\n- {name}: {}", about.as_deref().unwrap_or("(undescribed)"));
            }
            runtime.describe_more(SPAWN_AGENT, &listed);
        }
        if let Some(parent) = &session.parent {
            let (project, parent) = (self.clone(), parent.clone());
            let name = (id.strip_prefix(&format!("{}.", parent.id)))
                .unwrap_or(id)
                .to_owned();
            let (desc, func) = to_parent(Arc::new(move |text| {
                let (project, parent, name) = (project.clone(), parent.clone(), name.clone());
                async move {
                    let message = Message::new(MessageRole::User).with_contents([Part::text(
                        format!("This message is not from a person. The subagent '{name}' writes:\n{text}"),
                    )]);
                    project.deliver(&parent.agent, &parent.id, message).await
                }
                .boxed()
            }));
            runtime.add_tool(desc, func);
        }
        Ok(runtime)
    }

    /// Where the calls of the session `id`, of the agent `agent`, answered from outside wait,
    /// which tell its subscribers and the webhooks as each begins waiting.
    fn answers_of(&self, agent: &str, id: &str) -> crate::tool::Answers {
        let mut answers = self.answers.lock().unwrap();
        let answers = answers.entry(id.to_owned()).or_insert_with(|| {
            let (events, webhooks) = (self.events.clone(), self.webhooks.clone());
            let (agent, id) = (agent.to_owned(), id.to_owned());
            crate::tool::Answers::new(move |call| {
                let about = serde_json::json!({"agent": agent, "session": id, "calls": [call]});
                webhooks.send(CALL_WAITING, about);
                events.publish(&id, SessionEvent::Waiting(call.clone()));
            })
        });
        answers.clone()
    }

    /// Answer the call `answer`'s id names, of a turn of the session `id` of the agent `agent`,
    /// with `answer`, a [`MessageRole::Tool`] message. A call its turn waits on takes it as its
    /// result, answered `false`, as the turn goes on as it was. A call open otherwise, detached
    /// or left by a process that ended, takes it as a [`completion_message`],
    /// [`send`](Self::send) as the request `request`, answered `true`. Refused where no call of
    /// that id waits for an answer.
    pub(crate) async fn answer(
        &self,
        agent: &str,
        id: &str,
        answer: Message,
        model_key: Option<&str>,
        request: &str,
    ) -> Result<bool, Error> {
        let call = (answer.id.clone()).ok_or_else(|| {
            Error::InvalidArgs("a tool message answers the call of its id".into())
        })?;
        let waiting = self.answers.lock().unwrap().get(id).cloned();
        if let Some(waiting) = waiting
            && waiting.answer(&call, answer.clone())
        {
            return Ok(false);
        }
        let mut session = self.get_session(agent, id).await?;
        let open = open_calls(&session.state)
            .into_iter()
            .find(|open| open.id == call);
        // A subagent's calls are answered by the subagent alone.
        let open = open.filter(|open| !answered_by_subagent(&open.name));
        let open = open.ok_or_else(|| Refusal::NoOpenCall(call.clone()))?;
        {
            // A call with no result, left as its turn waited, is given a detached one's first.
            let turns = self.turns.lock().await;
            let unanswered = !(session.state.history.iter())
                .any(|m| m.role == MessageRole::Tool && m.id.as_deref() == Some(&call));
            if unanswered && !turns.contains_key(id) {
                let from = session.state.history.len();
                close_dangling_calls(&mut session.state.history);
                self.store()
                    .update_session(agent, &session)
                    .await
                    .map_err(Error::Store)?;
                let history = &session.state.history;
                self.tell_kept(id, history, from);
            }
        }
        let message = completion_message(&call, &open.name, answer);
        self.send(agent, id, message, model_key, false, request)
            .await?;
        Ok(true)
    }

    /// What runs each call a turn of the session `id`, of the agent `agent`, detaches: a task of
    /// its own, whose result comes to the session as [`completion_message`]'s, by
    /// [`completed`](Self::completed).
    fn detacher(&self, agent: &str, id: &str) -> impl Fn(Detached) + Send + Sync + 'static {
        let (project, agent, id) = (self.clone(), agent.to_owned(), id.to_owned());
        move |call: Detached| {
            // Held until the task is noted, which the task waits for to forget it.
            let mut detached = project.detached.lock().unwrap();
            let call_id = call.id.clone();
            let task = tokio::spawn({
                let (project, agent, id) = (project.clone(), agent.clone(), id.clone());
                async move {
                    let result = call.result.await;
                    let message = completion_message(&call.id, &call.name, result);
                    project.completed(&agent, &id, &call.name, message).await;
                    let mut detached = project.detached.lock().unwrap();
                    if let Some(calls) = detached.get_mut(&id) {
                        calls.remove(&call.id);
                        if calls.is_empty() {
                            detached.remove(&id);
                        }
                    }
                }
            });
            let calls = detached.entry(id.clone()).or_default();
            calls.insert(call_id, task.abort_handle());
        }
    }

    /// `message`, the result of a call to the tool `name` a turn of the session `id`, of the
    /// agent `agent`, detached, comes to the session: it goes to the turn it has running, or
    /// waits in its queue for the next, which begins now unless the agent's model is called with
    /// a client's key, which only a request brings. Nothing comes to a session removed.
    async fn completed(&self, agent: &str, id: &str, name: &str, message: Message) {
        let call = serde_json::json!({"id": message.id, "name": name});
        if let Err(e) = self.deliver(agent, id, message).await {
            log::debug!("a detached call of the session '{id}' ended: {e}");
            return;
        }
        let about = serde_json::json!({"agent": agent, "session": id, "call": call});
        self.webhooks.send(CALL_COMPLETED, about);
    }

    /// `message`, from no request, comes to the session `id` of the agent `agent`: it goes to
    /// the turn it has running, or waits in its queue for the next, which begins now unless the
    /// agent's model is called with a client's key, which only a request brings.
    async fn deliver(&self, agent: &str, id: &str, message: Message) -> Result<(), String> {
        let mut turns = self.turns.lock().await;
        (self.enqueue_message(agent, id, &message).await).map_err(|e| e.to_string())?;
        match turns.get_mut(id) {
            Some(running) => running.came(message, None),
            None if self.begins_turns(agent, id).await => {
                turns.insert(id.to_owned(), Running::default());
                tokio::spawn(self.next_turn(agent.to_owned(), id.to_owned()));
            }
            None => {}
        }
        Ok(())
    }

    /// Whether this project begins a turn of the session `id`, of the agent `agent`, on its own:
    /// not where the version it runs as calls its model with a client's key.
    async fn begins_turns(&self, agent: &str, id: &str) -> bool {
        let Ok(session) = self.get_session(agent, id).await else {
            return false;
        };
        let version = session.state.agent_version;
        let args = self.agent_as(agent, version).await;
        args.is_ok_and(|(_, args)| args.model_key_provider == ModelKeyProvider::Project)
    }

    /// How many calls the session `id`'s turns detached are running.
    #[cfg(test)]
    pub(crate) fn detached_calls(&self, id: &str) -> usize {
        let detached = self.detached.lock().unwrap();
        detached.get(id).map_or(0, HashMap::len)
    }

    /// End every call the session `id`'s turns detached.
    fn end_detached(&self, id: &str) {
        let calls = self.detached.lock().unwrap().remove(id);
        for task in calls.into_iter().flat_map(HashMap::into_values) {
            task.abort();
        }
    }

    /// Connect to the MCP server `args` describes, and provide its tools as `{name}__{tool}`, in
    /// place of those under `name`: answers with their names.
    async fn connect_mcp_server(
        &self,
        name: &str,
        args: &MCPServerPutArgs,
    ) -> anyhow::Result<Vec<String>> {
        let transport = MCPTransport::StreamableHTTP {
            url: args.url.clone(),
            headers: args.headers.clone(),
        };
        let server = MCPServer::connect(name, transport).await?;
        let mut provider = self.provider.write().unwrap();
        provider
            .tools
            .remove_by_prefix(&MCPServer::name_prefix(name));
        Ok(provider.tools.set(server))
    }

    /// Hold `sandbox` as the session `id`'s, for its turns to work in.
    fn hold_sandbox(&self, id: &str, sandbox: virtx::Sandbox) {
        self.sandboxes
            .lock()
            .unwrap()
            .insert(id.to_owned(), sandbox);
    }

    /// Let go of the sandbox of the session `id`, answering it, if it was held.
    fn release_sandbox(&self, id: &str) -> Option<virtx::Sandbox> {
        self.sandboxes.lock().unwrap().remove(id)
    }

    /// The virtx its sandboxes are made on.
    /// A sandbox made as `spec` says on the provider's virtx: each volume it mounts made first
    /// where virtx has none, its image built where virtx has none, and its processes started,
    /// none waited on.
    async fn make_sandbox(&self, spec: &SandboxSpec) -> Result<virtx::Sandbox, Error> {
        let virtx = self.virtx()?;
        for volume in &spec.volumes {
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

        // The image is tagged by what its recipe declares, so the same recipe finds it again.
        let declared = serde_json::to_vec(&spec.image).expect("a recipe serializes");
        let tag = format!(
            "ailoy-recipe:{}",
            hex::encode(&Sha256::digest(&declared)[..16])
        );
        let image = virtx::ImageName::Tag { tag: tag.clone() };
        let sandbox = match virtx.create_sandbox(&spec.create_args(image)).await {
            Err(e) if e.status() == Some(404) => {
                let job = virtx.build_image(spec.image.clone(), &tag);
                let digest = job.complete(false).await?;
                let image = virtx::ImageName::Digest { digest };
                virtx.create_sandbox(&spec.create_args(image)).await?
            }
            made => made?,
        };

        for cmd in &spec.processes {
            if let Err(e) = sandbox.exec(&virtx::SandboxExecArgs::new(cmd)).await {
                drop(sandbox.remove().await);
                return Err(e.into());
            }
        }
        Ok(sandbox)
    }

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
        let held = self.sandboxes.lock().unwrap().get(id).cloned();
        if let Some(held) = held {
            return Ok(Some(held));
        }
        let sandbox = self.virtx()?.get_sandbox(sandbox_id).await?;
        self.hold_sandbox(id, sandbox.clone());
        Ok(Some(sandbox))
    }

    /// Remove the sandbox of `session`, if it has one. One already gone, or not reached, is as
    /// good as removed.
    async fn remove_sandbox(&self, session: &SessionRecord) {
        let held = self.release_sandbox(&session.state.id);
        let sandbox = match held {
            Some(held) => Some(held),
            None => self.reach_sandbox(session).await.ok().flatten(),
        };
        self.release_sandbox(&session.state.id);
        if let Some(sandbox) = sandbox {
            let _ = sandbox.remove().await;
        }
    }
}

/// Whether `spec`'s browser tools drive the user's browser.
fn drives_user_browser(spec: &ailoy_core::agent::AgentSpec) -> bool {
    (spec.sandbox.as_ref()).is_some_and(|sandbox| sandbox.browser == SandboxBrowser::User)
}

/// The id the subagent `sub` of the session `id` is kept under.
fn subagent_id(id: &str, sub: &str) -> String {
    format!("{id}.{sub}")
}

/// Runs the subagents of the session `id` of the agent `agent`, their models called with
/// `model_key`, the key of the turn that gives them messages, where given.
struct SubagentsOf {
    project: Project,
    agent: String,
    id: String,
    model_key: Option<String>,
}

impl SubagentsOf {
    /// The subagent `name`, with the agent it runs as and the id it is kept under.
    async fn find(&self, name: &str) -> Result<(String, String), String> {
        let found = self.project.subagent(&self.agent, &self.id, name).await;
        let (sub_agent, sub) = found.map_err(|_| format!("there is no subagent '{name}'"))?;
        Ok((sub_agent, sub.state.id))
    }
}

impl SubagentHost for SubagentsOf {
    fn spawn(
        &self,
        call: String,
        agent: String,
        name: String,
        message: String,
    ) -> BoxFuture<'_, Result<(), String>> {
        async move {
            let key = self.model_key.as_deref();
            (self.project)
                .spawn_subagent(&self.agent, &self.id, &call, &agent, &name, message, key)
                .await
        }
        .boxed()
    }

    fn send(
        &self,
        call: String,
        to: String,
        message: String,
    ) -> BoxFuture<'_, Result<(), String>> {
        async move {
            let (sub_agent, sub_id) = self.find(&to).await?;
            let key = self.model_key.as_deref();
            (self.project)
                .send_subagent(&sub_agent, &sub_id, &call, message, key)
                .await
        }
        .boxed()
    }

    fn interrupt(&self, name: String) -> BoxFuture<'_, Result<(), String>> {
        async move {
            let (sub_agent, sub_id) = self.find(&name).await?;
            if !self.project.running(&sub_id).await {
                return Err(format!("the subagent '{name}' is not working"));
            }
            (self.project.cancel(&sub_agent, &sub_id).await).map_err(|e| e.to_string())
        }
        .boxed()
    }

    fn kill(&self, name: String) -> BoxFuture<'_, Result<(), String>> {
        async move {
            let (sub_agent, sub_id) = self.find(&name).await?;
            if self.project.running(&sub_id).await {
                return Err(format!(
                    "the subagent '{name}' is working: interrupt it first"
                ));
            }
            (self.project.remove_kept(&sub_agent, &sub_id).await).map_err(|e| e.to_string())
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use ailoy_core::agent::DEFAULT_PROJECT;

    use super::*;
    use crate::tool::r#impl::mcp::tests::served_over_http;

    /// Projects whose `default`, its one, keeps what it keeps in `store`.
    fn over(store: Arc<MemoryStore>) -> Projects {
        let membership = Arc::new(MemoryMembership::of([DEFAULT_PROJECT]));
        Projects::new(membership, move |name: &str| {
            let provider = Arc::new(RwLock::new(AgentProvider::new()));
            Ok(Project::new(name, provider).with_store(store.clone()))
        })
    }

    /// The default project of `projects`, as the admin reaches it.
    async fn default(projects: &Projects) -> Project {
        let got = projects.get(&Caller::Admin, DEFAULT_PROJECT, Role::Member);
        got.await.unwrap()
    }

    /// An MCP server put to a project gives it its tools, sent its headers, and is reached again
    /// as the project is, until removed.
    #[tokio::test]
    async fn test_a_project_is_given_the_tools_of_an_mcp_server_put_to_it() {
        let url = served_over_http("k").await;
        let store = Arc::new(MemoryStore::default());
        let project = default(&over(store.clone())).await;
        let args = MCPServerPutArgs::new(&url).header("x-key", "k");
        let put = project.put_mcp_server("search", &args).await.unwrap();
        assert!(
            put.tools.contains(&"search__echo".to_owned()),
            "{:?}",
            put.tools
        );

        // Another process over the same store reaches it again.
        let again = default(&over(store)).await;
        let listed = again.list_mcp_servers().await.unwrap();
        assert_eq!(listed, [put]);
        assert!(
            again
                .provider()
                .read()
                .unwrap()
                .tools
                .contains("search__echo")
        );

        again.remove_mcp_server("search").await.unwrap();
        assert!(again.list_mcp_servers().await.unwrap().is_empty());
        assert!(
            !again
                .provider()
                .read()
                .unwrap()
                .tools
                .contains("search__echo")
        );
    }

    /// An MCP server is refused a name its tools' names would not tell apart, and as it is not
    /// reached, and nothing of it is kept.
    #[tokio::test]
    async fn test_an_mcp_server_is_refused_a_bad_name_and_where_it_is_not_reached() {
        let url = served_over_http("k").await;
        let project = default(&over(Arc::default())).await;
        let args = MCPServerPutArgs::new(&url).header("x-key", "k");
        let refused = project.put_mcp_server("a__b", &args).await.err().unwrap();
        assert!(matches!(refused, Error::InvalidArgs(_)), "{refused}");

        let unkeyed = MCPServerPutArgs::new(&url);
        let refused = project
            .put_mcp_server("search", &unkeyed)
            .await
            .err()
            .unwrap();
        assert!(matches!(refused, Error::MCP(_)), "{refused}");
        assert!(project.list_mcp_servers().await.unwrap().is_empty());
    }

    /// A user makes a project they then own, and reach as no one else does until they give
    /// others roles there; a member reaches it, an owner alone changes its members, and its last
    /// owner stays.
    #[tokio::test]
    async fn test_a_project_is_reached_by_whom_it_gives_a_role() {
        let projects = over(Arc::default());
        let (alice, bob) = (Caller::User("alice".into()), Caller::User("bob".into()));
        let made = projects.create(&alice, "acme").await.unwrap();
        assert_eq!(made.role, Some(Role::Owner));
        let refused = projects.create(&bob, "acme").await.err().unwrap();
        assert!(matches!(refused, Error::Conflict(_)), "{refused}");
        let refused = projects.create(&bob, "Acme").await.err().unwrap();
        assert!(matches!(refused, Error::InvalidArgs(_)), "{refused}");

        let refused = projects
            .get(&bob, "acme", Role::Member)
            .await
            .err()
            .unwrap();
        assert!(matches!(refused, Error::Forbidden(_)), "{refused}");
        assert!(projects.list(&bob).await.unwrap().is_empty());

        projects
            .set_member(&alice, "acme", "bob", Some(Role::Member))
            .await
            .unwrap();
        assert!(projects.get(&bob, "acme", Role::Member).await.is_ok());
        let listed = projects.list(&bob).await.unwrap();
        assert_eq!(
            (listed[0].name.as_str(), listed[0].role.clone()),
            ("acme", Some(Role::Member))
        );
        let refused = projects
            .set_member(&bob, "acme", "carol", Some(Role::Member))
            .await;
        assert!(matches!(refused, Err(Error::Forbidden(_))));
        let refused = projects.remove(&bob, "acme").await;
        assert!(matches!(refused, Err(Error::Forbidden(_))));

        let refused = projects.set_member(&alice, "acme", "alice", None).await;
        assert!(matches!(refused, Err(Error::NoOwner(_))));
        let role = Role::Other("viewer".into());
        let refused = projects
            .set_member(&alice, "acme", "carol", Some(role))
            .await;
        assert!(matches!(refused, Err(Error::InvalidArgs(_))));
        let members = projects.members(&bob, "acme").await.unwrap();
        assert_eq!(members.len(), 2);

        // The admin reaches every project, with no role of its own.
        let all = projects.list(&Caller::Admin).await.unwrap();
        let names: Vec<_> = all
            .iter()
            .map(|project| (project.name.as_str(), project.role.clone()))
            .collect();
        assert_eq!(names, [("acme", None), ("default", None)]);

        projects.remove(&alice, "acme").await.unwrap();
        assert!(projects.get(&alice, "acme", Role::Member).await.is_err());
    }

    /// A project's owner sets how its app users sign in, which its members read, at an https
    /// issuer, or one on the loopback, whose keys are fetched as it is set; the project reached
    /// is let its users in by it from then on, and none once it is taken away.
    #[tokio::test]
    async fn test_a_project_s_owner_sets_how_its_app_users_sign_in() {
        use axum::{Json, routing::get};
        use serde_json::json;

        // An issuer on the loopback, whose discovery document names it, and a key set.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let issuer = format!("http://{}", listener.local_addr().unwrap());
        let document = json!({"issuer": issuer, "jwks_uri": format!("{issuer}/jwks")});
        let keys = json!({"keys": [{"kty": "oct", "kid": "k1", "alg": "HS256", "k": "c2VjcmV0"}]});
        let idp = axum::Router::new()
            .route(
                "/.well-known/openid-configuration",
                get(move || async { Json(document) }),
            )
            .route("/jwks", get(move || async { Json(keys) }))
            .route("/other/.well-known/openid-configuration", {
                let named = json!({"issuer": "https://another.example", "jwks_uri": "x"});
                get(move || async { Json(named) })
            });
        tokio::spawn(async move { axum::serve(listener, idp).await });

        let projects = over(Arc::default());
        let (alice, bob) = (Caller::User("alice".into()), Caller::User("bob".into()));
        projects.create(&alice, "acme").await.unwrap();
        projects
            .set_member(&alice, "acme", "bob", Some(Role::Member))
            .await
            .unwrap();
        let reached = projects.get(&alice, "acme", Role::Member).await.unwrap();
        let let_in = || reached.app_authenticator.read().unwrap().is_some();
        assert!(!let_in());

        let auth = AppAuth::new(&issuer, "my-app");
        let refused = projects
            .set_app_auth(&bob, "acme", Some(auth.clone()))
            .await;
        assert!(matches!(refused, Err(Error::Forbidden(_))));
        for wrong in [
            // Neither https nor on the loopback.
            "http://10.0.0.1".to_owned(),
            // Not reached.
            "http://127.0.0.1:1".to_owned(),
            // No discovery document there.
            format!("{issuer}/none"),
            // A discovery document of another issuer.
            format!("{issuer}/other"),
        ] {
            let wrong = AppAuth::new(&wrong, "my-app");
            let refused = projects.set_app_auth(&alice, "acme", Some(wrong)).await;
            assert!(matches!(refused, Err(Error::InvalidArgs(_))), "{refused:?}");
        }
        assert_eq!(projects.app_auth(&bob, "acme").await.unwrap(), None);

        projects
            .set_app_auth(&alice, "acme", Some(auth.clone()))
            .await
            .unwrap();
        assert_eq!(projects.app_auth(&bob, "acme").await.unwrap(), Some(auth));
        assert!(let_in());

        projects.set_app_auth(&alice, "acme", None).await.unwrap();
        assert_eq!(projects.app_auth(&bob, "acme").await.unwrap(), None);
        assert!(!let_in());
    }
}
