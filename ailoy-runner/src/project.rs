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
        AgentListOutputItem, AgentPutArgs, AgentState, Refusal, SandboxSpec, SessionEvent,
        SessionListOutputItem,
    },
    image::{ImageJob, ImageJobLogEntry, ImageListOutputItem, ImagePruneOutput},
    message::{Message, MessageDeltaOutput, Role as MessageRole},
    model::{ModelKeyProvider, ModelListOutputItem, ThinkingEffort},
    project::{AppAuth, ProjectListOutputItem, ProjectMemberListOutputItem, Role, is_project_name},
    tool::{MCPServerListOutputItem, MCPServerPutArgs, ToolDesc},
    volume::{DirEntry, VolumeAgent, VolumeListOutputItem, is_volume_of},
    webhook::{SWARM_IDLE, TURN_ENDED, TURN_FAILED, WebhookListOutputItem, WebhookPutArgs},
};
use futures::{FutureExt as _, Stream, StreamExt as _, future::BoxFuture};
use indexmap::IndexMap;
use sha2::{Digest as _, Sha256};
use tokio::sync::{Notify, watch};
use tracing::{Instrument as _, Span, field::Empty};
use virtx::Files as _;

use crate::{
    agent::{AgentProvider, AgentRuntime, AgentStore, MemoryStore, SessionRecord},
    events::Events,
    membership::{Caller, Membership, MemoryMembership, ProjectRecord},
    serve::{AppAuthenticator, Jwt},
    swarm::{
        Author, Member, MemberInfo, MessageTag, MessengerPostArgs, MessengerReadArgs,
        MessengerReadOutput, Notice, Swarm, SwarmEvent, SwarmHandle as _, SwarmInfo, SwarmMember,
        SwarmMessage, SwarmSpec, SwarmSpecListOutputItem, SwarmState, TagSpec, check_members,
        check_tags, is_name_char,
    },
    tool::{MCPServer, MCPTransport},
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
}

/// Its projects' swarms are let go of with it: what hands on each swarm's writes holds the
/// project, and ends as the swarm does.
impl Drop for Projects {
    fn drop(&mut self) {
        for project in self.reached.lock().unwrap().values() {
            project.swarms.lock().unwrap().clear();
        }
    }
}

impl Projects {
    /// The projects `membership` has, which `maker` makes.
    pub fn new(membership: Arc<dyn Membership>, maker: impl ProjectMaker + 'static) -> Projects {
        Projects {
            membership,
            reached: Mutex::new(HashMap::new()),
            making: tokio::sync::Mutex::new(()),
            maker: Box::new(maker),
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
            for (spec, id) in project.swarm_ids() {
                project.remove_swarm(&spec, &id).await?;
            }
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

    /// Reach every project the membership has, so that the swarms each keeps go on with no
    /// request to wait for.
    pub async fn reach_all(&self) -> anyhow::Result<()> {
        for project in self.membership.projects().await? {
            self.reach(&project.name).await?;
        }
        Ok(())
    }

    /// The project `name`, made as it is first reached, its app auth, model keys and MCP
    /// servers set and reached again, and its swarms going on, then: none, for a name the
    /// membership has no project of. An app's request reaches it so, its user signed in by the
    /// project.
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
        project.restore_swarms().await;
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
    /// Its swarms, by id, kept while this process runs.
    swarms: Arc<Mutex<IndexMap<String, Arc<Swarm>>>>,
    /// What happens in its sessions, told to those subscribed to each.
    events: Arc<Events>,
    /// Where it is told of what happens with no one connected.
    webhooks: Arc<Webhooks>,
}

/// Where a turn's deltas are sent.
type Deltas = futures::channel::mpsc::UnboundedSender<anyhow::Result<MessageDeltaOutput>>;

/// A request whose message waits in a session's queue for the next turn.
struct Waiter {
    deltas: Deltas,
    /// The model key the request carries.
    model_key: Option<String>,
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
    /// How many turns of a swarm's member failed since one ended.
    failures: u32,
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
            failures: 0,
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
            swarms: Default::default(),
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

    /// Keep the agent `args` describes under `name`: refused where it names a model or a tool
    /// this project is not provided, or a thinking effort this version does not know.
    pub async fn put_agent(&self, name: &str, args: &AgentPutArgs) -> Result<(), Error> {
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

    /// Every tag on the images of its virtx, each with its agents whose sandboxes are made of it
    /// and, by their recipe, the image it was built on.
    pub async fn list_images(&self) -> Result<Vec<ImageListOutputItem>, Error> {
        let images = self.virtx()?.list_image().await?;
        let agents = self.store().list_agents().await.map_err(Error::Store)?;
        // Each agent's image, in full, its name and its base.
        let built: Vec<(String, String, String)> = (agents.into_iter())
            .filter_map(|(name, args)| {
                let recipe = args.spec.sandbox?.image;
                let tag = full_reference(&recipe_tag(&recipe));
                Some((tag, name, full_reference(&recipe.base)))
            })
            .collect();
        let listed = images.into_iter().map(|image| {
            let of: Vec<_> = (built.iter())
                .filter(|(tag, ..)| *tag == image.reference)
                .collect();
            ImageListOutputItem {
                agents: of.iter().map(|(_, name, _)| name.clone()).collect(),
                base: of.first().map(|(.., base)| base.clone()),
                reference: image.reference,
                digest: image.digest,
            }
        });
        Ok(listed.collect())
    }

    /// Remove the image `reference` names from its virtx, with every tag on it in that name.
    pub async fn remove_image(&self, reference: &str) -> Result<(), Error> {
        Ok(self.virtx()?.remove_image(reference).await?)
    }

    /// Point the tag `target` at the image `source` names on its virtx; the tag as it is then
    /// listed.
    pub async fn tag_image(
        &self,
        target: &str,
        source: &str,
    ) -> Result<ImageListOutputItem, Error> {
        self.virtx()?.tag_image(source, target).await?;
        let target = full_reference(target);
        let images = self.list_images().await?;
        let tagged = images.into_iter().find(|image| image.reference == target);
        tagged.ok_or_else(|| Error::Unusable(format!("virtx lists no {target} once tagged")))
    }

    /// Remove the tag `reference` from its virtx, leaving the image it points at.
    pub async fn untag_image(&self, reference: &str) -> Result<(), Error> {
        Ok(self.virtx()?.untag_image(reference).await?)
    }

    /// Delete each image of its virtx that no tag points at and no sandbox uses.
    pub async fn prune_images(&self) -> Result<ImagePruneOutput, Error> {
        Ok(self.virtx()?.prune_image().await?)
    }

    /// Every image job its virtx holds.
    pub async fn list_image_jobs(&self) -> Result<Vec<ImageJob>, Error> {
        let jobs = self.virtx()?.list_image_job().await?;
        Ok(jobs.iter().map(|job| job.info().clone()).collect())
    }

    /// Start pulling `reference` from its registry onto its virtx, anonymously.
    pub async fn pull_image(&self, reference: &str) -> Result<ImageJob, Error> {
        let job = self.virtx()?.pull_image(reference, None).await?;
        Ok(job.info().clone())
    }

    /// Cancel the image job `id` of its virtx if it runs, and forget it.
    pub async fn remove_image_job(&self, id: &str) -> Result<(), Error> {
        let virtx = self.virtx()?;
        Ok(virtx.get_image_job(id).await?.remove().await?)
    }

    /// The log of the image job `id` of its virtx, from its start until how it ended.
    pub async fn image_job_log(
        &self,
        id: &str,
    ) -> Result<impl Stream<Item = Result<ImageJobLogEntry, Error>> + Send + 'static, Error> {
        let job = self.virtx()?.get_image_job(id).await?;
        Ok(job.log(None).map(|entry| entry.map_err(Error::from)))
    }

    /// Start building on its virtx the image the agent `name`'s sandboxes are made of, under
    /// the tag a session looks for it by.
    pub async fn build_agent_image(&self, name: &str) -> Result<ImageJob, Error> {
        let spec = self.get_agent(name).await?.spec;
        let Some(sandbox) = spec.sandbox else {
            return Err(Error::Unusable(format!(
                "the agent {name:?} has no sandbox"
            )));
        };
        let tag = recipe_tag(&sandbox.image);
        let job = self.virtx()?.build_image(sandbox.image, tag).await?;
        Ok(job.info().clone())
    }

    /// Every volume of its virtx, each with its agents whose sandboxes mount it.
    pub async fn list_volumes(&self) -> Result<Vec<VolumeListOutputItem>, Error> {
        let volumes = self.virtx()?.list_volume().await?;
        let listed = self
            .volumes_listed(volumes.iter().map(|v| v.info().clone()))
            .await?;
        Ok(listed)
    }

    /// Make an empty volume on its virtx under `name`, or one virtx picks; as it is listed.
    pub async fn create_volume(&self, name: Option<&str>) -> Result<VolumeListOutputItem, Error> {
        let volume = self.virtx()?.create_volume(name).await?;
        let listed = self.volumes_listed([volume.info().clone()]).await?;
        Ok(listed.into_iter().next().expect("one volume is listed"))
    }

    /// Delete the volume `name` of its virtx and everything in it.
    pub async fn remove_volume(&self, name: &str) -> Result<(), Error> {
        Ok(self.virtx()?.get_volume(name).await?.remove().await?)
    }

    /// The entries of the directory at `path` in the volume `name`, directories first, then by
    /// name.
    pub async fn read_volume_dir(&self, name: &str, path: &str) -> Result<Vec<DirEntry>, Error> {
        let mut entries = self.volume(name)?.read_dir(path).await?;
        entries.sort_by(|a, b| {
            (b.metadata.is_dir.cmp(&a.metadata.is_dir)).then_with(|| a.name.cmp(&b.name))
        });
        Ok(entries)
    }

    /// Create the directory at `path` in the volume `name`.
    pub async fn create_volume_dir(&self, name: &str, path: &str) -> Result<(), Error> {
        Ok(self.volume(name)?.create_dir(path).await?)
    }

    /// The whole file at `path` in the volume `name`.
    pub async fn read_volume_file(&self, name: &str, path: &str) -> Result<Vec<u8>, Error> {
        Ok(self.volume(name)?.read_file(path, 0, None).await?)
    }

    /// Write `content` as the whole file at `path` in the volume `name`, over what is there.
    pub async fn write_volume_file(
        &self,
        name: &str,
        path: &str,
        content: &[u8],
    ) -> Result<(), Error> {
        Ok(self.volume(name)?.write_file(path, content, None).await?)
    }

    /// Remove what is at `path` in the volume `name`: a directory with everything in it.
    pub async fn remove_volume_file(&self, name: &str, path: &str) -> Result<(), Error> {
        Ok(self.volume(name)?.remove_file(path, false).await?)
    }

    /// The volume `name` of its virtx, unasked: a call on its files is refused where there is
    /// none.
    fn volume(&self, name: &str) -> Result<virtx::Volume, Error> {
        let info = virtx::VolumeInfo {
            name: name.to_owned(),
            size: 0,
        };
        Ok(self.virtx()?.volume(info))
    }

    /// `volumes` as they are listed: each with its agents whose specs' sandboxes mount it, and
    /// the name with `{user}` they give it, where it is one user's.
    async fn volumes_listed(
        &self,
        volumes: impl IntoIterator<Item = virtx::VolumeInfo>,
    ) -> Result<Vec<VolumeListOutputItem>, Error> {
        let agents = self.store().list_agents().await.map_err(Error::Store)?;
        let mounts: Vec<(String, virtx::SandboxVolume)> = (agents.into_iter())
            .flat_map(|(name, args)| {
                let volumes = args.spec.sandbox.map(|s| s.volumes).unwrap_or_default();
                volumes.into_iter().map(move |v| (name.clone(), v))
            })
            .collect();
        let listed = volumes.into_iter().map(|volume| {
            let of: Vec<_> = (mounts.iter())
                .filter(|(_, mount)| is_volume_of(&mount.volume, self.name(), &volume.name))
                .collect();
            let pattern = (of.iter())
                .map(|(_, mount)| &mount.volume)
                .find(|declared| declared.contains("{user}"));
            VolumeListOutputItem {
                pattern: pattern.cloned(),
                agents: (of.iter())
                    .map(|(agent, mount)| VolumeAgent {
                        agent: agent.clone(),
                        path: mount.path.clone(),
                        readonly: mount.readonly,
                    })
                    .collect(),
                name: volume.name,
                size: volume.size,
            }
        });
        Ok(listed.collect())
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

    /// Start a session of the agent `agent`, of `user`, with `history`, working in the sandbox
    /// its spec names, made as [`make_sandbox`](Self::make_sandbox) makes it.
    pub async fn create_session(
        &self,
        agent: &str,
        history: Vec<Message>,
        user: Option<String>,
    ) -> Result<AgentState, Error> {
        let spec = self.get_agent(agent).await?.spec;
        let sandbox = match spec.sandbox_of(&self.name, user.as_deref())? {
            Some(sandbox) => Some(self.make_sandbox(&sandbox).await?),
            None => None,
        };

        let mut state = AgentState::new().with_history(history);
        state.sandbox_id = sandbox.as_ref().map(|sandbox| sandbox.id().to_owned());
        let session = SessionRecord::new(state, user);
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
        let turns = self.turns.lock().await;
        let sessions = sessions.into_iter().map(|session| SessionListOutputItem {
            message_count: session.state.history.len(),
            running: turns.contains_key(&session.state.id),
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
        self.events.close(id);
        Ok(())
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
    /// queue, and what is streamed is the turn that takes it. Refused for the session of a
    /// swarm's member.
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
    /// [`interrupt_stream`](Self::interrupt_stream).
    pub(crate) async fn start_stream(
        &self,
        agent: &str,
        id: &str,
        query: Message,
        model_key: Option<&str>,
        interrupt: bool,
    ) -> Result<impl Stream<Item = anyhow::Result<MessageDeltaOutput>> + use<>, Error> {
        if self.swarm_of(id).is_some() {
            return Err(Refusal::SwarmMember(id.to_owned()).into());
        }
        if interrupt {
            self.cancel(agent, id).await?;
        }
        let (deltas, stream) = futures::channel::mpsc::unbounded();
        let (session, cancel) = {
            let mut turns = self.turns.lock().await;
            if let Some(running) = turns.get_mut(id) {
                self.enqueue_message(agent, id, &query).await?;
                running.came(
                    query,
                    Some(Waiter {
                        deltas,
                        model_key: model_key.map(str::to_owned),
                    }),
                );
                return Ok(stream);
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
        match self.begin_turn(agent, session, model_key).await {
            Ok(turn) => self.spawn_turn(agent, turn, Some(query), vec![deltas], cancel),
            Err(e) => {
                self.stop_turns(id, Vec::new(), &Stopped::Failed(e.to_string()))
                    .await;
                return Err(e);
            }
        }
        Ok(stream)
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
                tokio::spawn(self.next_turn(agent.to_owned(), id.to_owned(), false));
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
        session: SessionRecord,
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
            .runtime(agent, &session, model_key)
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
    /// `query` where given, each delta sent to every one of `listeners`, until `cancel` is
    /// notified. As it ends, the next turn begins where the queue has messages; a turn that
    /// failed or was cancelled begins none.
    fn spawn_turn(
        &self,
        agent: &str,
        turn: Turn,
        query: Option<Message>,
        mut listeners: Vec<Deltas>,
        (cancel, steer): Handles,
    ) {
        let Turn {
            mut runtime,
            mut session,
            span,
        } = turn;
        let id = session.state.id.clone();

        // Each state to keep, kept in order on a task of its own, as the turn does not wait on it.
        let (keeps, mut kept) = futures::channel::mpsc::unbounded::<Keep>();
        let keeper = {
            let (store, agent, id) = (self.store.clone(), agent.to_owned(), id.clone());
            let mut queued = session.state.queue.len();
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
                        Ok(true) => {}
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
        if let Some(swarm) = self.swarm_of(&id) {
            swarm.set_active();
        }
        tokio::spawn(
            async move {
                let mut stopped = None;
                project.events.publish(&id, SessionEvent::TurnStarted);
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
                                // now, it leaves the queue, and who sent it hears the rest.
                                if delta.delta.role == Some(MessageRole::User) {
                                    let _ = keeps.unbounded_send(Keep::Steered(1));
                                    let mut turns = project.turns.lock().await;
                                    let waiting = turns.get_mut(&id).map(|running| {
                                        (!running.waiting.is_empty())
                                            .then(|| running.waiting.remove(0))
                                    });
                                    if let Some(Some(Some(waiter))) = waiting {
                                        listeners.push(waiter.deltas);
                                    }
                                }
                                // A reader gone leaves the turn to finish.
                                listeners.iter().for_each(|deltas| {
                                    let _ = deltas.unbounded_send(Ok(delta.clone()));
                                });
                                (project.events).publish(&id, SessionEvent::Output(delta))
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
                let _ = keeps.unbounded_send(Keep::State(runtime.state.clone()));
                drop((keeps, runtime));
                let _ = keeper.await;
                let about = serde_json::json!({"agent": agent, "session": id});
                match &stopped {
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
                project.events.publish(
                    &id,
                    match &stopped {
                        None => SessionEvent::TurnEnded,
                        Some(stopped) => SessionEvent::TurnFailed {
                            code: stopped.code().to_owned(),
                            message: stopped.to_string(),
                        },
                    },
                );
                if let Some(stopped) = &stopped {
                    let span = Span::current();
                    span.record("otel.status_code", "ERROR");
                    span.record("otel.status_description", stopped.to_string());
                }
                match stopped {
                    Some(Stopped::Failed(why)) => {
                        project.failed_turn(agent, id, listeners, why).await
                    }
                    Some(stopped) => project.stop_turns(&id, listeners, &stopped).await,
                    None => {
                        drop(listeners);
                        project.ended_turn(&id).await;
                        project.next_turn(agent, id, false).await;
                    }
                }
            }
            .instrument(span),
        );
    }

    /// Begin the next turn of the session `id` of the agent `agent`, which has one running, on
    /// its queue, streamed to those waiting for it; with an empty queue, the session has no
    /// turn running. A turn that cannot begin leaves the queue as it is. If `again`, the turn
    /// begins on an empty queue too, going on from the history.
    fn next_turn(&self, agent: String, id: String, again: bool) -> BoxFuture<'static, ()> {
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
                    (Some(session), Some(running)) if again || !session.state.queue.is_empty() => {
                        let waiting = std::mem::take(&mut running.waiting);
                        let waiting: Vec<Waiter> = waiting.into_iter().flatten().collect();
                        (session, waiting, running.handles())
                    }
                    _ => {
                        turns.remove(&id);
                        drop(turns);
                        project.settled(&id).await;
                        return;
                    }
                }
            };
            let model_key = waiting.iter().find_map(|waiter| waiter.model_key.clone());
            let listeners = waiting.into_iter().map(|waiter| waiter.deltas).collect();
            match (project.begin_turn(&agent, session, model_key.as_deref())).await {
                Ok(turn) => project.spawn_turn(&agent, turn, None, listeners, cancel),
                Err(e) => {
                    log::warn!("beginning a turn of the session '{id}': {e}");
                    let failed = project.failed_turn(agent, id, listeners, e.to_string());
                    failed.await;
                }
            }
        }
        .boxed()
    }

    /// A turn of the session `id` ended: its member of a swarm, if it is one's, has no failure
    /// to show.
    async fn ended_turn(&self, id: &str) {
        if let Some(running) = self.turns.lock().await.get_mut(id) {
            running.failures = 0;
        }
        if let Some(swarm) = self.swarm_of(id)
            && let Some(member) = swarm.member_of(id)
        {
            swarm.set_error(&member.name, None);
        }
    }

    /// A turn of the session `id` of the agent `agent` failed, for `why`. A swarm's member
    /// begins it again: once whatever its queue holds, and once more on a queue that holds
    /// something by then. After that it says so on the messenger, its queue is emptied, and
    /// it runs no turn until it is told of something new. Any other session has
    /// no turn running, as [`stop_turns`](Self::stop_turns) leaves it.
    fn failed_turn(
        &self,
        agent: String,
        id: String,
        listeners: Vec<Deltas>,
        why: String,
    ) -> BoxFuture<'static, ()> {
        let project = self.clone();
        async move {
            let stopped = Stopped::Failed(why.clone());
            let swarm = project.swarm_of(&id);
            let member = swarm
                .as_ref()
                .and_then(|swarm| swarm.member_of(&id).cloned());
            let (Some(swarm), Some(member)) = (swarm, member) else {
                return project.stop_turns(&id, listeners, &stopped).await;
            };
            let queued = project.store().get_session(&agent, &id).await;
            let queued = queued.is_ok_and(|session| {
                session.is_some_and(|session| !session.state.queue.is_empty())
            });
            let again = match project.turns.lock().await.get_mut(&id) {
                Some(running) if running.failures == 0 || (running.failures == 1 && queued) => {
                    running.failures += 1;
                    true
                }
                _ => false,
            };
            if again {
                log::warn!(
                    "a turn of the member '{}' failed, begun again: {why}",
                    member.name
                );
                drop(listeners);
                return project.next_turn(agent, id, true).await;
            }

            log::warn!("the turns of the member '{}' failed: {why}", member.name);
            // Said as the member's, naming nobody: no member is woken to fail in turn.
            let short: String = why.chars().take(200).collect();
            let said = format!(
                "[runner] {} stopped: its turns failed: {short}",
                member.name
            );
            let author = Author::Member(&member.name);
            let _ = swarm
                .messenger()
                .post(author, vec![MessageTag::Note], &said);
            swarm.settle().await;
            let emptied = project.store().dequeue_messages(&agent, &id, usize::MAX);
            if let Err(e) = emptied.await {
                log::warn!("emptying the queue of the session '{id}': {e:#}");
            }
            swarm.set_error(&member.name, Some(why));
            project.stop_turns(&id, listeners, &stopped).await;
            // Told of something since its queue was emptied.
            let mut turns = project.turns.lock().await;
            let session = project.store().get_session(&agent, &id).await;
            let told = session.is_ok_and(|session| {
                session.is_some_and(|session| !session.state.queue.is_empty())
            });
            if told && !turns.contains_key(&id) {
                turns.insert(id.clone(), Running::default());
                tokio::spawn(project.next_turn(agent, id, false));
            }
        }
        .boxed()
    }

    /// The session `id` has no turn running: `listeners`, and those waiting for its next turn,
    /// whose messages stay in its queue, are told `why`.
    async fn stop_turns(&self, id: &str, listeners: Vec<Deltas>, why: &Stopped) {
        let running = self.turns.lock().await.remove(id);
        let waiting = running.map(|running| running.waiting).unwrap_or_default();
        let waiting = waiting.into_iter().flatten().map(|waiter| waiter.deltas);
        for (deltas, waited) in (listeners.into_iter().map(|deltas| (deltas, false)))
            .chain(waiting.map(|deltas| (deltas, true)))
        {
            let why = match (why, waited) {
                (Stopped::Cancelled, _) => Cancelled.into(),
                (Stopped::Failed(why), false) => anyhow::anyhow!("{why}"),
                (Stopped::Failed(why), true) => {
                    anyhow::anyhow!("the turn before this one did not end: {why}")
                }
            };
            let _ = deltas.unbounded_send(Err(why));
        }
        self.settled(id).await;
    }

    /// The session `id` has no turn running any more: the swarm it is a member's, if no member
    /// has one, nor a message waiting for one, is idle, which its webhooks and those
    /// subscribed to it are told once for each time it ran.
    async fn settled(&self, id: &str) {
        let Some(swarm) = self.swarm_of(id) else {
            return;
        };
        let idle = (self.swarm_info(&swarm).await).is_ok_and(|info| info.state == SwarmState::Idle);
        if idle && swarm.idled() {
            (self.webhooks).send(
                SWARM_IDLE,
                serde_json::json!({"spec": swarm.spec, "swarm": swarm.id}),
            );
        }
    }

    /// The runtime of a turn of `session`, of the agent `agent`.
    async fn runtime(
        &self,
        agent: &str,
        session: &SessionRecord,
        model_key: Option<&str>,
    ) -> Result<AgentRuntime, Error> {
        let args = self.get_agent(agent).await?;
        let model_key = match args.model_key_provider {
            ModelKeyProvider::Project => None,
            ModelKeyProvider::Client => Some(model_key.ok_or(Error::NoModelKey)?),
        };
        let sandbox = self.reach_sandbox(session).await?;
        let state = session.state.clone();
        let member = self.swarm_of(&state.id).and_then(|swarm| {
            let member = swarm.member_of(&state.id)?;
            Some(SwarmMember {
                name: member.name.clone(),
                swarm: swarm.clone(),
            })
        });
        let made =
            AgentRuntime::try_in(&self.provider, args.spec, state, sandbox, model_key, member);
        made.await.map_err(|e| Error::Unusable(format!("{e:#}")))
    }

    /// The swarm the session `session` is a member's.
    fn swarm_of(&self, session: &str) -> Option<Arc<Swarm>> {
        let swarms = self.swarms.lock().unwrap();
        let mut swarms = swarms.values();
        swarms
            .find(|swarm| swarm.member_of(session).is_some())
            .cloned()
    }

    /// The swarm `id` of the spec `spec`.
    fn swarm(&self, spec: &str, id: &str) -> Result<Arc<Swarm>, Error> {
        let swarm = self.swarms.lock().unwrap().get(id).cloned();
        let swarm = swarm.filter(|swarm| swarm.spec == spec);
        Ok(swarm.ok_or_else(|| Refusal::NoSwarm(id.to_owned()))?)
    }

    /// Every swarm's spec it keeps, by name.
    pub async fn list_swarm_specs(&self) -> Result<Vec<SwarmSpecListOutputItem>, Error> {
        let specs = self
            .store()
            .list_swarm_specs()
            .await
            .map_err(Error::Store)?;
        let specs = specs.into_iter();
        Ok(specs
            .map(|(name, spec)| SwarmSpecListOutputItem { name, spec })
            .collect())
    }

    /// Keep the swarm's spec `spec` under `name`, in place of one already there. Refused for a
    /// name that is not letters, digits, `-` and `_`, and for members or tags that make no
    /// swarm; its agents are looked for as a swarm is made of it.
    pub async fn put_swarm_spec(&self, name: &str, spec: &SwarmSpec) -> Result<(), Error> {
        if name.is_empty() || !name.chars().all(is_name_char) {
            let why = format!("{name:?} is not a swarm spec's name: letters, digits, '-' and '_'");
            return Err(Error::InvalidArgs(why));
        }
        check_members(&spec.members).map_err(Error::InvalidArgs)?;
        if let Some(tags) = &spec.tags {
            check_tags(tags).map_err(Error::InvalidArgs)?;
        }
        let put = self.store().put_swarm_spec(name, spec);
        put.await.map_err(Error::Store)
    }

    /// The swarm's spec kept under `name`.
    pub async fn get_swarm_spec(&self, name: &str) -> Result<SwarmSpec, Error> {
        let spec = self.store().get_swarm_spec(name).await;
        let spec = spec.map_err(Error::Store)?;
        Ok(spec.ok_or_else(|| Refusal::NoSwarmSpec(name.to_owned()))?)
    }

    /// Keep the swarm's spec `name` no longer. The swarms made of it stay.
    pub async fn remove_swarm_spec(&self, name: &str) -> Result<(), Error> {
        let removed = self.store().remove_swarm_spec(name).await;
        removed.map_err(Error::Store)?;
        Ok(())
    }

    /// Make a swarm of the spec `name`: of its members, each with a session of its agent, and a
    /// messenger that starts with the guide. Refused for members that make no swarm, and for an
    /// agent whose model is called with the client's key, which a turn the server starts has
    /// none of.
    pub async fn create_swarm(&self, name: &str) -> Result<SwarmInfo, Error> {
        let spec = self.get_swarm_spec(name).await?;
        check_members(&spec.members).map_err(Error::InvalidArgs)?;
        let tags = spec.tags.clone().unwrap_or_else(TagSpec::defaults);
        check_tags(&tags).map_err(Error::InvalidArgs)?;
        for member in &spec.members {
            let agent = self.get_agent(&member.agent).await?;
            if agent.model_key_provider == ModelKeyProvider::Client {
                let why = "is called with the client's key, which a swarm's member has none of";
                return Err(Error::InvalidArgs(format!(
                    "the model of the agent '{}' {why}",
                    member.agent
                )));
            }
        }

        let mut members: Vec<Member> = Vec::with_capacity(spec.members.len());
        for member in &spec.members {
            match self.create_session(&member.agent, Vec::new(), None).await {
                Ok(session) => members.push(Member {
                    name: member.name.clone(),
                    agent: member.agent.clone(),
                    session: session.id,
                }),
                Err(e) => {
                    for made in &members {
                        let _ = self.remove_session(&made.agent, &made.session).await;
                    }
                    return Err(e);
                }
            }
        }

        let id = uuid::Uuid::new_v4().to_string();
        let (swarm, notices) = Swarm::new(
            id.clone(),
            name.to_owned(),
            members,
            tags,
            spec.guide.as_deref(),
        );
        let swarm = Arc::new(swarm);
        self.swarms.lock().unwrap().insert(id, swarm.clone());

        self.serve_swarm(&swarm, notices);
        swarm.settle().await;
        self.swarm_info(&swarm).await
    }

    /// Hand on what `swarm` sends as `notices`, in order, until it is removed: each message
    /// kept as it is written, the swarm kept as it changes, and a member told only once what
    /// came before is kept, so that what it is told of is there to read.
    fn serve_swarm(
        &self,
        swarm: &Arc<Swarm>,
        mut notices: futures::channel::mpsc::UnboundedReceiver<Notice>,
    ) {
        // Holds the swarm weakly, so that removing it ends this.
        let (project, id, served) = (self.clone(), swarm.id.clone(), Arc::downgrade(swarm));
        tokio::spawn(async move {
            let mut told: Vec<(String, Message)> = Vec::new();
            while let Some(notice) = notices.next().await {
                let Some(swarm) = served.upgrade() else {
                    break;
                };
                let kept = project.swarms.lock().unwrap().contains_key(&id);
                let tell = match notice {
                    Notice::Keep(message) => {
                        let appended =
                            project
                                .store()
                                .append_swarm_message(&swarm.spec, &id, &message);
                        if kept && let Err(e) = appended.await {
                            log::warn!("keeping a message of the swarm '{id}': {e:#}");
                        }
                        None
                    }
                    Notice::Notify { member, message } => {
                        told.push((member, message));
                        None
                    }
                    Notice::Save => {
                        if !told.is_empty() {
                            swarm.set_stopped(false);
                        }
                        if kept && let Err(e) = project.store().put_swarm(&swarm.record()).await {
                            log::warn!("keeping the swarm '{id}': {e:#}");
                        }
                        Some(None)
                    }
                    Notice::Flush(done) => Some(Some(done)),
                };
                let Some(done) = tell else {
                    continue;
                };
                for (member, message) in told.drain(..) {
                    let Some(to) = swarm.member(&member) else {
                        continue;
                    };
                    if let Err(e) = project.enqueue(&to.agent, &to.session, message).await {
                        log::warn!("notifying the member '{member}': {e}");
                    }
                }
                if let Some(done) = done {
                    let _ = done.send(());
                }
            }
        });
    }

    /// The spec and id of each of its swarms.
    fn swarm_ids(&self) -> Vec<(String, String)> {
        let swarms = self.swarms.lock().unwrap();
        let ids = swarms
            .values()
            .map(|swarm| (swarm.spec.clone(), swarm.id.clone()));
        ids.collect()
    }

    /// Bring back each swarm the store keeps, to go on from where it was: a member whose turn
    /// was cut short, or whose queue holds something, begins a turn. No member of a swarm that
    /// was cancelled begins one. A swarm a member's session of which is gone is left out.
    pub(crate) async fn restore_swarms(&self) {
        let ids = self.store().list_swarms().await.unwrap_or_else(|e| {
            log::warn!("listing the swarms of the project '{}': {e:#}", self.name);
            Vec::new()
        });
        for (spec, id) in ids {
            if self.swarms.lock().unwrap().contains_key(&id) {
                continue;
            }
            let (record, messages) = match self.store().get_swarm(&spec, &id).await {
                Ok(Some(kept)) => kept,
                Ok(None) => continue,
                Err(e) => {
                    log::warn!("reading the swarm '{id}': {e:#}");
                    continue;
                }
            };
            let mut sessions = Vec::with_capacity(record.members.len());
            for member in &record.members {
                let session = self.store().get_session(&member.agent, &member.session);
                if let Ok(Some(session)) = session.await {
                    sessions.push(session);
                }
            }
            if sessions.len() < record.members.len() {
                log::warn!("the swarm '{id}' is left out: a member's session is gone");
                continue;
            }

            let (swarm, notices) = Swarm::restore(record, messages);
            let swarm = Arc::new(swarm);
            (self.swarms.lock().unwrap()).insert(id.clone(), swarm.clone());
            self.serve_swarm(&swarm, notices);
            if swarm.stopped() {
                continue;
            }
            for (member, session) in swarm.members.iter().zip(sessions) {
                self.wake_member(member, &session.state).await;
            }
        }
    }

    /// Begin the turn of `member`, whose session is at `state`, where the process that ran it
    /// stopped with something for it to do.
    async fn wake_member(&self, member: &Member, state: &AgentState) {
        let (agent, id) = (member.agent.as_str(), member.session.as_str());
        // A turn ends on the assistant's message that calls no tool.
        let cut = state.history.last().is_some_and(|last| match last.role {
            MessageRole::User | MessageRole::Tool => true,
            MessageRole::Assistant => {
                (last.tool_calls.as_ref()).is_some_and(|calls| !calls.is_empty())
            }
            _ => false,
        });
        if cut || !state.queue.is_empty() {
            let mut turns = self.turns.lock().await;
            if !turns.contains_key(id) {
                // A turn cut short is begun again as one that failed.
                let running = Running {
                    failures: cut.into(),
                    ..Default::default()
                };
                turns.insert(id.to_owned(), running);
                tokio::spawn(self.next_turn(agent.to_owned(), id.to_owned(), cut));
            }
        }
    }

    /// Every swarm of the spec `spec`, in the order made: refused where neither the spec nor a
    /// swarm of it is kept.
    pub async fn list_swarms(&self, spec: &str) -> Result<Vec<SwarmInfo>, Error> {
        let swarms: Vec<_> = (self.swarms.lock().unwrap().values())
            .filter(|swarm| swarm.spec == spec)
            .cloned()
            .collect();
        if swarms.is_empty() {
            self.get_swarm_spec(spec).await?;
        }
        let mut listed = Vec::with_capacity(swarms.len());
        for swarm in &swarms {
            listed.push(self.swarm_info(swarm).await?);
        }
        Ok(listed)
    }

    /// The swarm `id` of the spec `spec`: its members, and whether each is running.
    pub async fn get_swarm(&self, spec: &str, id: &str) -> Result<SwarmInfo, Error> {
        let swarm = self.swarm(spec, id)?;
        self.swarm_info(&swarm).await
    }

    async fn swarm_info(&self, swarm: &Swarm) -> Result<SwarmInfo, Error> {
        let mut members = Vec::with_capacity(swarm.members.len());
        for member in &swarm.members {
            let running = self.turns.lock().await.contains_key(&member.session);
            let queued = || async {
                let session = self.get_session(&member.agent, &member.session).await?;
                Ok::<_, Error>(!session.state.queue.is_empty())
            };
            let state = match running || queued().await? {
                true => SwarmState::Running,
                false => SwarmState::Idle,
            };
            members.push(MemberInfo {
                name: member.name.clone(),
                agent: member.agent.clone(),
                session: member.session.clone(),
                state,
                error: swarm.error(&member.name),
            });
        }
        let running = (members.iter()).any(|member| member.state == SwarmState::Running);
        Ok(SwarmInfo {
            id: swarm.id.clone(),
            spec: swarm.spec.clone(),
            tags: swarm.tags.clone(),
            members,
            state: match running {
                true => SwarmState::Running,
                false => SwarmState::Idle,
            },
        })
    }

    /// What happens in the sessions of the members of the swarm `id` of the spec `spec` from
    /// now, each with the member it is of, until the swarm is removed.
    pub fn subscribe_swarm(
        &self,
        spec: &str,
        id: &str,
    ) -> Result<impl Stream<Item = SwarmEvent> + Send + use<>, Error> {
        let swarm = self.swarm(spec, id)?;
        let members = swarm.members.iter().map(|member| {
            let member = member.name.clone();
            (self
                .events
                .subscribe(&swarm.member(&member).expect("a member").session))
            .map(move |event| SwarmEvent::Member {
                member: member.clone(),
                event: Box::new(event),
            })
            .boxed()
        });
        let idles = swarm.idles().map(|()| SwarmEvent::Idle).boxed();
        Ok(futures::stream::select_all(members.chain([idles])))
    }

    /// Cancel the turn of every member of the swarm `id` of the spec `spec`, and empty their
    /// queues: no member runs until the next input. Its messenger stays as it is.
    pub async fn cancel_swarm(&self, spec: &str, id: &str) -> Result<(), Error> {
        let swarm = self.swarm(spec, id)?;
        swarm.set_quiet(true);
        swarm.flush().await;
        for member in &swarm.members {
            let (agent, session) = (member.agent.as_str(), member.session.as_str());
            let emptied = self.store().dequeue_messages(agent, session, usize::MAX);
            emptied.await.map_err(Error::Store)?;
            self.cancel(agent, session).await?;
            // What its turn was sent as it was cancelled.
            let emptied = self.store().dequeue_messages(agent, session, usize::MAX);
            emptied.await.map_err(Error::Store)?;
        }
        swarm.flush().await;
        swarm.set_quiet(false);
        swarm.set_stopped(true);
        swarm.settle().await;
        Ok(())
    }

    /// Keep the swarm `id` of the spec `spec` no longer, nor its members' sessions: their turns
    /// are cancelled first.
    pub async fn remove_swarm(&self, spec: &str, id: &str) -> Result<(), Error> {
        let swarm = self.swarm(spec, id)?;
        swarm.set_quiet(true);
        swarm.flush().await;
        for member in &swarm.members {
            let _ = self.cancel(&member.agent, &member.session).await;
            self.remove_session(&member.agent, &member.session).await?;
        }
        self.swarms.lock().unwrap().shift_remove(id);
        self.store()
            .remove_swarm(spec, id)
            .await
            .map_err(Error::Store)?;
        Ok(())
    }

    /// Write a message to the messenger of the swarm `id` of the spec `spec`, as the app.
    pub async fn post_swarm_message(
        &self,
        spec: &str,
        id: &str,
        args: MessengerPostArgs,
    ) -> Result<SwarmMessage, Error> {
        let swarm = self.swarm(spec, id)?;
        let posted = (swarm.messenger()).post(Author::App, args.tags, &args.text);
        swarm.settle().await;
        posted.map_err(Error::InvalidArgs)
    }

    /// The messages of the messenger of the swarm `id` of the spec `spec` that `args` asks for.
    pub fn read_swarm_messages(
        &self,
        spec: &str,
        id: &str,
        args: &MessengerReadArgs,
    ) -> Result<MessengerReadOutput, Error> {
        Ok(self.swarm(spec, id)?.messenger().read(None, args))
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

        let tag = recipe_tag(&spec.image);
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

    /// Its virtx, which its sandboxes are made on and its images kept on.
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

/// `reference` in full, as virtx lists it: a name of no registry is Docker Hub's, in its
/// `library/` where it has no path, and a name of no tag or digest is `:latest`.
fn full_reference(reference: &str) -> String {
    let full = match reference.split_once('/') {
        None => format!("docker.io/library/{reference}"),
        Some((host, _)) if host.contains(['.', ':']) || host == "localhost" => reference.to_owned(),
        Some(_) => format!("docker.io/{reference}"),
    };
    let last = full.rsplit('/').next().unwrap_or_default();
    match last.contains([':', '@']) {
        true => full,
        false => format!("{full}:latest"),
    }
}

/// The tag the image built of `recipe` is kept under: what the recipe declares, hashed, so the
/// same recipe finds it again.
pub(crate) fn recipe_tag(recipe: &virtx::Recipe) -> String {
    let declared = serde_json::to_vec(recipe).expect("a recipe serializes");
    let hash = hex::encode(&Sha256::digest(&declared)[..16]);
    format!("ailoy-recipe:{hash}")
}

#[cfg(test)]
mod tests {
    use ailoy_core::agent::DEFAULT_PROJECT;

    use super::*;
    use crate::tool::r#impl::mcp::tests::served_over_http;

    /// A reference is listed with its registry, Docker Hub's `library/` for a bare name, and
    /// `:latest` where it has no tag or digest.
    #[test]
    fn test_a_reference_in_full() {
        let full = [
            ("alpine", "docker.io/library/alpine:latest"),
            ("ailoy-recipe:0a1b", "docker.io/library/ailoy-recipe:0a1b"),
            ("team/app:1", "docker.io/team/app:1"),
            ("ghcr.io/team/app:1", "ghcr.io/team/app:1"),
            ("localhost:5000/app", "localhost:5000/app:latest"),
            ("alpine@sha256:aa", "docker.io/library/alpine@sha256:aa"),
        ];
        for (reference, expected) in full {
            assert_eq!(full_reference(reference), expected, "{reference}");
        }
    }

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
