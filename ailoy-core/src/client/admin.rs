use std::{io, process::Command};

use futures::{Stream, StreamExt as _};
use http_body_util::BodyExt as _;
use http_over_x::{
    Auth, Error, full,
    http::{self, HeaderMap, HeaderName, HeaderValue, Method},
    refused, segment, segments,
};

use crate::{
    agent::{
        AgentListOutputItem, AgentPutArgs, AgentState, PROJECT_HEADER, SessionCreateArgs,
        SessionEvent, SessionListOutputItem,
    },
    image::{
        ImageJob, ImageJobLogEntry, ImageListOutputItem, ImagePruneOutput, ImagePullArgs,
        ImageTagPutArgs,
    },
    message::{Message, MessageDeltaOutput},
    model::{ModelKeyPutArgs, ModelListOutputItem},
    project::{
        AppAuth, ProjectCreateArgs, ProjectListOutputItem, ProjectMemberListOutputItem,
        ProjectMemberSetArgs, Role,
    },
    swarm::{
        MessengerPostArgs, MessengerReadArgs, MessengerReadOutput, SwarmEvent, SwarmInfo,
        SwarmMessage, SwarmSpec, SwarmSpecListOutputItem,
    },
    tool::{MCPServerListOutputItem, MCPServerPutArgs, ToolDesc},
    volume::{DirEntry, VolumeCreateArgs, VolumeListOutputItem},
    webhook::{WebhookListOutputItem, WebhookPutArgs},
};

/// What the code that manages a server talks to it with: the tools and models a project is
/// provided, the agents it keeps, and their sessions, each with the sandbox the server makes for
/// it. The project is the one the `ailoy-project` header names, among the headers given or as
/// [`set_project`](Self::set_project) sets it; the default project without one.
pub struct Client {
    inner: http_over_x::Client,
}

impl Client {
    /// Serve `service` in this process, and talk to it over an in-memory pipe: `service` is
    /// the server's admin router. No credentials are sent, and the service is dropped once
    /// the client is. Must be called inside a tokio runtime.
    #[cfg(feature = "embed")]
    pub fn embed<S, B>(service: S) -> Client
    where
        S: tower_service::Service<
                http_over_x::http::Request<hyper::body::Incoming>,
                Response = http_over_x::http::Response<B>,
            > + Clone
            + Send
            + 'static,
        S::Future: Send + 'static,
        S::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
        B: http_body::Body<Data = bytes::Bytes> + Send + 'static,
        B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        let inner = http_over_x::Client::embed(service);
        Client { inner }
    }

    /// Start `command` as the server, and talk to it over its stdin and stdout. Must be called
    /// inside a tokio runtime.
    pub fn spawn(command: Command) -> io::Result<Client> {
        let inner = http_over_x::Client::spawn(command)?;
        Ok(Client { inner })
    }

    /// Reach the server at `url`, its base `http` or `https` URL, sending `auth`, the
    /// credentials it wants, and `headers`, whatever else it asks of each request, with every
    /// request. Refused when a token or a password would go in the clear: over `http` to any
    /// host but this machine.
    pub fn connect(url: &str, auth: Auth, headers: HeaderMap) -> Result<Client, Error> {
        let inner = http_over_x::Client::connect(url, auth, headers)?;
        Ok(Client { inner })
    }

    /// Name `project` in each request from now on, in place of an `ailoy-project` among the
    /// headers given; with `None`, the one among those headers, or the default project. Refused
    /// for a name no header carries.
    pub fn set_project(&self, project: Option<&str>) -> Result<(), Error> {
        let value = project.map(HeaderValue::from_str).transpose();
        let value = value.map_err(|e| Error::Client(format!("not a project's name: {e}")))?;
        let name = HeaderName::from_static(PROJECT_HEADER);
        self.inner.set_header(name, value);
        Ok(())
    }

    /// Every project this client's caller has a role in, with that role; every project, for the
    /// server's admin.
    pub async fn list_project(&self) -> Result<Vec<ProjectListOutputItem>, Error> {
        self.inner.get("/projects/").await
    }

    /// Make the project `name`, its owner the caller, where they are a member's sign-in's user.
    /// Refused for a name a project here has.
    pub async fn create_project(
        &self,
        name: impl Into<String>,
    ) -> Result<ProjectListOutputItem, Error> {
        let args = ProjectCreateArgs { name: name.into() };
        self.inner.post("/projects/", &args).await
    }

    /// Remove the project `name`, its agents and their sessions and sandboxes, where the caller
    /// owns it.
    pub async fn remove_project(&self, name: impl AsRef<str>) -> Result<(), Error> {
        let path = format!("/projects/{}", segment(name.as_ref()));
        self.inner.delete(&path).await
    }

    /// How the app users of the project `name` sign in, where the caller is a member: none,
    /// where it lets none in.
    pub async fn get_app_auth(&self, name: impl AsRef<str>) -> Result<Option<AppAuth>, Error> {
        let path = format!("/projects/{}/app-auth", segment(name.as_ref()));
        self.inner.get(&path).await
    }

    /// Let the app users of the project `name` sign in as `auth` says, where the caller owns
    /// it. Refused for an issuer or a key set at no `https` URL, but on the server's loopback,
    /// and where the server does not fetch the issuer's keys as it is set.
    pub async fn set_app_auth(
        &self,
        name: impl AsRef<str>,
        auth: &AppAuth,
    ) -> Result<AppAuth, Error> {
        let path = format!("/projects/{}/app-auth", segment(name.as_ref()));
        self.inner.put(&path, auth).await
    }

    /// Let no app's user of the project `name` in, where the caller owns it.
    pub async fn remove_app_auth(&self, name: impl AsRef<str>) -> Result<(), Error> {
        let path = format!("/projects/{}/app-auth", segment(name.as_ref()));
        self.inner.delete(&path).await
    }

    /// The members of the project `name`, where the caller is one.
    pub async fn list_project_member(
        &self,
        name: impl AsRef<str>,
    ) -> Result<Vec<ProjectMemberListOutputItem>, Error> {
        let path = format!("/projects/{}/members/", segment(name.as_ref()));
        self.inner.get(&path).await
    }

    /// Give `user` `role` in the project `name`, where the caller owns it.
    pub async fn set_project_member(
        &self,
        name: impl AsRef<str>,
        user: impl AsRef<str>,
        role: Role,
    ) -> Result<ProjectMemberListOutputItem, Error> {
        let (name, user) = (segment(name.as_ref()), segment(user.as_ref()));
        let path = format!("/projects/{name}/members/{user}");
        self.inner.put(&path, &ProjectMemberSetArgs { role }).await
    }

    /// Take `user`'s role in the project `name` away, where the caller owns it: refused where
    /// it would leave the project with no owner.
    pub async fn remove_project_member(
        &self,
        name: impl AsRef<str>,
        user: impl AsRef<str>,
    ) -> Result<(), Error> {
        let (name, user) = (segment(name.as_ref()), segment(user.as_ref()));
        self.inner
            .delete(&format!("/projects/{name}/members/{user}"))
            .await
    }

    /// Every tool the server provides, as it describes each to a model. A spec names the ones
    /// its agent uses.
    pub async fn list_tool(&self) -> Result<Vec<ToolDesc>, Error> {
        self.inner.get("/tools").await
    }

    /// Every org whose models the server makes. A spec names one of their models.
    pub async fn list_model(&self) -> Result<Vec<ModelListOutputItem>, Error> {
        self.inner.get("/models").await
    }

    /// Call the project's models of `org` with `key`, in place of one it had. Refused where
    /// the server makes them with no key given them.
    pub async fn put_model_key(
        &self,
        org: impl AsRef<str>,
        key: impl Into<String>,
    ) -> Result<ModelListOutputItem, Error> {
        let path = format!("/models/{}/key", segment(org.as_ref()));
        let args = ModelKeyPutArgs { key: key.into() };
        self.inner.put(&path, &args).await
    }

    /// Keep no key for the project's models of `org`, which are then refused.
    pub async fn remove_model_key(&self, org: impl AsRef<str>) -> Result<(), Error> {
        let path = format!("/models/{}/key", segment(org.as_ref()));
        self.inner.delete(&path).await
    }

    /// Every MCP server the project is given the tools of.
    pub async fn list_mcp_server(&self) -> Result<Vec<MCPServerListOutputItem>, Error> {
        self.inner.get("/mcp-servers/").await
    }

    /// Give the project the tools of the MCP server `args` describes, as `{name}__{tool}`, in
    /// place of one under `name`, kept and reached again as the server is. Refused as the
    /// server is not reached, or does not answer as an MCP server.
    pub async fn put_mcp_server(
        &self,
        name: impl AsRef<str>,
        args: &MCPServerPutArgs,
    ) -> Result<MCPServerListOutputItem, Error> {
        let path = format!("/mcp-servers/{}", segment(name.as_ref()));
        self.inner.put(&path, args).await
    }

    /// Give the project the tools of the MCP server `name` no longer.
    pub async fn remove_mcp_server(&self, name: impl AsRef<str>) -> Result<(), Error> {
        let path = format!("/mcp-servers/{}", segment(name.as_ref()));
        self.inner.delete(&path).await
    }

    /// Every webhook the project keeps, none with its secret.
    pub async fn list_webhooks(&self) -> Result<Vec<WebhookListOutputItem>, Error> {
        self.inner.get("/webhooks/").await
    }

    /// Keep the webhook `args` describes under `name`, in place of one already there: the
    /// project sends it the events it takes from now, each signed with its secret.
    pub async fn put_webhook(
        &self,
        name: impl AsRef<str>,
        args: &WebhookPutArgs,
    ) -> Result<WebhookListOutputItem, Error> {
        let path = format!("/webhooks/{}", segment(name.as_ref()));
        self.inner.put(&path, args).await
    }

    /// Send the webhook `name` nothing more, nor keep it.
    pub async fn remove_webhook(&self, name: impl AsRef<str>) -> Result<(), Error> {
        let path = format!("/webhooks/{}", segment(name.as_ref()));
        self.inner.delete(&path).await
    }

    /// Every agent the server keeps.
    pub async fn list_agent(&self) -> Result<Vec<AgentListOutputItem>, Error> {
        self.inner.get("/agents/").await
    }

    /// Keep the agent `args` describes under `name`, in place of one already there, whose
    /// sessions stay. Refused when the server lacks a tool the spec names.
    pub async fn put_agent(
        &self,
        name: impl AsRef<str>,
        args: &AgentPutArgs,
    ) -> Result<AgentListOutputItem, Error> {
        let path = format!("/agents/{}", segment(name.as_ref()));
        self.inner.put(&path, args).await
    }

    /// The agent `name`.
    pub async fn get_agent(&self, name: impl AsRef<str>) -> Result<AgentListOutputItem, Error> {
        let path = format!("/agents/{}", segment(name.as_ref()));
        self.inner.get(&path).await
    }

    /// Keep the agent `name` no longer, nor its sessions and their sandboxes.
    pub async fn remove_agent(&self, name: impl AsRef<str>) -> Result<(), Error> {
        let path = format!("/agents/{}", segment(name.as_ref()));
        self.inner.delete(&path).await
    }

    /// Start a session of the agent `agent`, as `args` describes it, with the sandbox the spec
    /// names made on the server's virtx. The answer is its state, whose id, made by the server,
    /// the session is known by. Refused when the spec's sandbox mounts a volume of its user and
    /// `args` names none, and as virtx refuses making it.
    pub async fn create_session(
        &self,
        agent: impl AsRef<str>,
        args: &SessionCreateArgs,
    ) -> Result<AgentState, Error> {
        let path = format!("/agents/{}/sessions/", segment(agent.as_ref()));
        self.inner.post(&path, args).await
    }

    /// Every session of the agent `agent`.
    pub async fn list_session(
        &self,
        agent: impl AsRef<str>,
    ) -> Result<Vec<SessionListOutputItem>, Error> {
        let path = format!("/agents/{}/sessions/", segment(agent.as_ref()));
        self.inner.get(&path).await
    }

    /// The state of the session `id` of the agent `agent`.
    pub async fn get_session(
        &self,
        agent: impl AsRef<str>,
        id: impl AsRef<str>,
    ) -> Result<AgentState, Error> {
        let (agent, id) = (segment(agent.as_ref()), segment(id.as_ref()));
        let path = format!("/agents/{agent}/sessions/{id}");
        self.inner.get(&path).await
    }

    /// Keep the session `id` of the agent `agent` no longer, nor its sandbox.
    pub async fn remove_session(
        &self,
        agent: impl AsRef<str>,
        id: impl AsRef<str>,
    ) -> Result<(), Error> {
        let (agent, id) = (segment(agent.as_ref()), segment(id.as_ref()));
        let path = format!("/agents/{agent}/sessions/{id}");
        self.inner.delete(&path).await
    }

    /// Every tag on the images of the project's virtx, each with the agents whose sandboxes
    /// are made of it.
    pub async fn list_images(&self) -> Result<Vec<ImageListOutputItem>, Error> {
        self.inner.get("/images/").await
    }

    /// Remove the image `reference` names (`name:tag` or `name@algorithm:hex`) from the
    /// project's virtx, and every tag on it in that name. One a sandbox or a build uses is
    /// refused `409`, with nothing removed.
    pub async fn remove_image(&self, reference: impl AsRef<str>) -> Result<(), Error> {
        let path = format!("/images/{}", segment(reference.as_ref()));
        self.inner.delete(&path).await
    }

    /// Point the tag `target` (`name:tag`) at the image `source` names on the project's virtx,
    /// moving it if it is in use; the tag as it is then listed.
    pub async fn tag_image(
        &self,
        target: impl AsRef<str>,
        source: impl Into<String>,
    ) -> Result<ImageListOutputItem, Error> {
        let path = format!("/images/tags/{}", segment(target.as_ref()));
        let args = ImageTagPutArgs {
            source: source.into(),
        };
        self.inner.put(&path, &args).await
    }

    /// Remove the tag `reference` (`name:tag`) from the project's virtx, leaving the image it
    /// points at. The last tag of an image a sandbox or a build uses is refused `409`.
    pub async fn untag_image(&self, reference: impl AsRef<str>) -> Result<(), Error> {
        let path = format!("/images/tags/{}", segment(reference.as_ref()));
        self.inner.delete(&path).await
    }

    /// Delete each image of the project's virtx that no tag points at and no sandbox uses.
    pub async fn prune_images(&self) -> Result<ImagePruneOutput, Error> {
        self.inner
            .post("/images/prune", &serde_json::json!({}))
            .await
    }

    /// Every image job the project's virtx holds: the pulls and builds running, and those
    /// ended it has not forgotten.
    pub async fn list_image_jobs(&self) -> Result<Vec<ImageJob>, Error> {
        self.inner.get("/images/jobs/").await
    }

    /// Start pulling `reference` from its registry onto the project's virtx, anonymously.
    pub async fn pull_image(&self, reference: impl Into<String>) -> Result<ImageJob, Error> {
        let args = ImagePullArgs {
            reference: reference.into(),
        };
        self.inner.post("/images/jobs/pull/", &args).await
    }

    /// Cancel the image job `id` if it runs, and forget it.
    pub async fn remove_image_job(&self, id: impl AsRef<str>) -> Result<(), Error> {
        let path = format!("/images/jobs/{}", segment(id.as_ref()));
        self.inner.delete(&path).await
    }

    /// The log of the image job `id`, from its start, until how it ended; a failure to read it
    /// is its last item.
    pub fn image_job_log<'a>(
        &'a self,
        id: impl AsRef<str>,
    ) -> impl Stream<Item = Result<ImageJobLogEntry, Error>> + Send + 'a {
        let path = format!("/images/jobs/{}/events", segment(id.as_ref()));
        super::events(&self.inner, path).map(|event| match event? {
            (Some(name), data) if name == "error" => Err(super::failed(&data.to_string())),
            (_, data) => serde_json::from_value(data).map_err(|e| Error::Client(e.to_string())),
        })
    }

    /// Start building the image the sandbox of the agent `name`'s sessions is made of, ahead
    /// of a session that would otherwise wait on it.
    pub async fn build_agent_image(&self, name: impl AsRef<str>) -> Result<ImageJob, Error> {
        let path = format!("/agents/{}/image", segment(name.as_ref()));
        self.inner.post(&path, &serde_json::json!({})).await
    }

    /// Every volume of the project's virtx, each with the agents whose sandboxes mount it.
    pub async fn list_volumes(&self) -> Result<Vec<VolumeListOutputItem>, Error> {
        self.inner.get("/volumes/").await
    }

    /// Make an empty volume on the project's virtx under `name`, or one virtx picks.
    pub async fn create_volume(
        &self,
        name: Option<impl Into<String>>,
    ) -> Result<VolumeListOutputItem, Error> {
        let args = VolumeCreateArgs {
            name: name.map(Into::into),
        };
        self.inner.post("/volumes/", &args).await
    }

    /// Delete the volume `name` and everything in it.
    pub async fn remove_volume(&self, name: impl AsRef<str>) -> Result<(), Error> {
        let path = format!("/volumes/{}", segment(name.as_ref()));
        self.inner.delete(&path).await
    }

    /// The entries of the directory at `path` in the volume `name`, directories first, then by
    /// name; the empty path is its root.
    pub async fn read_volume_dir(
        &self,
        name: impl AsRef<str>,
        path: impl AsRef<str>,
    ) -> Result<Vec<DirEntry>, Error> {
        let path = volume_path(name.as_ref(), "dir", path.as_ref());
        self.inner.get(&path).await
    }

    /// Create the directory at `path` in the volume `name`, whose parent must exist.
    pub async fn create_volume_dir(
        &self,
        name: impl AsRef<str>,
        path: impl AsRef<str>,
    ) -> Result<(), Error> {
        let path = volume_path(name.as_ref(), "dir", path.as_ref());
        self.send_bytes(Method::PUT, &path, Vec::new())
            .await
            .map(drop)
    }

    /// The whole file at `path` in the volume `name`.
    pub async fn read_volume_file(
        &self,
        name: impl AsRef<str>,
        path: impl AsRef<str>,
    ) -> Result<Vec<u8>, Error> {
        let path = volume_path(name.as_ref(), "files", path.as_ref());
        self.send_bytes(Method::GET, &path, Vec::new()).await
    }

    /// Write `content` as the whole file at `path` in the volume `name`, over what is there.
    /// Its parent directory must exist.
    pub async fn write_volume_file(
        &self,
        name: impl AsRef<str>,
        path: impl AsRef<str>,
        content: impl Into<Vec<u8>>,
    ) -> Result<(), Error> {
        let path = volume_path(name.as_ref(), "files", path.as_ref());
        self.send_bytes(Method::PUT, &path, content.into())
            .await
            .map(drop)
    }

    /// Remove what is at `path` in the volume `name`: a directory with everything in it.
    pub async fn remove_volume_file(
        &self,
        name: impl AsRef<str>,
        path: impl AsRef<str>,
    ) -> Result<(), Error> {
        let path = volume_path(name.as_ref(), "files", path.as_ref());
        self.inner.delete(&path).await
    }

    /// Send `method` to `path` with `body` as raw bytes, and answer the body of a success.
    async fn send_bytes(
        &self,
        method: Method,
        path: &str,
        body: Vec<u8>,
    ) -> Result<Vec<u8>, Error> {
        let request = http::Request::builder()
            .method(method)
            .uri(path)
            .header(http::header::CONTENT_TYPE, "application/octet-stream")
            .body(full(body))
            .map_err(|e| Error::Client(format!("not a request: {e}")))?;
        let response = self.inner.send(request).await?;
        if !response.status().is_success() {
            return Err(refused(response).await);
        }
        let body = response.into_body().collect().await;
        let body = body.map_err(|e| Error::Transport(format!("reading the response: {e}")))?;
        Ok(body.to_bytes().to_vec())
    }

    /// Every swarm's spec the project keeps.
    pub async fn list_swarm_specs(&self) -> Result<Vec<SwarmSpecListOutputItem>, Error> {
        self.inner.get("/swarms/").await
    }

    /// Keep the swarm's spec `spec` under `name`, in place of one already there, to make
    /// swarms of. Its agents are looked for as a swarm is made of it.
    pub async fn put_swarm_spec(
        &self,
        name: impl AsRef<str>,
        spec: &SwarmSpec,
    ) -> Result<SwarmSpecListOutputItem, Error> {
        let path = format!("/swarms/{}", segment(name.as_ref()));
        self.inner.put(&path, spec).await
    }

    /// The swarm's spec `name`.
    pub async fn get_swarm_spec(
        &self,
        name: impl AsRef<str>,
    ) -> Result<SwarmSpecListOutputItem, Error> {
        let path = format!("/swarms/{}", segment(name.as_ref()));
        self.inner.get(&path).await
    }

    /// Keep the swarm's spec `name` no longer. The swarms made of it stay.
    pub async fn remove_swarm_spec(&self, name: impl AsRef<str>) -> Result<(), Error> {
        let path = format!("/swarms/{}", segment(name.as_ref()));
        self.inner.delete(&path).await
    }

    /// Make a swarm of the spec `spec`, each member with a session of its agent.
    pub async fn create_swarm(&self, spec: impl AsRef<str>) -> Result<SwarmInfo, Error> {
        let path = format!("/swarms/{}/sessions/", segment(spec.as_ref()));
        self.inner.post(&path, &serde_json::json!({})).await
    }

    /// Every swarm of the spec `spec`, in the order made.
    pub async fn list_swarms(&self, spec: impl AsRef<str>) -> Result<Vec<SwarmInfo>, Error> {
        let path = format!("/swarms/{}/sessions/", segment(spec.as_ref()));
        self.inner.get(&path).await
    }

    /// The swarm `id` of the spec `spec`: its members, and whether each is running.
    pub async fn get_swarm(
        &self,
        spec: impl AsRef<str>,
        id: impl AsRef<str>,
    ) -> Result<SwarmInfo, Error> {
        self.inner.get(&swarm_path(spec, id, "")).await
    }

    /// Remove the swarm `id` of the spec `spec` with its members' sessions.
    pub async fn remove_swarm(
        &self,
        spec: impl AsRef<str>,
        id: impl AsRef<str>,
    ) -> Result<(), Error> {
        self.inner.delete(&swarm_path(spec, id, "")).await
    }

    /// Cancel the turn of every member of the swarm `id` of the spec `spec`, and empty their
    /// queues.
    pub async fn cancel_swarm(
        &self,
        spec: impl AsRef<str>,
        id: impl AsRef<str>,
    ) -> Result<(), Error> {
        let path = swarm_path(spec, id, "/cancel");
        self.inner.post_empty(&path, &()).await
    }

    /// What happens in the sessions of the members of the swarm `id` of the spec `spec` from
    /// now, each with the member it is of. Nothing before is sent again, and the stream stays
    /// open until dropped or the swarm is removed.
    pub fn subscribe_swarm<'a>(
        &'a self,
        spec: impl AsRef<str>,
        id: impl AsRef<str>,
    ) -> impl Stream<Item = Result<SwarmEvent, Error>> + Send + 'a {
        super::swarm_events(&self.inner, swarm_path(spec, id, "/events"))
    }

    /// Write a message to the messenger of the swarm `id` of the spec `spec`, as the app: a
    /// member its text names as `@name` is told, and starts a turn where it has none running.
    pub async fn post_swarm_message(
        &self,
        spec: impl AsRef<str>,
        id: impl AsRef<str>,
        args: &MessengerPostArgs,
    ) -> Result<SwarmMessage, Error> {
        let path = swarm_path(spec, id, "/messages");
        self.inner.post(&path, args).await
    }

    /// The messages of the messenger of the swarm `id` of the spec `spec` that `args` asks
    /// for, in the order written.
    pub async fn read_swarm_messages(
        &self,
        spec: impl AsRef<str>,
        id: impl AsRef<str>,
        args: &MessengerReadArgs,
    ) -> Result<MessengerReadOutput, Error> {
        let mut query = Vec::new();
        if let Some(after) = args.after {
            query.push(format!("after={after}"));
        }
        if let Some(limit) = args.limit {
            query.push(format!("limit={limit}"));
        }
        if let Some(tag) = &args.tag {
            let tag = serde_json::to_value(tag).unwrap_or_default();
            query.push(format!("tag={}", segment(tag.as_str().unwrap_or_default())));
        }
        let path = swarm_path(spec, id, "/messages");
        self.inner.get(&format!("{path}?{}", query.join("&"))).await
    }

    /// Cancel the turn running in the session `id` of the agent `agent`: answers once the
    /// session has none running, its turn's stream ended on an error of code `cancelled`.
    pub async fn cancel_session(
        &self,
        agent: impl AsRef<str>,
        id: impl AsRef<str>,
    ) -> Result<(), Error> {
        let (agent, id) = (segment(agent.as_ref()), segment(id.as_ref()));
        let path = format!("/agents/{agent}/sessions/{id}/cancel");
        self.inner.post_empty(&path, &()).await
    }

    /// Run one turn of the session `id` of the agent `agent` on `query`, and stream what it
    /// produces: the model's output as it is generated, and each tool's result whole, one delta
    /// each. The server keeps the session's history once the turn ends, read or not. Sent
    /// while the session has a turn running, `query` waits and what is streamed is the turn that
    /// takes it.
    pub fn run_stream<'a>(
        &'a self,
        agent: impl AsRef<str>,
        id: impl AsRef<str>,
        query: &Message,
    ) -> impl Stream<Item = Result<MessageDeltaOutput, Error>> + Send + 'a {
        let (agent, id) = (segment(agent.as_ref()), segment(id.as_ref()));
        super::run_stream(
            &self.inner,
            format!("/agents/{agent}/sessions/{id}"),
            query,
            false,
        )
    }

    /// What happens in the session `id` of the agent `agent` from now, whoever begins its
    /// turns: each turn's start, what it produces, and its end. Nothing before is sent again,
    /// and the stream stays open, with no turn running too, until dropped or the session is
    /// removed.
    pub fn subscribe_session<'a>(
        &'a self,
        agent: impl AsRef<str>,
        id: impl AsRef<str>,
    ) -> impl Stream<Item = Result<SessionEvent, Error>> + Send + 'a {
        let (agent, id) = (segment(agent.as_ref()), segment(id.as_ref()));
        let path = format!("/agents/{agent}/sessions/{id}/events");
        super::session_events(&self.inner, path)
    }

    /// [`run_stream`](Self::run_stream), the turn the session has running cancelled first: its
    /// stream ends as cancelled, and the turn on `query` takes its place.
    pub fn interrupt_stream<'a>(
        &'a self,
        agent: impl AsRef<str>,
        id: impl AsRef<str>,
        query: &Message,
    ) -> impl Stream<Item = Result<MessageDeltaOutput, Error>> + Send + 'a {
        let (agent, id) = (segment(agent.as_ref()), segment(id.as_ref()));
        super::run_stream(
            &self.inner,
            format!("/agents/{agent}/sessions/{id}"),
            query,
            true,
        )
    }
}

/// A client of the server `inner` reaches, however it was made.
impl From<http_over_x::Client> for Client {
    fn from(inner: http_over_x::Client) -> Self {
        Client { inner }
    }
}

/// The path of the swarm `id` of the spec `spec`, followed by `rest`.
fn swarm_path(spec: impl AsRef<str>, id: impl AsRef<str>, rest: &str) -> String {
    let (spec, id) = (segment(spec.as_ref()), segment(id.as_ref()));
    format!("/swarms/{spec}/sessions/{id}{rest}")
}

/// The path of `path` under `kind` (`dir` or `files`) of the volume `name`.
fn volume_path(name: &str, kind: &str, path: &str) -> String {
    format!("/volumes/{}/{kind}/{}", segment(name), segments(path))
}
