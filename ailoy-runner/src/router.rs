//! The two HTTP APIs that serve [`Projects`]: [`admin_router`] to `ailoy_core::Client`, and
//! [`router`] to `ailoy_core::AppClient`. Each request reaches the [`Project`] its
//! `ailoy-project` header names, the default project without one, and its handler asks that
//! project; what is here is the protocol's: the paths, the args read, and how a refusal is
//! answered.

use std::{convert::Infallible, sync::Arc};

use ailoy_core::{
    agent::{
        AgentListOutputItem, AgentPutArgs, AgentState, AppSessionCreateArgs, DEFAULT_PROJECT,
        PROJECT_HEADER, Refusal, SessionCreateArgs, SessionListOutputItem,
    },
    image::{ImageJob, ImageListOutputItem, ImagePruneOutput, ImagePullArgs, ImageTagPutArgs},
    message::Message,
    model::{INTERRUPT_HEADER, MODEL_KEY_HEADER, ModelKeyPutArgs, ModelListOutputItem},
    project::{
        AppAuth, ProjectCreateArgs, ProjectListOutputItem, ProjectMemberListOutputItem,
        ProjectMemberSetArgs, Role,
    },
    swarm::{
        MessengerPostArgs, MessengerReadArgs, MessengerReadOutput, SwarmInfo, SwarmSpec,
        SwarmSpecListOutputItem,
    },
    tool::{MCPServerListOutputItem, MCPServerPutArgs, ToolDesc},
    volume::{DirEntry, VolumeCreateArgs, VolumeListOutputItem},
    webhook::{WebhookListOutputItem, WebhookPutArgs},
};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, FromRequestParts, Path, Query, State},
    http::{HeaderMap, StatusCode, header, request::Parts},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures::StreamExt as _;
use serde_json::json;

use crate::{
    membership::Caller,
    project::{Cancelled, Error, Project, Projects},
};

/// What `projects` serve to an app, `ailoy_core::AppClient`: a session started of an agent a
/// project keeps, as the user its sign-in names by the bearer token sent, with the sandbox its
/// spec names; and the user's own sessions alone reached. Its paths are none of
/// [`admin_router`]'s, so one server may serve both merged, or each to its own listener.
pub fn router(projects: Arc<Projects>) -> Router {
    Router::new()
        .route("/sessions/", post(create_app_session))
        .route(
            "/sessions/{id}",
            get(get_app_session)
                .post(run_app)
                .delete(remove_app_session),
        )
        .route("/sessions/{id}/cancel", post(cancel_app))
        .route("/sessions/{id}/events", get(subscribe_app))
        .with_state(projects)
}

/// What `projects` serve to the code that manages them, `ailoy_core::Client`, as each request's
/// [`Caller`] may: the projects and their members, and in a project the tools and
/// models a project is provided, the keys its models are called with, the MCP servers it is given the tools of, the agents it keeps, and their sessions, each with the sandbox
/// made for it on the project's virtx; the images on that virtx, and the jobs that build them;
/// its volumes and their files; and its swarms, each with its messenger.
pub fn admin_router(projects: Arc<Projects>) -> Router {
    Router::new()
        .route("/projects/", get(list_projects).post(create_project))
        .route("/projects/{name}", axum::routing::delete(remove_project))
        .route(
            "/projects/{name}/app-auth",
            get(get_app_auth).put(set_app_auth).delete(remove_app_auth),
        )
        .route("/projects/{name}/members/", get(list_members))
        .route(
            "/projects/{name}/members/{user}",
            axum::routing::put(set_member).delete(remove_member),
        )
        .route("/tools", get(list_tools))
        .route("/models", get(list_models))
        .route(
            "/models/{org}/key",
            axum::routing::put(put_model_key).delete(remove_model_key),
        )
        .route("/mcp-servers/", get(list_mcp_servers))
        .route(
            "/mcp-servers/{name}",
            axum::routing::put(put_mcp_server).delete(remove_mcp_server),
        )
        .route("/webhooks/", get(list_webhooks))
        .route(
            "/webhooks/{name}",
            axum::routing::put(put_webhook).delete(remove_webhook),
        )
        .route("/agents/", get(list_agents))
        .route(
            "/agents/{name}",
            get(get_agent).put(put_agent).delete(remove_agent),
        )
        .route(
            "/agents/{name}/sessions/",
            post(create_session).get(list_sessions),
        )
        .route(
            "/agents/{name}/sessions/{id}",
            get(get_session).post(run).delete(remove_session),
        )
        .route("/agents/{name}/image", post(build_agent_image))
        .route("/agents/{name}/sessions/{id}/cancel", post(cancel))
        .route("/agents/{name}/sessions/{id}/events", get(subscribe))
        .route("/images/", get(list_images))
        .route("/images/prune", post(prune_images))
        .route("/images/jobs/", get(list_image_jobs))
        .route("/images/jobs/pull/", post(pull_image))
        .route("/images/jobs/{id}", axum::routing::delete(remove_image_job))
        .route("/images/jobs/{id}/events", get(image_job_log))
        .route(
            "/images/tags/{reference}",
            axum::routing::put(tag_image).delete(untag_image),
        )
        .route("/images/{reference}", axum::routing::delete(remove_image))
        .route("/volumes/", get(list_volumes).post(create_volume))
        .route("/volumes/{name}", axum::routing::delete(remove_volume))
        .route("/volumes/{name}/dir/", get(read_volume_root))
        .route(
            "/volumes/{name}/dir/{*path}",
            get(read_volume_dir).put(create_volume_dir),
        )
        .route(
            "/volumes/{name}/files/{*path}",
            get(read_volume_file)
                .put(write_volume_file)
                .delete(remove_volume_file)
                .layer(DefaultBodyLimit::max(VOLUME_FILE_LIMIT)),
        )
        .route("/swarms/", get(list_swarm_specs))
        .route(
            "/swarms/{name}",
            get(get_swarm_spec)
                .put(put_swarm_spec)
                .delete(remove_swarm_spec),
        )
        .route(
            "/swarms/{name}/sessions/",
            post(create_swarm).get(list_swarms),
        )
        .route(
            "/swarms/{name}/sessions/{id}",
            get(get_swarm).delete(remove_swarm),
        )
        .route("/swarms/{name}/sessions/{id}/cancel", post(cancel_swarm))
        .route("/swarms/{name}/sessions/{id}/events", get(subscribe_swarm))
        .route(
            "/swarms/{name}/sessions/{id}/messages",
            post(post_swarm_message).get(read_swarm_messages),
        )
        .with_state(projects)
}

/// A request not done as asked, as the protocol answers it: its status, and
/// `{"error": {"code", "message"}}`.
pub struct Refused(Box<Response>);

impl Refused {
    fn new(status: StatusCode, code: &str, message: String) -> Self {
        let body = json!({"error": {"code": code, "message": message}});
        Refused(Box::new((status, Json(body)).into_response()))
    }

    /// The args `body` holds.
    fn args<T: serde::de::DeserializeOwned>(body: &Bytes) -> Result<T, Refused> {
        http_over_x::from_body(body)
            .map_err(|why| Refused::new(StatusCode::BAD_REQUEST, "invalid_args", why))
    }
}

impl IntoResponse for Refused {
    fn into_response(self) -> Response {
        *self.0
    }
}

impl From<Error> for Refused {
    fn from(error: Error) -> Self {
        let message = error.to_string();
        let (status, code) = match &error {
            Error::Refused(
                Refusal::NoAgent(_)
                | Refusal::NoSession(_)
                | Refusal::NoSwarm(_)
                | Refusal::NoSwarmSpec(_),
            ) => (StatusCode::NOT_FOUND, "not_found"),
            Error::Refused(Refusal::SwarmMember(_)) => (StatusCode::CONFLICT, "swarm_member"),
            Error::Refused(Refusal::NoTool(_)) => {
                (StatusCode::UNPROCESSABLE_ENTITY, "unknown_tool")
            }
            Error::Refused(Refusal::NoModel(_)) => {
                (StatusCode::UNPROCESSABLE_ENTITY, "unknown_model")
            }
            Error::Refused(Refusal::NoClientKey(_)) => {
                (StatusCode::UNPROCESSABLE_ENTITY, "no_client_key")
            }
            Error::Refused(Refusal::NoUser) | Error::Unusable(_) => {
                (StatusCode::UNPROCESSABLE_ENTITY, "unusable")
            }
            Error::Unauthorized(_) => (StatusCode::UNAUTHORIZED, "unauthorized"),
            Error::InvalidArgs(_) => (StatusCode::BAD_REQUEST, "invalid_args"),
            Error::Forbidden(_) => (StatusCode::FORBIDDEN, "forbidden"),
            Error::Conflict(_) => (StatusCode::CONFLICT, "conflict"),
            Error::NoOwner(_) => (StatusCode::CONFLICT, "no_owner"),
            Error::MCP(_) => (StatusCode::BAD_GATEWAY, "mcp"),
            Error::SignIn(_) => (StatusCode::SERVICE_UNAVAILABLE, "sign_in"),
            Error::NoModelKey => (StatusCode::BAD_REQUEST, "no_model_key"),
            Error::Store(_) => (StatusCode::INTERNAL_SERVER_ERROR, "store"),
            // virtx's own status and code where it refused, `502` where it failed otherwise.
            Error::Virtx(e) => {
                let status = e
                    .status()
                    .and_then(|status| StatusCode::from_u16(status).ok());
                let status = status.unwrap_or(StatusCode::BAD_GATEWAY);
                return Refused::new(status, e.code().unwrap_or("virtx"), message);
            }
        };
        Refused::new(status, code, message)
    }
}

impl From<Refusal> for Refused {
    fn from(refusal: Refusal) -> Self {
        Error::from(refusal).into()
    }
}

/// Who a request is from, as the server's admin listener told it: the admin, for a request
/// with none told, as one served in this process.
impl<S: Send + Sync> FromRequestParts<S> for Caller {
    type Rejection = Infallible;

    async fn from_request_parts(parts: &mut Parts, _: &S) -> Result<Caller, Infallible> {
        Ok(parts
            .extensions
            .get::<Caller>()
            .cloned()
            .unwrap_or(Caller::Admin))
    }
}

/// The project a request's `ailoy-project` header names, the default project without one, as
/// its [`Caller`], where one is told, may reach it as a member; an app's request, whose user its
/// handler asks the project's sign-in of, reaches any here. `400` for a header no name is read
/// from, `403` for a project not here, or not the caller's.
impl FromRequestParts<Arc<Projects>> for Project {
    type Rejection = Refused;

    async fn from_request_parts(
        parts: &mut Parts,
        projects: &Arc<Projects>,
    ) -> Result<Project, Refused> {
        let name = match parts.headers.get(PROJECT_HEADER) {
            Some(name) => name.to_str().map_err(|_| {
                let why = format!("the {PROJECT_HEADER} header is not a project's name");
                Refused::new(StatusCode::BAD_REQUEST, "invalid_args", why)
            })?,
            None => DEFAULT_PROJECT,
        };
        if let Some(caller) = parts.extensions.get::<Caller>() {
            return Ok(projects.get(caller, name, Role::Member).await?);
        }
        let project = projects.reach(name).await.map_err(Error::Store)?;
        project.ok_or_else(|| Error::Forbidden(format!("no project here is {name:?}")).into())
    }
}

async fn list_projects(
    State(projects): State<Arc<Projects>>,
    caller: Caller,
) -> Result<Json<Vec<ProjectListOutputItem>>, Refused> {
    Ok(Json(projects.list(&caller).await?))
}

async fn create_project(
    State(projects): State<Arc<Projects>>,
    caller: Caller,
    body: Bytes,
) -> Result<Response, Refused> {
    let args: ProjectCreateArgs = Refused::args(&body)?;
    let made = projects.create(&caller, &args.name).await?;
    Ok((StatusCode::CREATED, Json(made)).into_response())
}

async fn remove_project(
    State(projects): State<Arc<Projects>>,
    caller: Caller,
    Path(name): Path<String>,
) -> Result<StatusCode, Refused> {
    projects.remove(&caller, &name).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn get_app_auth(
    State(projects): State<Arc<Projects>>,
    caller: Caller,
    Path(name): Path<String>,
) -> Result<Json<Option<AppAuth>>, Refused> {
    Ok(Json(projects.app_auth(&caller, &name).await?))
}

async fn set_app_auth(
    State(projects): State<Arc<Projects>>,
    caller: Caller,
    Path(name): Path<String>,
    body: Bytes,
) -> Result<Json<AppAuth>, Refused> {
    let args: AppAuth = Refused::args(&body)?;
    projects
        .set_app_auth(&caller, &name, Some(args.clone()))
        .await?;
    Ok(Json(args))
}

async fn remove_app_auth(
    State(projects): State<Arc<Projects>>,
    caller: Caller,
    Path(name): Path<String>,
) -> Result<StatusCode, Refused> {
    projects.set_app_auth(&caller, &name, None).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn list_members(
    State(projects): State<Arc<Projects>>,
    caller: Caller,
    Path(name): Path<String>,
) -> Result<Json<Vec<ProjectMemberListOutputItem>>, Refused> {
    Ok(Json(projects.members(&caller, &name).await?))
}

async fn set_member(
    State(projects): State<Arc<Projects>>,
    caller: Caller,
    Path((name, user)): Path<(String, String)>,
    body: Bytes,
) -> Result<Json<ProjectMemberListOutputItem>, Refused> {
    let args: ProjectMemberSetArgs = Refused::args(&body)?;
    projects
        .set_member(&caller, &name, &user, Some(args.role.clone()))
        .await?;
    Ok(Json(ProjectMemberListOutputItem {
        user,
        role: args.role,
    }))
}

async fn remove_member(
    State(projects): State<Arc<Projects>>,
    caller: Caller,
    Path((name, user)): Path<(String, String)>,
) -> Result<StatusCode, Refused> {
    projects.set_member(&caller, &name, &user, None).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn list_models(project: Project) -> Json<Vec<ModelListOutputItem>> {
    Json(project.list_models())
}

async fn put_model_key(
    project: Project,
    Path(org): Path<String>,
    body: Bytes,
) -> Result<Json<ModelListOutputItem>, Refused> {
    let args: ModelKeyPutArgs = Refused::args(&body)?;
    Ok(Json(project.put_model_key(&org, &args.key).await?))
}

async fn remove_model_key(
    project: Project,
    Path(org): Path<String>,
) -> Result<StatusCode, Refused> {
    project.remove_model_key(&org).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn list_tools(project: Project) -> Json<Vec<ToolDesc>> {
    Json(project.list_tools())
}

async fn list_mcp_servers(project: Project) -> Result<Json<Vec<MCPServerListOutputItem>>, Refused> {
    Ok(Json(project.list_mcp_servers().await?))
}

async fn put_mcp_server(
    project: Project,
    Path(name): Path<String>,
    body: Bytes,
) -> Result<Json<MCPServerListOutputItem>, Refused> {
    let args: MCPServerPutArgs = Refused::args(&body)?;
    Ok(Json(project.put_mcp_server(&name, &args).await?))
}

async fn remove_mcp_server(
    project: Project,
    Path(name): Path<String>,
) -> Result<StatusCode, Refused> {
    project.remove_mcp_server(&name).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn list_webhooks(project: Project) -> Json<Vec<WebhookListOutputItem>> {
    Json(project.list_webhooks())
}

async fn put_webhook(
    project: Project,
    Path(name): Path<String>,
    body: Bytes,
) -> Result<Json<WebhookListOutputItem>, Refused> {
    let args: WebhookPutArgs = Refused::args(&body)?;
    Ok(Json(project.put_webhook(&name, &args).await?))
}

async fn remove_webhook(project: Project, Path(name): Path<String>) -> Result<StatusCode, Refused> {
    project.remove_webhook(&name).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn list_agents(project: Project) -> Result<Json<Vec<AgentListOutputItem>>, Refused> {
    Ok(Json(project.list_agents().await?))
}

async fn put_agent(
    project: Project,
    Path(name): Path<String>,
    body: Bytes,
) -> Result<Json<AgentListOutputItem>, Refused> {
    let args: AgentPutArgs = Refused::args(&body)?;
    project.put_agent(&name, &args).await?;
    Ok(Json(AgentListOutputItem::new(name, args)))
}

async fn get_agent(
    project: Project,
    Path(name): Path<String>,
) -> Result<Json<AgentListOutputItem>, Refused> {
    let args = project.get_agent(&name).await?;
    Ok(Json(AgentListOutputItem::new(name, args)))
}

async fn remove_agent(project: Project, Path(name): Path<String>) -> Result<StatusCode, Refused> {
    project.remove_agent(&name).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn build_agent_image(
    project: Project,
    Path(name): Path<String>,
) -> Result<(StatusCode, Json<ImageJob>), Refused> {
    let job = project.build_agent_image(&name).await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

async fn list_images(project: Project) -> Result<Json<Vec<ImageListOutputItem>>, Refused> {
    Ok(Json(project.list_images().await?))
}

async fn remove_image(
    project: Project,
    Path(reference): Path<String>,
) -> Result<StatusCode, Refused> {
    project.remove_image(&reference).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn tag_image(
    project: Project,
    Path(target): Path<String>,
    body: Bytes,
) -> Result<Json<ImageListOutputItem>, Refused> {
    let args: ImageTagPutArgs = Refused::args(&body)?;
    Ok(Json(project.tag_image(&target, &args.source).await?))
}

async fn untag_image(
    project: Project,
    Path(reference): Path<String>,
) -> Result<StatusCode, Refused> {
    project.untag_image(&reference).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn pull_image(
    project: Project,
    body: Bytes,
) -> Result<(StatusCode, Json<ImageJob>), Refused> {
    let args: ImagePullArgs = Refused::args(&body)?;
    let job = project.pull_image(&args.reference).await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

async fn remove_image_job(project: Project, Path(id): Path<String>) -> Result<StatusCode, Refused> {
    project.remove_image_job(&id).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn prune_images(project: Project) -> Result<Json<ImagePruneOutput>, Refused> {
    Ok(Json(project.prune_images().await?))
}

async fn list_image_jobs(project: Project) -> Result<Json<Vec<ImageJob>>, Refused> {
    Ok(Json(project.list_image_jobs().await?))
}

/// The log of the image job `id`, an entry an event, `{"id", "log"}` or `{"id", "end"}` last;
/// a failure to read it is an `error` event, `{"error": {"code", "message"}}`.
async fn image_job_log(project: Project, Path(id): Path<String>) -> Result<Response, Refused> {
    let entries = project.image_job_log(&id).await?;
    Ok(event_stream(entries.map(|entry| match entry {
        Ok(entry) => (
            None,
            serde_json::to_value(&entry).expect("an entry serializes"),
        ),
        Err(e) => {
            let error = json!({"error": {"code": "virtx", "message": format!("{e:#}")}});
            (Some("error"), error)
        }
    })))
}

/// The most a file written to a volume may be: axum's default is 2 MiB.
const VOLUME_FILE_LIMIT: usize = 1 << 30;

async fn list_volumes(project: Project) -> Result<Json<Vec<VolumeListOutputItem>>, Refused> {
    Ok(Json(project.list_volumes().await?))
}

async fn create_volume(
    project: Project,
    body: Bytes,
) -> Result<(StatusCode, Json<VolumeListOutputItem>), Refused> {
    // No body at all asks for a name virtx picks, as `{}` does.
    let args: VolumeCreateArgs = match body.iter().all(u8::is_ascii_whitespace) {
        true => VolumeCreateArgs::default(),
        false => Refused::args(&body)?,
    };
    let volume = project.create_volume(args.name.as_deref()).await?;
    Ok((StatusCode::CREATED, Json(volume)))
}

async fn remove_volume(project: Project, Path(name): Path<String>) -> Result<StatusCode, Refused> {
    project.remove_volume(&name).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn read_volume_root(
    project: Project,
    Path(name): Path<String>,
) -> Result<Json<Vec<DirEntry>>, Refused> {
    Ok(Json(project.read_volume_dir(&name, "").await?))
}

async fn read_volume_dir(
    project: Project,
    Path((name, path)): Path<(String, String)>,
) -> Result<Json<Vec<DirEntry>>, Refused> {
    Ok(Json(project.read_volume_dir(&name, &path).await?))
}

async fn create_volume_dir(
    project: Project,
    Path((name, path)): Path<(String, String)>,
) -> Result<StatusCode, Refused> {
    project.create_volume_dir(&name, &path).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn read_volume_file(
    project: Project,
    Path((name, path)): Path<(String, String)>,
) -> Result<Response, Refused> {
    let content = project.read_volume_file(&name, &path).await?;
    let content_type = [(header::CONTENT_TYPE, "application/octet-stream")];
    Ok((content_type, content).into_response())
}

async fn write_volume_file(
    project: Project,
    Path((name, path)): Path<(String, String)>,
    body: Bytes,
) -> Result<StatusCode, Refused> {
    project.write_volume_file(&name, &path, &body).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn remove_volume_file(
    project: Project,
    Path((name, path)): Path<(String, String)>,
) -> Result<StatusCode, Refused> {
    project.remove_volume_file(&name, &path).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn create_session(
    project: Project,
    Path(agent): Path<String>,
    body: Bytes,
) -> Result<Response, Refused> {
    let args: SessionCreateArgs = Refused::args(&body)?;
    let state = project
        .create_session(&agent, args.history, args.user)
        .await?;
    Ok((StatusCode::CREATED, Json(state)).into_response())
}

async fn list_sessions(
    project: Project,
    Path(agent): Path<String>,
) -> Result<Json<Vec<SessionListOutputItem>>, Refused> {
    Ok(Json(project.list_sessions(&agent).await?))
}

async fn get_session(
    project: Project,
    Path((agent, id)): Path<(String, String)>,
) -> Result<Json<AgentState>, Refused> {
    Ok(Json(project.get_session(&agent, &id).await?.state))
}

async fn remove_session(
    project: Project,
    Path((agent, id)): Path<(String, String)>,
) -> Result<StatusCode, Refused> {
    project.remove_session(&agent, &id).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn run(
    project: Project,
    headers: HeaderMap,
    Path((agent, id)): Path<(String, String)>,
    body: Bytes,
) -> Result<Response, Refused> {
    turn(&project, &headers, &agent, &id, &body).await
}

async fn cancel(
    project: Project,
    Path((agent, id)): Path<(String, String)>,
) -> Result<StatusCode, Refused> {
    project.cancel(&agent, &id).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn list_swarm_specs(project: Project) -> Result<Json<Vec<SwarmSpecListOutputItem>>, Refused> {
    Ok(Json(project.list_swarm_specs().await?))
}

async fn put_swarm_spec(
    project: Project,
    Path(name): Path<String>,
    body: Bytes,
) -> Result<Json<SwarmSpecListOutputItem>, Refused> {
    let spec: SwarmSpec = Refused::args(&body)?;
    project.put_swarm_spec(&name, &spec).await?;
    Ok(Json(SwarmSpecListOutputItem { name, spec }))
}

async fn get_swarm_spec(
    project: Project,
    Path(name): Path<String>,
) -> Result<Json<SwarmSpecListOutputItem>, Refused> {
    let spec = project.get_swarm_spec(&name).await?;
    Ok(Json(SwarmSpecListOutputItem { name, spec }))
}

async fn remove_swarm_spec(
    project: Project,
    Path(name): Path<String>,
) -> Result<StatusCode, Refused> {
    project.remove_swarm_spec(&name).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn create_swarm(project: Project, Path(name): Path<String>) -> Result<Response, Refused> {
    let swarm = project.create_swarm(&name).await?;
    Ok((StatusCode::CREATED, Json(swarm)).into_response())
}

async fn list_swarms(
    project: Project,
    Path(name): Path<String>,
) -> Result<Json<Vec<SwarmInfo>>, Refused> {
    Ok(Json(project.list_swarms(&name).await?))
}

async fn get_swarm(
    project: Project,
    Path((name, id)): Path<(String, String)>,
) -> Result<Json<SwarmInfo>, Refused> {
    Ok(Json(project.get_swarm(&name, &id).await?))
}

async fn remove_swarm(
    project: Project,
    Path((name, id)): Path<(String, String)>,
) -> Result<StatusCode, Refused> {
    project.remove_swarm(&name, &id).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn cancel_swarm(
    project: Project,
    Path((name, id)): Path<(String, String)>,
) -> Result<StatusCode, Refused> {
    project.cancel_swarm(&name, &id).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn post_swarm_message(
    project: Project,
    Path((name, id)): Path<(String, String)>,
    body: Bytes,
) -> Result<Response, Refused> {
    let args: MessengerPostArgs = Refused::args(&body)?;
    let message = project.post_swarm_message(&name, &id, args).await?;
    Ok((StatusCode::CREATED, Json(message)).into_response())
}

async fn read_swarm_messages(
    project: Project,
    Path((name, id)): Path<(String, String)>,
    Query(args): Query<MessengerReadArgs>,
) -> Result<Json<MessengerReadOutput>, Refused> {
    Ok(Json(project.read_swarm_messages(&name, &id, &args)?))
}

async fn create_app_session(
    project: Project,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, Refused> {
    let user = project.app_user(bearer(&headers)).await?;
    let args: AppSessionCreateArgs = Refused::args(&body)?;
    let state = (project.create_session(&args.agent, args.history, Some(user))).await?;
    Ok((StatusCode::CREATED, Json(state)).into_response())
}

async fn get_app_session(
    project: Project,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<AgentState>, Refused> {
    let user = project.app_user(bearer(&headers)).await?;
    let agent = project.agent_of(&user, &id).await?;
    Ok(Json(project.get_session(&agent, &id).await?.state))
}

async fn remove_app_session(
    project: Project,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<StatusCode, Refused> {
    let user = project.app_user(bearer(&headers)).await?;
    let agent = project.agent_of(&user, &id).await?;
    project.remove_session(&agent, &id).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn run_app(
    project: Project,
    headers: HeaderMap,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Response, Refused> {
    let user = project.app_user(bearer(&headers)).await?;
    let agent = project.agent_of(&user, &id).await?;
    turn(&project, &headers, &agent, &id, &body).await
}

async fn subscribe(
    project: Project,
    Path((agent, id)): Path<(String, String)>,
) -> Result<Response, Refused> {
    let events = project.subscribe(&agent, &id).await?;
    Ok(event_stream(
        events.map(|event| (event.name(), event.data())),
    ))
}

async fn subscribe_swarm(
    project: Project,
    Path((name, id)): Path<(String, String)>,
) -> Result<Response, Refused> {
    let events = project.subscribe_swarm(&name, &id)?;
    Ok(event_stream(
        events.map(|event| (event.name(), event.data())),
    ))
}

async fn subscribe_app(
    project: Project,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, Refused> {
    let user = project.app_user(bearer(&headers)).await?;
    let agent = project.agent_of(&user, &id).await?;
    let events = project.subscribe(&agent, &id).await?;
    Ok(event_stream(
        events.map(|event| (event.name(), event.data())),
    ))
}

/// `events`, each its name and data, as an event stream, open until they end: an event with
/// no name, a turn's output, is sent with none.
fn event_stream(
    events: impl futures::Stream<Item = (Option<&'static str>, serde_json::Value)> + Send + 'static,
) -> Response {
    let events = events.map(|(name, data)| {
        let named = name.map_or_else(String::new, |name| format!("event: {name}\n"));
        Ok::<_, Infallible>(Bytes::from(format!("{named}data: {data}\n\n")))
    });
    let body = Body::from_stream(events);
    ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
}

async fn cancel_app(
    project: Project,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<StatusCode, Refused> {
    let user = project.app_user(bearer(&headers)).await?;
    let agent = project.agent_of(&user, &id).await?;
    project.cancel(&agent, &id).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// The bearer token `headers` carry, if they do.
pub(crate) fn bearer(headers: &HeaderMap) -> Option<&str> {
    let authorization = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    authorization.strip_prefix("Bearer ")
}

/// One turn of the session `id` of the agent `agent` on the query `body` holds, its model called
/// with the key `headers` carry where it is the client's, answered as an event stream, one
/// `MessageDeltaOutput` per event; a failure partway is an `error` event,
/// `{"error": {"code", "message"}}`, its code `cancelled` for a turn that was cancelled.
async fn turn(
    project: &Project,
    headers: &HeaderMap,
    agent: &str,
    id: &str,
    body: &Bytes,
) -> Result<Response, Refused> {
    let query: Message = Refused::args(body)?;
    let model_key = headers
        .get(MODEL_KEY_HEADER)
        .and_then(|key| key.to_str().ok());
    let interrupts = (headers.get(INTERRUPT_HEADER)).is_some_and(|value| value == "true");
    let deltas = project.start_stream(agent, id, query, model_key, interrupts);
    let deltas = deltas.await?;
    let events = deltas.map(|delta| {
        let event = match delta {
            Ok(delta) => {
                let data = serde_json::to_string(&delta).expect("a delta serializes");
                format!("data: {data}\n\n")
            }
            Err(e) => {
                let code = match e.is::<Cancelled>() {
                    true => "cancelled",
                    false => "turn_failed",
                };
                let error = json!({"error": {"code": code, "message": format!("{e:#}")}});
                format!("event: error\ndata: {error}\n\n")
            }
        };
        Ok::<_, Infallible>(Bytes::from(event))
    });
    let body = Body::from_stream(events);
    Ok(([(header::CONTENT_TYPE, "text/event-stream")], body).into_response())
}

#[cfg(test)]
pub(crate) mod tests {
    use ailoy_core::{
        AppClient, Client,
        agent::{AgentSpec, SandboxSpec, SessionEvent},
        image::{ImageJobEntry, ImageJobKind},
        message::{FinishReason, MessageDeltaOutput, MessageOutput, Part, Role, into_messages},
        model::{LangModelOptions, ModelKeyProvider, ThinkingEffort},
        swarm::{MemberSpec, MessageTag, SwarmEvent, SwarmState, TagSpec},
        tool::ToolDescBuilder,
        volume::VolumeAgent,
        webhook::{SIGNATURE_HEADER, SWARM_IDLE, TURN_ENDED, TURN_FAILED},
    };
    use futures::{future::BoxFuture, stream::BoxStream};

    use std::sync::{
        Mutex, RwLock,
        atomic::{AtomicUsize, Ordering},
    };

    use ailoy_core::agent::DEFAULT_PROJECT;

    use super::*;
    use crate::{
        agent::AgentProvider,
        membership::MemoryMembership,
        model::{InferLangModel, LangModelSet},
        project::{Project, recipe_tag},
        tool::{ToolFunc, ToolSet},
        tool_func,
    };

    /// `project` alone.
    pub(crate) fn one(project: Project) -> Arc<Projects> {
        Arc::new(Projects::one(project))
    }

    /// Provides one tool, `echo`.
    struct Echo;

    impl ToolSet for Echo {
        fn descs(&self) -> Vec<ToolDesc> {
            vec![
                ToolDescBuilder::new("echo")
                    .description("Say it back")
                    .build(),
            ]
        }

        fn make(&self, _name: &str) -> anyhow::Result<ToolFunc> {
            Ok(tool_func!(|args: Value| -> Value { args }))
        }
    }

    /// A client of a provider with `echo`, served in this process.
    fn client() -> Client {
        let mut provider = AgentProvider::new();
        provider.tools.set(Echo);
        // Models are never made here: an agent is only kept.
        for org in ["anthropic", "openai"] {
            provider.models.set(org, crate::model::Backend::Api);
        }
        let provider = Arc::new(RwLock::new(provider));
        Client::embed(admin_router(one(Project::new(DEFAULT_PROJECT, provider))))
    }

    /// A client of a provider that keeps the agent `a`.
    async fn client_with_agent() -> Client {
        let client = client();
        let args = AgentPutArgs::new(AgentSpec::new("anthropic"));
        client.put_agent("a", &args).await.unwrap();
        client
    }

    #[tokio::test]
    async fn test_the_tools_provided_are_listed() {
        let tools = client().list_tool().await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "echo");
        assert_eq!(tools[0].description.as_deref(), Some("Say it back"));
    }

    #[tokio::test]
    async fn test_an_agent_is_put_listed_and_removed() {
        let client = client();
        let spec = AgentSpec::new("anthropic/claude-sonnet-5-5").tool("echo");
        let args = AgentPutArgs::new(spec).model_key_provider(ModelKeyProvider::Client);

        let put = client.put_agent("image editor", &args).await.unwrap();
        assert_eq!(put.name, "image editor");
        assert_eq!(put.model_key_provider, ModelKeyProvider::Client);

        let got = client.get_agent("image editor").await.unwrap();
        assert_eq!(got.spec.model, "anthropic/claude-sonnet-5-5");
        assert_eq!(got.spec.tools, ["echo"]);
        let agents = client.list_agent().await.unwrap();
        let names: Vec<&str> = agents.iter().map(|agent| agent.name.as_str()).collect();
        assert_eq!(names, ["image editor"]);

        client.remove_agent("image editor").await.unwrap();
        assert!(client.list_agent().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_an_agent_put_again_replaces_the_one_there() {
        let client = client();
        let first = AgentPutArgs::new(AgentSpec::new("anthropic"));
        let second = AgentPutArgs::new(AgentSpec::new("openai"));
        client.put_agent("a", &first).await.unwrap();
        client.put_agent("a", &second).await.unwrap();

        let agents = client.list_agent().await.unwrap();
        assert_eq!(agents.len(), 1);
        assert_eq!(agents[0].spec.model, "openai");
    }

    #[tokio::test]
    async fn test_an_agent_naming_a_tool_nothing_provides_is_refused() {
        let client = client();
        let args = AgentPutArgs::new(AgentSpec::new("anthropic").tools(["echo", "nowhere"]));
        let error = client.put_agent("a", &args).await.err().unwrap();
        assert_eq!(error.status(), Some(422));
        assert_eq!(error.code(), Some("unknown_tool"));
        assert!(error.to_string().contains("nowhere"), "{error}");
        assert!(client.list_agent().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_an_agent_of_a_model_nothing_makes_is_refused() {
        let args = AgentPutArgs::new(AgentSpec::new("nobody/x"));
        let error = client().put_agent("a", &args).await.err().unwrap();
        assert_eq!(error.status(), Some(422));
        assert_eq!(error.code(), Some("unknown_model"));
        assert!(error.to_string().contains("nobody"), "{error}");
    }

    #[tokio::test]
    async fn test_an_agent_of_an_effort_not_known_is_refused() {
        let client = client();
        let spec =
            AgentSpec::new("anthropic").thinking_effort(ThinkingEffort::Other("ultra".into()));
        let error = client
            .put_agent("a", &AgentPutArgs::new(spec))
            .await
            .err()
            .unwrap();
        assert_eq!(error.status(), Some(400));
        assert_eq!(error.code(), Some("invalid_args"));
        assert!(error.to_string().contains("ultra"), "{error}");
        assert!(client.list_agent().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_an_agent_not_kept_is_refused() {
        let error = client().get_agent("none").await.err().unwrap();
        assert_eq!(error.status(), Some(404));
        assert_eq!(error.code(), Some("not_found"));
    }

    #[tokio::test]
    async fn test_removing_an_agent_not_kept_does_nothing() {
        client().remove_agent("none").await.unwrap();
    }

    #[tokio::test]
    async fn test_a_session_is_started_listed_and_removed() {
        let client = client_with_agent().await;
        let hello = Message::new(Role::User).with_contents([Part::text("hello")]);

        let empty = client
            .create_session("a", &SessionCreateArgs::new())
            .await
            .unwrap();
        assert!(empty.history.is_empty());
        let seeded = client
            .create_session("a", &SessionCreateArgs::new().history([hello]))
            .await
            .unwrap();
        assert_ne!(empty.id, seeded.id);

        let got = client.get_session("a", &seeded.id).await.unwrap();
        assert_eq!(got.history.len(), 1);
        assert_eq!(got.history[0].contents[0].as_text(), Some("hello"));
        let listed = client.list_session("a").await.unwrap();
        let counts: Vec<(&str, usize)> = listed
            .iter()
            .map(|session| (session.id.as_str(), session.message_count))
            .collect();
        assert_eq!(counts, [(empty.id.as_str(), 0), (seeded.id.as_str(), 1)]);

        client.remove_session("a", &empty.id).await.unwrap();
        let error = client.get_session("a", &empty.id).await.err().unwrap();
        assert_eq!(error.status(), Some(404));
        assert_eq!(client.list_session("a").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_a_session_of_an_agent_not_kept_is_refused() {
        let client = client();
        let args = SessionCreateArgs::new();
        let error = client.create_session("none", &args).await.err().unwrap();
        assert_eq!(error.status(), Some(404));
        assert_eq!(error.code(), Some("not_found"));
        let error = client.list_session("none").await.err().unwrap();
        assert_eq!(error.status(), Some(404));
    }

    #[tokio::test]
    async fn test_sessions_stay_when_their_agent_is_put_again() {
        let client = client_with_agent().await;
        let session = client
            .create_session("a", &SessionCreateArgs::new())
            .await
            .unwrap();

        let args = AgentPutArgs::new(AgentSpec::new("openai"));
        client.put_agent("a", &args).await.unwrap();
        let state = client.get_session("a", &session.id).await.unwrap();
        assert_eq!(state.id, session.id);
    }

    #[tokio::test]
    async fn test_sessions_go_with_their_agent() {
        let client = client_with_agent().await;
        let session = client
            .create_session("a", &SessionCreateArgs::new())
            .await
            .unwrap();

        client.remove_agent("a").await.unwrap();
        let args = AgentPutArgs::new(AgentSpec::new("anthropic"));
        client.put_agent("a", &args).await.unwrap();
        assert!(client.list_session("a").await.unwrap().is_empty());
        let error = client.get_session("a", &session.id).await.err().unwrap();
        assert_eq!(error.status(), Some(404));
    }

    /// A sandbox of the test image, mounting at `/home/u` each user's own volume, named
    /// `{prefix}-{user}`.
    fn sandbox_args(prefix: Option<&str>) -> SandboxSpec {
        let mut args = SandboxSpec::new(virtx::Recipe::new("python:3.12-slim"));
        args.memory_mib = Some(1024);
        if let Some(prefix) = prefix {
            let volume = json!([{"volume": format!("{prefix}-{{user}}"), "path": "/home/u"}]);
            args.volumes = serde_json::from_value(volume).unwrap();
        }
        args
    }

    /// A session of an agent whose spec names a sandbox needs a virtx to make it on, and a user
    /// where the sandbox mounts a volume of its user.
    #[tokio::test]
    async fn test_a_session_s_sandbox_needs_a_virtx_and_its_user() {
        let client = client();
        let spec = AgentSpec::new("anthropic").sandbox(sandbox_args(None));
        client
            .put_agent("s", &AgentPutArgs::new(spec))
            .await
            .unwrap();
        let error = (client.create_session("s", &SessionCreateArgs::new()).await)
            .err()
            .unwrap();
        assert_eq!(error.status(), Some(422));
        assert!(error.to_string().contains("no virtx"), "{error}");

        let spec = AgentSpec::new("anthropic").sandbox(sandbox_args(Some("home")));
        client
            .put_agent("u", &AgentPutArgs::new(spec))
            .await
            .unwrap();
        let error = (client.create_session("u", &SessionCreateArgs::new()).await)
            .err()
            .unwrap();
        assert_eq!(error.status(), Some(422));
        assert!(error.to_string().contains("of its user"), "{error}");
    }

    /// Answers `pong`, after a pause if `slow`, or fails, or calls the tool `nap`, whatever it
    /// is asked; or, if it `relays`, posts to the messenger what follows the first `say:` of
    /// the message it is asked, its first `+` as `@`. A relaying one fails each time it is
    /// asked a message with `boom` in it, and the first time it is asked one with `flaky` in it.
    struct Parrot {
        fails: bool,
        slow: bool,
        calls: bool,
        relays: bool,
        /// Calls the tool `wait`, which takes a moment, then answers `heard: ` and the user
        /// message that came meanwhile, or `pong` if none did.
        steps: bool,
        /// What it answers: `pong`, unless given.
        says: Option<String>,
    }

    /// How many times a [`Parrot`] failed on `boom`, and on `flaky`.
    static BOOMS: AtomicUsize = AtomicUsize::new(0);
    static FLAKES: AtomicUsize = AtomicUsize::new(0);

    impl InferLangModel for Parrot {
        fn infer(
            &self,
            _: &[Message],
            _: &[ToolDesc],
            _: &LangModelOptions,
        ) -> BoxFuture<'static, anyhow::Result<MessageOutput>> {
            unimplemented!("a turn streams")
        }

        fn infer_stream(
            &self,
            messages: &[Message],
            _: &[ToolDesc],
            _: &LangModelOptions,
        ) -> BoxStream<'static, anyhow::Result<MessageDeltaOutput>> {
            let slow = self.slow;
            let call = |name: &str, args: crate::datatype::Value| {
                Ok(MessageDeltaOutput::from(MessageOutput {
                    message: Message::new(Role::Assistant)
                        .with_tool_calls([Part::function("c1", name, args)]),
                    finish_reason: FinishReason::ToolCall {},
                    usage: None,
                }))
            };
            let asked = messages.last().filter(|last| last.role == Role::User);
            let asked = asked.and_then(|last| last.contents.first()?.as_text());
            let told = |word| self.relays && asked.is_some_and(|asked| asked.contains(word));
            let fails = self.fails
                || (told("boom") && BOOMS.fetch_add(1, Ordering::SeqCst) < usize::MAX)
                || (told("flaky") && FLAKES.fetch_add(1, Ordering::SeqCst) == 0);
            let relayed = asked
                .filter(|_| self.relays)
                .and_then(|asked| Some(asked.split_once("say:")?.1.replacen('+', "@", 1)));
            // In the middle of a turn: a tool's result is before the message it is asked.
            let stepped = messages.len().checked_sub(2).map(|at| &messages[at]);
            let stepped = stepped.is_some_and(|before| before.role == Role::Tool);
            let heard = asked.filter(|_| self.steps && stepped);
            let heard = heard.map(|asked| format!("heard: {asked}"));
            let output = match (fails, self.calls, relayed) {
                (true, ..) => Err(anyhow::anyhow!("no words today")),
                (_, true, _) => call("nap", crate::to_value!({})),
                _ if self.steps && asked.is_some() && !stepped => {
                    call("wait", crate::to_value!({}))
                }
                (_, _, Some(text)) => call("messenger_post", crate::to_value!({"text": text})),
                _ => Ok(MessageDeltaOutput::from(MessageOutput {
                    message: Message::new(Role::Assistant).with_contents([Part::text(
                        (heard.as_deref().or(self.says.as_deref())).unwrap_or("pong"),
                    )]),
                    finish_reason: FinishReason::Stop {},
                    usage: None,
                })),
            };
            Box::pin(futures::stream::once(async move {
                if slow {
                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                }
                output
            }))
        }
    }

    /// The default project of [`parrot_project`].
    pub(crate) fn parrots(spec: AgentSpec, virtx: Option<virtx::Client>) -> Project {
        parrot_project(DEFAULT_PROJECT, spec, virtx)
    }

    /// The project `name`, whose `parrot` org's models are [`Parrot`]s, failing ones under
    /// `parrot/fails`, slow ones under `parrot/slow` and ones that call the tool `nap`, which
    /// does not return, under `parrot/calls`, whose agent `p` is of `spec`, whose
    /// sandboxes are made through `virtx`, and whose apps' users are [`as_user`]'s.
    fn parrot_project(name: &str, spec: AgentSpec, virtx: Option<virtx::Client>) -> Project {
        let mut provider = AgentProvider::new();
        provider.models.set(
            "parrot",
            |_: &str, name: Option<&str>| -> anyhow::Result<Arc<dyn InferLangModel>> {
                Ok(Arc::new(Parrot {
                    fails: name == Some("fails"),
                    slow: name.is_some_and(|name| name.ends_with("slow")),
                    calls: name == Some("calls"),
                    relays: name.is_some_and(|name| name.starts_with("relay")),
                    steps: name == Some("steps"),
                    says: None,
                }))
            },
        );
        provider.tools.set((
            ToolDescBuilder::new("nap")
                .parameters(crate::to_value!({"type": "object", "properties": {}}))
                .build(),
            crate::tool_func!(async |_args: Value| -> Value {
                std::future::pending::<()>().await;
                crate::datatype::Value::Null
            }),
        ));
        provider.tools.set((
            ToolDescBuilder::new("wait")
                .parameters(crate::to_value!({"type": "object", "properties": {}}))
                .build(),
            crate::tool_func!(async |_args: Value| -> Value {
                tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                crate::datatype::Value::Null
            }),
        ));
        // The tools a sandbox brings.
        provider.tools.set(crate::tool::Console);
        provider.tools.set(crate::tool::SwarmTools);
        provider.virtx = virtx;
        let project = Project::new(name, Arc::new(RwLock::new(provider)))
            .with_app_authenticator(Arc::new(as_user));
        futures::executor::block_on(project.store().put_agent("p", &AgentPutArgs::new(spec)))
            .unwrap();
        project
    }

    /// The user `as-<user>` names: a sign-in for tests.
    fn as_user(token: &str) -> Option<String> {
        token.strip_prefix("as-").map(str::to_owned)
    }

    /// A client of `service`, served in this process, sending `token` as its bearer token,
    /// where given.
    fn signed_in(service: Router, token: Option<&str>) -> http_over_x::Client {
        let client = http_over_x::Client::embed(service);
        let value = token.map(|token| format!("Bearer {token}").parse().unwrap());
        client.set_header(header::AUTHORIZATION, value);
        client
    }

    /// A client of [`parrots`] whose agent `p` runs `model`, with a session started.
    async fn parrot_session(model: &str) -> (Client, String) {
        let client = Client::embed(admin_router(one(parrots(AgentSpec::new(model), None))));
        let args = SessionCreateArgs::new();
        let session = client.create_session("p", &args).await.unwrap();
        (client, session.id)
    }

    fn ping() -> Message {
        Message::new(Role::User).with_contents([Part::text("ping")])
    }

    #[tokio::test]
    async fn test_a_turn_streams_its_deltas_and_the_session_keeps_it() {
        let (client, id) = parrot_session("parrot/x").await;
        let deltas = client.run_stream("p", &id, &ping());
        let deltas = deltas.map(|delta| delta.map_err(anyhow::Error::from));
        let messages: Vec<_> = into_messages(deltas).collect().await;
        let messages: Vec<_> = messages.into_iter().map(Result::unwrap).collect();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].message.contents[0].as_text(), Some("pong"));

        let state = client.get_session("p", &id).await.unwrap();
        let roles: Vec<Role> = state.history.iter().map(|m| m.role.clone()).collect();
        assert_eq!(roles, [Role::User, Role::Assistant]);
    }

    /// Makes [`Parrot`]s with a caller's key alone, each answering the key it was made with.
    struct Keyed;

    impl LangModelSet for Keyed {
        fn name(&self) -> String {
            "keyed".to_owned()
        }

        fn make(
            &self,
            _: &str,
            _: Option<&str>,
        ) -> BoxFuture<'static, anyhow::Result<Arc<dyn InferLangModel>>> {
            Box::pin(async { anyhow::bail!("no key of its own") })
        }

        fn takes_key(&self, _: &str) -> bool {
            true
        }

        fn make_with_key(
            &self,
            _: &str,
            _: Option<&str>,
            key: &str,
        ) -> BoxFuture<'static, anyhow::Result<Arc<dyn InferLangModel>>> {
            let says = Some(key.to_owned());
            let parrot = Parrot {
                fails: false,
                slow: false,
                calls: false,
                relays: false,
                steps: false,
                says,
            };
            Box::pin(async move { Ok(Arc::new(parrot) as Arc<dyn InferLangModel>) })
        }
    }

    /// [`parrots`], with the `keyed` org's models made by [`Keyed`], and its agent `k` of
    /// `keyed/x` on the client's key.
    fn keyed() -> Project {
        let project = parrots(AgentSpec::new("parrot/x"), None);
        project
            .provider()
            .write()
            .unwrap()
            .models
            .set("keyed", Keyed);
        let args = AgentPutArgs::new(AgentSpec::new("keyed/x"))
            .model_key_provider(ModelKeyProvider::Client);
        futures::executor::block_on(project.store().put_agent("k", &args)).unwrap();
        project
    }

    /// A project's model key is what its models are called with, in place of the environment's,
    /// until removed; with no environment's keys, as on a server, a model with no key of the
    /// project's is refused.
    #[tokio::test]
    async fn test_a_project_s_model_key_calls_its_models() {
        let project = keyed();
        let args = AgentPutArgs::new(AgentSpec::new("keyed/x"));
        project.store().put_agent("own", &args).await.unwrap();
        let client = Client::embed(admin_router(one(project.clone())));
        /// What the model of a new session of `own` says, or why it failed.
        async fn said(client: &Client) -> Result<String, String> {
            let id = client
                .create_session("own", &SessionCreateArgs::new())
                .await;
            let deltas = client.run_stream("own", &id.unwrap().id, &ping());
            let deltas = deltas.map(|delta| delta.map_err(anyhow::Error::from));
            let messages: Vec<_> = into_messages(deltas).collect().await;
            match &messages[0] {
                Ok(output) => Ok(output.message.contents[0].as_text().unwrap().to_owned()),
                Err(e) => Err(format!("{e:#}")),
            }
        }

        // The environment's: `Keyed` finds none.
        let error = said(&client).await.err().unwrap();
        assert!(error.contains("no key of its own"), "{error}");

        let put = client.put_model_key("keyed", "sk-project").await.unwrap();
        assert!(put.key_set);
        assert_eq!(said(&client).await.unwrap(), "sk-project");
        let error = client.put_model_key("parrot", "sk").await.err().unwrap();
        assert_eq!(error.code(), Some("no_client_key"));

        client.remove_model_key("keyed").await.unwrap();
        project.provider().write().unwrap().models.env_keys = false;
        let error = said(&client).await.err().unwrap();
        assert!(error.contains("no key is set"), "{error}");
    }

    #[tokio::test]
    async fn test_the_orgs_whose_models_are_made_are_listed() {
        let client = Client::embed(admin_router(one(keyed())));
        let models = client.list_model().await.unwrap();
        let listed: Vec<_> = (models.iter())
            .map(|model| (model.org.as_str(), model.backend.as_str(), model.takes_key))
            .collect();
        assert_eq!(
            listed,
            [("parrot", "custom", false), ("keyed", "keyed", true)]
        );
    }

    #[tokio::test]
    async fn test_an_agent_on_the_client_s_key_needs_models_made_with_one() {
        let client = Client::embed(admin_router(one(keyed())));
        let args = AgentPutArgs::new(AgentSpec::new("parrot/x"))
            .model_key_provider(ModelKeyProvider::Client);
        let error = client.put_agent("c", &args).await.err().unwrap();
        assert_eq!(error.status(), Some(422));
        assert_eq!(error.code(), Some("no_client_key"));
    }

    /// A turn of an agent on the client's key runs with the key the client sends, and is
    /// refused without one.
    #[tokio::test]
    async fn test_a_turn_on_the_client_s_key_calls_the_model_with_the_key_sent() {
        let project = keyed();
        let args = AppSessionCreateArgs::new("k");
        let bare = AppClient::over(signed_in(router(one(project.clone())), Some("as-a")), &args)
            .await
            .unwrap();
        let outcomes: Vec<_> = bare.run_stream(&ping()).collect().await;
        let error = outcomes[0].as_ref().err().unwrap();
        assert_eq!(error.status(), Some(400));
        assert_eq!(error.code(), Some("no_model_key"));

        let raw = signed_in(router(one(project.clone())), Some("as-a"));
        let key = header::HeaderValue::from_static("sk-secret");
        raw.set_header(header::HeaderName::from_static(MODEL_KEY_HEADER), Some(key));
        let keyed = AppClient::over(raw, &args).await.unwrap();
        let deltas = keyed.run_stream(&ping());
        let deltas = deltas.map(|delta| delta.map_err(anyhow::Error::from));
        let messages: Vec<_> = into_messages(deltas).collect().await;
        let said = messages[0].as_ref().unwrap().message.contents[0].as_text();
        assert_eq!(said, Some("sk-secret"));
    }

    /// An agent's image is built ahead of its sessions under the tag they look for it by, its
    /// log read to its end; listed with the agent, tagged and untagged, and removed. Without a
    /// sandbox, or a virtx, there is none.
    #[tokio::test]
    async fn test_an_agent_s_image_is_built_listed_and_removed() {
        let virtx = crate::test_sandbox().await.client().clone();
        let built = uuid::Uuid::new_v4().simple().to_string();
        let recipe = virtx::Recipe::new("python:3.12-slim").step(format!("echo {built} > /built"));
        let spec = AgentSpec::new("parrot/x").sandbox(SandboxSpec::new(recipe.clone()));
        let client = Client::embed(admin_router(one(parrots(spec, Some(virtx.clone())))));

        let job = client.build_agent_image("p").await.unwrap();
        assert_eq!(job.reference, recipe_tag(&recipe));
        let log: Vec<_> = client.image_job_log(&job.id).collect().await;
        let end = match &log.last().unwrap().as_ref().unwrap().entry {
            ImageJobEntry::End(end) => end.clone(),
            entry => panic!("not an end: {entry:?}"),
        };
        assert!(end.digest.is_some(), "{log:?}");
        let jobs = client.list_image_jobs().await.unwrap();
        assert!(jobs.iter().any(|listed| listed.id == job.id));

        let images = client.list_images().await.unwrap();
        let image = images.iter().find(|image| image.agents == ["p"]);
        let image = image.unwrap_or_else(|| panic!("{images:?}"));
        assert!(image.reference.ends_with(&job.reference), "{image:?}");
        assert_eq!(image.digest, end.digest.unwrap());
        let base = image.base.as_deref();
        assert_eq!(base, Some("docker.io/library/python:3.12-slim"));
        assert_eq!(
            images
                .iter()
                .filter(|image| !image.agents.is_empty())
                .count(),
            1
        );
        let named = format!("team/app-{built}:1");
        let tagged = client.tag_image(&named, &image.reference).await.unwrap();
        assert_eq!(tagged.reference, format!("docker.io/{named}"));
        assert_eq!((&tagged.digest, tagged.agents.len()), (&image.digest, 0));
        client.untag_image(&named).await.unwrap();
        let images = client.list_images().await.unwrap();
        assert!(
            images
                .iter()
                .all(|listed| listed.reference != tagged.reference)
        );

        client.remove_image(&image.reference).await.unwrap();
        let images = client.list_images().await.unwrap();
        assert!(
            images
                .iter()
                .all(|listed| listed.reference != image.reference)
        );
        assert!(client.prune_images().await.is_ok());

        let bare = Client::embed(admin_router(one(parrots(
            AgentSpec::new("parrot/x"),
            Some(virtx),
        ))));
        let refused = bare.build_agent_image("p").await.err().unwrap();
        assert_eq!(refused.status(), Some(422));
        let none = Client::embed(admin_router(one(parrots(AgentSpec::new("parrot/x"), None))));
        assert_eq!(none.list_images().await.err().unwrap().status(), Some(422));
    }

    /// A volume is made, listed with the agent whose spec mounts it, by its name or as one
    /// user's; its files written past axum's default body limit, listed directories first, read
    /// back and removed with their directory; and the volume removed.
    #[tokio::test]
    async fn test_a_volume_s_files_are_written_read_and_removed() {
        let virtx = crate::test_sandbox().await.client().clone();
        let id = uuid::Uuid::new_v4().simple().to_string();
        let (fixed, per_user) = (format!("data-{id}"), format!("home-{id}-{{user}}"));
        let mut sandbox = SandboxSpec::new(virtx::Recipe::new("python:3.12-slim"));
        sandbox.volumes = serde_json::from_value(json!([
            {"volume": fixed, "path": "/data", "readonly": true},
            {"volume": per_user, "path": "/home"},
        ]))
        .unwrap();
        let spec = AgentSpec::new("parrot/x").sandbox(sandbox);
        let client = Client::embed(admin_router(one(parrots(spec, Some(virtx)))));

        let made = client.create_volume(Some(&fixed)).await.unwrap();
        let mount = |path: &str, readonly| VolumeAgent {
            agent: "p".into(),
            path: path.into(),
            readonly,
        };
        assert_eq!(made.agents, [mount("/data", true)]);
        assert_eq!(made.pattern, None);
        let users = format!("home-{id}-default.u_2e1");
        let made = client.create_volume(Some(&users)).await.unwrap();
        assert_eq!(made.agents, [mount("/home", false)]);
        assert_eq!(made.pattern.as_deref(), Some(per_user.as_str()));
        let picked = client.create_volume(None::<String>).await.unwrap();
        assert!(picked.agents.is_empty() && picked.pattern.is_none());
        client.remove_volume(&picked.name).await.unwrap();
        let listed = client.list_volumes().await.unwrap();
        let names: Vec<_> = listed.iter().map(|v| v.name.as_str()).collect();
        assert!(names.contains(&fixed.as_str()) && names.contains(&users.as_str()));
        assert!(!names.contains(&picked.name.as_str()), "{names:?}");

        let content: Vec<u8> = (0..3 << 20).map(|i| i as u8).collect();
        client.create_volume_dir(&fixed, "sub").await.unwrap();
        (client.write_volume_file(&fixed, "sub/a b.bin", content.clone()))
            .await
            .unwrap();
        client
            .write_volume_file(&fixed, "a.txt", "hi")
            .await
            .unwrap();
        let root = client.read_volume_dir(&fixed, "").await.unwrap();
        let names: Vec<_> = root.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["sub", "a.txt"]);
        assert!(root[0].metadata.is_dir);
        let sub = client.read_volume_dir(&fixed, "sub").await.unwrap();
        assert_eq!(sub.len(), 1);
        assert_eq!(
            (sub[0].name.as_str(), sub[0].metadata.size),
            ("a b.bin", 3 << 20)
        );
        let read = client
            .read_volume_file(&fixed, "sub/a b.bin")
            .await
            .unwrap();
        assert!(read == content, "{} bytes read", read.len());

        client.remove_volume_file(&fixed, "sub").await.unwrap();
        let root = client.read_volume_dir(&fixed, "").await.unwrap();
        assert_eq!(
            root.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
            ["a.txt"]
        );
        let missing = client.read_volume_file(&fixed, "sub/a b.bin").await;
        assert_eq!(missing.err().unwrap().status(), Some(404));

        client.remove_volume(&fixed).await.unwrap();
        client.remove_volume(&users).await.unwrap();
        let listed = client.list_volumes().await.unwrap();
        assert!(listed.iter().all(|v| v.name != fixed && v.name != users));
    }

    /// An image is pulled onto the project's virtx, its log read to its end, and its job
    /// forgotten once removed.
    #[tokio::test]
    async fn test_an_image_is_pulled_and_its_job_removed() {
        let virtx = crate::test_sandbox().await.client().clone();
        let client = Client::embed(admin_router(one(parrots(
            AgentSpec::new("parrot/x"),
            Some(virtx),
        ))));
        let job = client.pull_image("python:3.12-slim").await.unwrap();
        assert_eq!(job.kind, ImageJobKind::Pull);
        let log: Vec<_> = client.image_job_log(&job.id).collect().await;
        let ended = log.last().unwrap().as_ref().unwrap();
        assert!(
            matches!(&ended.entry, ImageJobEntry::End(end) if end.digest.is_some()),
            "{log:?}"
        );
        let images = client.list_images().await.unwrap();
        let pulled = "docker.io/library/python:3.12-slim";
        assert!(
            images.iter().any(|image| image.reference == pulled),
            "{images:?}"
        );

        client.remove_image_job(&job.id).await.unwrap();
        let jobs = client.list_image_jobs().await.unwrap();
        assert!(jobs.iter().all(|listed| listed.id != job.id));
        let refused = client.remove_image_job(&job.id).await.err().unwrap();
        assert_eq!(refused.status(), Some(404));
    }

    /// A session kept goes on in a process that did not start it, sharing its store: its
    /// history as it was kept, and its sandbox reached again on virtx, and removed with it.
    #[tokio::test]
    async fn test_a_session_kept_goes_on_where_its_sandbox_is_not_held() {
        let virtx = crate::test_sandbox().await.client().clone();
        let spec = AgentSpec::new("parrot/x").sandbox(sandbox_args(None));
        let first = parrots(spec.clone(), Some(virtx.clone()));
        let client = Client::embed(admin_router(one(first.clone())));
        let session = (client.create_session("p", &SessionCreateArgs::new()).await).unwrap();
        let sandbox = session.sandbox_id.clone().unwrap();
        let outcomes: Vec<_> = client.run_stream("p", &session.id, &ping()).collect().await;
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");

        let second = parrots(spec, Some(virtx.clone()));
        let second = Project::new(DEFAULT_PROJECT, second.provider().clone())
            .with_store(first.store().clone());
        let client = Client::embed(admin_router(one(second)));
        let outcomes: Vec<_> = client.run_stream("p", &session.id, &ping()).collect().await;
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        let state = client.get_session("p", &session.id).await.unwrap();
        assert_eq!(state.history.len(), 4);

        client.remove_session("p", &session.id).await.unwrap();
        let gone = virtx.get_sandbox(&sandbox).await.err().unwrap();
        assert_eq!(gone.status(), Some(404));
    }

    /// A session's sandbox is made for it on the provider's virtx, its turns work in it, and it
    /// goes with the session.
    #[tokio::test]
    async fn test_a_session_works_in_the_sandbox_made_for_it_until_it_goes() {
        let virtx = crate::test_sandbox().await.client().clone();
        let spec = AgentSpec::new("parrot/x").sandbox(sandbox_args(None));
        let project = parrots(spec, Some(virtx.clone()));
        let client = Client::embed(admin_router(one(project)));
        let session = (client.create_session("p", &SessionCreateArgs::new()).await).unwrap();
        let sandbox = session.sandbox_id.clone().unwrap();
        assert!(virtx.get_sandbox(&sandbox).await.is_ok());

        let outcomes: Vec<_> = client.run_stream("p", &session.id, &ping()).collect().await;
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        let state = client.get_session("p", &session.id).await.unwrap();
        assert_eq!(state.sandbox_id.as_deref(), Some(sandbox.as_str()));
        assert_eq!(state.history.len(), 2);

        client.remove_session("p", &session.id).await.unwrap();
        let gone = virtx.get_sandbox(&sandbox).await.err().unwrap();
        assert_eq!(gone.status(), Some(404));
    }

    /// A sandbox whose spec has a recipe is made of the image built of it, and its processes run
    /// in the background from the start.
    #[tokio::test]
    async fn test_a_session_s_sandbox_is_built_of_its_recipe_and_runs_its_processes() {
        let virtx = crate::test_sandbox().await.client().clone();
        let built = uuid::Uuid::new_v4().simple().to_string();
        let recipe = virtx::Recipe::new("python:3.12-slim").step(format!("echo {built} > /built"));
        let sandbox = SandboxSpec::new(recipe).process(["sh", "-c", "echo up > /up; sleep 600"]);
        let spec = AgentSpec::new("parrot/x").sandbox(sandbox);
        let client = Client::embed(admin_router(one(parrots(spec, Some(virtx.clone())))));
        let session = (client.create_session("p", &SessionCreateArgs::new()).await).unwrap();
        let sandbox = virtx
            .get_sandbox(session.sandbox_id.unwrap())
            .await
            .unwrap();

        let read = crate::console::exec(&sandbox, ["cat", "/built"], None);
        assert_eq!(read.await.unwrap().stdout, format!("{built}\n"));
        let mut up = String::new();
        for _ in 0..50 {
            up = (crate::console::exec(&sandbox, ["cat", "/up"], None)
                .await
                .unwrap())
            .stdout;
            if !up.is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        assert_eq!(up, "up\n");
        client.remove_session("p", &session.id).await.unwrap();
    }

    /// A user's volume is made for their first session, and what one session leaves in it is
    /// there for the next.
    #[tokio::test]
    async fn test_a_user_s_volume_outlives_their_session() {
        let virtx = crate::test_sandbox().await.client().clone();
        let prefix = format!("t{}", uuid::Uuid::new_v4().simple());
        let spec = AgentSpec::new("parrot/x").sandbox(sandbox_args(Some(&prefix)));
        let client = Client::embed(admin_router(one(parrots(spec, Some(virtx.clone())))));
        let args = SessionCreateArgs::new().user("u1");

        let first = client.create_session("p", &args).await.unwrap();
        let sandbox = virtx.get_sandbox(first.sandbox_id.unwrap()).await.unwrap();
        let wrote = ["sh", "-c", "echo kept > /home/u/note"];
        crate::console::exec(&sandbox, wrote, None).await.unwrap();
        client.remove_session("p", &first.id).await.unwrap();

        let second = client.create_session("p", &args).await.unwrap();
        let sandbox = virtx.get_sandbox(second.sandbox_id.unwrap()).await.unwrap();
        let read = crate::console::exec(&sandbox, ["cat", "/home/u/note"], None).await;
        client.remove_session("p", &second.id).await.unwrap();
        virtx
            .get_volume(format!("{prefix}-default.u1"))
            .await
            .unwrap()
            .remove()
            .await
            .unwrap();
        assert_eq!(read.unwrap().stdout, "kept\n");
    }

    #[tokio::test]
    async fn test_a_turn_that_fails_partway_ends_on_its_error() {
        let (client, id) = parrot_session("parrot/fails").await;
        let outcomes: Vec<_> = client.run_stream("p", &id, &ping()).collect().await;
        let error = outcomes.last().unwrap().as_ref().err().unwrap();
        assert_eq!(error.code(), Some("turn_failed"));
        assert!(error.to_string().contains("no words today"), "{error}");
    }

    /// A message sent while a turn runs waits for the next, which its request is streamed.
    #[tokio::test]
    async fn test_a_message_sent_while_a_turn_runs_is_the_next_turn() {
        let (client, id) = parrot_session("parrot/slow").await;
        let client = Arc::new(client);
        let first = tokio::spawn({
            let (client, id) = (client.clone(), id.clone());
            async move {
                client
                    .run_stream("p", &id, &ping())
                    .collect::<Vec<_>>()
                    .await
            }
        });
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let waiting = Message::new(Role::User).with_contents([Part::text("wait")]);
        let deltas = client.run_stream("p", &id, &waiting);
        let deltas = deltas.map(|delta| delta.map_err(anyhow::Error::from));
        let messages: Vec<_> = into_messages(deltas).collect().await;
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert!(first.await.unwrap().iter().all(Result::is_ok));

        let state = client.get_session("p", &id).await.unwrap();
        let said: Vec<_> = (state.history.iter())
            .map(|message| message.contents[0].as_text().unwrap())
            .collect();
        assert_eq!(said, ["ping", "pong", "wait", "pong"]);
        assert!(state.queue.is_empty());
    }

    /// A message sent while a turn runs a tool goes to the model with the tool's result, in the
    /// same turn: it is on the turn's stream once, who sent it hears the rest of the turn, and
    /// it waits in the queue no longer.
    #[tokio::test]
    async fn test_a_message_sent_as_a_turn_runs_a_tool_is_taken_by_that_turn() {
        let spec = AgentSpec::new("parrot/steps").tools(["wait"]);
        let client = Arc::new(Client::embed(admin_router(one(parrots(spec, None)))));
        let args = SessionCreateArgs::new();
        let id = client.create_session("p", &args).await.unwrap().id;
        let run = |text: &'static str| {
            let (client, id) = (client.clone(), id.clone());
            tokio::spawn(async move {
                let query = Message::new(Role::User).with_contents([Part::text(text)]);
                let deltas = client.run_stream("p", &id, &query);
                let deltas = deltas.map(|delta| delta.map_err(anyhow::Error::from));
                let outputs: Vec<_> = into_messages(deltas).collect().await;
                let messages = outputs.into_iter().map(|output| output.unwrap().message);
                messages.collect::<Vec<Message>>()
            })
        };
        let first = run("one");
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let second = run("two");
        let said = |messages: &[Message]| -> Vec<(Role, String)> {
            let text = |message: &Message| {
                let text = message.contents.first().and_then(|part| part.as_text());
                (message.role.clone(), text.unwrap_or_default().to_owned())
            };
            messages.iter().map(text).collect()
        };
        let (user, assistant) = (Role::User, Role::Assistant);
        let rest = [
            (user.clone(), "two".to_owned()),
            (assistant.clone(), "heard: two".to_owned()),
        ];

        let first = said(&first.await.unwrap());
        assert_eq!(first[first.len() - 2..], rest);
        assert_eq!(
            (first.len(), &first[0].0, &first[1].0),
            (4, &assistant, &Role::Tool)
        );
        assert_eq!(said(&second.await.unwrap()), rest);

        let state = client.get_session("p", &id).await.unwrap();
        let texts: Vec<_> = said(&state.history)
            .into_iter()
            .map(|(_, text)| text)
            .collect();
        assert_eq!(texts, ["one", "", "", "two", "heard: two"]);
        assert!(state.queue.is_empty());

        // With no turn running it begins one, as before.
        let third = said(&run("three").await.unwrap());
        assert_eq!(third.len(), 3);
    }

    /// A webhook on the loopback, answering `503` to its first `failing` requests: its URL, and
    /// each request it then took, as its signature and its body.
    async fn webhook(failing: usize) -> (String, Arc<Mutex<Vec<(String, String)>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/hook", listener.local_addr().unwrap());
        let taken = Arc::new(Mutex::new(Vec::new()));
        let (taking, asked) = (taken.clone(), Arc::new(AtomicUsize::new(0)));
        let take = move |headers: HeaderMap, body: String| {
            let (taking, asked) = (taking.clone(), asked.clone());
            async move {
                if asked.fetch_add(1, Ordering::SeqCst) < failing {
                    return StatusCode::SERVICE_UNAVAILABLE;
                }
                let signature = headers.get(SIGNATURE_HEADER).unwrap().to_str().unwrap();
                taking.lock().unwrap().push((signature.to_owned(), body));
                StatusCode::OK
            }
        };
        let app = Router::new().route("/hook", post(take));
        tokio::spawn(async move { axum::serve(listener, app).await });
        (url, taken)
    }

    /// What a webhook `taken` once it has `count` requests, each as its JSON, its signature
    /// made with `secret` checked.
    async fn taken_by(
        taken: &Mutex<Vec<(String, String)>>,
        count: usize,
        secret: &str,
    ) -> Vec<serde_json::Value> {
        for _ in 0..100 {
            if taken.lock().unwrap().len() >= count {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        let taken = taken.lock().unwrap().clone();
        let event = |(signature, body): &(String, String)| {
            let (at, v1) = signature.split_once(",v1=").unwrap();
            let at: u64 = at.strip_prefix("t=").unwrap().parse().unwrap();
            assert_eq!(v1, crate::webhook::signed(secret, at, body));
            serde_json::from_str(body).unwrap()
        };
        taken.iter().map(event).collect()
    }

    /// A project's webhook is sent each turn's end and failure, signed, the ones it takes
    /// alone, and again where it did not take one; it is listed without its secret, and sent
    /// nothing once removed.
    #[tokio::test]
    async fn test_a_webhook_is_told_of_turns_that_end_and_fail() {
        let project = parrots(AgentSpec::new("parrot/x"), None).with_webhooks_anywhere();
        let client = Client::embed(admin_router(one(project.clone())));
        let failing = AgentPutArgs::new(AgentSpec::new("parrot/fails"));
        client.put_agent("f", &failing).await.unwrap();
        let ((url, every), (failed_url, failed)) = (webhook(2).await, webhook(0).await);
        let put = WebhookPutArgs::new(&url, "s1");
        let listed = client.put_webhook("ops", &put).await.unwrap();
        assert_eq!(
            (listed.name.as_str(), listed.url.as_str()),
            ("ops", url.as_str())
        );
        let only = WebhookPutArgs::new(&failed_url, "s2").events([TURN_FAILED]);
        client.put_webhook("failures", &only).await.unwrap();
        let listed = client.list_webhooks().await.unwrap();
        let names: Vec<_> = listed.iter().map(|hook| hook.name.as_str()).collect();
        assert_eq!(names, ["failures", "ops"]);
        assert!(!serde_json::to_string(&listed).unwrap().contains("s1"));

        let args = SessionCreateArgs::new();
        let ok = client.create_session("p", &args).await.unwrap().id;
        let outcomes: Vec<_> = client.run_stream("p", &ok, &ping()).collect().await;
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        let bad = client.create_session("f", &args).await.unwrap().id;
        let outcomes: Vec<_> = client.run_stream("f", &bad, &ping()).collect().await;
        assert!(outcomes.last().unwrap().is_err());

        // The first was refused twice, then taken, before the second was sent.
        let events = taken_by(&every, 2, "s1").await;
        let about =
            |event: &serde_json::Value, field: &str| event[field].as_str().unwrap().to_owned();
        assert_eq!(about(&events[0], "type"), TURN_ENDED);
        assert_eq!(
            (about(&events[0], "agent"), about(&events[0], "session")),
            ("p".to_owned(), ok.clone())
        );
        assert_eq!(about(&events[0], "project"), DEFAULT_PROJECT);
        assert_eq!(about(&events[1], "type"), TURN_FAILED);
        assert_eq!(events[1]["error"]["code"], "turn_failed");
        assert!(about(&events[0], "id").starts_with("evt_"));
        assert_ne!(events[0]["id"], events[1]["id"]);
        let events = taken_by(&failed, 1, "s2").await;
        assert_eq!((events.len(), about(&events[0], "session")), (1, bad));

        client.remove_webhook("ops").await.unwrap();
        let outcomes: Vec<_> = client.run_stream("p", &ok, &ping()).collect().await;
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert_eq!(every.lock().unwrap().len(), 2);
        assert_eq!(client.list_webhooks().await.unwrap().len(), 1);
    }

    /// A webhook is refused a name or a URL that makes none, and what is kept is sent its
    /// events again by the next process.
    #[tokio::test]
    async fn test_a_webhook_is_refused_or_kept() {
        let guarded = parrots(AgentSpec::new("parrot/x"), None);
        let client = Client::embed(admin_router(one(guarded)));
        for (name, url) in [
            ("ops", "http://hooks.example.com/"),
            ("ops", "https://127.0.0.1/hook"),
            ("a b", "https://hooks.example.com/"),
        ] {
            let refused = client
                .put_webhook(name, &WebhookPutArgs::new(url, "s"))
                .await;
            assert_eq!(refused.err().unwrap().status(), Some(400), "{name} {url}");
        }

        let before = parrots(AgentSpec::new("parrot/x"), None).with_webhooks_anywhere();
        let client = Client::embed(admin_router(one(before.clone())));
        let (url, taken) = webhook(0).await;
        client
            .put_webhook("ops", &WebhookPutArgs::new(&url, "s"))
            .await
            .unwrap();
        drop(client);

        let after = parrots(AgentSpec::new("parrot/x"), None)
            .with_webhooks_anywhere()
            .with_store(before.store().clone());
        after.restore_webhooks().await;
        let client = Client::embed(admin_router(one(after)));
        assert_eq!(client.list_webhooks().await.unwrap().len(), 1);
        let id = client
            .create_session("p", &SessionCreateArgs::new())
            .await
            .unwrap()
            .id;
        let outcomes: Vec<_> = client.run_stream("p", &id, &ping()).collect().await;
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        assert_eq!(taken_by(&taken, 1, "s").await.len(), 1);
    }

    /// The names of the first `count` events of `events`, a turn's output as `output`.
    async fn first_events(
        events: impl futures::Stream<Item = Result<SessionEvent, ailoy_core::Error>>,
        count: usize,
    ) -> Vec<&'static str> {
        let events = events
            .take(count)
            .map(|event| event.unwrap().name().unwrap_or("output"));
        let waited = tokio::time::timeout(std::time::Duration::from_secs(5), events.collect());
        waited.await.unwrap()
    }

    /// Each one subscribed to a session is told of its turns from then, a request's and one the
    /// server starts alike, with what the request's own stream gets; an app's user subscribes
    /// to their own session alone.
    #[tokio::test]
    async fn test_those_subscribed_to_a_session_are_told_of_its_turns() {
        let project = parrots(AgentSpec::new("parrot/x"), None);
        let client = Arc::new(Client::embed(admin_router(one(project.clone()))));
        let args = SessionCreateArgs::new();
        let id = client.create_session("p", &args).await.unwrap().id;
        let subscribed = |count| {
            let (client, id) = (client.clone(), id.clone());
            tokio::spawn(
                async move { first_events(client.subscribe_session("p", &id), count).await },
            )
        };
        let (first, second) = (subscribed(6), subscribed(3));
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        let outcomes: Vec<_> = client.run_stream("p", &id, &ping()).collect().await;
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        // A turn the server starts, with no request to stream it to.
        project.enqueue("p", &id, ping()).await.unwrap();
        let turn = ["turn_started", "output", "turn_ended"];
        assert_eq!(first.await.unwrap(), [turn, turn].concat());
        assert_eq!(second.await.unwrap(), turn);

        let missing = client
            .subscribe_session("p", "none")
            .collect::<Vec<_>>()
            .await;
        assert_eq!(missing[0].as_ref().err().unwrap().status(), Some(404));

        let served = router(one(project));
        let args = AppSessionCreateArgs::new("p");
        let theirs: AgentState = (signed_in(served.clone(), Some("as-b"))
            .post("/sessions/", &args))
        .await
        .unwrap();
        let app = AppClient::over(signed_in(served.clone(), Some("as-a")), &args);
        let app = Arc::new(app.await.unwrap());
        let mine = tokio::spawn({
            let app = app.clone();
            async move { first_events(app.subscribe(), 3).await }
        });
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let outcomes: Vec<_> = app.run_stream(&ping()).collect().await;
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        assert_eq!(mine.await.unwrap(), turn);
        let raw = signed_in(served, Some("as-a"));
        let path = format!("/sessions/{}/events", theirs.id);
        let refused = raw.get::<serde_json::Value>(&path).await.err().unwrap();
        assert_eq!(refused.status(), Some(404));
    }

    /// A cancelled turn ends its stream, and that of who waits for the next, on `cancelled`;
    /// what waits stays in the queue, starting no turn, and the next turn takes it.
    #[tokio::test]
    async fn test_a_cancelled_turn_frees_its_session_and_starts_no_other() {
        let (client, id) = parrot_session("parrot/slow").await;
        let client = Arc::new(client);
        let run = |text: &'static str| {
            let (client, id) = (client.clone(), id.clone());
            tokio::spawn(async move {
                let query = Message::new(Role::User).with_contents([Part::text(text)]);
                (client.run_stream("p", &id, &query).collect::<Vec<_>>()).await
            })
        };
        client.cancel_session("p", &id).await.unwrap();
        let (first, second) = (run("one"), {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            run("two")
        });
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        client.cancel_session("p", &id).await.unwrap();
        for outcomes in [first.await.unwrap(), second.await.unwrap()] {
            let error = outcomes.last().unwrap().as_ref().err().unwrap();
            assert_eq!(error.code(), Some("cancelled"), "{error}");
        }
        let state = client.get_session("p", &id).await.unwrap();
        assert_eq!((state.history.len(), state.queue.len()), (1, 1));

        let outcomes = run("three").await.unwrap();
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        let state = client.get_session("p", &id).await.unwrap();
        let said: Vec<_> = (state.history.iter())
            .map(|message| message.contents[0].as_text().unwrap())
            .collect();
        assert_eq!(said, ["one", "two", "three", "pong"]);

        let error = client.cancel_session("p", "none").await.err().unwrap();
        assert_eq!(error.status(), Some(404));
    }

    /// A session is listed as running while it has a turn, and not once the turn is cancelled.
    #[tokio::test]
    async fn test_a_session_is_listed_as_running_while_its_turn_runs() {
        let (client, id) = parrot_session("parrot/slow").await;
        let client = Arc::new(client);
        let running = || async {
            let listed = client.list_session("p").await.unwrap();
            listed
                .iter()
                .find(|session| session.id == id)
                .unwrap()
                .running
        };
        assert!(!running().await);

        let turn = tokio::spawn({
            let (client, id) = (client.clone(), id.clone());
            async move { (client.run_stream("p", &id, &ping()).collect::<Vec<_>>()).await }
        });
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(running().await);

        client.cancel_session("p", &id).await.unwrap();
        turn.await.unwrap();
        assert!(!running().await);
    }

    /// A run that interrupts ends the turn its session has running as cancelled, and its own
    /// turn takes that one's place; with none running it is a run like any other.
    #[tokio::test]
    async fn test_an_interrupting_run_takes_the_place_of_the_running_turn() {
        let (client, id) = parrot_session("parrot/slow").await;
        let client = Arc::new(client);
        let query = |text| Message::new(Role::User).with_contents([Part::text(text)]);
        let first = tokio::spawn({
            let (client, id, query) = (client.clone(), id.clone(), query("one"));
            async move { (client.run_stream("p", &id, &query).collect::<Vec<_>>()).await }
        });
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        let second = client.interrupt_stream("p", &id, &query("two"));
        let second = second.collect::<Vec<_>>().await;
        assert!(second.iter().all(Result::is_ok), "{second:?}");
        let first = first.await.unwrap();
        let error = first.last().unwrap().as_ref().err().unwrap();
        assert_eq!(error.code(), Some("cancelled"), "{error}");

        let third = client.interrupt_stream("p", &id, &query("three"));
        let third = third.collect::<Vec<_>>().await;
        assert!(third.iter().all(Result::is_ok), "{third:?}");
        let state = client.get_session("p", &id).await.unwrap();
        let said: Vec<_> = (state.history.iter())
            .map(|message| message.contents[0].as_text().unwrap())
            .collect();
        assert_eq!(said, ["one", "two", "pong", "three", "pong"]);
    }

    /// A turn cancelled while a tool runs gives the call up, closed with a result saying so.
    #[tokio::test]
    async fn test_a_cancelled_turn_closes_the_calls_it_gave_up() {
        let spec = AgentSpec::new("parrot/calls").tools(["nap"]);
        let client = Arc::new(Client::embed(admin_router(one(parrots(spec, None)))));
        let args = SessionCreateArgs::new();
        let id = client.create_session("p", &args).await.unwrap().id;
        let turn = tokio::spawn({
            let (client, id) = (client.clone(), id.clone());
            async move { (client.run_stream("p", &id, &ping()).collect::<Vec<_>>()).await }
        });
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        client.cancel_session("p", &id).await.unwrap();
        let outcomes = turn.await.unwrap();
        let error = outcomes.last().unwrap().as_ref().err().unwrap();
        assert_eq!(error.code(), Some("cancelled"), "{error}");

        let history = client.get_session("p", &id).await.unwrap().history;
        let roles: Vec<_> = history.iter().map(|m| m.role.clone()).collect();
        assert_eq!(roles, [Role::User, Role::Assistant, Role::Tool]);
        assert_eq!(history[2].id.as_deref(), Some("c1"));
    }

    /// A swarm of the agent `p` of [`parrots`], running `model`: the members `a`, `b` and `r`.
    async fn parrot_swarm(model: &str) -> (Client, SwarmInfo) {
        parrot_swarm_of(&parrots(AgentSpec::new(model), None)).await
    }

    /// [`parrot_swarm`], of the project `project`.
    async fn parrot_swarm_of(project: &Project) -> (Client, SwarmInfo) {
        let client = Client::embed(admin_router(one(project.clone())));
        let member = |name: &str| MemberSpec::new(name, "p");
        let members = vec![member("a"), member("b"), member("r")];
        let spec = SwarmSpec {
            members,
            ..Default::default()
        };
        let swarm = make_swarm(&client, "parrots", &spec).await.unwrap();
        (client, swarm)
    }

    /// A swarm of `spec`, kept under `name` first.
    async fn make_swarm(
        client: &Client,
        name: &str,
        spec: &SwarmSpec,
    ) -> Result<SwarmInfo, ailoy_core::Error> {
        client.put_swarm_spec(name, spec).await?;
        client.create_swarm(name).await
    }

    /// The messages of `swarm` once it has `count`, as who each is from and its text.
    async fn swarm_messages(
        client: &Client,
        swarm: &SwarmInfo,
        count: usize,
    ) -> Vec<(String, String)> {
        let mut read = MessengerReadOutput::default();
        for _ in 0..100 {
            let (spec, id) = (&swarm.spec, &swarm.id);
            read = (client
                .read_swarm_messages(spec, id, &Default::default())
                .await)
                .unwrap();
            if read.messages.len() >= count {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        let said = read.messages.into_iter();
        said.map(|message| (message.from, message.text)).collect()
    }

    /// A message of the app's that names a member starts that member's turn, and the members
    /// go on through the messenger, each told its name and writing as itself.
    #[tokio::test]
    async fn test_the_members_of_a_swarm_talk_through_its_messenger() {
        let (client, swarm) = parrot_swarm("parrot/relay").await;
        let names: Vec<_> = (swarm.members.iter())
            .map(|member| member.name.as_str())
            .collect();
        assert_eq!(names, ["a", "b", "r"]);
        assert_eq!(swarm.state, SwarmState::Idle);

        let args = MessengerPostArgs {
            text: "@a say:+b say:hello".to_owned(),
            tags: Vec::new(),
        };
        let posted = client
            .post_swarm_message(&swarm.spec, &swarm.id, &args)
            .await
            .unwrap();
        assert_eq!((posted.index, posted.from.as_str()), (2, "app"));
        let said = swarm_messages(&client, &swarm, 4).await;
        let said: Vec<_> = said.iter().map(|(from, text)| (&**from, &**text)).collect();
        let expected = [
            ("app", "@a say:+b say:hello"),
            ("a", "@b say:hello"),
            ("b", "hello"),
        ];
        assert_eq!(said[1..], expected);

        // The member was told its name, and of its messenger alone, by its system message.
        let a = &swarm.members[0];
        let mut history = client.get_session("p", &a.session).await.unwrap().history;
        for _ in 0..100 {
            if history.len() == 5 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            history = client.get_session("p", &a.session).await.unwrap().history;
        }
        let roles: Vec<_> = history.iter().map(|m| m.role.clone()).collect();
        let (user, assistant) = (Role::User, Role::Assistant);
        let expected = [Role::System, user, assistant.clone(), Role::Tool, assistant];
        assert_eq!(roles, expected);
        let system = history[0].contents[0].as_text().unwrap();
        assert!(system.contains("the member `a`") && system.contains("messenger_read"));
        let told = history[1].contents[0].as_text().unwrap();
        assert_eq!(told, "[messenger #2 from app]\n@a say:+b say:hello");

        let read = MessengerReadArgs {
            tag: Some(MessageTag::Guide),
            ..Default::default()
        };
        let guide = client
            .read_swarm_messages(&swarm.spec, &swarm.id, &read)
            .await
            .unwrap();
        assert_eq!(guide.messages.len(), 1);
        // A member is reached through the messenger alone.
        let direct: Vec<_> = client.run_stream("p", &a.session, &ping()).collect().await;
        let error = direct[0].as_ref().err().unwrap();
        assert_eq!(error.status(), Some(409));
        assert_eq!(error.code(), Some("swarm_member"));

        client.remove_swarm(&swarm.spec, &swarm.id).await.unwrap();
        let gone = client
            .get_swarm(&swarm.spec, &swarm.id)
            .await
            .err()
            .unwrap();
        assert_eq!(gone.status(), Some(404));
        let gone = client.get_session("p", &a.session).await.err().unwrap();
        assert_eq!(gone.status(), Some(404));
    }

    /// A swarm made with tags of its own lets its messages carry those alone, beyond `guide`,
    /// and its guide tells what each means; tags that make none are refused.
    #[tokio::test]
    async fn test_a_swarm_is_made_with_tags_of_its_own() {
        let client = Client::embed(admin_router(one(parrots(AgentSpec::new("parrot/x"), None))));
        let create = |tags: Option<Vec<TagSpec>>, guide: Option<&str>| {
            let spec = SwarmSpec {
                members: vec![MemberSpec::new("a", "p")],
                guide: guide.map(str::to_owned),
                tags,
            };
            let client = &client;
            async move { make_swarm(client, "tagged", &spec).await }
        };
        let tags = vec![
            TagSpec::new("fact", "a checked finding"),
            TagSpec::new("fail", ""),
        ];
        let swarm = create(Some(tags.clone()), Some("Work.")).await.unwrap();
        assert_eq!(swarm.tags, tags);
        let read = MessengerReadArgs::default();
        let said = client
            .read_swarm_messages(&swarm.spec, &swarm.id, &read)
            .await
            .unwrap();
        assert!(
            said.messages[0]
                .text
                .ends_with("## Tags\n\n- \"fact\": a checked finding\n- \"fail\""),
            "{}",
            said.messages[0].text
        );
        let post = |tag: &str| MessengerPostArgs {
            text: "x".to_owned(),
            tags: vec![MessageTag::named(tag)],
        };
        assert!(
            client
                .post_swarm_message(&swarm.spec, &swarm.id, &post("fact"))
                .await
                .is_ok()
        );
        for tag in ["note", "task"] {
            let refused = client
                .post_swarm_message(&swarm.spec, &swarm.id, &post(tag))
                .await;
            assert_eq!(refused.err().unwrap().status(), Some(400), "{tag}");
        }

        let plain = create(None, None).await.unwrap();
        assert_eq!(plain.tags, TagSpec::defaults());
        let said = client
            .read_swarm_messages(&plain.spec, &plain.id, &read)
            .await
            .unwrap();
        assert!(
            said.messages[0]
                .text
                .contains("\n- \"note\": what you found")
        );
        for name in ["guide", "task", "a b", ""] {
            let refused = create(Some(vec![TagSpec::new(name, "")]), None).await;
            assert_eq!(refused.err().unwrap().status(), Some(400), "{name:?}");
        }
        let twice = vec![TagSpec::new("fact", ""), TagSpec::new("fact", "")];
        assert_eq!(
            create(Some(twice), None).await.err().unwrap().status(),
            Some(400)
        );
    }

    /// A swarm's spec is kept under its name, listed and read back, and swarms are made of it
    /// under that name until it is removed, which leaves them; one that makes no swarm is
    /// refused.
    #[tokio::test]
    async fn test_a_swarm_is_made_of_a_spec_kept_under_its_name() {
        let client = Client::embed(admin_router(one(parrots(AgentSpec::new("parrot/x"), None))));
        let spec = SwarmSpec {
            members: vec![MemberSpec::new("a", "p"), MemberSpec::new("b", "p")],
            guide: Some("Work.".to_owned()),
            tags: Some(vec![TagSpec::new("fact", "checked")]),
        };
        let kept = client.put_swarm_spec("pair", &spec).await.unwrap();
        assert_eq!((kept.name.as_str(), &kept.spec), ("pair", &spec));
        let later = SwarmSpec {
            members: vec![MemberSpec::new("solo", "none")],
            ..Default::default()
        };
        client.put_swarm_spec("later", &later).await.unwrap();
        let listed = client.list_swarm_specs().await.unwrap();
        let names: Vec<_> = listed.iter().map(|item| item.name.as_str()).collect();
        assert_eq!(names, ["pair", "later"]);
        assert_eq!(client.get_swarm_spec("pair").await.unwrap().spec, spec);

        let swarm = client.create_swarm("pair").await.unwrap();
        assert_eq!(swarm.spec, "pair");
        let members: Vec<_> = swarm.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(members, ["a", "b"]);
        assert_eq!(swarm.tags, spec.tags.clone().unwrap());
        let read = MessengerReadArgs::default();
        let said = client
            .read_swarm_messages(&swarm.spec, &swarm.id, &read)
            .await
            .unwrap();
        assert_eq!(
            said.messages[0].text,
            "Work.\n\n## Members\n\n- a\n- b\n\n## Tags\n\n- \"fact\": checked"
        );

        // Its agent is looked for as a swarm is made of it.
        let status =
            |refused: Result<SwarmInfo, ailoy_core::Error>| refused.err().unwrap().status();
        assert_eq!(status(client.create_swarm("later").await), Some(404));
        assert_eq!(status(client.create_swarm("none").await), Some(404));

        for (name, bad) in [
            ("a b", spec.clone()),
            ("none", SwarmSpec::default()),
            (
                "twice",
                SwarmSpec {
                    tags: Some(vec![TagSpec::new("guide", "")]),
                    ..spec.clone()
                },
            ),
        ] {
            let refused = client.put_swarm_spec(name, &bad).await;
            assert_eq!(refused.err().unwrap().status(), Some(400), "{name:?}");
        }

        client.remove_swarm_spec("pair").await.unwrap();
        let gone = client.get_swarm_spec("pair").await.err().unwrap();
        assert_eq!(gone.status(), Some(404));
        assert_eq!(status(client.create_swarm("pair").await), Some(404));
        assert!(client.get_swarm("pair", &swarm.id).await.is_ok());
        let listed = client.list_swarms("pair").await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, swarm.id);
    }

    /// Members that make no swarm are refused, as is a message with a tag not the app's.
    #[tokio::test]
    async fn test_a_swarm_needs_a_member_and_agents_with_a_key_of_the_project() {
        let client = Client::embed(admin_router(one(keyed())));
        let create = |members: Vec<MemberSpec>| {
            let spec = SwarmSpec {
                members,
                ..Default::default()
            };
            let client = &client;
            async move { make_swarm(client, "team", &spec).await }
        };
        let none = create(Vec::new()).await.err().unwrap();
        assert_eq!(none.status(), Some(400));
        let unknown = create(vec![MemberSpec::new("a", "none")]);
        assert_eq!(unknown.await.err().unwrap().status(), Some(404));

        let keyed = create(vec![MemberSpec::new("a", "k")]);
        assert_eq!(keyed.await.err().unwrap().status(), Some(400));

        let members = ["a", "b"].map(|name| MemberSpec::new(name, "p"));
        let swarm = create(members.to_vec()).await.unwrap();
        let args = MessengerPostArgs {
            text: "x".to_owned(),
            tags: vec![MessageTag::Task],
        };
        let refused = client
            .post_swarm_message(&swarm.spec, &swarm.id, &args)
            .await;
        assert_eq!(refused.err().unwrap().status(), Some(400));
    }

    /// What a swarm writes is kept as it happens, its messages in order; and nothing of it
    /// once it is removed.
    #[tokio::test]
    async fn test_a_swarm_is_kept_as_it_changes() {
        let project = parrots(AgentSpec::new("parrot/relay"), None);
        let client = Client::embed(admin_router(one(project.clone())));
        let member = |name: &str| MemberSpec::new(name, "p");
        let spec = SwarmSpec {
            members: vec![member("a"), member("r")],
            ..Default::default()
        };
        let swarm = make_swarm(&client, "pair", &spec).await.unwrap();
        let kept = || async {
            let kept = project
                .store()
                .get_swarm(&swarm.spec, &swarm.id)
                .await
                .unwrap();
            kept.unwrap()
        };
        let (record, messages) = kept().await;
        assert_eq!((record.members.len(), messages.len()), (2, 1));
        assert_eq!(record.members[0].session, swarm.members[0].session);

        let args = MessengerPostArgs {
            text: "@a say:hello".to_owned(),
            tags: Vec::new(),
        };
        client
            .post_swarm_message(&swarm.spec, &swarm.id, &args)
            .await
            .unwrap();
        swarm_messages(&client, &swarm, 3).await;
        idle_swarm(&client, &swarm).await;
        let (_, messages) = kept().await;
        let all = MessengerReadArgs::default();
        let read = client
            .read_swarm_messages(&swarm.spec, &swarm.id, &all)
            .await
            .unwrap();
        assert_eq!(messages, read.messages);
        assert_eq!(messages[2].text, "hello");

        client.remove_swarm(&swarm.spec, &swarm.id).await.unwrap();
        assert!(
            project
                .store()
                .get_swarm(&swarm.spec, &swarm.id)
                .await
                .unwrap()
                .is_none()
        );
        assert!(project.store().list_swarms().await.unwrap().is_empty());
    }

    /// A project of [`parrots`] running `model` over what `before` keeps, as the next process
    /// reaches it, its swarms going on; and the session of the member `name` of `swarm`.
    async fn restarted(before: &Project, model: &str) -> (Project, Client) {
        let after = parrots(AgentSpec::new(model), None).with_store(before.store().clone());
        after.restore_swarms().await;
        let client = Client::embed(admin_router(one(after.clone())));
        (after, client)
    }

    /// The texts of the history of the session `id` of the agent `p`.
    async fn said_in(client: &Client, id: &str) -> Vec<String> {
        let history = client.get_session("p", id).await.unwrap().history;
        let text = |message: &Message| Some(message.contents.first()?.as_text()?.to_owned());
        history.iter().filter_map(text).collect()
    }

    /// A swarm goes on in the next process from what was kept: its messages are as they were, a
    /// member whose queue holds something begins its turn, and a new message takes the next
    /// index.
    #[tokio::test]
    async fn test_a_swarm_goes_on_in_the_next_process() {
        let before = parrots(AgentSpec::new("parrot/relay"), None);
        let (client, swarm) = parrot_swarm_of(&before).await;
        let args = MessengerPostArgs {
            text: "@a say:hello".to_owned(),
            tags: Vec::new(),
        };
        client
            .post_swarm_message(&swarm.spec, &swarm.id, &args)
            .await
            .unwrap();
        swarm_messages(&client, &swarm, 3).await;
        idle_swarm(&client, &swarm).await;
        let read = MessengerReadArgs::default();
        let said = client
            .read_swarm_messages(&swarm.spec, &swarm.id, &read)
            .await
            .unwrap();

        // What another member was told of as the process stopped.
        let session = swarm.members[1].session.clone();
        let told = Message::new(Role::User).with_contents([Part::text("say:still here")]);
        let queued = before.store().enqueue_message("p", &session, &told);
        assert!(queued.await.unwrap());
        drop(client);

        let (_after, client) = restarted(&before, "parrot/relay").await;
        let again = client.get_swarm(&swarm.spec, &swarm.id).await.unwrap();
        assert_eq!(again.members.len(), 3);
        let kept = client
            .read_swarm_messages(&swarm.spec, &swarm.id, &read)
            .await
            .unwrap();
        assert_eq!(kept.messages[..3], said.messages[..]);

        let said = swarm_messages(&client, &swarm, 4).await;
        assert_eq!(said[3], ("b".to_owned(), "still here".to_owned()));
        idle_swarm(&client, &swarm).await;
        // The member that ended its turn before the process stopped is left as it was.
        let told = said_in(&client, &swarm.members[0].session).await;
        assert_eq!(
            told.iter()
                .filter(|text| text.contains("[messenger #"))
                .count(),
            1
        );
    }

    /// A member whose turn was cut short as the process stopped begins it again; no member of
    /// a swarm that was cancelled begins one; and a swarm is left out once a member's session
    /// is gone.
    #[tokio::test]
    async fn test_a_swarm_restored_wakes_whom_it_should() {
        let before = parrots(AgentSpec::new("parrot/relay"), None);
        let (client, swarm) = parrot_swarm_of(&before).await;
        let session = swarm.members[0].session.clone();
        let mut cut = before.store().get_session("p", &session).await.unwrap();
        let cut = cut.as_mut().unwrap();
        let told = Message::new(Role::User).with_contents([Part::text("say:cut short")]);
        cut.state.history.push(told);
        assert!(before.store().update_session("p", cut).await.unwrap());
        drop(client);

        let (after, client) = restarted(&before, "parrot/relay").await;
        let said = swarm_messages(&client, &swarm, 2).await;
        assert_eq!(said[1], ("a".to_owned(), "cut short".to_owned()));
        idle_swarm(&client, &swarm).await;

        // Cancelled, with a member's turn left cut short.
        client.cancel_swarm(&swarm.spec, &swarm.id).await.unwrap();
        let mut cut = after.store().get_session("p", &session).await.unwrap();
        let cut = cut.as_mut().unwrap();
        let told = Message::new(Role::User).with_contents([Part::text("say:never")]);
        cut.state.history.push(told);
        assert!(after.store().update_session("p", cut).await.unwrap());
        drop(client);
        let (last, client) = restarted(&after, "parrot/relay").await;
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        let swarm = client.get_swarm(&swarm.spec, &swarm.id).await.unwrap();
        assert_eq!(swarm.state, SwarmState::Idle);
        assert_eq!(swarm_messages(&client, &swarm, 2).await.len(), 2);

        // Told of something, it runs again, and is no longer as cancelled.
        let args = MessengerPostArgs {
            text: "@b say:back".to_owned(),
            tags: Vec::new(),
        };
        client
            .post_swarm_message(&swarm.spec, &swarm.id, &args)
            .await
            .unwrap();
        assert_eq!(swarm_messages(&client, &swarm, 4).await.len(), 4);
        let (kept, _) = (last
            .store()
            .get_swarm(&swarm.spec, &swarm.id)
            .await
            .unwrap())
        .unwrap();
        assert!(!kept.stopped);

        last.store().remove_session("p", &session).await.unwrap();
        drop(client);
        let (_, client) = restarted(&last, "parrot/relay").await;
        let gone = client
            .get_swarm(&swarm.spec, &swarm.id)
            .await
            .err()
            .unwrap();
        assert_eq!(gone.status(), Some(404));
    }

    /// `swarm` once it is idle.
    async fn idle_swarm(client: &Client, swarm: &SwarmInfo) -> SwarmInfo {
        let (spec, id) = (&swarm.spec, &swarm.id);
        let mut swarm = client.get_swarm(spec, id).await.unwrap();
        for _ in 0..100 {
            if swarm.state == SwarmState::Idle {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            swarm = client.get_swarm(spec, id).await.unwrap();
        }
        swarm
    }

    /// A member's turn that fails is begun again, and ends as if it had not failed.
    #[tokio::test]
    async fn test_a_member_s_failed_turn_is_begun_again() {
        let (client, swarm) = parrot_swarm("parrot/relay").await;
        let args = MessengerPostArgs {
            text: "@a flaky say:hello".to_owned(),
            tags: Vec::new(),
        };
        client
            .post_swarm_message(&swarm.spec, &swarm.id, &args)
            .await
            .unwrap();
        let said = swarm_messages(&client, &swarm, 3).await;
        assert_eq!(said[2], ("a".to_owned(), "hello".to_owned()));
        assert_eq!(FLAKES.load(Ordering::SeqCst), 2);

        let swarm = idle_swarm(&client, &swarm).await;
        assert_eq!(swarm.state, SwarmState::Idle);
        assert!(swarm.members.iter().all(|member| member.error.is_none()));
    }

    /// A member whose turns keep failing says so on the messenger, waking nobody, and waits
    /// with an empty queue, showing why, until it is told of something new.
    #[tokio::test]
    async fn test_a_member_whose_turns_fail_stops_and_says_so() {
        let (client, swarm) = parrot_swarm("parrot/relay").await;
        let post = |text: &str| {
            let args = MessengerPostArgs {
                text: text.to_owned(),
                tags: Vec::new(),
            };
            let (client, swarm) = (&client, &swarm);
            async move {
                let posted = client.post_swarm_message(&swarm.spec, &swarm.id, &args);
                posted.await.unwrap()
            }
        };
        post("@a boom").await;
        let said = swarm_messages(&client, &swarm, 3).await;
        let (from, text) = &said[2];
        assert_eq!(from, "a");
        assert!(
            text.starts_with("[runner] a stopped: its turns failed: "),
            "{text}"
        );
        // The turn, begun again once, and once more on the queue it took back.
        assert_eq!(BOOMS.load(Ordering::SeqCst), 3);

        let idle = idle_swarm(&client, &swarm).await;
        assert_eq!(idle.state, SwarmState::Idle);
        let a = idle.members[0].clone();
        assert!(a.error.is_some_and(|why| why.contains("no words")));
        let session = client.get_session("p", &a.session).await.unwrap();
        assert!(session.queue.is_empty());

        post("@a say:back").await;
        let said = swarm_messages(&client, &swarm, 5).await;
        assert_eq!(said[4], ("a".to_owned(), "back".to_owned()));
        let idle = idle_swarm(&client, &swarm).await;
        assert_eq!(idle.members[0].error, None);
    }

    /// One subscribed to a swarm is told of the turns of each member, with whose each is.
    #[tokio::test]
    async fn test_one_subscribed_to_a_swarm_is_told_of_its_members_turns() {
        let (client, swarm) = parrot_swarm("parrot/relay").await;
        let client = Arc::new(client);
        let told = tokio::spawn({
            let (client, spec, id) = (client.clone(), swarm.spec.clone(), swarm.id.clone());
            async move {
                let events = client.subscribe_swarm(&spec, &id).take(10).map(|event| {
                    let event = event.unwrap();
                    let SwarmEvent::Member { member, event } = &event else {
                        panic!("{event:?}");
                    };
                    (member.clone(), event.name().unwrap_or("output"))
                });
                let waited =
                    tokio::time::timeout(std::time::Duration::from_secs(5), events.collect());
                waited.await.unwrap()
            }
        });
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let args = MessengerPostArgs {
            text: "@a say:+b say:hello".to_owned(),
            tags: Vec::new(),
        };
        client
            .post_swarm_message(&swarm.spec, &swarm.id, &args)
            .await
            .unwrap();

        // Each posts with one call, then answers: a turn of five events.
        let told: Vec<(String, &str)> = told.await.unwrap();
        let turn = ["turn_started", "output", "output", "output", "turn_ended"];
        for member in ["a", "b"] {
            let of: Vec<_> = (told.iter().filter(|(from, _)| from == member))
                .map(|(_, event)| *event)
                .collect();
            assert_eq!(of, turn, "{member}: {told:?}");
        }

        let missing = client
            .subscribe_swarm(&swarm.spec, "none")
            .collect::<Vec<_>>()
            .await;
        assert_eq!(missing[0].as_ref().err().unwrap().status(), Some(404));
    }

    /// A swarm that ran and has no member running, nor a message waiting for one, tells its
    /// webhooks and those subscribed to it that it is idle, once for each time it ran.
    #[tokio::test]
    async fn test_a_swarm_that_goes_idle_says_so_once() {
        let project = parrots(AgentSpec::new("parrot/relay"), None).with_webhooks_anywhere();
        let (client, swarm) = parrot_swarm_of(&project).await;
        let client = Arc::new(client);
        let (url, taken) = webhook(0).await;
        let hook = WebhookPutArgs::new(&url, "s").events([SWARM_IDLE]);
        client.put_webhook("ops", &hook).await.unwrap();
        let idles = tokio::spawn({
            let (client, spec, id) = (client.clone(), swarm.spec.clone(), swarm.id.clone());
            async move {
                let events = client.subscribe_swarm(&spec, &id);
                let idles = events
                    .filter(|event| futures::future::ready(matches!(event, Ok(SwarmEvent::Idle))));
                let waited = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    idles.take(2).collect::<Vec<_>>(),
                );
                waited.await.unwrap().len()
            }
        });
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        // Two members run, one after the other: idle once both have stopped.
        let post = |text: &str| {
            let args = MessengerPostArgs {
                text: text.to_owned(),
                tags: Vec::new(),
            };
            let (client, spec, id) = (client.clone(), swarm.spec.clone(), swarm.id.clone());
            async move { client.post_swarm_message(&spec, &id, &args).await.unwrap() }
        };
        post("@a say:+b say:hello").await;
        let events = taken_by(&taken, 1, "s").await;
        assert_eq!(events[0]["type"], SWARM_IDLE);
        assert_eq!(events[0]["spec"], swarm.spec.as_str());
        assert_eq!(events[0]["swarm"], swarm.id.as_str());
        assert_eq!(swarm_messages(&client, &swarm, 4).await.len(), 4);
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert_eq!(taken.lock().unwrap().len(), 1);

        // A message that names nobody runs nobody, and it is idle as it was.
        post("nobody is named").await;
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert_eq!(taken.lock().unwrap().len(), 1);

        post("@b say:again").await;
        assert_eq!(taken_by(&taken, 2, "s").await.len(), 2);
        assert_eq!(idles.await.unwrap(), 2);
    }

    /// A cancelled swarm has no member running, and none starts until the next input.
    #[tokio::test]
    async fn test_a_cancelled_swarm_starts_no_turn() {
        let (client, swarm) = parrot_swarm("parrot/relay-slow").await;
        let args = MessengerPostArgs {
            text: "@all say:@all say:again".to_owned(),
            tags: Vec::new(),
        };
        client
            .post_swarm_message(&swarm.spec, &swarm.id, &args)
            .await
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let running = client.get_swarm(&swarm.spec, &swarm.id).await.unwrap();
        assert_eq!(running.state, SwarmState::Running);

        client.cancel_swarm(&swarm.spec, &swarm.id).await.unwrap();
        let cancelled = client.get_swarm(&swarm.spec, &swarm.id).await.unwrap();
        assert_eq!(cancelled.state, SwarmState::Idle);
        tokio::time::sleep(std::time::Duration::from_millis(700)).await;
        assert_eq!(swarm_messages(&client, &swarm, 2).await.len(), 2);
        for member in &swarm.members {
            let state = client.get_session("p", &member.session).await.unwrap();
            assert!(state.queue.is_empty());
            assert!(state.history.iter().all(|m| m.role != Role::Assistant));
        }
    }

    /// A message put in a session's queue starts a turn with no request, kept in its history.
    #[tokio::test]
    async fn test_a_queued_message_starts_a_turn_of_its_own() {
        let project = parrots(AgentSpec::new("parrot/slow"), None);
        let client = Client::embed(admin_router(one(project.clone())));
        let args = SessionCreateArgs::new();
        let id = client.create_session("p", &args).await.unwrap().id;
        let refused = project.enqueue("p", "none", ping()).await;
        assert!(matches!(
            refused,
            Err(Error::Refused(Refusal::NoSession(_)))
        ));

        // The second waits for the turn the first starts, and is the turn after it.
        project.enqueue("p", &id, ping()).await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        project.enqueue("p", &id, ping()).await.unwrap();
        let mut state = client.get_session("p", &id).await.unwrap();
        for _ in 0..100 {
            if state.history.len() == 4 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            state = client.get_session("p", &id).await.unwrap();
        }
        let roles: Vec<_> = state.history.iter().map(|m| m.role.clone()).collect();
        let (user, assistant) = (Role::User, Role::Assistant);
        assert_eq!(roles, [user.clone(), assistant.clone(), user, assistant]);
        assert!(state.queue.is_empty());
    }

    #[tokio::test]
    async fn test_a_turn_of_an_agent_that_cannot_be_made_is_refused() {
        // It has a skill, and no sandbox to read it from.
        let spec = AgentSpec::new("parrot/x").skill("/skills/x");
        let client = Client::embed(admin_router(one(parrots(spec, None))));
        let args = SessionCreateArgs::new();
        let id = client.create_session("p", &args).await.unwrap().id;
        let outcomes: Vec<_> = client.run_stream("p", &id, &ping()).collect().await;
        let error = outcomes[0].as_ref().err().unwrap();
        assert_eq!(error.status(), Some(422));
        assert_eq!(error.code(), Some("unusable"));
        // The session is free again for the next turn.
        let outcomes: Vec<_> = client.run_stream("p", &id, &ping()).collect().await;
        assert_eq!(outcomes[0].as_ref().err().unwrap().code(), Some("unusable"));
    }

    /// An app's session runs its turns, is kept as its user's, and goes as they close it.
    #[tokio::test]
    async fn test_an_app_reaches_its_session_and_removes_it() {
        let project = parrots(AgentSpec::new("parrot/x"), None);
        let client = Client::embed(admin_router(one(project.clone())));
        let args = AppSessionCreateArgs::new("p");
        let app = AppClient::over(signed_in(router(one(project.clone())), Some("as-a")), &args)
            .await
            .unwrap();

        let outcomes: Vec<_> = app.run_stream(&ping()).collect().await;
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        let state = app.get_session().await.unwrap();
        assert_eq!(state.history.len(), 2);
        assert_eq!(
            client
                .get_session("p", app.id())
                .await
                .unwrap()
                .history
                .len(),
            2
        );

        let kept = project.store().get_session("p", app.id()).await.unwrap();
        let kept = kept.unwrap();
        assert_eq!(kept.user.as_deref(), Some("a"));

        let id = app.id().to_owned();
        app.close().await.unwrap();
        let error = client.get_session("p", &id).await.err().unwrap();
        assert_eq!(error.status(), Some(404));
    }

    /// An app's user reaches their own sessions alone: another's is as one not kept, and
    /// without a token the sign-in names them by they are refused.
    #[tokio::test]
    async fn test_an_app_s_user_reaches_their_own_sessions_alone() {
        let served = router(one(parrots(AgentSpec::new("parrot/x"), None)));
        let args = AppSessionCreateArgs::new("p");
        let as_b = signed_in(served.clone(), Some("as-b"));
        let theirs: AgentState = as_b.post("/sessions/", &args).await.unwrap();
        let raw = signed_in(served.clone(), Some("as-a"));
        let mine: AgentState = raw.post("/sessions/", &args).await.unwrap();

        let path = format!("/sessions/{}", theirs.id);
        let error = raw.get::<AgentState>(&path).await.err().unwrap();
        assert_eq!(error.status(), Some(404));
        let path = format!("/sessions/{}", mine.id);
        let state: AgentState = raw.get(&path).await.unwrap();
        assert_eq!(state.id, mine.id);

        for token in [None, Some("someone")] {
            let raw = signed_in(served.clone(), token);
            let error = raw.get::<AgentState>(&path).await.err().unwrap();
            assert_eq!(error.status(), Some(401));
            let error = raw
                .post::<AgentState>("/sessions/", &args)
                .await
                .err()
                .unwrap();
            assert_eq!(error.status(), Some(401));
        }
    }

    /// A project without a sign-in lets no app's user in.
    #[tokio::test]
    async fn test_no_app_s_user_is_let_in_without_a_sign_in() {
        let parrots = parrots(AgentSpec::new("parrot/x"), None);
        let project = Project::new(DEFAULT_PROJECT, parrots.provider().clone())
            .with_store(parrots.store().clone());
        let args = AppSessionCreateArgs::new("p");
        let error = AppClient::over(signed_in(router(one(project)), Some("as-a")), &args).await;
        let error = error.err().unwrap();
        assert_eq!(error.status(), Some(401));
        assert!(error.to_string().contains("no app's user"), "{error}");
    }

    /// A request reaches the project its `ailoy-project` header names, the default project
    /// without one, each with its own agents and its own sign-in; a name no project here has is
    /// refused.
    #[tokio::test]
    async fn test_a_request_reaches_the_project_its_header_names() {
        let membership = MemoryMembership::of(["default", "other"]);
        let projects = Projects::new(Arc::new(membership), |name: &str| match name {
            "default" => Ok(parrot_project(name, AgentSpec::new("parrot/x"), None)),
            _ => {
                let users = |token: &str| token.strip_prefix("other-").map(str::to_owned);
                let project = parrot_project(name, AgentSpec::new("parrot/fails"), None);
                Ok(project.with_app_authenticator(Arc::new(users)))
            }
        });
        let projects = Arc::new(projects);
        let default = Client::embed(admin_router(projects.clone()));
        let other = Client::embed(admin_router(projects.clone()));
        other.set_project(Some("other")).unwrap();
        assert_eq!(default.get_agent("p").await.unwrap().spec.model, "parrot/x");
        assert_eq!(
            other.get_agent("p").await.unwrap().spec.model,
            "parrot/fails"
        );
        other.remove_agent("p").await.unwrap();
        assert!(default.get_agent("p").await.is_ok());

        let nowhere = Client::embed(admin_router(projects.clone()));
        nowhere.set_project(Some("nowhere")).unwrap();
        let error = nowhere.list_agent().await.err().unwrap();
        assert_eq!(error.status(), Some(403));

        // A token of the default project's sign-in names no user of the other.
        let app = signed_in(router(projects.clone()), Some("as-a"));
        let project = header::HeaderValue::from_static("other");
        app.set_header(
            header::HeaderName::from_static(PROJECT_HEADER),
            Some(project),
        );
        let args = AppSessionCreateArgs::new("p");
        let error = app
            .post::<AgentState>("/sessions/", &args)
            .await
            .err()
            .unwrap();
        assert_eq!(error.status(), Some(401));
    }

    /// Each router serves its own client's paths and none of the other's.
    #[tokio::test]
    async fn test_the_routers_share_no_path() {
        let project = parrots(AgentSpec::new("parrot/x"), None);
        let client = Client::embed(router(one(project.clone())));
        assert_eq!(client.list_agent().await.err().unwrap().status(), Some(404));
        let args = AppSessionCreateArgs::new("p");
        let error = AppClient::embed(admin_router(one(project)), &args).await;
        assert_eq!(error.err().unwrap().status(), Some(404));
    }
}
