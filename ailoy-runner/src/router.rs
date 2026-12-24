//! The two HTTP APIs that serve [`Projects`]: [`admin_router`] to `ailoy_core::Client`, and
//! [`router`] to `ailoy_core::AppClient`. Each request reaches the [`Project`] its
//! `ailoy-project` header names, the default project without one, and its handler asks that
//! project; what is here is the protocol's: the paths, the args read, and how a refusal is
//! answered.

use std::{convert::Infallible, sync::Arc};

use ailoy_core::{
    agent::{
        Accepted, AgentListOutputItem, AgentPutArgs, AgentState, AgentVersionListOutputItem,
        AppSessionCreateArgs, DEFAULT_PROJECT, HistoryPage, HistoryQuery, PROJECT_HEADER, Refusal,
        SessionCreateArgs, SessionListOutputItem, SessionVersionArgs,
    },
    browser::BrowserCode,
    message::{Message, Role as MessageRole},
    model::{
        INTERRUPT_HEADER, MODEL_KEY_HEADER, ModelKeyPutArgs, ModelListOutputItem, REQUEST_HEADER,
    },
    project::{
        AppAuth, ProjectCreateArgs, ProjectListOutputItem, ProjectMemberListOutputItem,
        ProjectMemberSetArgs, Role,
    },
    tool::{MCPServerListOutputItem, MCPServerPutArgs, ToolDesc},
    webhook::{WebhookListOutputItem, WebhookPutArgs},
};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{
        FromRequestParts, Path, Query, State, rejection::QueryRejection, ws::WebSocketUpgrade,
    },
    http::{HeaderMap, StatusCode, header, request::Parts},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures::StreamExt as _;
use serde_json::json;

use crate::{
    membership::Caller,
    project::{Error, Project, Projects, new_request},
    user_browser::{self, UserBrowser},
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
        .route("/sessions/{id}/history", get(get_app_history))
        .route("/sessions/{id}/browser/code", post(browser_code))
        .route("/browser", get(connect_browser))
        .with_state(projects)
}

/// What `projects` serve to the code that manages them, `ailoy_core::Client`, as each request's
/// [`Caller`] may: the projects and their members, and in a project the tools and
/// models a project is provided, the keys its models are called with, the MCP servers it is given the tools of, the agents it keeps, and their sessions, each with the sandbox
/// made for it on the project's virtx.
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
        .route("/agents/{name}/versions/", get(list_agent_versions))
        .route("/agents/{name}/versions/{version}", get(get_agent_version))
        .route(
            "/agents/{name}/sessions/",
            post(create_session).get(list_sessions),
        )
        .route(
            "/agents/{name}/sessions/{id}",
            get(get_session).post(run).delete(remove_session),
        )
        .route("/agents/{name}/sessions/{id}/cancel", post(cancel))
        .route("/agents/{name}/sessions/{id}/events", get(subscribe))
        .route("/agents/{name}/sessions/{id}/history", get(get_history))
        .route(
            "/agents/{name}/sessions/{id}/version",
            post(set_session_version),
        )
        .route(
            "/agents/{name}/sessions/{id}/subagents/{sub}",
            get(get_subagent),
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

    /// The query a request's URL holds.
    fn query<T>(query: Result<Query<T>, QueryRejection>) -> Result<T, Refused> {
        query
            .map(|Query(query)| query)
            .map_err(|why| Refused::new(StatusCode::BAD_REQUEST, "invalid_args", why.body_text()))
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
                Refusal::NoAgent(_) | Refusal::NoAgentVersion(..) | Refusal::NoSession(_),
            ) => (StatusCode::NOT_FOUND, "not_found"),
            Error::Refused(Refusal::Running(_)) => (StatusCode::CONFLICT, "running"),
            Error::Refused(Refusal::NoOpenCall(_)) => (StatusCode::CONFLICT, "no_open_call"),
            Error::Refused(Refusal::NoUserBrowser(_)) => (StatusCode::CONFLICT, "no_user_browser"),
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

async fn list_agent_versions(
    project: Project,
    Path(name): Path<String>,
) -> Result<Json<Vec<AgentVersionListOutputItem>>, Refused> {
    Ok(Json(project.list_agent_versions(&name).await?))
}

async fn get_agent_version(
    project: Project,
    Path((name, version)): Path<(String, u64)>,
) -> Result<Json<AgentListOutputItem>, Refused> {
    let args = project.get_agent_version(&name, version).await?;
    Ok(Json(AgentListOutputItem::new(name, args)))
}

async fn remove_agent(project: Project, Path(name): Path<String>) -> Result<StatusCode, Refused> {
    project.remove_agent(&name).await?;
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
    let state = project.get_session(&agent, &id).await?.state;
    Ok(Json(answered(&project, &agent, state).await?))
}

/// `state`, of a session of the agent `agent`, as a server answers it, with its open calls and
/// its subagents.
async fn answered(
    project: &Project,
    agent: &str,
    mut state: AgentState,
) -> Result<AgentState, Refused> {
    state.open_calls = crate::agent::open_calls(&state);
    state.subagents = project.list_subagents(agent, &state.id).await?;
    Ok(state)
}

async fn get_subagent(
    project: Project,
    Path((agent, id, sub)): Path<(String, String, String)>,
) -> Result<Json<AgentState>, Refused> {
    Ok(Json(project.get_subagent(&agent, &id, &sub).await?))
}

async fn set_session_version(
    project: Project,
    Path((agent, id)): Path<(String, String)>,
    body: Bytes,
) -> Result<Json<AgentState>, Refused> {
    let args: SessionVersionArgs = Refused::args(&body)?;
    Ok(Json(
        project
            .set_session_version(&agent, &id, args.version)
            .await?,
    ))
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
    let state = project.get_session(&agent, &id).await?.state;
    Ok(Json(answered(&project, &agent, state).await?))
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
    Ok(event_stream(project.subscribe(&agent, &id).await?))
}

async fn subscribe_app(
    project: Project,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, Refused> {
    let user = project.app_user(bearer(&headers)).await?;
    let agent = project.agent_of(&user, &id).await?;
    Ok(event_stream(project.subscribe(&agent, &id).await?))
}

async fn get_history(
    project: Project,
    Path((agent, id)): Path<(String, String)>,
    query: Result<Query<HistoryQuery>, QueryRejection>,
) -> Result<Json<HistoryPage>, Refused> {
    let query = Refused::query(query)?;
    Ok(Json(project.get_history(&agent, &id, &query).await?))
}

async fn get_app_history(
    project: Project,
    headers: HeaderMap,
    Path(id): Path<String>,
    query: Result<Query<HistoryQuery>, QueryRejection>,
) -> Result<Json<HistoryPage>, Refused> {
    let query = Refused::query(query)?;
    let user = project.app_user(bearer(&headers)).await?;
    let agent = project.agent_of(&user, &id).await?;
    Ok(Json(project.get_history(&agent, &id, &query).await?))
}

/// A code that connects the Ailoy extension to the session, as `ailoy_core::browser` says.
async fn browser_code(
    State(projects): State<Arc<Projects>>,
    project: Project,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<BrowserCode>, Refused> {
    let user = project.app_user(bearer(&headers)).await?;
    let agent = project.agent_of(&user, &id).await?;
    project.user_browser_of(&agent, &id).await?;
    Ok(Json(projects.browser_keys().code(
        project.name(),
        &agent,
        &id,
    )))
}

/// The keys the extension connects by: a code, or the token it reconnects with.
#[derive(serde::Deserialize)]
struct BrowserKeyQuery {
    code: Option<String>,
    resume: Option<String>,
}

/// The Ailoy extension's WebSocket, to the session its code, or resume token, names: no bearer
/// token, the key being the extension's. A key that connects to no session is answered by the
/// socket closed with a code of `user_browser`'s.
async fn connect_browser(
    State(projects): State<Arc<Projects>>,
    Query(key): Query<BrowserKeyQuery>,
    upgrade: WebSocketUpgrade,
) -> Response {
    let attached = attach_browser(&projects, key).await;
    upgrade.on_upgrade(move |mut socket| async move {
        match attached {
            Ok((browser, session, resume)) => browser.extension(socket, &session, &resume).await,
            Err((code, reason)) => {
                let _ = socket.send(user_browser::close(code, &reason)).await;
            }
        }
    })
}

/// The user's browser `key` connects to, with its session's id and the token that reconnects
/// to it; an `Err` is the close code and reason.
async fn attach_browser(
    projects: &Projects,
    key: BrowserKeyQuery,
) -> Result<(Arc<UserBrowser>, String, String), (u16, String)> {
    let taken = projects
        .browser_keys()
        .take(key.code.as_deref(), key.resume.as_deref());
    let (to, resume) = taken.map_err(|(code, why)| (code, why.to_owned()))?;
    let project = projects.reach(&to.project).await.ok().flatten();
    let browser = match project {
        Some(project) => (project.user_browser_of(&to.agent, &to.session).await).ok(),
        None => None,
    };
    let Some(browser) = browser else {
        projects.browser_keys().forget(&resume);
        return Err((user_browser::SESSION_REMOVED, "session removed".to_owned()));
    };
    Ok((browser, to.session, resume))
}

/// `events` as an event stream, open until they end: each an event of its name, a turn's
/// output of none, with its data.
fn event_stream(
    events: impl futures::Stream<Item = ailoy_core::agent::SessionEvent> + Send + 'static,
) -> Response {
    let events = events.map(|event| {
        let named = (event.name()).map_or_else(String::new, |name| format!("event: {name}\n"));
        Ok::<_, Infallible>(Bytes::from(format!("{named}data: {}\n\n", event.data())))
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

/// Send the message `body` holds to the session `id` of the agent `agent`, its model called
/// with the key `headers` carry where it is the client's, as the request id `headers` carry or
/// one made: answered at once, `202` with [`Accepted`], as the turn that takes it is told to
/// the session's subscribers. An answer its call took where it waited is `200`, with no
/// request.
async fn turn(
    project: &Project,
    headers: &HeaderMap,
    agent: &str,
    id: &str,
    body: &Bytes,
) -> Result<Response, Refused> {
    let query: Message = Refused::args(body)?;
    let header = |name| headers.get(name).and_then(|value| value.to_str().ok());
    let model_key = header(MODEL_KEY_HEADER);
    let interrupts = header(INTERRUPT_HEADER) == Some("true");
    let request = header(REQUEST_HEADER).map_or_else(new_request, str::to_owned);
    let sent = match query.role {
        MessageRole::Tool => (project.answer(agent, id, query, model_key, &request)).await?,
        _ => {
            (project.send(agent, id, query, model_key, interrupts, &request)).await?;
            true
        }
    };
    let status = match sent {
        true => StatusCode::ACCEPTED,
        false => StatusCode::OK,
    };
    let accepted = Accepted {
        request: sent.then_some(request),
    };
    Ok((status, Json(accepted)).into_response())
}

#[cfg(test)]
pub(crate) mod tests {
    use ailoy_core::{
        AppClient, Client,
        agent::{
            AgentSpec, KeptMessage, SandboxSpec, SessionEvent, SubagentListOutputItem,
            SubagentStatus,
        },
        message::{FinishReason, MessageDeltaOutput, MessageOutput, Part, Role, into_messages},
        model::{LangModelOptions, ModelKeyProvider, ThinkingEffort},
        tool::ToolDescBuilder,
        webhook::{CALL_COMPLETED, CALL_WAITING, SIGNATURE_HEADER, TURN_ENDED, TURN_FAILED},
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
        project::Project,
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
    async fn test_each_version_of_an_agent_is_kept_until_it_goes() {
        let client = client();
        for model in ["anthropic", "openai"] {
            let args = AgentPutArgs::new(AgentSpec::new(model));
            client.put_agent("a", &args).await.unwrap();
        }
        let versions = client.list_agent_versions("a").await.unwrap();
        let versions: Vec<u64> = versions.iter().map(|item| item.version).collect();
        assert_eq!(versions, [1, 2]);
        let first = client.get_agent_version("a", 1).await.unwrap();
        assert_eq!(first.spec.model, "anthropic");
        let second = client.get_agent_version("a", 2).await.unwrap();
        assert_eq!(second.spec.model, "openai");

        let error = client.get_agent_version("a", 3).await.err().unwrap();
        assert_eq!(error.status(), Some(404));
        assert_eq!(error.code(), Some("not_found"));
        client.remove_agent("a").await.unwrap();
        let error = client.list_agent_versions("a").await.err().unwrap();
        assert_eq!(error.status(), Some(404));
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
    /// is asked.
    struct Parrot {
        fails: bool,
        slow: bool,
        calls: bool,
        /// Calls the tool `wait`, which takes a moment, then answers `heard: ` and the user
        /// message that came meanwhile, or `pong` if none did.
        steps: bool,
        /// Asked `ping`, calls the tool `wait` in the background, then answers `pong`.
        detaches: bool,
        /// Asked `ping`, calls `ask_user`, in the background if `asks_aside`, then answers
        /// `pong`.
        asks: bool,
        asks_aside: bool,
        /// Asked a URL, opens it with `browser_navigate`, and answers what the call did.
        browses: bool,
        /// Leads subagents as [`lead`] does.
        leads: bool,
        /// Works as a subagent as [`work`] does.
        works: bool,
        /// What it answers: `pong`, unless given.
        says: Option<String>,
    }

    /// An assistant's message calling `name` with `args`, under an id its place in `messages`
    /// makes.
    fn calling(messages: &[Message], name: &str, args: crate::datatype::Value) -> MessageOutput {
        MessageOutput {
            message: Message::new(Role::Assistant).with_tool_calls([Part::function(
                format!("c{}", messages.len()),
                name,
                args,
            )]),
            finish_reason: FinishReason::ToolCall {},
            usage: None,
        }
    }

    /// An assistant's message saying `text`.
    fn saying(text: impl Into<String>) -> MessageOutput {
        MessageOutput {
            message: Message::new(Role::Assistant).with_contents([Part::text(text.into())]),
            finish_reason: FinishReason::Stop {},
            usage: None,
        }
    }

    /// The text of `message`.
    fn text_of(message: &Message) -> String {
        message.contents.iter().filter_map(Part::as_text).collect()
    }

    /// As a session that spawns subagents: asked `spawn:<m>`, spawns the agent `w` as `a` with
    /// `m`; `spawn-as:<agent>`, spawns `agent` as `b`; `send:<m>`, sends `a` `m`; `interrupt`
    /// and `kill`, does so to `a`; `describe`, answers `spawn_agent`'s description. A tool's
    /// result it answers with its text, and any other message with `pong`.
    fn lead(messages: &[Message], tools: &[ToolDesc]) -> MessageOutput {
        let last = messages.last().unwrap();
        if last.role == Role::Tool {
            let said = match last.contents.first().and_then(Part::as_value) {
                Some(_) => "detached".to_owned(),
                None => text_of(last),
            };
            return saying(said);
        }
        let asked = text_of(last);
        let to_a = || crate::to_value!({"name": "a"});
        match asked.split_once(':') {
            _ if last.id.is_some() => saying("pong"),
            Some(("spawn", m)) => calling(
                messages,
                "spawn_agent",
                crate::to_value!({"agent": "w", "name": "a", "message": m}),
            ),
            Some(("spawn-as", agent)) => calling(
                messages,
                "spawn_agent",
                crate::to_value!({"agent": agent, "name": "b", "message": "hi"}),
            ),
            Some(("send", m)) => calling(
                messages,
                "send_message",
                crate::to_value!({"to": "a", "message": m}),
            ),
            _ if asked == "interrupt" => calling(messages, "interrupt_agent", to_a()),
            _ if asked == "kill" => calling(messages, "kill_agent", to_a()),
            _ if asked == "describe" => {
                let spawn = tools.iter().find(|tool| tool.name == "spawn_agent");
                saying(spawn.and_then(|tool| tool.description.clone()).unwrap_or_default())
            }
            _ => saying("pong"),
        }
    }

    /// As a subagent: asked `wait`, calls `wait`; `tell`, calls `message_parent` with
    /// `halfway`; `tools`, answers its tools' names; anything else, answers `did: ` and it. A
    /// tool's result it answers with `done`.
    fn work(messages: &[Message], tools: &[ToolDesc]) -> MessageOutput {
        let last = messages.last().unwrap();
        if last.role == Role::Tool {
            return saying("done");
        }
        match text_of(last).as_str() {
            "wait" => calling(messages, "wait", crate::to_value!({})),
            "tell" => calling(
                messages,
                "message_parent",
                crate::to_value!({"message": "halfway"}),
            ),
            "tools" => {
                let mut names: Vec<_> = tools.iter().map(|tool| tool.name.clone()).collect();
                names.sort();
                saying(names.join(","))
            }
            asked => saying(format!("did: {asked}")),
        }
    }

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
            tools: &[ToolDesc],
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
            // In the middle of a turn: a tool's result is before the message it is asked.
            let stepped = messages.len().checked_sub(2).map(|at| &messages[at]);
            let stepped = stepped.is_some_and(|before| before.role == Role::Tool);
            let heard = asked.filter(|_| self.steps && stepped);
            let heard = heard.map(|asked| format!("heard: {asked}"));
            let output = match (self.fails, self.calls) {
                _ if self.leads => Ok(lead(messages, tools).into()),
                _ if self.works => Ok(work(messages, tools).into()),
                _ if self.browses => match messages.last() {
                    Some(last) if last.role == Role::Tool => {
                        Ok(MessageDeltaOutput::from(MessageOutput {
                            message: Message::new(Role::Assistant).with_contents([Part::text(
                                last.contents
                                    .iter()
                                    .filter_map(Part::as_text)
                                    .collect::<String>(),
                            )]),
                            finish_reason: FinishReason::Stop {},
                            usage: None,
                        }))
                    }
                    _ => call(
                        "browser_navigate",
                        crate::to_value!({"url": asked.unwrap_or("")}),
                    ),
                },
                (true, _) => Err(anyhow::anyhow!("no words today")),
                (_, true) => call("nap", crate::to_value!({})),
                _ if (self.asks || self.asks_aside) && asked == Some("ping") => {
                    let args =
                        crate::to_value!({"question": "where?", "background": self.asks_aside});
                    call("ask_user", args)
                }
                _ if self.detaches && asked == Some("ping") => {
                    call("wait", crate::to_value!({"background": true}))
                }
                _ if self.steps && asked.is_some() && !stepped => {
                    call("wait", crate::to_value!({}))
                }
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
                    slow: name == Some("slow"),
                    calls: name == Some("calls"),
                    steps: name == Some("steps"),
                    detaches: name == Some("detaches"),
                    asks: name == Some("asks"),
                    asks_aside: name == Some("asks-aside"),
                    browses: name == Some("browses"),
                    leads: name == Some("leads"),
                    works: name == Some("works"),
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
        provider.tools.set(crate::tool::AskUser);
        provider.tools.set(crate::tool::Subagents);
        // The tools a sandbox brings.
        provider.tools.set(crate::tool::Console);
        provider.tools.set(crate::tool::Browser);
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
                steps: false,
                detaches: false,
                asks: false,
                asks_aside: false,
                browses: false,
                leads: false,
                works: false,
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

    /// The outcome of a turn of the session `id` of the agent `p` on [`ping`]: its last answer's
    /// text, or its error's code.
    async fn ping_outcome(client: &Client, id: &str) -> String {
        let outcomes: Vec<_> = client.run_stream("p", id, &ping()).collect().await;
        if let Some(Err(e)) = outcomes.last() {
            return e.code().unwrap().to_owned();
        }
        let deltas =
            futures::stream::iter(outcomes).map(|delta| delta.map_err(anyhow::Error::from));
        let messages: Vec<_> = into_messages(deltas).collect().await;
        let last = messages.last().unwrap().as_ref().unwrap();
        last.message.contents[0].as_text().unwrap().to_owned()
    }

    /// A session runs as the version of its agent it started with, and as another once moved to
    /// it; the agent put again changes only the sessions started after.
    #[tokio::test]
    async fn test_a_session_runs_as_its_version_of_the_agent_until_moved() {
        let (client, old) = parrot_session("parrot/x").await;
        let state = client.get_session("p", &old).await.unwrap();
        assert_eq!(state.agent_version, Some(1));
        let args = AgentPutArgs::new(AgentSpec::new("parrot/fails"));
        client.put_agent("p", &args).await.unwrap();

        assert_eq!(ping_outcome(&client, &old).await, "pong");
        let args = SessionCreateArgs::new();
        let new = client.create_session("p", &args).await.unwrap();
        assert_eq!(new.agent_version, Some(2));
        assert_eq!(ping_outcome(&client, &new.id).await, "turn_failed");

        let moved = client.set_session_version("p", &old, 2).await.unwrap();
        assert_eq!(moved.agent_version, Some(2));
        assert_eq!(moved.history.len(), 2);
        assert_eq!(ping_outcome(&client, &old).await, "turn_failed");
        let back = client.set_session_version("p", &new.id, 1).await.unwrap();
        assert_eq!(back.agent_version, Some(1));
        assert_eq!(ping_outcome(&client, &new.id).await, "pong");

        let error = client
            .set_session_version("p", &old, 3)
            .await
            .err()
            .unwrap();
        assert_eq!(error.status(), Some(404));
        assert_eq!(error.code(), Some("not_found"));
    }

    #[tokio::test]
    async fn test_a_session_is_not_moved_while_its_turn_runs() {
        let (client, id) = parrot_session("parrot/slow").await;
        let client = Arc::new(client);
        let args = AgentPutArgs::new(AgentSpec::new("parrot/x"));
        client.put_agent("p", &args).await.unwrap();
        let running = tokio::spawn({
            let (client, id) = (client.clone(), id.clone());
            async move { ping_outcome(&client, &id).await }
        });
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let error = client.set_session_version("p", &id, 2).await.err().unwrap();
        assert_eq!(error.status(), Some(409));
        assert_eq!(error.code(), Some("running"));

        assert_eq!(running.await.unwrap(), "pong");
        let state = client.get_session("p", &id).await.unwrap();
        assert_eq!(state.agent_version, Some(1));
    }

    /// A session kept with no version runs as the agent's latest as its first turn begins, and
    /// keeps that one.
    #[tokio::test]
    async fn test_a_session_with_no_version_takes_the_latest_as_its_turn_begins() {
        let project = parrots(AgentSpec::new("parrot/fails"), None);
        let client = Client::embed(admin_router(one(project.clone())));
        let session = crate::agent::SessionRecord::new(AgentState::new(), None);
        assert!(project.store().create_session("p", &session).await.unwrap());
        let args = AgentPutArgs::new(AgentSpec::new("parrot/x"));
        client.put_agent("p", &args).await.unwrap();

        let id = &session.state.id;
        assert_eq!(ping_outcome(&client, id).await, "pong");
        let state = client.get_session("p", id).await.unwrap();
        assert_eq!(state.agent_version, Some(2));
        let args = AgentPutArgs::new(AgentSpec::new("parrot/fails"));
        client.put_agent("p", &args).await.unwrap();
        assert_eq!(ping_outcome(&client, id).await, "pong");
    }

    /// A call run in the background goes on past its turn, and its result begins a turn of its
    /// own, with no one's message.
    #[tokio::test]
    async fn test_a_detached_call_s_result_begins_a_turn_once_it_ends() {
        let spec = AgentSpec::new("parrot/detaches").tool("wait");
        let project = parrots(spec, None);
        let client = Client::embed(admin_router(one(project.clone())));
        let id = client
            .create_session("p", &SessionCreateArgs::new())
            .await
            .unwrap()
            .id;
        assert_eq!(ping_outcome(&client, &id).await, "pong");
        let state = client.get_session("p", &id).await.unwrap();
        let detached = state.history[2].contents[0].as_value().unwrap();
        assert_eq!(
            detached.as_object().unwrap()["detached"],
            crate::datatype::Value::Bool(true)
        );
        assert_eq!(project.detached_calls(&id), 1);

        let state = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let state = client.get_session("p", &id).await.unwrap();
                if state.history.len() == 6 {
                    break state;
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
        })
        .await
        .unwrap();
        let roles: Vec<Role> = state.history.iter().map(|m| m.role.clone()).collect();
        let tool = [Role::Assistant, Role::Tool, Role::Assistant];
        assert_eq!(roles[1..4], tool);
        assert_eq!(roles[4..], [Role::User, Role::Assistant]);
        let completed = &state.history[4];
        assert_eq!(completed.id.as_deref(), Some("c1"));
        let said = completed.contents[0].as_text().unwrap();
        assert!(
            said.contains("not from a person") && said.contains("c1"),
            "{said}"
        );
        assert_eq!(project.detached_calls(&id), 0);
    }

    #[tokio::test]
    async fn test_a_detached_call_ends_with_its_session() {
        let spec = AgentSpec::new("parrot/detaches").tool("wait");
        let project = parrots(spec, None);
        let client = Client::embed(admin_router(one(project.clone())));
        let args = SessionCreateArgs::new();
        let id = client.create_session("p", &args).await.unwrap().id;
        assert_eq!(ping_outcome(&client, &id).await, "pong");
        assert_eq!(project.detached_calls(&id), 1);

        client.remove_session("p", &id).await.unwrap();
        assert_eq!(project.detached_calls(&id), 0);
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        assert!(client.get_session("p", &id).await.is_err());
    }

    /// A turn goes on from a history whose detached call never brought its result, as after
    /// the process that ran it ended.
    #[tokio::test]
    async fn test_a_turn_goes_on_past_a_detached_call_that_never_ended() {
        let project = parrots(AgentSpec::new("parrot/x").tool("wait"), None);
        let client = Client::embed(admin_router(one(project.clone())));
        let call = Message::new(Role::Assistant).with_tool_calls([Part::function(
            "c1",
            "wait",
            crate::to_value!({}),
        )]);
        let note = crate::to_value!({"detached": true, "note": "in the background"});
        let detached = Message::new(Role::Tool)
            .with_contents([Part::Value { value: note }])
            .with_id("c1");
        let args = SessionCreateArgs::new().history([ping(), call, detached]);
        let id = client.create_session("p", &args).await.unwrap().id;

        assert_eq!(ping_outcome(&client, &id).await, "pong");
        let state = client.get_session("p", &id).await.unwrap();
        assert_eq!(state.history.len(), 5);
    }

    /// The answer `text` to the call `c1`.
    fn answer(text: &str) -> Message {
        Message::new(Role::Tool)
            .with_contents([Part::text(text)])
            .with_id("c1")
    }

    /// The state of the session `id` of `p` once `until` holds of it.
    async fn state_once(
        client: &Client,
        id: &str,
        until: impl Fn(&AgentState) -> bool,
    ) -> AgentState {
        let polled = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let state = client.get_session("p", id).await.unwrap();
                if until(&state) {
                    break state;
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        });
        polled.await.unwrap()
    }

    /// An answer sent as a turn waits on its question is the question's result: the answer's
    /// request ends at once, and the turn goes on to its end; a second answer is refused.
    #[tokio::test]
    async fn test_an_answer_is_the_result_of_the_question_its_turn_waits_on() {
        let project = parrots(AgentSpec::new("parrot/asks").tool("ask_user"), None);
        let client = Arc::new(Client::embed(admin_router(one(project.clone()))));
        let id = (client.create_session("p", &SessionCreateArgs::new()).await)
            .unwrap()
            .id;
        let mut events = Box::pin(project.subscribe("p", &id).await.unwrap());
        let turn = tokio::spawn({
            let (client, id) = (client.clone(), id.clone());
            async move { ping_outcome(&client, &id).await }
        });
        let state = state_once(&client, &id, |state| !state.open_calls.is_empty()).await;
        assert_eq!(state.open_calls[0].id, "c1");
        assert_eq!(state.open_calls[0].name, "ask_user");
        let waiting = loop {
            if let SessionEvent::Waiting(call) = events.next().await.unwrap() {
                break call;
            }
        };
        assert_eq!(waiting.id, "c1");

        let answered: Vec<_> = client
            .run_stream("p", &id, &answer("staging"))
            .collect()
            .await;
        assert!(answered.is_empty(), "{answered:?}");
        assert_eq!(turn.await.unwrap(), "pong");
        let state = client.get_session("p", &id).await.unwrap();
        assert_eq!(state.history[2].contents[0].as_text(), Some("staging"));
        assert_eq!(state.history.len(), 4);
        assert!(state.open_calls.is_empty());

        let again: Vec<_> = client.run_stream("p", &id, &answer("prod")).collect().await;
        let error = again[0].as_ref().err().unwrap();
        assert_eq!(error.status(), Some(409));
        assert_eq!(error.code(), Some("no_open_call"));
    }

    /// An answer to a question asked in the background comes as a message of its own, which
    /// begins a turn.
    #[tokio::test]
    async fn test_an_answer_to_a_detached_question_begins_a_turn() {
        let project = parrots(AgentSpec::new("parrot/asks-aside").tool("ask_user"), None);
        let client = Client::embed(admin_router(one(project)));
        let id = (client.create_session("p", &SessionCreateArgs::new()).await)
            .unwrap()
            .id;
        assert_eq!(ping_outcome(&client, &id).await, "pong");
        let state = state_once(&client, &id, |state| !state.open_calls.is_empty()).await;
        assert_eq!(state.history.len(), 4);

        let answered: Vec<_> = client
            .run_stream("p", &id, &answer("staging"))
            .collect()
            .await;
        assert!(answered.is_empty(), "{answered:?}");
        let state = state_once(&client, &id, |state| state.history.len() == 6).await;
        let completed = &state.history[4];
        assert_eq!(
            (completed.role.clone(), completed.id.as_deref()),
            (Role::User, Some("c1"))
        );
        assert_eq!(completed.contents[1].as_text(), Some("staging"));
        assert!(state.open_calls.is_empty());
    }

    /// An answer to a question left without a result, as by a process that ended as its turn
    /// waited, begins a turn, streamed to the answer's request.
    #[tokio::test]
    async fn test_an_answer_to_a_question_left_waiting_begins_a_turn() {
        let project = parrots(AgentSpec::new("parrot/x").tool("ask_user"), None);
        let client = Client::embed(admin_router(one(project)));
        let asked = Message::new(Role::Assistant).with_tool_calls([Part::function(
            "c1",
            "ask_user",
            crate::to_value!({"question": "where?"}),
        )]);
        let args = SessionCreateArgs::new().history([ping(), asked]);
        let id = client.create_session("p", &args).await.unwrap().id;
        let state = client.get_session("p", &id).await.unwrap();
        assert_eq!(state.open_calls.len(), 1);
        let without = AgentPutArgs::new(AgentSpec::new("parrot/x"));
        client.put_agent("p", &without).await.unwrap();
        let error = client.set_session_version("p", &id, 2).await.err().unwrap();
        assert_eq!(error.code(), Some("unknown_tool"));

        let deltas = client.run_stream("p", &id, &answer("staging"));
        let deltas = deltas.map(|delta| delta.map_err(anyhow::Error::from));
        let messages: Vec<_> = into_messages(deltas).collect().await;
        let last = messages.last().unwrap().as_ref().unwrap();
        assert_eq!(last.message.contents[0].as_text(), Some("pong"));
        let state = client.get_session("p", &id).await.unwrap();
        let roles: Vec<Role> = state.history.iter().map(|m| m.role.clone()).collect();
        let tail = [Role::Tool, Role::User, Role::Assistant];
        assert_eq!(roles[2..], tail);
        assert!(state.open_calls.is_empty());
    }

    /// A message sent as a turn waits on its question leaves the question open, and goes to
    /// the model after the answer, with it.
    #[tokio::test]
    async fn test_a_message_sent_as_a_question_waits_goes_to_the_model_after_its_answer() {
        let project = parrots(AgentSpec::new("parrot/asks").tool("ask_user"), None);
        let client = Arc::new(Client::embed(admin_router(one(project))));
        let id = (client.create_session("p", &SessionCreateArgs::new()).await)
            .unwrap()
            .id;
        let turn = tokio::spawn({
            let (client, id) = (client.clone(), id.clone());
            async move { ping_outcome(&client, &id).await }
        });
        state_once(&client, &id, |state| !state.open_calls.is_empty()).await;
        let aside = tokio::spawn({
            let (client, id) = (client.clone(), id.clone());
            async move {
                let hi = Message::new(Role::User).with_contents([Part::text("hi")]);
                client.run_stream("p", &id, &hi).collect::<Vec<_>>().await
            }
        });
        let state = state_once(&client, &id, |state| !state.queue.is_empty()).await;
        assert_eq!(state.open_calls[0].id, "c1");
        assert_eq!(state.history.len(), 2);

        let answered: Vec<_> = client
            .run_stream("p", &id, &answer("staging"))
            .collect()
            .await;
        assert!(answered.is_empty(), "{answered:?}");
        assert_eq!(turn.await.unwrap(), "pong");
        assert!(aside.await.unwrap().iter().all(Result::is_ok));
        let state = client.get_session("p", &id).await.unwrap();
        let roles: Vec<Role> = state.history.iter().map(|m| m.role.clone()).collect();
        let tail = [Role::Tool, Role::User, Role::Assistant];
        assert_eq!(roles[2..], tail);
        assert_eq!(state.history[2].contents[0].as_text(), Some("staging"));
        assert_eq!(state.history[3].contents[0].as_text(), Some("hi"));
        assert!(state.queue.is_empty() && state.open_calls.is_empty());
    }

    /// A webhook is told of a question as it begins waiting, with the call, and of the
    /// completion message of a call detached, as it is queued.
    #[tokio::test]
    async fn test_a_webhook_is_told_of_a_waiting_call_and_a_completed_one() {
        let spec = AgentSpec::new("parrot/asks-aside").tool("ask_user");
        let project = parrots(spec, None).with_webhooks_anywhere();
        let client = Client::embed(admin_router(one(project)));
        let (url, taken) = webhook(0).await;
        let put = WebhookPutArgs::new(&url, "s").events([CALL_WAITING, CALL_COMPLETED]);
        client.put_webhook("calls", &put).await.unwrap();
        let id = (client.create_session("p", &SessionCreateArgs::new()).await)
            .unwrap()
            .id;
        assert_eq!(ping_outcome(&client, &id).await, "pong");
        let events = taken_by(&taken, 1, "s").await;
        assert_eq!(events[0]["type"], CALL_WAITING);
        assert_eq!(
            (&events[0]["agent"], &events[0]["session"]),
            (&"p".into(), &id.clone().into())
        );
        let call = &events[0]["calls"][0];
        assert_eq!(
            (&call["id"], &call["name"]),
            (&"c1".into(), &"ask_user".into())
        );
        assert_eq!(call["arguments"]["question"], "where?");

        client
            .run_stream("p", &id, &answer("staging"))
            .collect::<Vec<_>>()
            .await;
        let events = taken_by(&taken, 2, "s").await;
        assert_eq!(events.len(), 2);
        assert_eq!(events[1]["type"], CALL_COMPLETED);
        assert_eq!(events[1]["session"], id.as_str());
        let call = &events[1]["call"];
        assert_eq!(
            (&call["id"], &call["name"]),
            (&"c1".into(), &"ask_user".into())
        );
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

    /// The names of the first `count` events of `events` but the messages kept, a turn's output
    /// as `output`.
    async fn first_events(
        events: impl futures::Stream<Item = Result<SessionEvent, ailoy_core::Error>>,
        count: usize,
    ) -> Vec<&'static str> {
        let events = events
            .filter(|event| {
                let kept = matches!(event, Ok(SessionEvent::Kept { .. }));
                futures::future::ready(!kept)
            })
            .take(count)
            .map(|event| event.unwrap().name().unwrap_or("output"));
        let waited = tokio::time::timeout(std::time::Duration::from_secs(5), events.collect());
        waited.await.unwrap()
    }

    /// Each one subscribed to a session is told of it as it is, then of its turns from then, a
    /// request's and one the server starts alike; an app's user subscribes to their own session
    /// alone.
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
        let (first, second) = (subscribed(7), subscribed(4));
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        let outcomes: Vec<_> = client.run_stream("p", &id, &ping()).collect().await;
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        // A turn the server starts, with no request to stream it to.
        project.enqueue("p", &id, ping()).await.unwrap();
        let turn = ["turn_started", "output", "turn_ended"];
        assert_eq!(
            first.await.unwrap(),
            [&["snapshot"][..], &turn, &turn].concat()
        );
        assert_eq!(second.await.unwrap(), [&["snapshot"][..], &turn].concat());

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
            async move { first_events(app.subscribe(), 4).await }
        });
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let outcomes: Vec<_> = app.run_stream(&ping()).collect().await;
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        assert_eq!(mine.await.unwrap(), [&["snapshot"][..], &turn].concat());
        let raw = signed_in(served, Some("as-a"));
        let path = format!("/sessions/{}/events", theirs.id);
        let refused = raw.get::<serde_json::Value>(&path).await.err().unwrap();
        assert_eq!(refused.status(), Some(404));
    }

    /// A message sent is answered at once with its request id, which the turn that takes it
    /// names to the session's subscribers; one sent while a turn runs is named by the next, and
    /// one who subscribes meanwhile is told a turn runs.
    #[tokio::test]
    async fn test_a_message_sent_is_answered_at_once_and_told_to_subscribers() {
        let project = parrots(AgentSpec::new("parrot/slow"), None);
        let service = admin_router(one(project.clone()));
        let raw = Arc::new(http_over_x::Client::embed(service.clone()));
        let client = Client::embed(service);
        let id = client
            .create_session("p", &SessionCreateArgs::new())
            .await
            .unwrap()
            .id;
        let mut events = Box::pin(client.subscribe_session("p", &id));
        assert!(matches!(
            events.next().await,
            Some(Ok(SessionEvent::Snapshot { running: false, .. }))
        ));
        let send = |request: &'static str| {
            let raw = raw.clone();
            let path = format!("/agents/p/sessions/{id}");
            async move {
                let body = serde_json::to_vec(&ping()).unwrap();
                let sent = http_over_x::http::Request::post(&path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(REQUEST_HEADER, request)
                    .body(http_over_x::full(body))
                    .unwrap();
                let response = raw.send(sent).await.unwrap();
                let status = response.status();
                let accepted: Accepted = http_over_x::json(response).await.unwrap();
                (status, accepted)
            }
        };

        // Each is answered before its turn's model, which takes half a second, answers.
        let begun = std::time::Instant::now();
        let first = send("r1").await;
        let second = send("r2").await;
        assert!(begun.elapsed() < std::time::Duration::from_millis(400));
        assert_eq!(first.0, StatusCode::ACCEPTED);
        assert_eq!(first.1.request.as_deref(), Some("r1"));
        assert_eq!(second.1.request.as_deref(), Some("r2"));
        let mut late = Box::pin(client.subscribe_session("p", &id));
        assert!(matches!(
            late.next().await,
            Some(Ok(SessionEvent::Snapshot { running: true, .. }))
        ));

        let mut told = Vec::new();
        while told.len() < 6 {
            let event = tokio::time::timeout(std::time::Duration::from_secs(5), events.next());
            told.push(match event.await.unwrap().unwrap().unwrap() {
                SessionEvent::TurnStarted { requests } => format!("started {}", requests.join(",")),
                SessionEvent::Output(_) => "output".to_owned(),
                SessionEvent::TurnEnded => "ended".to_owned(),
                SessionEvent::Kept { .. } => continue,
                other => format!("{other:?}"),
            });
        }
        let turn = |request: &str| {
            [
                format!("started {request}"),
                "output".into(),
                "ended".into(),
            ]
        };
        assert_eq!(told, [turn("r1"), turn("r2")].concat());
    }

    /// Each message the history keeps is told at its position, which the history read after
    /// has; a turn that fails before its model's first message tells none of what it began
    /// with, which it takes back out.
    #[tokio::test]
    async fn test_each_message_kept_is_told_at_its_position_in_the_history() {
        let project = parrots(AgentSpec::new("parrot/x").tool("wait"), None);
        let client = Client::embed(admin_router(one(project.clone())));
        let id = client
            .create_session("p", &SessionCreateArgs::new())
            .await
            .unwrap()
            .id;
        let mut events = Box::pin(client.subscribe_session("p", &id));
        assert!(matches!(
            events.next().await,
            Some(Ok(SessionEvent::Snapshot { .. }))
        ));
        let wait = Message::new(Role::User).with_contents([Part::text("wait")]);
        for query in [ping(), wait] {
            let outcomes: Vec<_> = client.run_stream("p", &id, &query).collect().await;
            assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        }
        let mut told = Vec::new();
        let mut ended = 0;
        while ended < 2 {
            let event = tokio::time::timeout(std::time::Duration::from_secs(5), events.next());
            match event.await.unwrap().unwrap().unwrap() {
                SessionEvent::Kept { seq, message } => told.push((seq, message)),
                SessionEvent::TurnEnded => ended += 1,
                _ => {}
            }
        }
        let history = client.get_session("p", &id).await.unwrap().history;
        let positions: Vec<u64> = told.iter().map(|(seq, _)| *seq).collect();
        assert_eq!(positions, (0..history.len() as u64).collect::<Vec<_>>());
        for ((_, message), kept) in told.iter().zip(&history) {
            assert_eq!(
                serde_json::to_value(message).unwrap(),
                serde_json::to_value(kept).unwrap()
            );
        }

        // A turn whose model fails tells of none of what it began with.
        let args = AgentPutArgs::new(AgentSpec::new("parrot/fails"));
        client.put_agent("q", &args).await.unwrap();
        let id = client
            .create_session("q", &SessionCreateArgs::new())
            .await
            .unwrap()
            .id;
        let mut events = Box::pin(client.subscribe_session("q", &id));
        // The snapshot comes once the subscription is in place.
        assert!(matches!(
            events.next().await,
            Some(Ok(SessionEvent::Snapshot { .. }))
        ));
        let outcomes: Vec<_> = client.run_stream("q", &id, &ping()).collect().await;
        assert!(outcomes.iter().any(Result::is_err), "{outcomes:?}");
        loop {
            let event = tokio::time::timeout(std::time::Duration::from_secs(5), events.next());
            match event.await.unwrap().unwrap().unwrap() {
                SessionEvent::Kept { seq, .. } => panic!("told of {seq} from a failed turn"),
                SessionEvent::TurnFailed { .. } => break,
                _ => {}
            }
        }
        let state = client.get_session("q", &id).await.unwrap();
        assert!(state.history.is_empty());
    }

    /// A session's history is read by pages of positions, forward and back, by the admin and
    /// by the app whose session it is.
    #[tokio::test]
    async fn test_a_history_is_read_by_pages_of_positions() {
        let project = parrots(AgentSpec::new("parrot/x").tool("wait"), None);
        let client = Client::embed(admin_router(one(project.clone())));
        let args = AppSessionCreateArgs::new("p");
        let app = AppClient::over(signed_in(router(one(project.clone())), Some("as-a")), &args)
            .await
            .unwrap();
        let wait = Message::new(Role::User).with_contents([Part::text("wait")]);
        for query in [ping(), wait] {
            let outcomes: Vec<_> = app.run_stream(&query).collect().await;
            assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
        }
        let history = app.get_session().await.unwrap().history;
        let whole = |pages: Vec<KeptMessage>| -> Vec<(u64, serde_json::Value)> {
            let values = pages.into_iter();
            values
                .map(|kept| (kept.seq, serde_json::to_value(kept.message).unwrap()))
                .collect()
        };
        let expected = whole(
            (history.iter().zip(0..))
                .map(|(message, seq)| KeptMessage {
                    seq,
                    message: message.clone(),
                })
                .collect(),
        );

        let page = app.get_history(&HistoryQuery::default()).await.unwrap();
        assert_eq!((whole(page.messages), page.next), (expected.clone(), None));
        let (mut forward, mut query) = (Vec::new(), HistoryQuery::default().limit(2));
        loop {
            let page = client.get_history("p", app.id(), &query).await.unwrap();
            forward.extend(page.messages);
            match page.next {
                Some(next) => query = HistoryQuery::after(next).limit(2),
                None => break,
            }
        }
        assert_eq!(whole(forward), expected);
        let (mut back, mut query) = (Vec::new(), HistoryQuery::latest().limit(3));
        loop {
            let page = app.get_history(&query).await.unwrap();
            back.splice(0..0, page.messages);
            match page.next {
                Some(next) => query = HistoryQuery::before(next).limit(3),
                None => break,
            }
        }
        assert_eq!(whole(back), expected);

        let raw = http_over_x::Client::embed(admin_router(one(project)));
        let path = format!("/agents/p/sessions/{}/history?limit=many", app.id());
        let refused = raw.get::<serde_json::Value>(&path).await.err().unwrap();
        assert_eq!(refused.code(), Some("invalid_args"));
        let query = HistoryQuery::default();
        let refused = client.get_history("p", "none", &query).await;
        assert_eq!(refused.err().unwrap().status(), Some(404));
    }

    /// Who follows a session is given each message of its history once and in order, those
    /// kept before they began and those kept after alike, however a turn runs as they begin.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_who_follows_a_session_is_given_each_message_once_in_order() {
        let (client, id) = parrot_session("parrot/slow").await;
        let client = Arc::new(client);
        let turns = tokio::spawn({
            let (client, id) = (client.clone(), id.clone());
            async move {
                for _ in 0..3 {
                    let outcomes: Vec<_> = client.run_stream("p", &id, &ping()).collect().await;
                    assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
                }
            }
        });
        // Each turn keeps the query and the model's answer: six messages in all.
        let followers: Vec<_> = (0..20u64)
            .map(|i| {
                let (client, id) = (client.clone(), id.clone());
                tokio::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(i * 80)).await;
                    let mut followed = Box::pin(client.follow_session("p", &id, None));
                    let mut seqs = Vec::new();
                    while seqs.last() != Some(&5) {
                        let event = tokio::time::timeout(
                            std::time::Duration::from_secs(5),
                            followed.next(),
                        );
                        if let SessionEvent::Kept { seq, .. } =
                            event.await.unwrap().unwrap().unwrap()
                        {
                            seqs.push(seq);
                        }
                    }
                    seqs
                })
            })
            .collect();
        let turns = tokio::time::timeout(std::time::Duration::from_secs(10), turns);
        turns.await.expect("the turns end").unwrap();
        for follower in followers {
            assert_eq!(follower.await.unwrap(), (0..6).collect::<Vec<u64>>());
        }

        // From a position on, only those after it.
        let mut followed = Box::pin(client.follow_session("p", &id, Some(3)));
        let mut given = Vec::new();
        while given.len() < 2 {
            let event = tokio::time::timeout(std::time::Duration::from_secs(5), followed.next());
            if let Some(Ok(SessionEvent::Kept { seq, .. })) = event.await.unwrap() {
                given.push(seq);
            }
        }
        assert_eq!(given, [4, 5]);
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

    /// A spec whose browser is the user's, in a sandbox with no network.
    fn user_browser_spec() -> AgentSpec {
        let mut sandbox = SandboxSpec::new(virtx::Recipe::new("python:3.12-slim"))
            .abin(crate::tool::BROWSER_ABIN)
            .network(false)
            .browser(ailoy_core::agent::SandboxBrowser::User);
        sandbox.memory_mib = Some(2048);
        AgentSpec::new("parrot/browses")
            .sandbox(sandbox)
            .tools(["browser_navigate"])
    }

    /// The Ailoy extension in a Chrome's place, connected to the server at `at` by `key`, a
    /// query: each CDP request answered as `Browser.getVersion` would be, and each message that
    /// comes sent on the receiver. The task ends as the server closes it, on the close code.
    async fn fake_extension(
        at: &str,
        key: &str,
    ) -> (
        tokio::task::JoinHandle<Option<u16>>,
        futures::channel::mpsc::UnboundedReceiver<serde_json::Value>,
    ) {
        use futures::SinkExt as _;
        use tokio_tungstenite::tungstenite::Message as Ws;
        let url = format!("ws://{at}/browser?{key}");
        let (socket, _) = tokio_tungstenite::connect_async(url).await.unwrap();
        let (mut sink, mut stream) = socket.split();
        let (came, messages) = futures::channel::mpsc::unbounded();
        let task = tokio::spawn(async move {
            while let Some(Ok(message)) = stream.next().await {
                match message {
                    Ws::Text(text) => {
                        let message: serde_json::Value = serde_json::from_str(&text).unwrap();
                        if let Some(id) = message.get("id") {
                            let answer = json!({"id": id, "result": {"product": "Fake/1"}});
                            let _ = sink.send(Ws::Text(answer.to_string().into())).await;
                        }
                        let _ = came.unbounded_send(message);
                    }
                    Ws::Close(frame) => return frame.map(|frame| u16::from(frame.code)),
                    _ => {}
                }
            }
            None
        });
        (task, messages)
    }

    /// What a CDP client in `sandbox` is answered to `Browser.getVersion` at the user's browser,
    /// over a WebSocket of its own.
    async fn version_in(sandbox: &virtx::Sandbox) -> String {
        const CLIENT: &str = r#"
import base64, json, os, socket, struct
s = socket.create_connection(("10.0.2.2", 9222), timeout=10)
key = base64.b64encode(os.urandom(16)).decode()
s.sendall(("GET /devtools/browser/ailoy HTTP/1.1\r\nHost: 10.0.2.2:9222\r\n"
           "Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
           f"Sec-WebSocket-Key: {key}\r\n\r\n").encode())
f = s.makefile("rb")
while f.readline() not in (b"\r\n", b""): pass
data = json.dumps({"id": 1, "method": "Browser.getVersion"}).encode()
mask = os.urandom(4)
s.sendall(bytes([0x81, 0x80 | len(data)]) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))
op, n = f.read(2)
n &= 0x7f
if n == 126: n = struct.unpack(">H", f.read(2))[0]
print(f.read(n).decode() if op == 0x81 else f"closed {op}")
"#;
        let out = crate::console::exec(sandbox, ["python3", "-c", CLIENT], Some(30_000));
        let out = out.await.unwrap();
        format!("{}{}", out.stdout, out.stderr)
    }

    /// What the last turn of `app`, of a [`Parrot`] that browses, answered.
    async fn browsed(app: &AppClient, url: &str) -> String {
        let asked = Message::new(Role::User).with_contents([Part::text(url)]);
        let ran: Vec<_> = app.run_stream(&asked).collect().await;
        assert!(ran.iter().all(Result::is_ok), "{ran:?}");
        let state = app.get_session().await.unwrap();
        let last = state.history.last().unwrap();
        last.contents.iter().filter_map(Part::as_text).collect()
    }

    /// A session's browser calls reach the user's browser the extension connects by a code,
    /// from a sandbox with no network: CDP carried both ways as it is. Before the extension
    /// connects, and once it goes, a call is answered that it is not connected; it reconnects
    /// by its resume token, not by the code again; the session removed, it is closed so.
    #[tokio::test]
    async fn test_a_session_drives_the_browser_its_extension_connects() {
        let virtx = crate::test_sandbox().await.client().clone();
        let project = parrots(user_browser_spec(), Some(virtx.clone()));
        let served = router(one(project.clone()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = listener.local_addr().unwrap().to_string();
        tokio::spawn(http_over_x::serve_tcp(served.clone(), listener));
        let args = AppSessionCreateArgs::new("p");
        let app = AppClient::over(signed_in(served, Some("as-a")), &args).await;
        let app = app.unwrap();
        let not_connected = browsed(&app, "https://example.com").await;
        assert!(not_connected.contains("not connected"), "{not_connected}");

        let code = app.browser_code().await.unwrap();
        assert_eq!(code.code.len(), 6);
        let crockford = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
        assert!(code.code.bytes().all(|b| crockford.contains(&b)));
        let (extension, mut came) = fake_extension(&at, &format!("code={}", code.code)).await;
        let attached = came.next().await.unwrap();
        assert_eq!(attached["method"], "Ailoy.attached");
        assert_eq!(attached["params"]["session"], app.id());
        let resume = attached["params"]["resume"].as_str().unwrap().to_owned();

        // The call forwards the sandbox's port, its client reaching the extension.
        browsed(&app, "https://example.com").await;
        let id = app.get_session().await.unwrap().sandbox_id.unwrap();
        let sandbox = virtx.get_sandbox(id).await.unwrap();
        let version = version_in(&sandbox).await;
        assert!(version.contains(r#""product":"Fake/1""#), "{version}");
        let methods: Vec<_> = std::iter::from_fn(|| came.try_recv().ok())
            .filter_map(|message| message["method"].as_str().map(str::to_owned))
            .collect();
        assert!(
            methods.contains(&"Ailoy.clientConnected".into()),
            "{methods:?}"
        );
        assert!(
            methods.contains(&"Browser.getVersion".into()),
            "{methods:?}"
        );

        let (used, _) = fake_extension(&at, &format!("code={}", code.code)).await;
        assert_eq!(used.await.unwrap(), Some(user_browser::UNKNOWN_KEY));
        extension.abort();
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        let not_connected = browsed(&app, "https://example.com").await;
        assert!(not_connected.contains("not connected"), "{not_connected}");

        let (extension, mut came) = fake_extension(&at, &format!("resume={resume}")).await;
        assert_eq!(came.next().await.unwrap()["method"], "Ailoy.attached");
        let version = version_in(&sandbox).await;
        assert!(version.contains(r#""product":"Fake/1""#), "{version}");

        project.remove_session("p", app.id()).await.unwrap();
        let closed = tokio::time::timeout(std::time::Duration::from_secs(5), extension);
        let closed = closed.await.unwrap().unwrap();
        assert_eq!(closed, Some(user_browser::SESSION_REMOVED));
    }

    /// A code is given only for a session whose spec drives its user's browser.
    #[tokio::test]
    async fn test_no_browser_code_for_a_session_that_drives_the_sandbox_s() {
        let served = router(one(parrots(AgentSpec::new("parrot/x"), None)));
        let args = AppSessionCreateArgs::new("p");
        let app = AppClient::over(signed_in(served, Some("as-a")), &args).await;
        let error = app.unwrap().browser_code().await.err().unwrap();
        assert_eq!(error.status(), Some(409));
        assert_eq!(error.code(), Some("no_user_browser"));
    }

    /// What the session `id` of `p` answers the message `text` with, the turn's last.
    async fn said_to(client: &Client, id: &str, text: &str) -> String {
        let query = Message::new(Role::User).with_contents([Part::text(text)]);
        let deltas = client.run_stream("p", id, &query);
        let deltas = deltas.map(|delta| delta.map_err(anyhow::Error::from));
        let messages: Vec<_> = into_messages(deltas).collect().await;
        let last = messages.last().unwrap().as_ref().unwrap();
        text_of(&last.message)
    }

    /// A session of `p`, of [`parrots`], which spawns `w`: the project, a client of it, and the
    /// session's id. `w` is described as `does work`, and names `ask_user` and subagents of its
    /// own.
    async fn leading() -> (Project, Arc<Client>, String) {
        let project = parrots(AgentSpec::new("parrot/leads").subagents(["w"]), None);
        let worker = AgentSpec::new("parrot/works")
            .tools(["wait", "ask_user"])
            .subagents(["w"])
            .description("does work");
        (project.put_agent("w", &AgentPutArgs::new(worker)).await).unwrap();
        let client = Arc::new(Client::embed(admin_router(one(project.clone()))));
        let args = SessionCreateArgs::new();
        let id = client.create_session("p", &args).await.unwrap().id;
        (project, client, id)
    }

    /// The completion messages of `state`'s history: the id of the call each brings the result
    /// of, and its text.
    fn completions(state: &AgentState) -> Vec<(String, String)> {
        let completed = state.history.iter().filter(|m| m.role == Role::User);
        let completed = completed.filter_map(|m| Some((m.id.clone()?, text_of(m))));
        completed.collect()
    }

    /// Whether `state` has `n` completions, its last turn's answer after them, and its
    /// subagents idle.
    fn settled(state: &AgentState, n: usize) -> bool {
        completions(state).len() == n
            && state.history.last().is_some_and(|m| m.role == Role::Assistant)
            && (state.subagents.iter()).all(|sub| sub.status == SubagentStatus::Idle)
    }

    /// A subagent's answer comes to its session as the result of the call that spawned it,
    /// which begins a turn; the session lists it, its history is read by its name, its events
    /// go to the session's subscribers as its own, and it goes with its session.
    #[tokio::test]
    async fn test_a_subagent_s_answer_comes_as_the_result_of_the_call_that_spawned_it() {
        let (project, client, id) = leading().await;
        let mut events = Box::pin(project.subscribe("p", &id).await.unwrap());
        assert_eq!(said_to(&client, &id, "spawn:hi").await, "detached");
        let state = state_once(&client, &id, |state| settled(state, 1)).await;
        let done = completions(&state);
        assert_eq!(done[0].0, "c1");
        assert!(done[0].1.contains("did: hi"), "{}", done[0].1);
        assert_eq!(text_of(state.history.last().unwrap()), "pong");
        assert!(state.open_calls.is_empty());
        let listed = SubagentListOutputItem {
            id: "a".into(),
            agent: "w".into(),
            status: SubagentStatus::Idle,
        };
        assert_eq!(state.subagents, [listed]);
        let kept = client.get_subagent("p", &id, "a").await.unwrap();
        assert_eq!(kept.history[0].id.as_deref(), Some("c1"));
        assert!(project.list_sessions("w").await.unwrap().is_empty());

        let mut ended = false;
        while let Ok(Some(event)) =
            tokio::time::timeout(std::time::Duration::from_millis(200), events.next()).await
        {
            if let SessionEvent::Subagent { id: of, event } = event {
                assert_eq!(of, "a");
                ended |= matches!(*event, SessionEvent::TurnEnded);
            }
        }
        assert!(ended);

        project.remove_session("p", &id).await.unwrap();
        let gone = project.store().find_session(&format!("{id}.a")).await;
        assert!(gone.unwrap().is_none());
    }

    /// Messages a subagent takes in one turn are answered by its last answer, given the last
    /// call; each call before it is told so.
    #[tokio::test]
    async fn test_calls_a_subagent_takes_in_one_turn_are_answered_by_its_last_answer() {
        let (_, client, id) = leading().await;
        assert_eq!(said_to(&client, &id, "spawn:wait").await, "detached");
        assert_eq!(said_to(&client, &id, "send:two").await, "detached");
        let state = state_once(&client, &id, |state| settled(state, 2)).await;
        let done: std::collections::HashMap<_, _> = completions(&state).into_iter().collect();
        assert!(done["c5"].contains("did: two"), "{}", done["c5"]);
        assert!(done["c1"].contains("together with the call c5"), "{}", done["c1"]);
        let kept = client.get_subagent("p", &id, "a").await.unwrap();
        let ids: Vec<_> = (kept.history.iter())
            .filter(|m| m.role == Role::User)
            .map(|m| m.id.as_deref())
            .collect();
        assert_eq!(ids, [Some("c1"), Some("c5")]);
    }

    /// A working subagent interrupted stops, its calls given the error, and stays; the user
    /// answers none of its calls.
    #[tokio::test]
    async fn test_a_subagent_interrupted_stops_and_stays() {
        let (_, client, id) = leading().await;
        assert_eq!(said_to(&client, &id, "spawn:wait").await, "detached");
        let answer = Message::new(Role::Tool)
            .with_contents([Part::text("x")])
            .with_id("c1");
        let answered: Vec<_> = client.run_stream("p", &id, &answer).collect().await;
        let error = answered[0].as_ref().err().unwrap();
        assert_eq!(error.code(), Some("no_open_call"));

        said_to(&client, &id, "interrupt").await;
        let state = state_once(&client, &id, |state| settled(state, 1)).await;
        let interrupted = (state.history.iter()).any(|m| text_of(m) == "interrupted a");
        assert!(interrupted);
        let done = completions(&state);
        assert!(done[0].1.contains("stopped: the turn was cancelled"), "{}", done[0].1);
        assert_eq!(state.subagents.len(), 1);
        let again = said_to(&client, &id, "interrupt").await;
        assert_eq!(again, "error: the subagent 'a' is not working");
    }

    /// Only an idle subagent is killed, and its name is free again.
    #[tokio::test]
    async fn test_only_an_idle_subagent_is_killed() {
        let (_, client, id) = leading().await;
        assert_eq!(said_to(&client, &id, "spawn:wait").await, "detached");
        let refused = said_to(&client, &id, "kill").await;
        assert_eq!(refused, "error: the subagent 'a' is working: interrupt it first");
        state_once(&client, &id, |state| settled(state, 1)).await;

        assert_eq!(said_to(&client, &id, "kill").await, "killed a");
        let state = client.get_session("p", &id).await.unwrap();
        assert!(state.subagents.is_empty());
        let error = client.get_subagent("p", &id, "a").await.err().unwrap();
        assert_eq!(error.status(), Some(404));
        assert_eq!(said_to(&client, &id, "spawn:again").await, "detached");
    }

    /// A subagent spawns none, asks no one, and writes to its session by `message_parent`; a
    /// session spawns only the agents its spec names, each described to its model.
    #[tokio::test]
    async fn test_a_subagent_spawns_none_and_writes_to_its_session() {
        let (_, client, id) = leading().await;
        assert_eq!(said_to(&client, &id, "spawn:tools").await, "detached");
        let state = state_once(&client, &id, |state| settled(state, 1)).await;
        let done = completions(&state);
        assert!(done[0].1.contains("message_parent,wait"), "{}", done[0].1);
        let described = said_to(&client, &id, "describe").await;
        assert!(described.contains("- w: does work"), "{described}");
        let refused = said_to(&client, &id, "spawn-as:p").await;
        assert_eq!(refused, "error: 'p' is not an agent you can spawn");

        let (_, client, id) = leading().await;
        assert_eq!(said_to(&client, &id, "spawn:tell").await, "detached");
        let state = state_once(&client, &id, |state| settled(state, 1)).await;
        let written = (state.history.iter())
            .filter(|m| m.role == Role::User && m.id.is_none())
            .any(|m| text_of(m).ends_with("The subagent 'a' writes:\nhalfway"));
        assert!(written, "{:?}", state.history);
        assert!(completions(&state)[0].1.contains("done"));
    }
}
