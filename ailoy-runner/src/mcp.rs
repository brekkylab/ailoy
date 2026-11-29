//! The agents a project keeps, served to an MCP (Model Context Protocol) client, such as an
//! assistant's connector, over streamable HTTP at `/mcp`: each agent is a tool that runs one
//! turn of it, as the app's user the bearer token sent names, the same one [`router`](crate::router)
//! lets in.
//!
//! A call without a `session_id` starts a session, with the sandbox its agent's spec names,
//! and its result names the session for the next call to go on with; a call with one goes on
//! with it, where it is the user's and of that agent.

use std::sync::Arc;

use ailoy_core::{
    message::{Message, Part, Role, into_messages},
    model::MODEL_KEY_HEADER,
};
use axum::{
    Router,
    extract::Request,
    http::request::Parts,
    middleware::{self, Next},
    response::Response,
};
use futures::StreamExt as _;
use rmcp::{
    RoleServer, ServerHandler,
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock,
        ErrorData as McpError, ListToolsResult, PaginatedRequestParams, ServerCapabilities,
        ServerConfig, Tool,
    },
    service::RequestContext,
    transport::streamable_http_server::{
        StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
    },
};
use serde_json::json;

use crate::{
    project::{Project, Projects},
    router::{Refused, bearer},
};

/// What `projects` serve to an MCP client at `/mcp`: the agents of the project its
/// `ailoy-project` header names, the default project without one, each a tool, to the app's
/// user the project's sign-in names by the bearer token sent; `401` for a token that names
/// none. Its path is none of [`router`](crate::router)'s or
/// [`admin_router`](crate::admin_router)'s, so it is merged with either.
pub fn mcp_router(projects: Arc<Projects>) -> Router {
    // Served statelessly: the sessions a call goes on with are the project's, named in its
    // args, so no MCP session is kept. Each request is let in by its bearer token, not by its
    // `Host`, so a server behind any name is reached.
    let config = StreamableHttpServerConfig::default()
        .with_legacy_session_mode(false)
        .with_json_response(true)
        .disable_allowed_hosts();
    let service: StreamableHttpService<Agents, LocalSessionManager> =
        StreamableHttpService::new(|| Ok(Agents), Default::default(), config);
    let sign_in = |project: Project, mut request: Request, next: Next| async move {
        let user = project.app_user(bearer(request.headers())).await;
        // What `Agents` reads of the request, as rmcp passes its `Parts` on.
        request
            .extensions_mut()
            .insert((project, user.map_err(Refused::from)?));
        Ok::<Response, Refused>(next.run(request).await)
    };
    Router::new()
        .route_service("/mcp", service)
        .route_layer(middleware::from_fn_with_state(projects, sign_in))
}

/// The agents of the project a request reaches, as the tools of an MCP server: what it serves
/// is read of each request, so one is the same for every request.
#[derive(Clone)]
struct Agents;

impl ServerHandler for Agents {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "Each tool is an agent that works in a sandbox of its own: call it with a `prompt` \
             to run one turn of it. A call without a `session_id` starts a new session, and its \
             result ends with the session's id; pass it as `session_id` to go on with that \
             session, its history and its sandbox.",
        )
    }

    async fn list_tools(
        &self,
        _: Option<PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        let (project, _) = signed_in(&context)?;
        let agents = project.list_agents().await;
        let agents = agents.map_err(|e| McpError::internal_error(e.to_string(), None))?;
        let schema = json!({
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "What to ask the agent."},
                "session_id": {
                    "type": "string",
                    "description": "The session to go on with, as a call's result named it; \
                                    none starts a new one.",
                },
            },
            "required": ["prompt"],
        });
        let schema = Arc::new(schema.as_object().expect("an object").clone());
        let tools = agents.into_iter().map(|agent| {
            let description = format!(
                "Run one turn of the agent '{}' ({}) on `prompt`, in its session `session_id`, \
                 or in a new session without one.",
                agent.name, agent.spec.model
            );
            Tool::new(agent.name, description, schema.clone())
        });
        Ok(ListToolsResult::with_all_items(tools.collect()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let (project, user) = signed_in(&context)?;
        let parts = context
            .extensions
            .get::<Parts>()
            .expect("rmcp passes the request on");
        let agent = request.name.as_ref();
        let args = request.arguments.unwrap_or_default();
        let Some(prompt) = args.get("prompt").and_then(|prompt| prompt.as_str()) else {
            return Err(McpError::invalid_params(
                "`prompt` is a string to ask",
                None,
            ));
        };
        let session = args.get("session_id").and_then(|id| id.as_str());

        // A refusal, or a turn failed partway, is the tool's result, for the model to read.
        let refused = |why: String| {
            let result = CallToolResult::error(vec![ContentBlock::text(why)]);
            Ok(CallToolResponse::Complete(result))
        };
        let id = match session {
            Some(id) => match project.agent_of(&user, id).await {
                Ok(of) if of == agent => id.to_owned(),
                Ok(_) => return refused(format!("the session '{id}' is not of '{agent}'")),
                Err(e) => return refused(e.to_string()),
            },
            None => match project.create_session(agent, Vec::new(), Some(user)).await {
                Ok(state) => state.id,
                Err(e) => return refused(e.to_string()),
            },
        };
        let query = Message::new(Role::User).with_contents([Part::text(prompt)]);
        // Where the agent's model is called with the client's key, the key sent.
        let model_key = (parts.headers.get(MODEL_KEY_HEADER)).and_then(|key| key.to_str().ok());
        let deltas = match project.run_stream(agent, &id, query, model_key).await {
            Ok(deltas) => deltas,
            Err(e) => return refused(format!("{e}\nsession_id: {id}")),
        };
        let mut answer = None;
        let mut messages = std::pin::pin!(into_messages(deltas));
        while let Some(message) = messages.next().await {
            match message {
                Ok(output) if output.message.role == Role::Assistant => {
                    answer = Some(output.message)
                }
                Ok(_) => {}
                Err(e) => return refused(format!("{e:#}\nsession_id: {id}")),
            }
        }
        // What the agent said last, its text.
        let texts = answer.iter().flat_map(|answer| &answer.contents);
        let answer: Vec<&str> = texts.filter_map(Part::as_text).collect();
        let result = CallToolResult::success(vec![
            ContentBlock::text(answer.join("\n")),
            ContentBlock::text(format!("session_id: {id}")),
        ]);
        Ok(CallToolResponse::Complete(result))
    }
}

/// The project a request reaches and the user it is from, as [`mcp_router`] let it in.
fn signed_in(context: &RequestContext<RoleServer>) -> Result<(Project, String), McpError> {
    let parts = context.extensions.get::<Parts>();
    let signed_in = parts.and_then(|parts| parts.extensions.get::<(Project, String)>());
    let signed_in = signed_in.ok_or_else(|| McpError::internal_error("not signed in", None))?;
    Ok(signed_in.clone())
}

#[cfg(test)]
mod tests {
    use ailoy_core::agent::AgentSpec;
    use rmcp::{
        RoleClient, ServiceExt as _,
        service::RunningService,
        transport::{
            StreamableHttpClientTransport,
            streamable_http_client::StreamableHttpClientTransportConfig,
        },
    };

    use super::*;
    use crate::router::tests::{one, parrots};

    /// `service` on this machine's loopback: the URL of its MCP server.
    async fn served(service: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, service).await });
        url
    }

    /// A client of the MCP server at `url`, sending `token` as its bearer token.
    async fn connect(url: &str, token: &str) -> anyhow::Result<RunningService<RoleClient, ()>> {
        let config = StreamableHttpClientTransportConfig::with_uri(url).auth_header(token);
        Ok(
            ().serve(StreamableHttpClientTransport::from_config(config))
                .await?,
        )
    }

    /// A call of the agent `agent` on `prompt`, in the session `session_id` where given: the
    /// texts of its result, and whether it is an error.
    async fn call(
        client: &RunningService<RoleClient, ()>,
        agent: &str,
        prompt: &str,
        session_id: Option<&str>,
    ) -> (Vec<String>, bool) {
        let mut args = json!({"prompt": prompt});
        if let Some(id) = session_id {
            args["session_id"] = json!(id);
        }
        let args = args.as_object().unwrap().clone();
        let params = CallToolRequestParams::new(agent.to_owned()).with_arguments(args);
        let result = client.peer().call_tool(params).await.unwrap();
        let texts = result.content.iter().filter_map(|block| match block {
            ContentBlock::Text(text) => Some(text.text.clone()),
            _ => None,
        });
        (texts.collect(), result.is_error.unwrap_or(false))
    }

    /// Each agent is a tool; a call without a session starts one of the user's, which a call
    /// naming it goes on with, and a session of another user is refused.
    #[tokio::test]
    async fn test_an_agent_is_a_tool_whose_calls_go_on_with_a_session() {
        let project = parrots(AgentSpec::new("parrot/x"), None);
        let url = served(mcp_router(one(project.clone()))).await;
        let as_a = connect(&url, "as-a").await.unwrap();
        let tools = as_a.peer().list_all_tools().await.unwrap();
        let names: Vec<&str> = tools.iter().map(|tool| tool.name.as_ref()).collect();
        assert_eq!(names, ["p"]);

        let (texts, failed) = call(&as_a, "p", "ping", None).await;
        assert!(!failed, "{texts:?}");
        assert_eq!(texts[0], "pong");
        let id = texts[1].strip_prefix("session_id: ").unwrap().to_owned();
        let kept = project
            .store()
            .get_session("p", &id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(kept.user.as_deref(), Some("a"));
        assert_eq!(kept.state.history.len(), 2);

        let (texts, failed) = call(&as_a, "p", "ping", Some(&id)).await;
        assert!(!failed, "{texts:?}");
        assert_eq!(texts[1], format!("session_id: {id}"));
        let kept = project
            .store()
            .get_session("p", &id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(kept.state.history.len(), 4);

        let as_b = connect(&url, "as-b").await.unwrap();
        let (_, failed) = call(&as_b, "p", "ping", Some(&id)).await;
        assert!(failed);
        let (_, failed) = call(&as_a, "nobody", "ping", None).await;
        assert!(failed);
    }

    /// A client whose token names no user of the project is refused before it is served.
    #[tokio::test]
    async fn test_no_user_is_let_in_without_a_token_the_project_names() {
        let project = parrots(AgentSpec::new("parrot/x"), None);
        let url = served(mcp_router(one(project))).await;
        assert!(connect(&url, "someone").await.is_err());
    }
}
