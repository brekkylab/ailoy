//! MCP (Model Context Protocol) client support.
//!
//! Discovery (`tools/list`) happens once, at registration; the server becomes one
//! [`ToolSet`](crate::tool::ToolSet), an [`MCPServer`], of each of its tools under a
//! prefix, sharing the live connection:
//!
//! ```text
//! MCPServer::connect("github", transport)   ← async: initialize + tools/list
//!         │
//!         │  ToolProvider::set(server)          ← N names
//!         ▼
//! "github__create_issue" ┐
//! "github__list_issues"  ┴→ MCPServer
//! ```
//!
//! The server's session ends once none of its tools is provided any more.
//!
//! ```no_run
//! # use ailoy_runner::{agent::{AgentSpec, default_provider}, tool::{MCPServer, MCPTransport}};
//! # async fn example() -> anyhow::Result<()> {
//! let transport = MCPTransport::Stdio {
//!     command: "npx".into(),
//!     args: vec!["-y".into(), "@modelcontextprotocol/server-github".into()],
//! };
//! let server = MCPServer::connect("github", transport).await?;
//! let names = default_provider().write().unwrap().tools.set(server);
//!
//! let spec = AgentSpec::new("anthropic/claude-sonnet-4-6").tools(names);
//!
//! // ... build and run agents against `spec` ...
//!
//! // Ends the child process; without this it outlives every agent that used it.
//! let prefix = MCPServer::name_prefix("github");
//! default_provider().write().unwrap().tools.remove_by_prefix(&prefix);
//! # Ok(())
//! # }
//! ```

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use anyhow::Context as _;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use rmcp::{
    RoleClient, ServiceExt as _,
    model::{CallToolRequestParams, CallToolResult, ContentBlock, ResourceContents},
    service::RunningService,
    transport::{
        StreamableHttpClientTransport, TokioChildProcess,
        streamable_http_client::StreamableHttpClientTransportConfig,
    },
};

use crate::{
    datatype::{Bytes, Value},
    message::{Message, Part, Role},
    tool::{MAX_TOOL_NAME_LEN, ToolDesc, ToolDescBuilder, ToolFunc, ToolSet, sanitize_tool_name},
    tool_func,
};

/// Separator between the registry prefix and the server's own tool name.
///
/// Not `/` or `.`: the OpenAI and Anthropic schemas limit tool names to
/// `[A-Za-z0-9_-]`. Doubled so the boundary stays legible when a prefix or
/// remote name contains `_` itself.
pub const MCP_NAME_SEPARATOR: &str = "__";

// ── Connection ────────────────────────────────────────────────────────────────

/// A live MCP session plus the tool list it reported at startup.
pub struct MCPConnection {
    service: RunningService<RoleClient, ()>,
    tools: Vec<rmcp::model::Tool>,
}

impl std::fmt::Debug for MCPConnection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MCPConnection")
            .field(
                "tools",
                &self
                    .tools
                    .iter()
                    .map(|t| t.name.as_ref())
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl MCPConnection {
    /// Spawn `command` and speak MCP over its stdio.
    ///
    /// Stderr goes to `/dev/null` so server logs don't interleave with the host's
    /// terminal output.
    pub async fn stdio(
        command: impl AsRef<str>,
        args: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> anyhow::Result<Self> {
        let mut cmd = tokio::process::Command::new(command.as_ref());
        cmd.args(args.into_iter().map(|a| a.as_ref().to_string()));

        let (transport, _stderr) = TokioChildProcess::builder(cmd)
            .stderr(std::process::Stdio::null())
            .spawn()?;

        Self::serve(transport).await
    }

    /// Connect to a remote MCP server over streamable HTTP, sending `headers` with each request.
    pub async fn streamable_http(
        url: impl AsRef<str>,
        headers: &BTreeMap<String, String>,
    ) -> anyhow::Result<Self> {
        let mut sent = HashMap::with_capacity(headers.len());
        for (name, value) in headers {
            let header = || format!("the header {name:?}");
            let name = reqwest::header::HeaderName::try_from(name.as_str()).with_context(header)?;
            let value = reqwest::header::HeaderValue::try_from(value).with_context(header)?;
            sent.insert(name, value);
        }
        let config =
            StreamableHttpClientTransportConfig::with_uri(url.as_ref()).custom_headers(sent);
        Self::serve(StreamableHttpClientTransport::from_config(config)).await
    }

    /// Drive `initialize` and the paginated `tools/list` that follows it.
    ///
    /// `()` is rmcp's do-nothing client handler: this crate is a tool caller, so
    /// it answers no server-initiated requests (no sampling, no roots).
    pub(crate) async fn serve<T, E, A>(transport: T) -> anyhow::Result<Self>
    where
        T: rmcp::transport::IntoTransport<RoleClient, E, A>,
        E: std::error::Error + Send + Sync + 'static,
    {
        let service = ().serve(transport).await?;
        let tools = service.peer().list_all_tools().await?;
        Ok(Self { service, tools })
    }

    /// The tools the server reported, as it named them.
    pub fn tools(&self) -> &[rmcp::model::Tool] {
        &self.tools
    }

    /// Close the session, which for a stdio server also ends the child process.
    ///
    /// Cancellation rather than [`RunningService::cancel`] because the entries in
    /// the registry share this connection through an `Arc` and so none of them
    /// can consume it by value.
    pub fn shutdown(&self) {
        self.service.cancellation_token().cancel();
    }
}

/// How an MCP (Model Context Protocol) server is reached.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum MCPTransport {
    /// Spawns a child process and communicates over its stdio.
    ///
    /// `command` is the executable, not a shell line: `args` are passed through
    /// as written, so nothing here is word-split or glob-expanded.
    ///
    /// The server runs on the host, outside the agent's sandbox, with whatever access this
    /// process has: connect only to servers the caller trusts.
    Stdio { command: String, args: Vec<String> },

    /// Connects to a remote MCP server over HTTP streaming, at `url`, sending `headers` with
    /// each request.
    StreamableHTTP {
        url: String,
        headers: BTreeMap<String, String>,
    },
}

// ── Registry entry ────────────────────────────────────────────────────────────

/// One remote tool, bound to the connection that serves it.
///
/// Cloning shares the session; every entry from the same server points at the
/// same `Arc`, which is what makes shutting one down a single operation.
#[derive(Clone)]
pub struct MCPToolEntry {
    conn: Arc<MCPConnection>,
    /// Unprefixed name the server knows; sent on the wire.
    remote_name: String,
}

impl std::fmt::Debug for MCPToolEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MCPToolEntry")
            .field("remote_name", &self.remote_name)
            .finish()
    }
}

impl MCPToolEntry {
    pub(crate) fn new(conn: Arc<MCPConnection>, remote_name: impl Into<String>) -> Self {
        Self {
            conn,
            remote_name: remote_name.into(),
        }
    }

    /// Build the [`ToolFunc`] that performs `tools/call` for this tool.
    ///
    /// Pure, not console-bound: the call goes to the server over a connection
    /// this entry already holds, so there is no sandbox to borrow and the
    /// resulting stream is `'static`.
    pub(crate) fn tool_func(&self) -> ToolFunc {
        let conn = self.conn.clone();
        let remote_name = self.remote_name.clone();

        tool_func!(async |args: Value, id: String| -> Message
            with [conn = conn.clone(), remote_name = remote_name.clone()]
            {
            // Non-object args mismatch the schema; reporting that helps the model
            // more than an empty call the server rejects.
            let arguments = match serde_json::Value::from(args) {
                serde_json::Value::Object(map) => Some(map),
                serde_json::Value::Null => None,
                other => {
                    return error_message(
                        id,
                        format!(
                            "expected a JSON object of arguments, got {}",
                            type_name_of(&other)
                        ),
                    );
                }
            };

            let mut params = CallToolRequestParams::new(remote_name.clone());
            if let Some(arguments) = arguments {
                params = params.with_arguments(arguments);
            }

            match conn.service.peer().call_tool(params).await {
                Ok(result) => Message::new(Role::Tool)
                    .with_contents(call_tool_result_to_parts(result))
                    .with_id(id),
                Err(e) => error_message(id, e.to_string()),
            }
        })
    }
}

/// Every tool one server reported, each under `{prefix}__{name}`, as a
/// [`ToolSet`].
pub struct MCPServer {
    conn: Arc<MCPConnection>,
    descs: Vec<ToolDesc>,
    /// The name the server knows each tool by, by the name it is provided under.
    remote_names: HashMap<String, String>,
}

impl MCPServer {
    /// Connect to the server `transport` reaches, and offer each of its tools as
    /// `{prefix}__{name}`.
    pub async fn connect(prefix: &str, transport: MCPTransport) -> anyhow::Result<Self> {
        let conn = match transport {
            MCPTransport::Stdio { command, args } => MCPConnection::stdio(command, args).await?,
            MCPTransport::StreamableHTTP { url, headers } => {
                MCPConnection::streamable_http(url, &headers).await?
            }
        };
        Ok(Self::new(prefix, conn))
    }

    /// What the name of every tool offered under `prefix` starts with, to remove them by.
    pub fn name_prefix(prefix: &str) -> String {
        prefixed_tool_name(prefix, "")
    }

    pub(crate) fn new(prefix: &str, conn: MCPConnection) -> Self {
        let mut descs = Vec::with_capacity(conn.tools().len());
        let mut remote_names = HashMap::with_capacity(conn.tools().len());
        for tool in conn.tools() {
            let desc = mcp_tool_desc(prefix, tool);
            remote_names.insert(desc.name.clone(), tool.name.to_string());
            descs.push(desc);
        }
        Self {
            conn: Arc::new(conn),
            descs,
            remote_names,
        }
    }
}

/// Once its tools are no longer provided, the session ends, which, for a stdio server, ends
/// the child process. An agent's call already under way fails.
impl Drop for MCPServer {
    fn drop(&mut self) {
        self.conn.shutdown();
    }
}

impl ToolSet for MCPServer {
    fn descs(&self) -> Vec<ToolDesc> {
        self.descs.clone()
    }

    fn make(&self, name: &str) -> anyhow::Result<ToolFunc> {
        let remote = self
            .remote_names
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("the MCP server has no tool '{name}'"))?;
        Ok(MCPToolEntry::new(self.conn.clone(), remote.clone()).tool_func())
    }
}

fn error_message(id: String, detail: impl std::fmt::Display) -> Message {
    Message::new(Role::Tool)
        .with_contents([Part::text(format!("Error: {detail}"))])
        .with_id(id)
}

fn type_name_of(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "a boolean",
        serde_json::Value::Number(_) => "a number",
        serde_json::Value::String(_) => "a string",
        serde_json::Value::Array(_) => "an array",
        serde_json::Value::Object(_) => "an object",
    }
}

// ── Descriptions ──────────────────────────────────────────────────────────────

/// Turn a server's tool into the [`ToolDesc`] a spec carries, under `prefix`.
pub(crate) fn mcp_tool_desc(prefix: &str, tool: &rmcp::model::Tool) -> ToolDesc {
    let name = prefixed_tool_name(prefix, &tool.name);
    warn_if_tool_name_too_long(&name);

    // Passed through verbatim: already JSON Schema, and rewriting risks
    // disagreeing with the server about what it accepts.
    let parameters = Value::from(serde_json::Value::Object((*tool.input_schema).clone()));

    let mut builder = ToolDescBuilder::new(name).parameters(parameters);
    if let Some(description) = tool.description.as_ref() {
        builder = builder.description(description.to_string());
    }
    if let Some(output_schema) = tool.output_schema.as_ref() {
        builder = builder.returns(Value::from(serde_json::Value::Object(
            (**output_schema).clone(),
        )));
    }
    builder.build()
}

/// Warn when `name` is longer than every model API will accept.
///
/// A warning, not an error: the target provider is unknown here.
fn warn_if_tool_name_too_long(name: &str) {
    if name.len() > MAX_TOOL_NAME_LEN {
        log::warn!(
            "tool name '{name}' is {} characters; some model APIs reject names over {MAX_TOOL_NAME_LEN}",
            name.len()
        );
    }
}

/// `{prefix}__{name}`, with anything a model API would refuse mapped to `_`.
///
/// Sanitises rather than refusing: the wire uses the verbatim remote name, and
/// one oddly-named tool should not cost the caller the whole server.
pub(crate) fn prefixed_tool_name(prefix: &str, remote_name: &str) -> String {
    let mut out =
        String::with_capacity(prefix.len() + MCP_NAME_SEPARATOR.len() + remote_name.len());
    out.push_str(&sanitize_tool_name(prefix));
    out.push_str(MCP_NAME_SEPARATOR);
    out.push_str(&sanitize_tool_name(remote_name));
    out
}

// ── Result mapping ────────────────────────────────────────────────────────────

/// Map a `tools/call` result onto the parts of a tool message.
///
/// A server that declares an `outputSchema` returns both `structuredContent` and
/// a text rendering of it in `content`; the structured form is preferred, since
/// it is the one the schema describes and the one a caller can parse.
pub(crate) fn call_tool_result_to_parts(result: CallToolResult) -> Vec<Part> {
    if result.is_error.unwrap_or(false) {
        // Errors are the server's own report of a failed call, not a transport
        // failure, so they belong in the conversation for the model to react to.
        let detail = result
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text(text) => Some(text.text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let detail = if detail.is_empty() {
            "the tool reported an error with no detail".to_string()
        } else {
            detail
        };
        return vec![Part::text(format!("Error: {detail}"))];
    }

    if let Some(structured) = result.structured_content {
        return vec![Part::value(Value::from(structured))];
    }

    let mut parts = Vec::with_capacity(result.content.len());
    for block in result.content {
        parts.push(content_block_to_part(block));
    }
    if parts.is_empty() {
        // A call that returned nothing still has to say so: an empty content
        // list would otherwise reach the model as a tool message with no parts.
        parts.push(Part::value(Value::Null));
    }
    parts
}

/// Unknown `#[non_exhaustive]` variants from a newer protocol become placeholder
/// text rather than being dropped, which would look like an empty result.
fn content_block_to_part(block: ContentBlock) -> Part {
    match block {
        ContentBlock::Text(text) => Part::text(text.text),

        ContentBlock::Image(image) => match BASE64.decode(image.data.as_bytes()) {
            Ok(data) => Part::image_embedded(image.mime_type.clone(), Bytes::from(data))
                .unwrap_or_else(|e| Part::text(format!("[unreadable image: {e}]"))),
            Err(e) => Part::text(format!("[image with undecodable base64 payload: {e}]")),
        },

        // No audio part exists in this crate's message model, and inlining the
        // base64 would put a blob in the history that no model reads. Describe
        // it instead, so the model knows something came back and what it was.
        ContentBlock::Audio(audio) => Part::text(format!(
            "[audio omitted: {}, {} bytes base64]",
            audio.mime_type,
            audio.data.len()
        )),

        ContentBlock::Resource(resource) => match resource.resource {
            ResourceContents::TextResourceContents { uri, text, .. } => {
                Part::text(format!("{uri}:\n{text}"))
            }
            ResourceContents::BlobResourceContents { uri, mime_type, .. } => Part::text(format!(
                "[binary resource omitted: {uri}{}]",
                mime_type.map(|m| format!(", {m}")).unwrap_or_default()
            )),
            other => Part::text(format!("[unsupported MCP resource: {other:?}]")),
        },

        ContentBlock::ResourceLink(link) => {
            Part::text(format!("[resource link: {} ({})]", link.name, link.uri))
        }

        other => Part::text(format!("[unsupported MCP content block: {other:?}]")),
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
pub(crate) mod tests {
    use futures::StreamExt as _;
    use rmcp::{
        ServerHandler,
        model::{
            CallToolResponse, ErrorData as McpError, ListToolsResult, PaginatedRequestParams,
            ServerConfig, Tool,
        },
        service::RequestContext,
    };

    use super::*;
    use crate::agent::AgentProvider;

    // ── A server to talk to ───────────────────────────────────────────────────

    /// `echo` returns plain content (an error for "boom"); `odd.name/tool` returns
    /// `structuredContent` under a name the model APIs refuse.
    #[derive(Clone)]
    pub(crate) struct TestServer;

    fn schema(json: serde_json::Value) -> Arc<rmcp::model::JsonObject> {
        Arc::new(json.as_object().expect("schema must be an object").clone())
    }

    impl ServerHandler for TestServer {
        fn get_info(&self) -> ServerConfig {
            ServerConfig::default()
        }

        fn list_tools(
            &self,
            _request: Option<PaginatedRequestParams>,
            _context: RequestContext<rmcp::RoleServer>,
        ) -> impl Future<Output = Result<ListToolsResult, McpError>> + Send + '_ {
            let tools = vec![
                Tool::new(
                    "echo",
                    "Echo the message back",
                    schema(serde_json::json!({
                        "type": "object",
                        "properties": { "message": { "type": "string" } },
                        "required": ["message"]
                    })),
                ),
                // A name with characters the model APIs refuse, to prove the
                // sanitised name is what gets registered and the raw one is
                // still what goes on the wire.
                Tool::new(
                    "odd.name/tool",
                    "Returns structured content",
                    schema(serde_json::json!({ "type": "object" })),
                ),
            ];
            std::future::ready(Ok(ListToolsResult::with_all_items(tools)))
        }

        fn call_tool(
            &self,
            request: CallToolRequestParams,
            _context: RequestContext<rmcp::RoleServer>,
        ) -> impl Future<Output = Result<CallToolResponse, McpError>> + Send + '_ {
            let result = match request.name.as_ref() {
                "echo" => {
                    let message = request
                        .arguments
                        .as_ref()
                        .and_then(|a| a.get("message"))
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string();
                    if message == "boom" {
                        CallToolResult::error(vec![ContentBlock::text("it went boom")])
                    } else {
                        CallToolResult::success(vec![ContentBlock::text(message)])
                    }
                }
                "odd.name/tool" => {
                    // Both halves, as a server with an `outputSchema` really
                    // answers: the structured value and a text rendering of it.
                    let mut result =
                        CallToolResult::success(vec![ContentBlock::text("{\"ok\":true}")]);
                    result.structured_content = Some(serde_json::json!({ "ok": true }));
                    result
                }
                other => {
                    return std::future::ready(Err(McpError::invalid_params(
                        format!("no such tool: {other}"),
                        None,
                    )));
                }
            };
            std::future::ready(Ok(CallToolResponse::Complete(result)))
        }
    }

    /// Client and server over an in-memory pipe — the real protocol, including
    /// `initialize` and `tools/list`, without a process or a socket.
    async fn connected() -> MCPConnection {
        let (client_io, server_io) = tokio::io::duplex(8192);
        tokio::spawn(async move {
            if let Ok(server) = TestServer.serve(server_io).await {
                let _ = server.waiting().await;
            }
        });
        MCPConnection::serve(client_io)
            .await
            .expect("connecting to the test server")
    }

    /// [`TestServer`] served over streamable HTTP on this machine's loopback, letting in a
    /// request whose `x-key` header is `key` alone: its URL.
    pub(crate) async fn served_over_http(key: &'static str) -> String {
        use axum::{extract::Request, http::StatusCode, middleware::Next, response::IntoResponse};
        use rmcp::transport::streamable_http_server::{
            StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
        };

        let config = StreamableHttpServerConfig::default()
            .with_json_response(true)
            .with_sse_keep_alive(None);
        let service: StreamableHttpService<TestServer, LocalSessionManager> =
            StreamableHttpService::new(|| Ok(TestServer), Default::default(), config);
        let keyed = axum::middleware::from_fn(move |request: Request, next: Next| async move {
            match request
                .headers()
                .get("x-key")
                .is_some_and(|sent| sent == key)
            {
                true => next.run(request).await,
                false => StatusCode::UNAUTHORIZED.into_response(),
            }
        });
        let router = axum::Router::new()
            .nest_service("/mcp", service)
            .layer(keyed);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, router).await });
        url
    }

    /// A server over streamable HTTP is sent the headers given with each request.
    #[tokio::test]
    async fn test_a_streamable_http_server_is_sent_the_headers_given() {
        let url = served_over_http("k").await;
        let headers = BTreeMap::from([("x-key".to_owned(), "k".to_owned())]);
        let conn = MCPConnection::streamable_http(&url, &headers)
            .await
            .unwrap();
        assert!(conn.tools().iter().any(|tool| tool.name == "echo"));
        assert!(
            MCPConnection::streamable_http(&url, &BTreeMap::new())
                .await
                .is_err()
        );
    }

    // ── Names ─────────────────────────────────────────────────────────────────

    #[test]
    fn test_prefixed_name_uses_double_underscore() {
        assert_eq!(
            prefixed_tool_name("github", "create_issue"),
            "github__create_issue"
        );
    }

    #[test]
    fn test_prefixed_name_sanitizes_both_halves() {
        // `/` and `.` are refused by the OpenAI and Anthropic name schemas.
        assert_eq!(
            prefixed_tool_name("my.server", "odd/name"),
            "my_server__odd_name"
        );
    }

    #[test]
    fn test_prefixed_name_keeps_hyphens_and_digits() {
        assert_eq!(prefixed_tool_name("srv-1", "get-time2"), "srv-1__get-time2");
    }

    // ── Descriptions ──────────────────────────────────────────────────────────

    #[test]
    fn test_tool_desc_passes_schema_through_unchanged() {
        let input = serde_json::json!({
            "type": "object",
            "properties": { "message": { "type": "string" } },
            "required": ["message"]
        });
        let tool = Tool::new("echo", "Echo it", schema(input.clone()));

        let desc = mcp_tool_desc("srv", &tool);

        assert_eq!(desc.name, "srv__echo");
        assert_eq!(desc.description.as_deref(), Some("Echo it"));
        assert_eq!(serde_json::Value::from(desc.parameters), input);
        assert!(desc.returns.is_none());
    }

    // ── Result mapping ────────────────────────────────────────────────────────

    #[test]
    fn test_structured_content_wins_over_its_text_rendering() {
        let mut result = CallToolResult::success(vec![ContentBlock::text("{\"ok\":true}")]);
        result.structured_content = Some(serde_json::json!({ "ok": true }));
        let parts = call_tool_result_to_parts(result);
        assert_eq!(parts.len(), 1);
        assert_eq!(
            parts[0]
                .as_value()
                .map(|v| serde_json::Value::from(v.clone())),
            Some(serde_json::json!({ "ok": true }))
        );
    }

    #[test]
    fn test_error_result_becomes_text_the_model_can_read() {
        let result = CallToolResult::error(vec![ContentBlock::text("rate limited")]);
        let parts = call_tool_result_to_parts(result);
        assert_eq!(parts[0].as_text(), Some("Error: rate limited"));
    }

    #[test]
    fn test_empty_result_still_produces_a_part() {
        let parts = call_tool_result_to_parts(CallToolResult::default());
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].as_value(), Some(&Value::Null));
    }

    #[test]
    fn test_image_content_is_decoded_not_dropped() {
        let png = vec![0x89, 0x50, 0x4E, 0x47];
        let result =
            CallToolResult::success(vec![ContentBlock::image(BASE64.encode(&png), "image/png")]);
        let parts = call_tool_result_to_parts(result);
        assert!(
            parts[0].is_image(),
            "expected an image part, got {:?}",
            parts[0]
        );
    }

    #[test]
    fn test_undecodable_image_degrades_to_text() {
        let result =
            CallToolResult::success(vec![ContentBlock::image("not base64!!", "image/png")]);
        let parts = call_tool_result_to_parts(result);
        assert!(parts[0].as_text().unwrap().contains("undecodable"));
    }

    fn provide(provider: &AgentProvider, names: &[String]) -> HashMap<String, ToolFunc> {
        names
            .iter()
            .map(|name| (name.clone(), provider.tools.create(name).unwrap().1))
            .collect()
    }

    // ── End to end ────────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_discovery_reports_every_tool() {
        let conn = connected().await;
        let names: Vec<_> = conn.tools().iter().map(|t| t.name.to_string()).collect();
        assert_eq!(names, vec!["echo", "odd.name/tool"]);
    }

    #[tokio::test]
    async fn test_registration_fans_one_server_out_into_entries() {
        let conn = connected().await;
        let mut provider = AgentProvider::new();
        let names = provider.tools.set(MCPServer::new("test", conn));

        assert_eq!(names, vec!["test__echo", "test__odd_name_tool"]);
        assert!(provider.tools.create("test__echo").is_ok());
    }

    #[tokio::test]
    async fn test_provided_func_calls_through_to_the_server() {
        let conn = connected().await;
        let mut provider = AgentProvider::new();
        let names = provider.tools.set(MCPServer::new("test", conn));

        let funcs = provide(&provider, &names);
        let func = funcs.get("test__echo").expect("echo was registered");

        // Pure: an MCP call needs no console, so the stream is `'static`.
        let out = func
            .call_pure(crate::to_value!({ "message": "hello" }), "call-1")
            .expect("MCP tools are pure")
            .next()
            .await
            .expect("one output");

        assert_eq!(out.message.contents[0].as_text(), Some("hello"));
        assert_eq!(out.message.id.as_deref(), Some("call-1"));
    }

    #[tokio::test]
    async fn test_sanitized_name_still_calls_the_servers_own_name() {
        let conn = connected().await;
        let mut provider = AgentProvider::new();
        let names = provider.tools.set(MCPServer::new("test", conn));

        let funcs = provide(&provider, &names);
        let out = funcs
            .get("test__odd_name_tool")
            .expect("the renamed tool was registered")
            .call_pure(Value::object_empty(), "call-1")
            .unwrap()
            .next()
            .await
            .unwrap();

        // Reaching the handler at all proves `odd.name/tool` went out on the
        // wire, not the sanitised `odd_name_tool` the model sees.
        assert_eq!(
            out.message.contents[0]
                .as_value()
                .map(|v| serde_json::Value::from(v.clone())),
            Some(serde_json::json!({ "ok": true }))
        );
    }

    #[tokio::test]
    async fn test_server_side_error_reaches_the_model_as_text() {
        let conn = connected().await;
        let mut provider = AgentProvider::new();
        let names = provider.tools.set(MCPServer::new("test", conn));

        let funcs = provide(&provider, &names);
        let out = funcs
            .get("test__echo")
            .unwrap()
            .call_pure(crate::to_value!({ "message": "boom" }), "call-1")
            .unwrap()
            .next()
            .await
            .unwrap();

        assert_eq!(
            out.message.contents[0].as_text(),
            Some("Error: it went boom")
        );
    }

    #[tokio::test]
    async fn test_non_object_arguments_are_reported_not_sent() {
        let conn = connected().await;
        let mut provider = AgentProvider::new();
        let names = provider.tools.set(MCPServer::new("test", conn));

        let funcs = provide(&provider, &names);
        let out = funcs
            .get("test__echo")
            .unwrap()
            .call_pure(Value::string("just a string"), "call-1")
            .unwrap()
            .next()
            .await
            .unwrap();

        let text = out.message.contents[0].as_text().unwrap();
        assert!(text.starts_with("Error:"), "got {text}");
        assert!(text.contains("a string"), "got {text}");
    }

    #[tokio::test]
    async fn test_removing_the_prefix_takes_the_whole_server() {
        let conn = connected().await;
        let mut provider = AgentProvider::new();
        provider.tools.set(MCPServer::new("test", conn));

        let prefix = MCPServer::name_prefix("test");
        assert_eq!(provider.tools.remove_by_prefix(&prefix), 2);
        assert!(provider.tools.create("test__echo").is_err());
        assert_eq!(provider.tools.remove_by_prefix(&prefix), 0);
    }

    #[tokio::test]
    async fn test_removing_a_prefix_leaves_a_neighbouring_one() {
        let mut provider = AgentProvider::new();
        provider
            .tools
            .set(MCPServer::new("test", connected().await));
        provider
            .tools
            .set(MCPServer::new("test2", connected().await));

        // "test" must not take "test2": the prefix includes the separator.
        let prefix = MCPServer::name_prefix("test");
        assert_eq!(provider.tools.remove_by_prefix(&prefix), 2);
        assert!(provider.tools.create("test2__echo").is_ok());
    }
}
