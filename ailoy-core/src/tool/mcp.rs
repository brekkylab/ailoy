//! What a project on a server is given an MCP server's tools by: [`MCPServerPutArgs`], kept with
//! its agents, and [`MCPServerListOutputItem`], as the server answers.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What `PUT /mcp-servers/{name}` takes: an MCP server over streamable HTTP, whose tools the
/// project is provided as `{name}__{tool}`, reached again as the project is.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MCPServerPutArgs {
    /// Its URL.
    pub url: String,

    /// Headers sent with each request to it, as the credentials it asks for.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
}

impl MCPServerPutArgs {
    /// The server at `url`, sent no headers of its own.
    pub fn new(url: impl Into<String>) -> Self {
        MCPServerPutArgs {
            url: url.into(),
            headers: BTreeMap::new(),
        }
    }

    /// Send `name` as `value` with each request.
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }
}

/// An MCP server a project is given the tools of, as the server answers it: its headers left
/// out, as they may hold its credentials.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MCPServerListOutputItem {
    /// The name it is kept under, which its tools' names start with.
    pub name: String,

    pub url: String,

    /// The names its tools are provided under; none while it is not reached.
    pub tools: Vec<String>,
}
