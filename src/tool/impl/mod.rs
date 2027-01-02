mod builtins;
mod mcp;

pub use builtins::WebSearchEngineKind;
pub(crate) use builtins::*;
/// The built-in shell tool, for an embedder that runs its own agent over a sandbox and wants the
/// same `shell` as the default agent: its description, and the function that runs a command in the
/// agent's sandbox.
pub use builtins::{get_shell_tool_desc, get_shell_tool_func, get_shell_tool_func_in};
pub use mcp::{MCP_NAME_SEPARATOR, MCPConnection, MCPToolEntry};
pub(crate) use mcp::{mcp_tool_desc, prefixed_tool_name};
