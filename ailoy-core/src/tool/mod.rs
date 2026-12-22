//! A tool as described to a model ([`ToolDesc`]), and an MCP server a project on a server is
//! given the tools of ([`MCPServerPutArgs`]). A spec names a tool and holds none of them.

mod desc;
mod mcp;

pub use desc::*;
pub use mcp::*;
