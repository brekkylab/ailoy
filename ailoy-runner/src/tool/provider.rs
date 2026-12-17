use ailoy_core::tool::ToolSet;

use crate::{
    agent::default_provider,
    tool::{MCPServer, MCPTransport},
};

/// Provide the tools of `set` in the [`default_provider`], each in place of one of its name: a
/// function of this process (`(ToolDesc, ToolFunc)`), a group of this crate's, or a set of your
/// own. Answers their names, to list in a spec's `tools`.
pub fn register_tools(set: impl ToolSet + 'static) -> Vec<String> {
    default_provider().write().unwrap().tools.set(set)
}

/// Stop providing the tool `name` in the [`default_provider`]. Answers whether it was provided.
pub fn remove_tool(name: &str) -> bool {
    default_provider().write().unwrap().tools.remove(name)
}

/// Connect to the MCP server `transport` names and provide each of its tools as
/// `{prefix}__{name}` in the [`default_provider`], in place of a server there under the prefix.
/// Answers their names.
///
/// A stdio server runs outside any sandbox, with this process's access.
pub async fn register_mcp(prefix: &str, transport: MCPTransport) -> anyhow::Result<Vec<String>> {
    let server = MCPServer::connect(prefix, transport).await?;
    let mut provider = default_provider().write().unwrap();
    (provider.tools).remove_by_prefix(&MCPServer::name_prefix(prefix));
    Ok(provider.tools.set(server))
}

/// Stop providing the tools registered under `prefix` in the [`default_provider`], and end that
/// server's session. Answers how many were removed.
pub fn unregister_mcp(prefix: &str) -> usize {
    let name_prefix = MCPServer::name_prefix(prefix);
    (default_provider().write().unwrap().tools).remove_by_prefix(&name_prefix)
}

#[cfg(test)]
mod tests {
    use ailoy_core::tool::ToolDescBuilder;

    use super::*;
    use crate::tool_func;

    #[test]
    fn test_a_registered_tool_is_provided_until_it_is_removed() {
        let desc = ToolDescBuilder::new("registered_echo").build();
        let names = register_tools((desc, tool_func!(|args: Value| -> Value { args })));
        assert_eq!(names, ["registered_echo"]);
        assert!(
            default_provider()
                .read()
                .unwrap()
                .tools
                .contains("registered_echo")
        );

        assert!(remove_tool("registered_echo"));
        assert!(
            !default_provider()
                .read()
                .unwrap()
                .tools
                .contains("registered_echo")
        );
        assert!(!remove_tool("registered_echo"));
    }

    #[test]
    fn test_unregistering_a_prefix_nothing_is_under_removes_nothing() {
        assert_eq!(unregister_mcp("no-such-server"), 0);
    }
}
