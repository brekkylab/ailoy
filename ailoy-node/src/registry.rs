//! The tools of this process's provider, which an agent makes the tools it names through: every
//! built-in tool from the start, as models have a provider per org (see [`crate::model`]).
//!
//! The registering functions return the names of the tools they provide, to list in a spec's
//! `tools`.

use std::collections::HashMap;

use ailoy::tool::{
    MCPTransport, ToolDesc, WebSearchProvider,
    get_web_search_provider as get_web_search_provider_rs, register_mcp, register_tools,
    remove_tool as remove_tool_rs, set_web_search_provider as set_web_search_provider_rs,
    unregister_mcp as unregister_mcp_rs,
};
use napi::{
    Env, JsValue, ValueType,
    bindgen_prelude::{FromNapiValue, PromiseRaw, Unknown, within_runtime_if_available},
};
use napi_derive::napi;

use crate::{
    convert::{from_js, string, strings},
    error::{self, Result, promise, thrown},
    tool::{Callback, tool_func},
};

/// Stop providing the tool `name`. Answers whether it was provided.
#[napi]
pub fn remove_tool_provider(#[napi(ts_arg_type = "string")] name: Unknown<'_>) -> Result<bool> {
    let name = string(name, "name")?;
    Ok(remove_tool_rs(&name))
}

fn tool_callback(env: &Env, func: Unknown<'_>) -> Result<Callback> {
    match func.get_type().map_err(|e| error::invalid(e.reason))? {
        ValueType::Function => unsafe { Callback::from_napi_value(env.raw(), func.raw()) }
            .map_err(|e| error::invalid(e.reason)),
        _ => Err(error::invalid("a tool's func has to be a function")),
    }
}

/// Provide the tool `desc` describes by calling `func`, in place of one of its name, and answer
/// its name. See [`crate::tool`] for how `func` is called.
///
/// `desc.name` is what the model calls and what a spec lists.
#[napi]
pub fn register_tool(
    env: &Env,
    #[napi(ts_arg_type = "ToolDesc")] desc: Unknown<'_>,
    #[napi(ts_arg_type = "(args: any) => unknown")] func: Unknown<'_>,
) -> Result<String> {
    let func = tool_callback(env, func)?;
    let parsed: ToolDesc = from_js(env, desc, "a tool description")?;
    let name = parsed.name.clone();
    register_tools((parsed, tool_func(func)));
    Ok(name)
}

/// Start the MCP server `command args…` on this host and provide each of its tools as
/// `{prefix}__{name}`, in place of a server there under it, settling with their names.
///
/// The server runs outside any console, with this process's access — register only servers
/// you trust.
#[napi(ts_return_type = "Promise<Array<string>>")]
pub fn register_mcp_stdio<'env>(
    env: &'env Env,
    #[napi(ts_arg_type = "string")] prefix: Unknown<'_>,
    #[napi(ts_arg_type = "string")] command: Unknown<'_>,
    #[napi(ts_arg_type = "Array<string> | null")] args: Option<Unknown<'_>>,
) -> napi::Result<PromiseRaw<'env, Vec<String>>> {
    let prepared = (|| -> Result<_> {
        Ok((
            string(prefix, "prefix")?,
            string(command, "command")?,
            strings(args, "args")?,
        ))
    })();
    let (prefix, command, args) = prepared.map_err(|e| thrown(env, e))?;
    promise(env, async move {
        let transport = MCPTransport::Stdio { command, args };
        register_mcp(&prefix, transport)
            .await
            .map_err(error::anyhow)
    })
}

/// Connect to the streamable-HTTP MCP server at `url`, sending `headers` with each request,
/// and provide each of its tools as `{prefix}__{name}`, in place of a server there under it,
/// settling with their names.
#[napi(ts_return_type = "Promise<Array<string>>")]
pub fn register_mcp_streamable_http<'env>(
    env: &'env Env,
    #[napi(ts_arg_type = "string")] prefix: Unknown<'_>,
    #[napi(ts_arg_type = "string")] url: Unknown<'_>,
    headers: Option<HashMap<String, String>>,
) -> napi::Result<PromiseRaw<'env, Vec<String>>> {
    let prepared = (|| -> Result<_> { Ok((string(prefix, "prefix")?, string(url, "url")?)) })();
    let (prefix, url) = prepared.map_err(|e| thrown(env, e))?;
    promise(env, async move {
        let headers = headers.unwrap_or_default().into_iter().collect();
        let transport = MCPTransport::StreamableHTTP { url, headers };
        register_mcp(&prefix, transport)
            .await
            .map_err(error::anyhow)
    })
}

/// Drop the tools registered under `prefix` and end that server's session. Answers with how
/// many were removed.
#[napi]
pub fn unregister_mcp(#[napi(ts_arg_type = "string")] prefix: Unknown<'_>) -> Result<u32> {
    let prefix = string(prefix, "prefix")?;
    // Off the runtime is fine for the provider, but ending the session cancels a task on it.
    Ok(within_runtime_if_available(|| unregister_mcp_rs(&prefix)) as u32)
}

/// Search with `provider` — `'web'`, `'brave'`, `'tavily'`, `'exa'` or `'naver'` — in every
/// `web_search` tool built from now on.
#[napi]
pub fn set_web_search_provider(
    env: &Env,
    #[napi(ts_arg_type = "WebSearchProvider")] provider: Unknown<'_>,
) -> Result<()> {
    set_web_search_provider_rs(from_js::<WebSearchProvider>(
        env,
        provider,
        "a web search provider",
    )?);
    Ok(())
}

/// The provider `web_search` tools are built with.
#[napi(ts_return_type = "WebSearchProvider")]
pub fn get_web_search_provider() -> String {
    get_web_search_provider_rs().to_string()
}
