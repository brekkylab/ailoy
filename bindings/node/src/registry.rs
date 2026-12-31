//! The process-wide registry an agent builds its tools from: a provider per tool name, seeded
//! with every built-in tool, as models have one per org (see [`crate::model`]).
//!
//! The registering functions return the tool descriptions they registered, to pass to
//! `AgentBuilder.tool`/`tools`.

use ailoy::tool::{
    ToolDesc, ToolFunc, register_mcp_stdio as register_mcp_stdio_rs,
    register_mcp_streamable_http as register_mcp_streamable_http_rs,
    remove_tool_provider as remove_tool_provider_rs, set_tool_provider as set_tool_provider_rs,
    unregister_mcp as unregister_mcp_rs,
};
use napi::{
    Env, JsValue, ValueType,
    bindgen_prelude::{FromNapiValue, PromiseRaw, Unknown, within_runtime_if_available},
};
use napi_derive::napi;

use crate::{
    convert::{Json, from_js, string, strings},
    error::{self, MessageOf, Result, promise, thrown},
    tool::{Callback, tool_func},
};

fn tool_of(env: &Env, func: Unknown<'_>) -> Result<ToolFunc> {
    if func.get_type().map_err(|e| error::invalid(e.reason))? != ValueType::Function {
        return Err(error::invalid("a tool's func has to be a function"));
    }
    let func = unsafe { Callback::from_napi_value(env.raw(), func.raw()) }
        .map_err(|e| error::invalid(e.reason))?;
    let message_of = MessageOf::new(env).map_err(|e| error::ailoy(e.reason))?;
    Ok(tool_func(func, message_of))
}

/// Build the tool `name` by calling `func`, replacing the provider it had. See [`crate::tool`]
/// for how `func` is called.
#[napi]
pub fn set_tool_provider(
    env: &Env,
    #[napi(ts_arg_type = "string")] name: Unknown<'_>,
    #[napi(ts_arg_type = "(args: any, context: any, options: CallOptions) => unknown")]
    func: Unknown<'_>,
) -> Result<()> {
    let name = string(name, "name")?;
    let func = tool_of(env, func)?;
    set_tool_provider_rs(name, func);
    Ok(())
}

/// Stop building the tool `name`. Answers whether it had a provider.
#[napi]
pub fn remove_tool_provider(#[napi(ts_arg_type = "string")] name: Unknown<'_>) -> Result<bool> {
    let name = string(name, "name")?;
    Ok(remove_tool_provider_rs(&name).is_some())
}

/// Build the tool `desc` describes by calling `func`, and hand `desc` back.
///
/// `desc.name` is what the model calls and what the provider is set under. `func` returns
/// JSON-compatible data, or a tool message (`{ role: 'tool', contents: [...] }`) whose parts, images
/// included, the model gets as they are.
#[napi(ts_return_type = "ToolDesc")]
pub fn register_tool(
    env: &Env,
    #[napi(ts_arg_type = "ToolDesc")] desc: Unknown<'_>,
    #[napi(ts_arg_type = "(args: any, context: any, options: CallOptions) => unknown")]
    func: Unknown<'_>,
) -> Result<Json<ToolDesc>> {
    let func = tool_of(env, func)?;
    let parsed: ToolDesc = from_js(env, desc, "a tool description")?;
    set_tool_provider_rs(parsed.name.clone(), func);
    Ok(Json(parsed))
}

/// Start the MCP server `command args…` on this host and register each of its tools as
/// `{prefix}__{name}`, settling with their descriptions.
///
/// The server runs outside any console, with this process's access — register only servers
/// you trust.
#[napi(ts_return_type = "Promise<Array<ToolDesc>>")]
pub fn register_mcp_stdio<'env>(
    env: &'env Env,
    #[napi(ts_arg_type = "string")] prefix: Unknown<'_>,
    #[napi(ts_arg_type = "string")] command: Unknown<'_>,
    #[napi(ts_arg_type = "Array<string> | null")] args: Option<Unknown<'_>>,
) -> napi::Result<PromiseRaw<'env, Json<Vec<ToolDesc>>>> {
    let prepared = (|| -> Result<_> {
        Ok((
            string(prefix, "prefix")?,
            string(command, "command")?,
            strings(args, "args")?,
        ))
    })();
    let (prefix, command, args) = prepared.map_err(|e| thrown(env, e))?;
    promise(env, async move {
        register_mcp_stdio_rs(&prefix, &command, &args)
            .await
            .map(Json)
            .map_err(error::anyhow)
    })
}

/// Connect to the streamable-HTTP MCP server at `url` and register each of its tools as
/// `{prefix}__{name}`, settling with their descriptions.
#[napi(ts_return_type = "Promise<Array<ToolDesc>>")]
pub fn register_mcp_streamable_http<'env>(
    env: &'env Env,
    #[napi(ts_arg_type = "string")] prefix: Unknown<'_>,
    #[napi(ts_arg_type = "string")] url: Unknown<'_>,
) -> napi::Result<PromiseRaw<'env, Json<Vec<ToolDesc>>>> {
    let prepared = (|| -> Result<_> { Ok((string(prefix, "prefix")?, string(url, "url")?)) })();
    let (prefix, url) = prepared.map_err(|e| thrown(env, e))?;
    promise(env, async move {
        register_mcp_streamable_http_rs(&prefix, &url)
            .await
            .map(Json)
            .map_err(error::anyhow)
    })
}

/// Drop the tools registered under `prefix` and end that server's session. Answers with how
/// many were removed.
#[napi]
pub fn unregister_mcp(#[napi(ts_arg_type = "string")] prefix: Unknown<'_>) -> Result<u32> {
    let prefix = string(prefix, "prefix")?;
    // Off the runtime is fine for the registry, but ending the session cancels a task on it.
    Ok(within_runtime_if_available(|| unregister_mcp_rs(&prefix)) as u32)
}
