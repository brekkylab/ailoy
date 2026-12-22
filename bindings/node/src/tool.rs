//! JavaScript functions bridged into Rust: a tool's [`ToolFunc`], and a tool call's
//! [`ToolPreHook`] and [`ToolPostHook`].
//!
//! A tool func is called with the model's arguments as one object, whose fields the tool's
//! parameters schema names, and returns the result or a promise of it. The result must be what
//! a message can hold: `null`, a boolean, a number, a string, or an array or object of those. A
//! JavaScript tool is not handed the sandbox; one that runs commands holds its own `Sandbox`.
//!
//! A hook is called with the tool call and the run's context, and a post-hook also with the
//! result; see the hook types below for what each returns. Each is bridged the same way a tool
//! func is.

use std::sync::Arc;

use ailoy::{
    datatype::Value,
    message::Message,
    tool::{ToolCall, ToolEnv, ToolFunc, ToolPostHook, ToolPreHook, ToolVerdict},
    tool_func,
};
use futures::{FutureExt as _, future::BoxFuture};
use napi::{
    Env, JsValue, Status, ValueType,
    bindgen_prelude::{FnArgs, FromNapiValue, Promise, Unknown},
    sys,
    threadsafe_function::ThreadsafeFunction,
};
use napi_derive::napi;
use serde::de::DeserializeOwned;

use crate::{convert::Json, error};

/// Called with the arguments (not error-first). Threadsafe because a JavaScript function runs
/// only on the JavaScript thread, which a turn leaves free as promises iterate it; weak so a
/// registered tool does not keep the process alive.
pub type Callback =
    ThreadsafeFunction<Json<Value>, Returned<Value>, Json<Value>, Status, false, true>;

/// What calling a JavaScript function returned: the result, or a promise of it.
pub enum Returned<T: DeserializeOwned + Send + 'static> {
    Ready(T),
    Pending(Promise<Json<T>>),
}

impl<T: DeserializeOwned + Send + 'static> Returned<T> {
    /// The result, once a promise of it settles.
    pub async fn settle(self) -> Result<T, String> {
        match self {
            Returned::Ready(value) => Ok(value),
            Returned::Pending(promise) => promise.await.map(|json| json.0).map_err(reason),
        }
    }
}

impl<T: DeserializeOwned + Send + 'static> FromNapiValue for Returned<T> {
    unsafe fn from_napi_value(env: sys::napi_env, napi_val: sys::napi_value) -> napi::Result<Self> {
        let mut is_promise = false;
        napi::check_status!(unsafe { sys::napi_is_promise(env, napi_val, &mut is_promise) })?;
        Ok(if is_promise {
            Returned::Pending(unsafe { Promise::from_napi_value(env, napi_val)? })
        } else {
            Returned::Ready(unsafe { Json::<T>::from_napi_value(env, napi_val)? }.0)
        })
    }
}

pub fn tool_func(func: Callback) -> ToolFunc {
    let func = Arc::new(func);
    tool_func!(async |args: Value| -> Result<Value, String> with [func = func.clone()] {
        call(&func, args).await
    })
}

async fn call(func: &Callback, args: Value) -> Result<Value, String> {
    func.call_async_catch(Json(args))
        .await
        .map_err(reason)?
        .settle()
        .await
}

/// The error's own message. A rejection comes back wrapped once more, as
/// `"GenericFailure, <message>"`, which is napi's bookkeeping rather than the tool's.
pub fn reason(error: napi::Error) -> String {
    let reason = error.reason.as_str();
    reason
        .strip_prefix("GenericFailure, ")
        .unwrap_or(reason)
        .to_string()
}

/// The run's context — what `run`/`runStream` were given — kept as JSON for a hook to read.
pub struct Context(pub Value);

/// `env`'s context as a [`Context`] holds it, or `null` when the run was given none.
fn context_of(env: ToolEnv<'_>) -> Value {
    env.context::<Context>()
        .map(|c| c.0.clone())
        .unwrap_or(Value::Null)
}

/// What `ToolVerdict.allow()` and `ToolVerdict.deny(reason)` make: `'allow'` or `{ deny: reason }`.
/// Anything else a pre-hook returns fails to read as one, which refuses the call.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Allow,
    Deny(String),
}

/// A pre-hook's say over a tool call: allow it, or deny it with a reason the model gets as the
/// result. A pre-hook returns one, or nothing to allow.
#[napi(js_name = "ToolVerdict")]
pub struct JsToolVerdict {}

#[napi]
impl JsToolVerdict {
    /// Let the call run.
    #[napi(ts_return_type = "Verdict")]
    pub fn allow() -> Json<Verdict> {
        Json(Verdict::Allow)
    }

    /// Refuse the call; the model gets `reason` as the result and can try something else.
    #[napi(ts_return_type = "Verdict")]
    pub fn deny(reason: String) -> Json<Verdict> {
        Json(Verdict::Deny(reason))
    }
}

/// Called with `(call, context)`; returns a `ToolVerdict`, or nothing to allow.
pub type PreCallback = ThreadsafeFunction<
    FnArgs<(Json<ToolCall>, Json<Value>)>,
    Returned<Option<Verdict>>,
    FnArgs<(Json<ToolCall>, Json<Value>)>,
    Status,
    false,
    true,
>;

/// Called with `(call, result, context)`; returns a replacement message, or nothing to keep it.
pub type PostCallback = ThreadsafeFunction<
    FnArgs<(Json<ToolCall>, Json<Message>, Json<Value>)>,
    Returned<Option<Message>>,
    FnArgs<(Json<ToolCall>, Json<Message>, Json<Value>)>,
    Status,
    false,
    true,
>;

/// A JavaScript function asked before each tool call runs. One that throws, or returns something
/// that is not a verdict, refuses the call.
pub struct JsPreHook(Arc<PreCallback>);

impl JsPreHook {
    pub fn new(cb: PreCallback) -> Self {
        JsPreHook(Arc::new(cb))
    }
}

impl ToolPreHook for JsPreHook {
    fn before(&self, call: &ToolCall, env: ToolEnv<'_>) -> BoxFuture<'static, ToolVerdict> {
        let cb = self.0.clone();
        let call = call.clone();
        let context = context_of(env);
        async move {
            match call_pre(&cb, call, context).await {
                Ok(Some(Verdict::Deny(reason))) | Err(reason) => ToolVerdict::Deny(reason),
                Ok(Some(Verdict::Allow) | None) => ToolVerdict::Allow,
            }
        }
        .boxed()
    }
}

/// A JavaScript function asked after each tool call that was not refused. One that throws, or
/// returns something that is not a message, withholds the result.
pub struct JsPostHook(Arc<PostCallback>);

impl JsPostHook {
    pub fn new(cb: PostCallback) -> Self {
        JsPostHook(Arc::new(cb))
    }
}

impl ToolPostHook for JsPostHook {
    fn after(
        &self,
        call: &ToolCall,
        result: Message,
        env: ToolEnv<'_>,
    ) -> BoxFuture<'static, Message> {
        let cb = self.0.clone();
        let call = call.clone();
        let context = context_of(env);
        async move {
            match call_post(&cb, call.clone(), result.clone(), context).await {
                Ok(Some(message)) => message,
                Ok(None) => result,
                Err(_) => call.post_hook_failed(),
            }
        }
        .boxed()
    }
}

async fn call_pre(
    cb: &PreCallback,
    call: ToolCall,
    context: Value,
) -> Result<Option<Verdict>, String> {
    cb.call_async_catch((Json(call), Json(context)).into())
        .await
        .map_err(reason)?
        .settle()
        .await
}

async fn call_post(
    cb: &PostCallback,
    call: ToolCall,
    result: Message,
    context: Value,
) -> Result<Option<Message>, String> {
    cb.call_async_catch((Json(call), Json(result), Json(context)).into())
        .await
        .map_err(reason)?
        .settle()
        .await
}

/// The JavaScript function `func` as a threadsafe callback, or the error that it is not a function.
fn callback<T: FromNapiValue>(env: &Env, func: Unknown<'_>) -> error::Result<T> {
    match func.get_type().map_err(|e| error::invalid(e.reason))? {
        ValueType::Function => unsafe { T::from_napi_value(env.raw(), func.raw()) }
            .map_err(|e| error::invalid(e.reason)),
        _ => Err(error::invalid("a hook has to be a function")),
    }
}

/// A JavaScript pre-hook function as its threadsafe callback.
pub fn pre_callback(env: &Env, func: Unknown<'_>) -> error::Result<PreCallback> {
    callback(env, func)
}

/// A JavaScript post-hook function as its threadsafe callback.
pub fn post_callback(env: &Env, func: Unknown<'_>) -> error::Result<PostCallback> {
    callback(env, func)
}
