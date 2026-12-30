//! JavaScript functions bridged into Rust: a tool's [`ToolFunc`], a tool call's [`ToolPreHook`] and
//! [`ToolPostHook`], and a turn's [`TurnHook`].
//!
//! A tool func is called with the model's arguments as one object, whose fields the tool's
//! parameters schema names, then the run's context, `undefined` if it was given none, and then
//! [`CallOptions`]. It returns the result or a promise of it. The result must be a tool message,
//! whose parts the model gets as they are, or what a message can hold: `null`, a boolean, a number,
//! a string, or an array or object of those. A JavaScript tool is not handed the sandbox; one that
//! runs commands holds its own `Sandbox`.
//!
//! A hook is called with the tool call, the run's context and [`CallOptions`], a post-hook also with
//! the result, and a turn hook with an array of calls and their results in place of the one; see the
//! hook types below for what each returns. Each is bridged the same way a tool func is.

use std::sync::Arc;

use ailoy::{
    datatype::Value,
    message::{FinishReason, Message, MessageOutput, Part, Role},
    tool::{
        CallResult, ToolCall, ToolEnv, ToolFunc, ToolPostHook, ToolPreHook, ToolVerdict, TurnHook,
        TurnVerdict,
    },
};
use futures::{FutureExt as _, StreamExt as _, future::BoxFuture, stream};
use napi::{
    Env, JsValue, Status, ValueType,
    bindgen_prelude::{
        FnArgs, FromNapiValue, Function, JsObjectValue, JsValuesTupleIntoVec, Object, Promise,
        ToNapiValue, Unknown,
    },
    sys,
    threadsafe_function::ThreadsafeFunction,
};
use napi_derive::napi;

use crate::{
    abort::{CallOptions, call_options},
    convert::Json,
    error,
};

/// Called with [`ToolArgs`] (not error-first). Threadsafe because a JavaScript function runs
/// only on the JavaScript thread, which a turn leaves free as promises iterate it; weak so a
/// registered tool does not keep the process alive.
pub type Callback =
    ThreadsafeFunction<ToolArgs, Returned<ToolResult>, ToolArgs, Status, false, true>;

/// `(args, context, options)`, with an `undefined` context when the run was given none, so that a
/// default the tool has for its second parameter stands.
pub struct ToolArgs(Value, Option<Context>, CallOptions);

impl JsValuesTupleIntoVec for ToolArgs {
    fn into_vec(self, env: sys::napi_env) -> napi::Result<Vec<sys::napi_value>> {
        let mut args = Json(self.0).into_vec(env)?;
        args.push(match self.1 {
            Some(context) => unsafe { Context::to_napi_value(env, context)? },
            None => unsafe { <()>::to_napi_value(env, ())? },
        });
        args.push(unsafe { CallOptions::to_napi_value(env, self.2)? });
        Ok(args)
    }
}

/// The parts a tool returned: a tool message's own, or anything else as one value.
pub struct ToolResult(Vec<Part>);

impl FromNapiValue for ToolResult {
    unsafe fn from_napi_value(env: sys::napi_env, napi_val: sys::napi_value) -> napi::Result<Self> {
        let returned = unsafe { Unknown::from_napi_value(env, napi_val)? };
        if let Some(contents) = message_contents(&returned)? {
            let Json(parts) = unsafe { Json::from_napi_value(env, contents.raw()) }
                .map_err(|e| invalid("a tool message", e))?;
            return Ok(Self(parts));
        }
        let Json(value) = unsafe { Json::<Value>::from_napi_value(env, napi_val) }
            .map_err(|e| invalid("a tool result a message can hold", e))?;
        Ok(Self(vec![Part::value(value)]))
    }
}

fn invalid(what: &str, error: napi::Error) -> napi::Error {
    napi::Error::new(Status::InvalidArg, format!("not {what}: {}", error.reason))
}

/// The `contents` of an object with the role `'tool'`; `None` for anything else.
fn message_contents<'env>(returned: &Unknown<'env>) -> napi::Result<Option<Unknown<'env>>> {
    if returned.get_type()? != ValueType::Object {
        return Ok(None);
    }
    let object: Object<'env> = unsafe { returned.cast()? };
    if object.is_array()? || !object.has_named_property("contents")? {
        return Ok(None);
    }
    match object.get::<Unknown>("role")? {
        Some(role) if role.get_type()? == ValueType::String => {
            let role: String = unsafe { role.cast()? };
            if role != "tool" {
                return Ok(None);
            }
            object.get_named_property_unchecked("contents").map(Some)
        }
        _ => Ok(None),
    }
}

/// What calling a JavaScript function returned: the result, or a promise of it.
pub enum Returned<T: FromNapiValue + Send + 'static> {
    Ready(T),
    Pending(Promise<T>),
}

impl<T: FromNapiValue + Send + 'static> Returned<T> {
    /// The result, once a promise of it settles.
    pub async fn settle(self) -> Result<T, String> {
        match self {
            Returned::Ready(value) => Ok(value),
            Returned::Pending(promise) => promise.await.map_err(reason),
        }
    }
}

impl<T: FromNapiValue + Send + 'static> FromNapiValue for Returned<T> {
    unsafe fn from_napi_value(env: sys::napi_env, napi_val: sys::napi_value) -> napi::Result<Self> {
        let mut is_promise = false;
        napi::check_status!(unsafe { sys::napi_is_promise(env, napi_val, &mut is_promise) })?;
        Ok(if is_promise {
            Returned::Pending(unsafe { Promise::from_napi_value(env, napi_val)? })
        } else {
            Returned::Ready(unsafe { T::from_napi_value(env, napi_val)? })
        })
    }
}

pub fn tool_func(func: Callback) -> ToolFunc {
    let func = Arc::new(func);
    ToolFunc::new(move |args, id, env| {
        let func = func.clone();
        let context = env.context::<Context>().cloned();
        stream::once(async move {
            let (options, abort) = call_options();
            let result = call(&func, ToolArgs(args, context, options)).await;
            abort.done();
            let contents =
                result.unwrap_or_else(|error| vec![Part::text(format!("error: {error}"))]);
            MessageOutput {
                message: Message::new(Role::Tool).with_contents(contents).with_id(id),
                finish_reason: FinishReason::Stop {},
                usage: None,
            }
        })
        .boxed()
    })
}

async fn call(func: &Callback, args: ToolArgs) -> Result<Vec<Part>, String> {
    func.call_async_catch(args)
        .await
        .map_err(reason)?
        .settle()
        .await
        .map(|result| result.0)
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

/// The run's context, which `run` and `runStream` were given, as the text `JSON.stringify` makes of
/// it. Each hook and tool gets its own `JSON.parse` of that; a hook gets `null` when the run was
/// given none.
#[derive(Clone)]
pub struct Context(Arc<str>);

impl Context {
    /// `value` as a [`Context`], or `INVALID_ARG` when JSON cannot hold it.
    pub fn new(env: &Env, value: Unknown<'_>) -> error::Result<Self> {
        let not_one = |reason: &str| error::invalid(format!("not a run context: {reason}"));
        let text = json_method(env, "stringify", value).map_err(|e| not_one(&e.reason))?;
        // `undefined`, for a function or a symbol.
        if text.get_type().map_err(|e| not_one(&e.reason))? != ValueType::String {
            return Err(not_one("JSON has no form for it"));
        }
        let text = unsafe { text.cast::<String>() }.map_err(|e| not_one(&e.reason))?;
        Ok(Self(text.into()))
    }

    fn of(env: ToolEnv<'_>) -> Self {
        let context = env.context::<Self>().cloned();
        context.unwrap_or_else(|| Self("null".into()))
    }
}

impl ToNapiValue for Context {
    unsafe fn to_napi_value(env: sys::napi_env, val: Self) -> napi::Result<sys::napi_value> {
        let env = Env::from_raw(env);
        let text = env.create_string(&val.0)?.to_unknown();
        Ok(json_method(&env, "parse", text)?.raw())
    }
}

/// `JSON[method](value)`.
fn json_method<'env>(
    env: &'env Env,
    method: &str,
    value: Unknown<'env>,
) -> napi::Result<Unknown<'env>> {
    let json: Object = env.get_global()?.get_named_property("JSON")?;
    let method: Function<Unknown, Unknown> = json.get_named_property(method)?;
    method.call(value)
}

/// What `ToolVerdict.allow()` and `ToolVerdict.deny(reason)` make: `'allow'` or `{ deny: reason }`.
/// Anything else a pre-hook returns fails to read as one, which refuses the call.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase", try_from = "Value")]
pub enum Verdict {
    Allow,
    Deny(String),
}

impl TryFrom<Value> for Verdict {
    type Error = &'static str;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let field = value.as_object().filter(|fields| fields.len() == 1);
        let reason = field.and_then(|fields| fields.get("deny")?.as_str());
        match (value.as_str(), reason) {
            (Some("allow"), _) => Ok(Verdict::Allow),
            (_, Some(reason)) => Ok(Verdict::Deny(reason.to_owned())),
            _ => Err("not a ToolVerdict"),
        }
    }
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

/// What `TurnVerdict.proceed()` and `TurnVerdict.end()` make: `'proceed'` or `'end'`. Anything else a
/// turn hook returns fails to read as one, which ends the turn with an error.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase", try_from = "Value")]
pub enum TurnDecision {
    Proceed,
    End,
}

impl TryFrom<Value> for TurnDecision {
    type Error = &'static str;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        match value.as_str() {
            Some("proceed") => Ok(TurnDecision::Proceed),
            Some("end") => Ok(TurnDecision::End),
            _ => Err("not a TurnVerdict"),
        }
    }
}

/// A turn hook's say over whether the turn goes on. A turn hook returns one, or nothing to proceed.
#[napi(js_name = "TurnVerdict")]
pub struct JsTurnVerdict {}

#[napi]
impl JsTurnVerdict {
    /// Ask the model again, with the results.
    #[napi(ts_return_type = "TurnDecision")]
    pub fn proceed() -> Json<TurnDecision> {
        Json(TurnDecision::Proceed)
    }

    /// End the turn with the results, without a reply to them.
    #[napi(ts_return_type = "TurnDecision")]
    pub fn end() -> Json<TurnDecision> {
        Json(TurnDecision::End)
    }
}

/// Called with `(call, context, options)`; returns a `ToolVerdict`, or nothing to allow.
pub type PreCallback = ThreadsafeFunction<
    FnArgs<(Json<ToolCall>, Context, CallOptions)>,
    Returned<Json<Option<Verdict>>>,
    FnArgs<(Json<ToolCall>, Context, CallOptions)>,
    Status,
    false,
    true,
>;

/// Called with `(call, result, context, options)`; returns a replacement message, or nothing to keep
/// it.
pub type PostCallback = ThreadsafeFunction<
    FnArgs<(Json<ToolCall>, Json<Message>, Context, CallOptions)>,
    Returned<Json<Option<Message>>>,
    FnArgs<(Json<ToolCall>, Json<Message>, Context, CallOptions)>,
    Status,
    false,
    true,
>;

/// Called with `(results, context, options)`; returns a `TurnVerdict`, or nothing to proceed.
pub type TurnCallback = ThreadsafeFunction<
    FnArgs<(Json<Vec<CallResult>>, Context, CallOptions)>,
    Returned<Json<Option<TurnDecision>>>,
    FnArgs<(Json<Vec<CallResult>>, Context, CallOptions)>,
    Status,
    false,
    true,
>;

/// The reason a call is refused with when a pre-hook fails.
const FAILED: &str = "a hook failed";

/// A JavaScript function asked before each tool call runs. One that throws, or returns something
/// that is not a verdict, refuses the call with [`FAILED`], since the error may hold a secret.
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
        let context = Context::of(env);
        async move {
            match call_pre(&cb, call, context).await {
                Ok(Some(Verdict::Deny(reason))) => ToolVerdict::Deny(reason),
                Ok(Some(Verdict::Allow) | None) => ToolVerdict::Allow,
                Err(_) => ToolVerdict::Deny(FAILED.to_owned()),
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
        let context = Context::of(env);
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

/// A JavaScript function asked whether the turn goes on once every call of the model's reply has its
/// result. One that throws, or returns something that is not a verdict, ends the turn with that
/// error, which goes to the program and not to the model.
pub struct JsTurnHook(Arc<TurnCallback>);

impl JsTurnHook {
    pub fn new(cb: TurnCallback) -> Self {
        JsTurnHook(Arc::new(cb))
    }
}

impl TurnHook for JsTurnHook {
    fn after_calls(
        &self,
        results: &[CallResult],
        env: ToolEnv<'_>,
    ) -> BoxFuture<'static, anyhow::Result<TurnVerdict>> {
        let cb = self.0.clone();
        let results = results.to_vec();
        let context = Context::of(env);
        async move {
            match call_turn(&cb, results, context).await {
                Ok(Some(TurnDecision::End)) => Ok(TurnVerdict::End),
                Ok(Some(TurnDecision::Proceed) | None) => Ok(TurnVerdict::Proceed),
                Err(error) => Err(anyhow::anyhow!(error)),
            }
        }
        .boxed()
    }
}

async fn call_pre(
    cb: &PreCallback,
    call: ToolCall,
    context: Context,
) -> Result<Option<Verdict>, String> {
    let (options, abort) = call_options();
    let called = cb.call_async_catch((Json(call), context, options).into());
    let verdict = async { called.await.map_err(reason)?.settle().await }.await;
    abort.done();
    verdict.map(|verdict| verdict.0)
}

async fn call_post(
    cb: &PostCallback,
    call: ToolCall,
    result: Message,
    context: Context,
) -> Result<Option<Message>, String> {
    let (options, abort) = call_options();
    let called = cb.call_async_catch((Json(call), Json(result), context, options).into());
    let message = async { called.await.map_err(reason)?.settle().await }.await;
    abort.done();
    message.map(|message| message.0)
}

async fn call_turn(
    cb: &TurnCallback,
    results: Vec<CallResult>,
    context: Context,
) -> Result<Option<TurnDecision>, String> {
    let (options, abort) = call_options();
    let called = cb.call_async_catch((Json(results), context, options).into());
    let decision = async { called.await.map_err(reason)?.settle().await }.await;
    abort.done();
    decision.map(|decision| decision.0)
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

/// A JavaScript turn hook function as its threadsafe callback.
pub fn turn_callback(env: &Env, func: Unknown<'_>) -> error::Result<TurnCallback> {
    callback(env, func)
}
