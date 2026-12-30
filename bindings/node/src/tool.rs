//! JavaScript functions bridged into Rust: a tool's [`ToolFunc`], and a tool call's
//! [`ToolPreHook`] and [`ToolPostHook`].
//!
//! A tool func is called with the model's arguments as one object, whose fields the tool's
//! parameters schema names, then the run's context, `undefined` if it was given none, and then
//! [`CallOptions`]. It returns the result or a promise of it. The result must be a tool message,
//! whose parts the model gets as they are, or what a message can hold: `null`, a boolean, a number,
//! a string, or an array or object of those. A JavaScript tool is not handed the sandbox; one that
//! runs commands holds its own `Sandbox`.
//!
//! A hook is called with the tool call, the run's context and [`CallOptions`], and a post-hook also
//! with the result; see the hook types below for what each returns. Each is bridged the same way a
//! tool func is.

use std::sync::Arc;

use ailoy::{
    datatype::Value,
    message::{FinishReason, Message, MessageOutput, Part, Role},
    tool::{ToolCall, ToolEnv, ToolFunc, ToolPostHook, ToolPreHook, ToolVerdict},
};
use futures::{FutureExt as _, StreamExt as _, future::BoxFuture, stream};
use napi::{
    Env, JsValue, Property, PropertyAttributes, Status, ValueType,
    bindgen_prelude::{
        ClassInstance, FnArgs, FromNapiValue, Function, JavaScriptClassExt, JsObjectValue,
        JsValuesTupleIntoVec, Object, Promise, ToNapiValue, TypeTag, Unknown,
    },
    sys,
    threadsafe_function::ThreadsafeFunction,
};
use napi_derive::napi;

use crate::{
    abort::{CallOptions, call_options},
    convert::Json,
    error::{self, MessageOf},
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
    Pending(Promise<Settled<T>>),
}

impl<T: FromNapiValue + Send + 'static> Returned<T> {
    /// The result, once a promise of it settles.
    pub async fn settle(self) -> napi::Result<T> {
        match self {
            Returned::Ready(value) => Ok(value),
            Returned::Pending(promise) => promise.await?.0,
        }
    }
}

/// What a promise gave, as a `T`, or why it is not one. An error out of reading it would be thrown
/// in the promise's own `then`, and come back as one the program threw.
pub struct Settled<T>(napi::Result<T>);

impl<T: FromNapiValue> FromNapiValue for Settled<T> {
    unsafe fn from_napi_value(env: sys::napi_env, napi_val: sys::napi_value) -> napi::Result<Self> {
        Ok(Settled(unsafe { T::from_napi_value(env, napi_val) }))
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

pub fn tool_func(func: Callback, message_of: MessageOf) -> ToolFunc {
    let func = Arc::new((func, message_of));
    ToolFunc::new(move |args, id, env| {
        let func = func.clone();
        let context = env.context::<Context>().cloned();
        stream::once(async move {
            let (func, message_of) = &*func;
            let (options, abort) = call_options();
            let result = call(func, ToolArgs(args, context, options)).await;
            abort.done();
            let contents = match result {
                Ok(contents) => contents,
                Err(error) => {
                    let message = message_of.read(error).await;
                    vec![Part::text(format!("error: {message}"))]
                }
            };
            MessageOutput {
                message: Message::new(Role::Tool).with_contents(contents).with_id(id),
                finish_reason: FinishReason::Stop {},
                usage: None,
            }
        })
        .boxed()
    })
}

async fn call(func: &Callback, args: ToolArgs) -> napi::Result<Vec<Part>> {
    let result = func.call_async_catch(args).await?.settle().await?;
    Ok(result.0)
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
        Self::or_null(env.context::<Self>())
    }

    pub fn or_null(context: Option<&Self>) -> Self {
        context.cloned().unwrap_or_else(|| Self("null".into()))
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

/// A pre-hook's say over a tool call: allow it, or deny it with a reason the model gets as the
/// result. A pre-hook returns one, or nothing to allow.
#[napi(js_name = "ToolVerdict")]
#[derive(Clone)]
pub struct JsToolVerdict {
    verdict: ToolVerdict,
}

#[napi]
impl JsToolVerdict {
    /// Let the call run.
    #[napi]
    pub fn allow(env: &Env) -> napi::Result<ClassInstance<'_, JsToolVerdict>> {
        let verdict = ToolVerdict::Allow;
        Self { verdict }.into_js(env)
    }

    /// Refuse the call; the model gets `reason` as the result and can try something else.
    #[napi]
    pub fn deny(env: &Env, reason: String) -> napi::Result<ClassInstance<'_, JsToolVerdict>> {
        let verdict = ToolVerdict::Deny(reason);
        Self { verdict }.into_js(env)
    }

    /// Why the call is refused, or `null` when it is allowed.
    #[napi(getter)]
    pub fn reason(&self) -> Option<String> {
        match &self.verdict {
            ToolVerdict::Allow => None,
            ToolVerdict::Deny(reason) => Some(reason.clone()),
        }
    }
}

/// A class whose instances a hook returns.
pub trait Verdict: Clone + TypeTag + JavaScriptClassExt + 'static {
    /// The class's name in JavaScript.
    const NAME: &'static str;
    /// The getter that reads what a verdict says.
    const SAYS: &'static str;

    /// What the verdict says, as [`SAYS`](Self::SAYS) reads it.
    fn says(&self) -> impl ToNapiValue;

    /// The verdict as an instance that holds what it says as a property of its own. A getter is on
    /// the prototype, where `assert.deepStrictEqual` and `console.log` do not look: with it alone,
    /// any two verdicts of a class are deeply equal.
    fn into_js(self, env: &Env) -> napi::Result<ClassInstance<'_, Self>> {
        let says = Property::new()
            .with_utf8_name(Self::SAYS)?
            .with_napi_value(env, self.says())?
            .with_property_attributes(PropertyAttributes::Enumerable);
        let verdict = self.into_instance(env)?;
        verdict.as_object(env).define_properties(&[says])?;
        Ok(verdict)
    }
}

impl Verdict for JsToolVerdict {
    const NAME: &'static str = "ToolVerdict";
    const SAYS: &'static str = "reason";

    fn says(&self) -> impl ToNapiValue {
        self.reason()
    }
}

/// What a hook that gives a verdict returned: an instance of `T`, or nothing. Anything else fails to
/// read as one.
pub struct Said<T>(pub Option<T>);

impl<T: Verdict> FromNapiValue for Said<T> {
    unsafe fn from_napi_value(env: sys::napi_env, napi_val: sys::napi_value) -> napi::Result<Self> {
        let said = unsafe { Option::<ClassInstance<T>>::from_napi_value(env, napi_val) };
        let said =
            said.map_err(|_| napi::Error::new(Status::InvalidArg, format!("not a {}", T::NAME)))?;
        Ok(Self(said.map(|verdict| T::clone(&verdict))))
    }
}

/// The last argument of a pre-hook: [`CallOptions`], and as `calls` every call of the reply.
pub struct PreHookOptions(CallOptions, Vec<ToolCall>);

impl ToNapiValue for PreHookOptions {
    unsafe fn to_napi_value(env: sys::napi_env, val: Self) -> napi::Result<sys::napi_value> {
        let options = unsafe { CallOptions::to_napi_value(env, val.0)? };
        let mut options = unsafe { Object::from_napi_value(env, options)? };
        options.set_named_property("calls", Json(val.1))?;
        unsafe { Object::to_napi_value(env, options) }
    }
}

/// Called with `(call, context, options)`; returns a `ToolVerdict`, or nothing to allow.
pub type PreCallback = ThreadsafeFunction<
    FnArgs<(Json<ToolCall>, Context, PreHookOptions)>,
    Returned<Said<JsToolVerdict>>,
    FnArgs<(Json<ToolCall>, Context, PreHookOptions)>,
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
        let calls = env.calls().to_vec();
        let context = Context::of(env);
        async move {
            match call_pre(&cb, call, calls, context).await {
                Ok(Some(said)) => said.verdict,
                Ok(None) => ToolVerdict::Allow,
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

async fn call_pre(
    cb: &PreCallback,
    call: ToolCall,
    calls: Vec<ToolCall>,
    context: Context,
) -> napi::Result<Option<JsToolVerdict>> {
    let (options, abort) = call_options();
    let options = PreHookOptions(options, calls);
    let called = cb.call_async_catch((Json(call), context, options).into());
    let verdict = async { called.await?.settle().await }.await;
    abort.done();
    verdict.map(|verdict| verdict.0)
}

async fn call_post(
    cb: &PostCallback,
    call: ToolCall,
    result: Message,
    context: Context,
) -> napi::Result<Option<Message>> {
    let (options, abort) = call_options();
    let called = cb.call_async_catch((Json(call), Json(result), context, options).into());
    let message = async { called.await?.settle().await }.await;
    abort.done();
    message.map(|message| message.0)
}

/// The JavaScript function `func` as a threadsafe callback, or the error that it is not a function.
pub fn callback<T: FromNapiValue>(env: &Env, func: Unknown<'_>) -> error::Result<T> {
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
