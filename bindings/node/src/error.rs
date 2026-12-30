//! How ailoy's failures arrive in JavaScript.
//!
//! An `Error` with `code` `AILOY_ERROR` for everything ailoy itself reports (an unserved model,
//! an unregistered tool, an API error), and `VIRTX_ERROR` for a sandbox's failure. An `Error` that
//! a function of the program's threw, where that ends the turn or the build, arrives as it is.

use std::future::Future;

use napi::{
    Env, JsError, JsValue, Status, ValueType,
    bindgen_prelude::{
        FromNapiValue, Function, JsObjectValue, Object, PromiseRaw, ToNapiValue, Unknown,
    },
    threadsafe_function::ThreadsafeFunction,
};

pub type Result<T> = napi::Result<T, String>;

pub fn ailoy(reason: impl ToString) -> napi::Error<String> {
    napi::Error::new("AILOY_ERROR".to_string(), reason)
}

/// Why a [`promise`] is rejected.
pub enum Failure {
    /// An error of ours, with its `code`.
    Coded(napi::Error<String>),
    /// What a function of the program's threw, and the message it has as an error of ours.
    Thrown(napi::Error, String),
}

impl From<napi::Error<String>> for Failure {
    fn from(error: napi::Error<String>) -> Self {
        Failure::Coded(error)
    }
}

pub fn anyhow(error: anyhow::Error) -> Failure {
    let error = match error.downcast::<virtx::Error>() {
        Ok(error) => return virtx(error).into(),
        Err(error) => error,
    };
    let whole = format!("{error:#}");
    match error.downcast::<Thrown>() {
        Ok(Thrown(error)) => Failure::Thrown(error, whole),
        Err(_) => ailoy(whole).into(),
    }
}

/// What a function of the program's threw or rejected with, on its way through ailoy.
#[derive(Debug)]
struct Thrown(napi::Error);

impl std::fmt::Display for Thrown {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(reason(&self.0))
    }
}

impl std::error::Error for Thrown {}

/// `error`, of a call into JavaScript, as ailoy carries it.
pub fn called(error: napi::Error) -> anyhow::Error {
    match is_thrown(&error) {
        true => Thrown(error).into(),
        false => anyhow::Error::msg(reason(&error).to_owned()),
    }
}

/// Whether `error`, of a call into JavaScript, is what the function threw, and not napi's own, such
/// as of a result that has the wrong type.
fn is_thrown(error: &napi::Error) -> bool {
    matches!(
        error.status,
        Status::PendingException | Status::GenericFailure
    )
}

/// Reads the message of what a function threw. napi leaves out one that takes running JavaScript to
/// read, such as the getter a `DOMException` has, so this goes back to the JavaScript thread for it.
pub struct MessageOf(ThreadsafeFunction<napi::Error, String, napi::Error, Status, false, true>);

impl MessageOf {
    pub fn new(env: &Env) -> napi::Result<Self> {
        let read = env.create_function_from_closure("messageOf", |ctx| {
            let thrown: Unknown = ctx.get(0)?;
            if !is_error(ctx.env, &thrown)? {
                return text(thrown);
            }
            text(unsafe { thrown.cast::<Object>() }?.get_named_property("message")?)
        })?;
        let read = read.build_threadsafe_function().weak::<true>().build()?;
        Ok(Self(read))
    }

    /// The message of `error`, of a call into JavaScript.
    pub async fn read(&self, error: napi::Error) -> String {
        let known = reason(&error).to_owned();
        if !is_thrown(&error) {
            return known;
        }
        self.0.call_async_catch(error).await.unwrap_or(known)
    }
}

/// `String(value)`.
fn text(value: Unknown<'_>) -> napi::Result<String> {
    value.coerce_to_string()?.into_utf8()?.into_owned()
}

/// The error's own message. A rejection comes back wrapped once more, as
/// `"GenericFailure, <message>"`, which is napi's bookkeeping rather than the function's.
pub fn reason(error: &napi::Error) -> &str {
    let reason = error.reason.as_str();
    reason.strip_prefix("GenericFailure, ").unwrap_or(reason)
}

/// A sandbox's failure, `VIRTX_ERROR`, its message carrying the server's status where it gave one.
pub fn virtx(error: virtx::Error) -> napi::Error<String> {
    napi::Error::new("VIRTX_ERROR".to_string(), error.to_string())
}

pub fn invalid(reason: impl ToString) -> napi::Error<String> {
    napi::Error::new("INVALID_ARG".to_string(), reason)
}

/// A JavaScript number where ailoy takes a `u64` (a token count, `topK`).
///
/// napi converts numbers to `i64`; a negative one is rejected here rather than wrapped into a
/// huge count.
pub fn unsigned(value: Option<i64>, what: &str) -> Result<Option<u64>> {
    value
        .map(|v| u64::try_from(v).map_err(|_| invalid(format!("{what} must not be negative"))))
        .transpose()
}

/// Run `fut` on napi's runtime, rejecting with its error's own `code`.
///
/// Not napi's `async fn` or `spawn_future`, which reject with a [`Status`](napi::Status) as the
/// `code`: this runs `fut` to a plain `Result` and builds the JavaScript error back on the main
/// thread, where one can be made.
pub fn promise<'env, T, F>(env: &'env Env, fut: F) -> napi::Result<PromiseRaw<'env, T>>
where
    T: ToNapiValue + Send + 'static,
    F: Future<Output = std::result::Result<T, Failure>> + Send + 'static,
{
    env.spawn_future_with_callback(async move { Ok(fut.await) }, |env, result| {
        result.map_err(|e| match e {
            Failure::Coded(error) => thrown(env, error),
            Failure::Thrown(error, whole) => {
                rethrown(env, error).unwrap_or_else(|| thrown(env, ailoy(whole)))
            }
        })
    })
}

/// `error` as the very object that was thrown, or `None` if that was not an `Error`, or napi made
/// `error` itself.
fn rethrown(env: &Env, error: napi::Error) -> Option<napi::Error> {
    let made = error.status.as_ref().to_owned();
    let raw = unsafe { napi::Error::to_napi_value(env.raw(), error) }.ok()?;
    let object = unsafe { Unknown::from_napi_value(env.raw(), raw) }.ok()?;
    if !is_error(env, &object).ok()? {
        return None;
    }
    // An error napi made has its status as the `code`.
    let code: Option<Unknown> = unsafe { object.cast::<Object>() }.ok()?.get("code").ok()?;
    let napis = code.is_some_and(|code| {
        matches!(code.get_type(), Ok(ValueType::String))
            && unsafe { code.cast::<String>() }.is_ok_and(|code| code == made)
    });
    (!napis).then(|| napi::Error::from(object))
}

/// Whether `value` is an `Error`. Node.js 22 does not count a `DOMException` as one in
/// `napi_is_error`, such as what the signal of an `AbortController` or a timeout throws.
fn is_error(env: &Env, value: &Unknown<'_>) -> napi::Result<bool> {
    let class: Function<Unknown, Unknown> = env.get_global()?.get_named_property("Error")?;
    Ok(value.is_error()? || value.instanceof(class)?)
}

/// Our error as a thrown JavaScript error, for paths that must return napi's own error type.
pub fn thrown(env: &Env, error: napi::Error<String>) -> napi::Error {
    napi::Error::from(JsError::from(error).into_unknown(*env))
}
