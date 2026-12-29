//! A JavaScript function as a [`ToolFunc`].
//!
//! The function is called with the model's arguments as one object, whose fields the tool's
//! parameters schema names, and returns the result or a promise of it. The result must be a tool
//! message, whose parts the model gets as they are, or what a message can hold: `null`, a boolean,
//! a number, a string, or an array or object of those.
//!
//! A JavaScript tool is not handed the sandbox; one that runs commands holds its own
//! `Sandbox`.

use std::sync::Arc;

use ailoy::{
    datatype::Value,
    message::{Message, Part, Role},
    tool::ToolFunc,
    tool_func,
};
use napi::{
    JsValue, Status, ValueType,
    bindgen_prelude::{FromNapiValue, JsObjectValue, Object, Promise, Unknown},
    sys,
    threadsafe_function::ThreadsafeFunction,
};

use crate::convert::Json;

/// Called with the arguments (not error-first). Threadsafe because a JavaScript function runs
/// only on the JavaScript thread, which a turn leaves free as promises iterate it; weak so a
/// registered tool does not keep the process alive.
pub type Callback =
    ThreadsafeFunction<Json<Value>, Returned<ToolResult>, Json<Value>, Status, false, true>;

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
    tool_func!(async |args: Value, id: String| -> Message with [func = func.clone()] {
        let contents = call(&func, args)
            .await
            .unwrap_or_else(|error| vec![Part::text(format!("error: {error}"))]);
        Message::new(Role::Tool).with_contents(contents).with_id(id)
    })
}

async fn call(func: &Callback, args: Value) -> Result<Vec<Part>, String> {
    func.call_async_catch(Json(args))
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
