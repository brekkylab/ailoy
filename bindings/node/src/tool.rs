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
    Status,
    bindgen_prelude::{FromNapiValue, Promise},
    sys,
    threadsafe_function::ThreadsafeFunction,
};

use serde::de::DeserializeOwned;

use crate::convert::Json;

/// Called with the arguments (not error-first). Threadsafe because a JavaScript function runs
/// only on the JavaScript thread, which a turn leaves free as promises iterate it; weak so a
/// registered tool does not keep the process alive.
pub type Callback =
    ThreadsafeFunction<Json<Value>, Returned<ToolResult>, Json<Value>, Status, false, true>;

/// What a tool returned: a tool message, or anything else a message can hold as one value.
#[derive(serde::Deserialize)]
#[serde(untagged)]
pub enum ToolResult {
    Message(ToolMessage),
    Value(Value),
}

/// An object with the role `'tool'` and `contents`. Its id is the call's, whatever it says.
#[derive(serde::Deserialize)]
pub struct ToolMessage {
    #[serde(rename = "role")]
    _role: ToolRole,
    contents: Vec<Part>,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum ToolRole {
    Tool,
}

impl ToolResult {
    fn contents(self) -> Result<Vec<Part>, String> {
        match self {
            ToolResult::Message(message) => Ok(message.contents),
            ToolResult::Value(value) => {
                let is_message = value.pointer("/role").and_then(Value::as_str) == Some("tool")
                    && value.pointer("/contents").is_some();
                if is_message {
                    return Err("not a tool message: its contents are not parts".into());
                }
                Ok(vec![Part::value(value)])
            }
        }
    }
}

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
        .await?
        .contents()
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
