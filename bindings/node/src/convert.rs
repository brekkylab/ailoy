//! Crossing as objects: ailoy's types to JavaScript through their serde form, and back.
//!
//! A [`Message`] crosses both ways as the JSON ailoy writes, `{ role: 'assistant', ... }`,
//! except that bytes (an embedded image) are a `Buffer` rather than base64.

use ailoy::message::Message;
use napi::{
    Env, JsValue, ValueType,
    bindgen_prelude::{FromNapiValue, Object, ToNapiValue, Unknown},
    sys,
};
use serde::{Serialize, de::DeserializeOwned};

use crate::error::{Result, invalid};

/// A value that crosses as its serde form, in either direction.
///
/// Converted where napi converts, on the JavaScript thread — so a future can settle with
/// one, and the conversion happens when the promise does.
pub struct Json<T>(pub T);

impl<T: Serialize> ToNapiValue for Json<T> {
    unsafe fn to_napi_value(env: sys::napi_env, val: Self) -> napi::Result<sys::napi_value> {
        Ok(Env::from_raw(env).to_js_value(&val.0)?.raw())
    }
}

impl<T: DeserializeOwned> FromNapiValue for Json<T> {
    unsafe fn from_napi_value(env: sys::napi_env, napi_val: sys::napi_value) -> napi::Result<Self> {
        let value = unsafe { Unknown::from_napi_value(env, napi_val)? };
        Env::from_raw(env).from_js_value(value).map(Json)
    }
}

/// `INVALID_ARG` naming what was expected, since serde's error names only the field it
/// tripped on.
pub fn from_js<T: DeserializeOwned>(env: &Env, value: Unknown<'_>, what: &str) -> Result<T> {
    env.from_js_value(value)
        .map_err(|e| invalid(format!("not {what}: {}", e.reason)))
}

/// A string argument, `INVALID_ARG` when it is not one.
///
/// Arguments are taken as JavaScript values and checked here, since napi's own conversion of a
/// `String` rejects with its own code (`StringExpected`), not `INVALID_ARG`.
pub fn string(value: Unknown<'_>, what: &str) -> Result<String> {
    if value.get_type().map_err(|e| invalid(e.reason))? != ValueType::String {
        return Err(invalid(format!("{what} must be a string")));
    }
    unsafe { value.cast::<String>() }.map_err(|e| invalid(format!("{what}: {}", e.reason)))
}

/// A list of strings, absent when `undefined` or `null`, `INVALID_ARG` for anything else but an
/// array of strings.
pub fn strings(value: Option<Unknown<'_>>, what: &str) -> Result<Vec<String>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    match value.get_type().map_err(|e| invalid(e.reason))? {
        ValueType::Undefined | ValueType::Null => Ok(Vec::new()),
        _ if !is_array(&value)? => Err(invalid(format!("{what} must be an array of strings"))),
        _ => unsafe { value.cast::<Vec<String>>() }
            .map_err(|e| invalid(format!("{what}: {}", e.reason))),
    }
}

/// Whether `value` is an array; `false` for anything but an object.
fn is_array(value: &Unknown<'_>) -> Result<bool> {
    if value.get_type().map_err(|e| invalid(e.reason))? != ValueType::Object {
        return Ok(false);
    }
    let object: Object = unsafe { value.cast() }.map_err(|e| invalid(e.reason))?;
    object.is_array().map_err(|e| invalid(e.reason))
}

/// Whether an argument is present and an object (not an array): `false` for `undefined` or
/// `null`, `INVALID_ARG` for anything else.
fn present_object(value: &Unknown<'_>, what: &str) -> Result<bool> {
    match value.get_type().map_err(|e| invalid(e.reason))? {
        ValueType::Undefined | ValueType::Null => Ok(false),
        ValueType::Object if !is_array(value)? => Ok(true),
        _ => Err(invalid(format!("{what} must be an object"))),
    }
}

/// An options argument as the `#[napi(object)]` struct `T`: absent when `undefined` or `null`,
/// `INVALID_ARG` when it is not an object or a field has the wrong type.
pub fn options_of<T: FromNapiValue>(value: Option<Unknown<'_>>, what: &str) -> Result<Option<T>> {
    let Some(value) = value else {
        return Ok(None);
    };
    if !present_object(&value, what)? {
        return Ok(None);
    }
    unsafe { value.cast::<T>() }
        .map(Some)
        .map_err(|e| invalid(format!("{what}: {}", e.reason)))
}

/// An object argument, absent when `undefined` or `null`, `INVALID_ARG` for anything else.
pub fn object<'env>(value: Option<Unknown<'env>>, what: &str) -> Result<Option<Object<'env>>> {
    let Some(value) = value else {
        return Ok(None);
    };
    if !present_object(&value, what)? {
        return Ok(None);
    }
    unsafe { value.cast::<Object>() }
        .map(Some)
        .map_err(|e| invalid(format!("{what}: {}", e.reason)))
}

/// A query as a caller may spell it: a message, or a string as the user's text.
pub fn query(env: &Env, value: Unknown<'_>) -> Result<Message> {
    if value.get_type().map_err(|e| invalid(e.reason))? == ValueType::String {
        let text: String = from_js(env, value, "a string")?;
        return Ok(Message::from(text));
    }
    from_js(env, value, "a message")
}
