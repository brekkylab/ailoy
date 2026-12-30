//! A JavaScript function bridged into Rust as a [`TurnHook`], and the verdict it returns.
//!
//! It is called with the turn's messages so far, the run's context and [`CallOptions`], the same way
//! a tool func is (see [`crate::tool`]).

use std::{any::Any, sync::Arc};

use ailoy::{
    agent::{TurnHook, TurnVerdict},
    datatype::Value,
    message::Message,
};
use futures::{FutureExt as _, future::BoxFuture};
use napi::{
    Env, Status,
    bindgen_prelude::{FnArgs, Unknown},
    threadsafe_function::ThreadsafeFunction,
};
use napi_derive::napi;

use crate::{
    abort::{CallOptions, call_options},
    convert::Json,
    error,
    tool::{Context, Returned, callback, reason},
};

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
    /// Ask the model again, with the tool results.
    #[napi(ts_return_type = "TurnDecision")]
    pub fn proceed() -> Json<TurnDecision> {
        Json(TurnDecision::Proceed)
    }

    /// End the turn with the tool results, without a reply to them.
    #[napi(ts_return_type = "TurnDecision")]
    pub fn end() -> Json<TurnDecision> {
        Json(TurnDecision::End)
    }
}

/// Called with `(messages, context, options)`; returns a `TurnVerdict`, or nothing to proceed.
pub type TurnCallback = ThreadsafeFunction<
    FnArgs<(Json<Vec<Message>>, Context, CallOptions)>,
    Returned<Json<Option<TurnDecision>>>,
    FnArgs<(Json<Vec<Message>>, Context, CallOptions)>,
    Status,
    false,
    true,
>;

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
        messages: &[Message],
        context: Option<&(dyn Any + Send + Sync)>,
    ) -> BoxFuture<'static, anyhow::Result<TurnVerdict>> {
        let cb = self.0.clone();
        let messages = messages.to_vec();
        let context = Context::or_null(context.and_then(|c| c.downcast_ref()));
        async move {
            match call_turn(&cb, messages, context).await {
                Ok(Some(TurnDecision::End)) => Ok(TurnVerdict::End),
                Ok(Some(TurnDecision::Proceed) | None) => Ok(TurnVerdict::Proceed),
                Err(error) => Err(anyhow::anyhow!(error)),
            }
        }
        .boxed()
    }
}

async fn call_turn(
    cb: &TurnCallback,
    messages: Vec<Message>,
    context: Context,
) -> Result<Option<TurnDecision>, String> {
    let (options, abort) = call_options();
    let called = cb.call_async_catch((Json(messages), context, options).into());
    let decision = async { called.await.map_err(reason)?.settle().await }.await;
    abort.done();
    decision.map(|decision| decision.0)
}

/// A JavaScript turn hook function as its threadsafe callback.
pub fn turn_callback(env: &Env, func: Unknown<'_>) -> error::Result<TurnCallback> {
    callback(env, func)
}
