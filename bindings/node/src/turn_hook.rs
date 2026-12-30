//! A JavaScript function bridged into Rust as a [`TurnHook`], and the verdict it returns.
//!
//! It is called with the turn's messages so far, the run's context and [`CallOptions`], the same way
//! a tool func is (see [`crate::tool`]).

use std::{any::Any, sync::Arc};

use ailoy::{
    agent::{TurnHook, TurnVerdict},
    message::Message,
};
use futures::{FutureExt as _, future::BoxFuture};
use napi::{
    Env, Status,
    bindgen_prelude::{ClassInstance, FnArgs, ToNapiValue, Unknown},
    threadsafe_function::ThreadsafeFunction,
};
use napi_derive::napi;

use crate::{
    abort::{CallOptions, call_options},
    convert::Json,
    error,
    tool::{Context, Returned, Said, Verdict, callback, reason},
};

/// A turn hook's say over whether the turn goes on. A turn hook returns one, or nothing to proceed.
#[napi(js_name = "TurnVerdict")]
#[derive(Clone)]
pub struct JsTurnVerdict {
    verdict: TurnVerdict,
}

#[napi]
impl JsTurnVerdict {
    /// Ask the model again, with the tool results.
    #[napi]
    pub fn proceed(env: &Env) -> napi::Result<ClassInstance<'_, JsTurnVerdict>> {
        let verdict = TurnVerdict::Proceed;
        Self { verdict }.into_js(env)
    }

    /// End the turn with the tool results, without a reply to them.
    #[napi]
    pub fn end(env: &Env) -> napi::Result<ClassInstance<'_, JsTurnVerdict>> {
        let verdict = TurnVerdict::End;
        Self { verdict }.into_js(env)
    }

    /// Whether the turn ends.
    #[napi(getter)]
    pub fn ends(&self) -> bool {
        self.verdict == TurnVerdict::End
    }
}

impl Verdict for JsTurnVerdict {
    const NAME: &'static str = "TurnVerdict";
    const SAYS: &'static str = "ends";

    fn says(&self) -> impl ToNapiValue {
        self.ends()
    }
}

/// Called with `(messages, context, options)`; returns a `TurnVerdict`, or nothing to proceed.
pub type TurnCallback = ThreadsafeFunction<
    FnArgs<(Json<Vec<Message>>, Context, CallOptions)>,
    Returned<Said<JsTurnVerdict>>,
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
    fn decide(
        &self,
        messages: &[Message],
        context: Option<&(dyn Any + Send + Sync)>,
    ) -> BoxFuture<'static, anyhow::Result<TurnVerdict>> {
        let cb = self.0.clone();
        let messages = messages.to_vec();
        let context = Context::or_null(context.and_then(|c| c.downcast_ref()));
        async move {
            match call_turn(&cb, messages, context).await {
                Ok(Some(said)) => Ok(said.verdict),
                Ok(None) => Ok(TurnVerdict::Proceed),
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
) -> Result<Option<JsTurnVerdict>, String> {
    let (options, abort) = call_options();
    let called = cb.call_async_catch((Json(messages), context, options).into());
    let verdict = async { called.await.map_err(reason)?.settle().await }.await;
    abort.done();
    verdict.map(|verdict| verdict.0)
}

/// A JavaScript turn hook function as its threadsafe callback.
pub fn turn_callback(env: &Env, func: Unknown<'_>) -> error::Result<TurnCallback> {
    callback(env, func)
}
