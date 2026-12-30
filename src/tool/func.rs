use std::{
    any::Any,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use futures::{
    StreamExt,
    future::BoxFuture,
    stream::{self, BoxStream},
};

pub use tokio_util::sync::CancellationToken;

use crate::{
    console::Sandbox,
    datatype::Value,
    message::{FinishReason, Message, MessageOutput, Part, Role},
};

pub(crate) fn tool_error(id: String, reason: impl std::fmt::Display) -> Message {
    Message::new(Role::Tool)
        .with_contents([Part::text(format!("error: {reason}"))])
        .with_id(id)
}

/// The turn a call is made in, for a tool or a hook to [`end`](Self::end).
#[derive(Clone, Debug, Default)]
pub struct Turn(Arc<AtomicBool>);

impl Turn {
    /// End the turn once each call of the model's reply has its result. The results stay in the
    /// history and the model is not asked again, so the turn ends without a reply to them.
    ///
    /// For the call to make before it is over: by the next reply it does nothing.
    pub fn end(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn is_ended(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// What an agent lends a tool, and the hooks around it, for one call: its sandbox, the run's
/// context, the signal that the call was stopped, and the turn, to end it. Each reads what it
/// needs; a tool that needs something it was not lent reports that as its own error.
#[derive(Clone, Copy)]
pub struct ToolEnv<'a> {
    sandbox: Option<&'a Sandbox>,
    context: Option<&'a (dyn Any + Send + Sync)>,
    cancellation: Option<&'a CancellationToken>,
    turn: Option<&'a Turn>,
}

impl<'a> ToolEnv<'a> {
    /// The env of a call made outside an agent's run, as in a test of a tool or a hook.
    ///
    /// A context held in an `Arc`, as [`run_with_ctx`](crate::agent::Agent::run_with_ctx) takes it,
    /// is lent as `Some(&*context)`. `Some(&context)` lends the `Arc` itself, which
    /// [`context::<T>()`](Self::context) does not find as a `T`.
    ///
    /// ```
    /// # futures::executor::block_on(async {
    /// use ailoy::{datatype::Value, tool::ToolEnv, tool_func};
    /// use futures::StreamExt as _;
    ///
    /// let echo = tool_func!(|args: Value| -> Value { args });
    /// let env = ToolEnv::new(None, None);
    /// let output = echo.call(Value::bool(true), "call-1", env).next().await.unwrap();
    /// assert_eq!(output.message.contents[0].as_value(), Some(&Value::bool(true)));
    /// # });
    /// ```
    pub fn new(sandbox: Option<&'a Sandbox>, context: Option<&'a (dyn Any + Send + Sync)>) -> Self {
        Self {
            sandbox,
            context,
            cancellation: None,
            turn: None,
        }
    }

    /// The same env, whose [`cancellation`](Self::cancellation) is `token`.
    pub fn with_cancellation(self, token: &'a CancellationToken) -> Self {
        Self {
            cancellation: Some(token),
            ..self
        }
    }

    /// The same env, whose [`turn`](Self::turn) is `turn`.
    pub fn with_turn(self, turn: &'a Turn) -> Self {
        Self {
            turn: Some(turn),
            ..self
        }
    }

    /// The agent's sandbox, for a tool that runs commands in it. `None` if the agent has none.
    pub fn sandbox(&self) -> Option<&'a Sandbox> {
        self.sandbox
    }

    /// The context the run was given ([`Agent::run_with_ctx`](crate::agent::Agent::run_with_ctx)),
    /// as a `T`. `None` if the run has none, or it is not a `T`.
    pub fn context<T: Any>(&self) -> Option<&'a T> {
        self.context.and_then(|c| c.downcast_ref::<T>())
    }

    /// Cancelled when the turn is stopped before the call is over.
    ///
    /// Stopping a turn drops the tool's stream, so work the stream awaits stops by itself. The token
    /// is for what a drop does not reach: a thread, as `spawn_blocking` gives, or a spawned task.
    pub fn cancellation(&self) -> CancellationToken {
        self.cancellation.cloned().unwrap_or_default()
    }

    /// The turn the call is made in, to [`end`](Turn::end). Outside an agent's run, one that
    /// nothing reads.
    pub fn turn(&self) -> Turn {
        self.turn.cloned().unwrap_or_default()
    }
}

/// A tool body: it takes the call's arguments, its id and its [`ToolEnv`], which the returned
/// stream may borrow from.
#[rustfmt::skip]
type ToolFn =
    dyn for<'a> Fn(Value, String, ToolEnv<'a>) -> BoxStream<'a, MessageOutput> + Send + Sync;

#[derive(Clone)]
pub struct ToolFunc {
    f: Arc<ToolFn>,
}

impl ToolFunc {
    /// Construct a [`ToolFunc`] from a closure that receives a [`ToolEnv`] each call. The
    /// closure reads what it needs (`env.sandbox()`, `env.context::<T>()`) and reports its own
    /// error when a resource it needs is absent.
    ///
    /// Prefer the [`crate::tool_func!`] macro; use `new` directly for a tool that reads the run's
    /// [`context`](ToolEnv::context).
    pub fn new<F>(f: F) -> Self
    where
        F: for<'a> Fn(Value, String, ToolEnv<'a>) -> BoxStream<'a, MessageOutput>
            + Send
            + Sync
            + 'static,
    {
        Self { f: Arc::new(f) }
    }

    /// Macro sugar for a tool that needs nothing from the env. Adapts to [`new`](Self::new).
    #[doc(hidden)]
    pub fn new_pure<F>(f: F) -> Self
    where
        F: Fn(Value, String) -> BoxStream<'static, MessageOutput> + Send + Sync + 'static,
    {
        Self::new(move |args, id, _env: ToolEnv<'_>| f(args, id))
    }

    /// Macro sugar for a tool that borrows the agent's `&Sandbox`. Adapts to [`new`](Self::new),
    /// reporting an error when the agent has no sandbox.
    #[doc(hidden)]
    pub fn new_with_sandbox<F>(f: F) -> Self
    where
        F: for<'a> Fn(Value, String, &'a Sandbox) -> BoxStream<'a, MessageOutput>
            + Send
            + Sync
            + 'static,
    {
        Self::new(move |args, id, env: ToolEnv<'_>| match env.sandbox() {
            Some(sandbox) => f(args, id, sandbox),
            None => __private::no_sandbox(id),
        })
    }

    /// Invoke the tool with the call's [`ToolEnv`].
    pub fn call<'a>(
        &self,
        args: Value,
        id: impl Into<String>,
        env: ToolEnv<'a>,
    ) -> BoxStream<'a, MessageOutput> {
        (self.f)(args, id.into(), env)
    }

    /// Invoke the tool with no sandbox and no context; a tool that needs either reports that as
    /// its own error.
    pub fn call_pure(
        &self,
        args: Value,
        id: impl Into<String>,
    ) -> BoxStream<'static, MessageOutput> {
        self.call(args, id, ToolEnv::new(None, None))
    }
}

/// Wrapping helpers used by the [`crate::tool_func!`] macro to turn user output
/// (a [`Value`]/[`Message`], an async future of one, or a stream of them) into
/// the canonical `BoxStream<_, MessageOutput>` shape.
#[doc(hidden)]
pub mod __private {
    use super::*;

    pub fn result_message<E: std::fmt::Display>(id: String, result: Result<Value, E>) -> Message {
        match result {
            Ok(value) => Message::new(Role::Tool)
                .with_contents([Part::value(value)])
                .with_id(id),
            Err(error) => tool_error(id, error),
        }
    }

    pub fn value_to_stream(id: String, value: Value) -> BoxStream<'static, MessageOutput> {
        stream::once(std::future::ready(MessageOutput {
            message: Message::new(Role::Tool)
                .with_contents([Part::value(value)])
                .with_id(id),
            finish_reason: FinishReason::Stop {},
            usage: None,
        }))
        .boxed()
    }

    pub fn message_to_stream(message: Message) -> BoxStream<'static, MessageOutput> {
        stream::once(std::future::ready(MessageOutput {
            message,
            finish_reason: FinishReason::Stop {},
            usage: None,
        }))
        .boxed()
    }

    /// The error a sandbox tool returns when the agent lent it no sandbox.
    pub fn no_sandbox(id: String) -> BoxStream<'static, MessageOutput> {
        message_to_stream(tool_error(
            id,
            "this tool needs a sandbox, and the agent has none; \
             give it one with `AgentBuilder::sandbox`",
        ))
    }

    pub fn value_fut_to_stream<'a>(
        id: String,
        fut: BoxFuture<'a, Value>,
    ) -> BoxStream<'a, MessageOutput> {
        Box::pin(stream::once(async move {
            MessageOutput {
                message: Message::new(Role::Tool)
                    .with_contents([Part::value(fut.await)])
                    .with_id(id),
                finish_reason: FinishReason::Stop {},
                usage: None,
            }
        }))
    }

    pub fn message_fut_to_stream<'a>(fut: BoxFuture<'a, Message>) -> BoxStream<'a, MessageOutput> {
        Box::pin(stream::once(async move {
            MessageOutput {
                message: fut.await,
                finish_reason: FinishReason::Stop {},
                usage: None,
            }
        }))
    }

    pub fn value_stream_to_msg_stream<'a>(
        id: String,
        s: BoxStream<'a, Value>,
    ) -> BoxStream<'a, MessageOutput> {
        Box::pin(s.map(move |value| {
            MessageOutput {
                message: Message::new(Role::Tool)
                    .with_contents([Part::value(value)])
                    .with_id(id.clone()),
                finish_reason: FinishReason::Stop {},
                usage: None,
            }
        }))
    }

    pub fn message_stream_to_msg_stream<'a>(
        s: BoxStream<'a, Message>,
    ) -> BoxStream<'a, MessageOutput> {
        Box::pin(s.map(|message| MessageOutput {
            message,
            finish_reason: FinishReason::Stop {},
            usage: None,
        }))
    }
}

/// Build a [`ToolFunc`] from a closure without writing the canonical
/// closure shape or its `BoxFuture`/`BoxStream`/`Box::pin` boilerplate by hand.
///
/// # Forms
///
/// Sync — closure body returns a value/message directly:
///
/// ```ignore
/// tool_func!(|args: Value| -> Value { … })
/// tool_func!(|args: Value, sandbox: &Sandbox| -> Value { … })
/// tool_func!(|args: Value, id: String| -> Message { … })
/// tool_func!(|args: Value, id: String, sandbox: &Sandbox| -> Message { … })
/// ```
///
/// Fallible value tools return a value part on success or a text part containing
/// `error: <reason>` on failure. The error must implement [`std::fmt::Display`].
///
/// ```ignore
/// tool_func!(|args: Value| -> Result<Value, MyError> { … })
/// tool_func!(async |args: Value| -> Result<Value, MyError> { … })
/// ```
///
/// Async — closure body is `async`-awaitable:
///
/// ```ignore
/// tool_func!(async |args: Value| -> Value { … })
/// tool_func!(async |args: Value, sandbox: &Sandbox| -> Value { … })
/// tool_func!(async |args: Value, id: String| -> Message { … })
/// tool_func!(async |args: Value, id: String, sandbox: &Sandbox| -> Message { … })
/// tool_func!(async |args: Value, env: ToolEnv| -> Result<Value, E> with [name = expr, ...] { … })
/// ```
///
/// Stream — closure body produces a `Stream`/`BoxStream`:
///
/// ```ignore
/// tool_func!(stream |args: Value| -> Value { … })
/// tool_func!(stream |args: Value, sandbox: &Sandbox| -> Value { … })
/// tool_func!(stream |args: Value, id: String| -> Message { … })
/// tool_func!(stream |args: Value, id: String, sandbox: &Sandbox| -> Message { … })
/// ```
///
/// Async/stream variants also accept a `with [name = expr, ...]` clause to lift
/// per-call clones out of the `async move` capture (otherwise the surrounding
/// `Fn` closure tries to move the same outer variable on every call):
///
/// ```ignore
/// tool_func!(async |args: Value, sandbox: &Sandbox| -> Value
///     with [runner = runner.clone()]
///     {
///         // body sees local `runner` (the per-call clone)
///     }
/// )
/// ```
#[macro_export]
macro_rules! tool_func {
    (|$args:ident : Value| -> Result<Value, $err:ty> $body:block) => {
        {
            let body = move |$args: $crate::datatype::Value| -> ::core::result::Result<$crate::datatype::Value, $err> { $body };
            $crate::tool::ToolFunc::new_pure(move |args, id| {
                $crate::tool::__private::message_to_stream($crate::tool::__private::result_message(id, body(args)))
            })
        }
    };
    (async |$args:ident : Value| -> Result<Value, $err:ty> $body:block) => {
        $crate::tool_func!(async |$args: Value| -> Result<Value, $err> with [] $body)
    };
    (async |$args:ident : Value| -> Result<Value, $err:ty>
        with [$($cap:ident = $expr:expr),* $(,)?] $body:block) => {
        $crate::tool::ToolFunc::new_pure(move |$args, id| {
            $(let $cap = $expr;)*
            let fut = async move $body;
            $crate::tool::__private::message_fut_to_stream(::std::boxed::Box::pin(async move {
                let result: ::core::result::Result<$crate::datatype::Value, $err> = fut.await;
                $crate::tool::__private::result_message(id, result)
            }))
        })
    };
    (async |$args:ident : Value, $env:ident : ToolEnv| -> Result<Value, $err:ty>
        with [$($cap:ident = $expr:expr),* $(,)?] $body:block) => {
        $crate::tool::ToolFunc::new(move |$args, id, $env: $crate::tool::ToolEnv<'_>| {
            $(let $cap = $expr;)*
            let fut = async move $body;
            $crate::tool::__private::message_fut_to_stream(::std::boxed::Box::pin(async move {
                let result: ::core::result::Result<$crate::datatype::Value, $err> = fut.await;
                $crate::tool::__private::result_message(id, result)
            }))
        })
    };
    // ─── sync, pure ───────────────────────────────────────────────────────
    (|$args:ident : Value| -> Value $body:block) => {
        $crate::tool::ToolFunc::new_pure(
            move |$args: $crate::datatype::Value, id: ::std::string::String| {
                let value: $crate::datatype::Value = $body;
                $crate::tool::__private::value_to_stream(id, value)
            },
        )
    };

    (|$args:ident : Value, $id:ident : String| -> Message $body:block) => {
        $crate::tool::ToolFunc::new_pure(
            move |$args: $crate::datatype::Value, $id: ::std::string::String| {
                let message: $crate::message::Message = $body;
                $crate::tool::__private::message_to_stream(message)
            },
        )
    };

    // ─── sync, with sandbox ───────────────────────────────────────────────
    (|$args:ident : Value, $sandbox:ident : &Sandbox| -> Value $body:block) => {
        $crate::tool::ToolFunc::new_with_sandbox(
            move |$args: $crate::datatype::Value,
                  id: ::std::string::String,
                  $sandbox: &$crate::console::Sandbox|
                  -> ::futures::stream::BoxStream<'_, $crate::message::MessageOutput> {
                let value: $crate::datatype::Value = $body;
                $crate::tool::__private::value_to_stream(id, value)
            },
        )
    };

    (
        |$args:ident : Value, $id:ident : String, $sandbox:ident : &Sandbox| -> Message
            $body:block
    ) => {
        $crate::tool::ToolFunc::new_with_sandbox(
            move |$args: $crate::datatype::Value,
                  $id: ::std::string::String,
                  $sandbox: &$crate::console::Sandbox|
                  -> ::futures::stream::BoxStream<'_, $crate::message::MessageOutput> {
                let message: $crate::message::Message = $body;
                $crate::tool::__private::message_to_stream(message)
            },
        )
    };

    // ─── async, pure ──────────────────────────────────────────────────────
    (async |$args:ident : Value| -> Value $body:block) => {
        $crate::tool_func!(async |$args: Value| -> Value with [] $body)
    };

    (
        async |$args:ident : Value| -> Value
            with [$($cap:ident = $expr:expr),* $(,)?] $body:block
    ) => {
        $crate::tool::ToolFunc::new_pure(
            move |$args: $crate::datatype::Value, id: ::std::string::String| {
                $(let $cap = $expr;)*
                let fut: ::futures::future::BoxFuture<'static, $crate::datatype::Value> =
                    ::std::boxed::Box::pin(async move $body);
                $crate::tool::__private::value_fut_to_stream(id, fut)
            },
        )
    };

    (async |$args:ident : Value, $id:ident : String| -> Message $body:block) => {
        $crate::tool_func!(
            async |$args: Value, $id: String| -> Message with [] $body
        )
    };

    (
        async |$args:ident : Value, $id:ident : String| -> Message
            with [$($cap:ident = $expr:expr),* $(,)?] $body:block
    ) => {
        $crate::tool::ToolFunc::new_pure(
            move |$args: $crate::datatype::Value, $id: ::std::string::String| {
                $(let $cap = $expr;)*
                let fut: ::futures::future::BoxFuture<'static, $crate::message::Message> =
                    ::std::boxed::Box::pin(async move $body);
                $crate::tool::__private::message_fut_to_stream(fut)
            },
        )
    };

    // ─── async, with sandbox ──────────────────────────────────────────────
    (async |$args:ident : Value, $sandbox:ident : &Sandbox| -> Value $body:block) => {
        $crate::tool_func!(
            async |$args: Value, $sandbox: &Sandbox| -> Value with [] $body
        )
    };

    (
        async |$args:ident : Value, $sandbox:ident : &Sandbox| -> Value
            with [$($cap:ident = $expr:expr),* $(,)?] $body:block
    ) => {
        $crate::tool::ToolFunc::new_with_sandbox(
            move |$args: $crate::datatype::Value,
                  id: ::std::string::String,
                  $sandbox: &$crate::console::Sandbox|
                  -> ::futures::stream::BoxStream<'_, $crate::message::MessageOutput> {
                $(let $cap = $expr;)*
                let fut: ::futures::future::BoxFuture<'_, $crate::datatype::Value> =
                    ::std::boxed::Box::pin(async move $body);
                $crate::tool::__private::value_fut_to_stream(id, fut)
            },
        )
    };

    (
        async |$args:ident : Value, $id:ident : String, $sandbox:ident : &Sandbox|
            -> Message $body:block
    ) => {
        $crate::tool_func!(
            async |$args: Value, $id: String, $sandbox: &Sandbox| -> Message with [] $body
        )
    };

    (
        async |$args:ident : Value, $id:ident : String, $sandbox:ident : &Sandbox|
            -> Message with [$($cap:ident = $expr:expr),* $(,)?] $body:block
    ) => {
        $crate::tool::ToolFunc::new_with_sandbox(
            move |$args: $crate::datatype::Value,
                  $id: ::std::string::String,
                  $sandbox: &$crate::console::Sandbox|
                  -> ::futures::stream::BoxStream<'_, $crate::message::MessageOutput> {
                $(let $cap = $expr;)*
                let fut: ::futures::future::BoxFuture<'_, $crate::message::Message> =
                    ::std::boxed::Box::pin(async move $body);
                $crate::tool::__private::message_fut_to_stream(fut)
            },
        )
    };

    // ─── stream, pure ─────────────────────────────────────────────────────
    (stream |$args:ident : Value| -> Value $body:block) => {
        $crate::tool::ToolFunc::new_pure(
            move |$args: $crate::datatype::Value, id: ::std::string::String| {
                let s: ::futures::stream::BoxStream<'static, $crate::datatype::Value> =
                    ::futures::StreamExt::boxed($body);
                $crate::tool::__private::value_stream_to_msg_stream(id, s)
            },
        )
    };

    (stream |$args:ident : Value, $id:ident : String| -> Message $body:block) => {
        $crate::tool::ToolFunc::new_pure(
            move |$args: $crate::datatype::Value, $id: ::std::string::String| {
                let s: ::futures::stream::BoxStream<'static, $crate::message::Message> =
                    ::futures::StreamExt::boxed($body);
                $crate::tool::__private::message_stream_to_msg_stream(s)
            },
        )
    };

    // ─── stream, with sandbox ─────────────────────────────────────────────
    (stream |$args:ident : Value, $sandbox:ident : &Sandbox| -> Value $body:block) => {
        $crate::tool::ToolFunc::new_with_sandbox(
            move |$args: $crate::datatype::Value,
                  id: ::std::string::String,
                  $sandbox: &$crate::console::Sandbox|
                  -> ::futures::stream::BoxStream<'_, $crate::message::MessageOutput> {
                let s: ::futures::stream::BoxStream<'_, $crate::datatype::Value> =
                    ::std::boxed::Box::pin($body);
                $crate::tool::__private::value_stream_to_msg_stream(id, s)
            },
        )
    };

    (
        stream |$args:ident : Value, $id:ident : String, $sandbox:ident : &Sandbox|
            -> Message $body:block
    ) => {
        $crate::tool::ToolFunc::new_with_sandbox(
            move |$args: $crate::datatype::Value,
                  $id: ::std::string::String,
                  $sandbox: &$crate::console::Sandbox|
                  -> ::futures::stream::BoxStream<'_, $crate::message::MessageOutput> {
                let s: ::futures::stream::BoxStream<'_, $crate::message::Message> =
                    ::std::boxed::Box::pin($body);
                $crate::tool::__private::message_stream_to_msg_stream(s)
            },
        )
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sandbox;

    #[tokio::test]
    async fn test_sync_value() {
        let sandbox = test_sandbox().await;
        let f = tool_func!(|_args: Value| -> Value { Value::string("ok") });
        let out = f
            .call(
                Value::object_empty(),
                "call-1",
                ToolEnv::new(Some(&sandbox), None),
            )
            .next()
            .await
            .unwrap();
        assert_eq!(
            out.message.contents[0].as_value(),
            Some(&Value::string("ok"))
        );
        assert_eq!(out.message.id.as_deref(), Some("call-1"));
    }

    #[tokio::test]
    async fn test_sync_value_with_sandbox() {
        let sandbox = test_sandbox().await;
        let f = tool_func!(|_args: Value, _sandbox: &Sandbox| -> Value { Value::string("ok") });
        let out = f
            .call(
                Value::object_empty(),
                "call-1",
                ToolEnv::new(Some(&sandbox), None),
            )
            .next()
            .await
            .unwrap();
        assert_eq!(
            out.message.contents[0].as_value(),
            Some(&Value::string("ok"))
        );
    }

    #[tokio::test]
    async fn test_async_value() {
        let sandbox = test_sandbox().await;
        let f = tool_func!(async |_args: Value| -> Value { Value::bool(true) });
        let out = f
            .call(
                Value::object_empty(),
                "call-1",
                ToolEnv::new(Some(&sandbox), None),
            )
            .next()
            .await
            .unwrap();
        assert_eq!(out.message.contents[0].as_value(), Some(&Value::bool(true)));
    }

    #[tokio::test]
    async fn test_async_value_with_sandbox() {
        let sandbox = test_sandbox().await;
        let f = tool_func!(async |_args: Value, sandbox: &Sandbox| -> Value {
            // `exec` takes an argv: a shell must be invoked explicitly.
            let r = crate::console::exec(sandbox, ["sh", "-c", "echo hi"], None)
                .await
                .unwrap();
            Value::string(r.stdout.trim().to_string())
        });
        let out = f
            .call(
                Value::object_empty(),
                "call-1",
                ToolEnv::new(Some(&sandbox), None),
            )
            .next()
            .await
            .unwrap();
        assert_eq!(
            out.message.contents[0].as_value(),
            Some(&Value::string("hi"))
        );
    }

    #[tokio::test]
    async fn test_stream_value() {
        let sandbox = test_sandbox().await;
        let f = tool_func!(stream |_args: Value| -> Value {
            stream::iter(vec![Value::integer(1), Value::integer(2), Value::integer(3)])
        });
        let outputs: Vec<_> = f
            .call(
                Value::object_empty(),
                "call-1",
                ToolEnv::new(Some(&sandbox), None),
            )
            .collect()
            .await;
        assert_eq!(outputs.len(), 3);
        assert_eq!(
            outputs[2].message.contents[0].as_value(),
            Some(&Value::integer(3))
        );
    }

    #[tokio::test]
    async fn test_fallible_tool_outputs_keep_the_call_id_and_part_type() {
        let sync = tool_func!(|args: Value| -> Result<Value, &'static str> {
            if matches!(args, Value::Null) {
                Err("missing input")
            } else {
                Ok(args)
            }
        });
        let late = tool_func!(async |args: Value| -> Result<Value, String> {
            if matches!(args, Value::Null) {
                Err("missing input".to_owned())
            } else {
                Ok(args)
            }
        });
        let data = Value::string("error: this is data");
        for tool in [sync, late] {
            let failed = tool.call_pure(Value::Null, "bad").next().await.unwrap();
            assert_eq!(failed.message.role, Role::Tool);
            assert_eq!(failed.message.id.as_deref(), Some("bad"));
            assert_eq!(
                failed.message.contents[0].as_text(),
                Some("error: missing input")
            );
            let output = tool.call_pure(data.clone(), "ok").next().await.unwrap();
            assert_eq!(output.message.contents[0].as_value(), Some(&data));
        }
    }

    #[tokio::test]
    async fn a_sandbox_tool_without_a_sandbox_reports_an_error() {
        let with_sandbox =
            tool_func!(|_args: Value, _sandbox: &Sandbox| -> Value { Value::bool(true) });
        let out = with_sandbox
            .call_pure(Value::object_empty(), "call-1")
            .next()
            .await
            .unwrap();
        assert_eq!(out.message.role, Role::Tool);
        assert!(
            out.message.contents[0]
                .as_text()
                .is_some_and(|t| t.contains("needs a sandbox"))
        );
    }
}
