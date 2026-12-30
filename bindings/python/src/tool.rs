//! Python callables bridged into Rust: a tool's [`ToolFunc`], and a tool call's
//! [`ToolPreHook`] and [`ToolPostHook`].
//!
//! A tool func's arguments, a dict whose keys the tool's parameters schema names, are passed as
//! keyword arguments; non-object arguments as the one positional argument. A parameter named
//! `context` is passed the run's context, and one named `cancelled` a `threading.Event` set when
//! the turn is stopped before the callable returned. The callable returns the result or an awaitable
//! of it, and the result must be a tool message, whose parts the model gets as they are, or what a
//! message can hold: `None`, a bool, a number, a string, or a list or dict of those. A Python tool
//! is not handed the sandbox; one that runs commands holds its own `virtx.Sandbox`.
//!
//! A hook is called with the tool call and the run's context, a post-hook also with the result, and
//! a turn hook with a list of calls and their results in place of the one; see the hook types below
//! for what each returns. Each is bridged the same way a tool func is.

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
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyTuple},
};
use pyo3_async_runtimes::{TaskLocals, into_future_with_locals, tokio::get_current_locals};

use crate::convert::{from_py, to_py};

/// `func` as a tool. A parameter named `context` or `cancelled` is given as [`crate::tool`] says,
/// unless `schema`, the parameters the model gives, has one of that name.
pub fn tool_func(py: Python<'_>, func: Py<PyAny>, schema: Option<&Value>) -> ToolFunc {
    let param = |name: &str| match schema.and_then(|s| s.pointer(&format!("/properties/{name}"))) {
        Some(_) => None,
        None => param(func.bind(py), name),
    };
    let takes = Takes {
        context: param("context"),
        cancelled: param("cancelled").is_some(),
    };
    let func = Arc::new(func);
    ToolFunc::new(move |args, id, env| {
        let func = func.clone();
        let context = context_of(env);
        stream::once(async move {
            let contents = call(func, args, takes, context)
                .await
                .unwrap_or_else(|error| vec![Part::text(format!("error: {error}"))]);
            MessageOutput {
                message: Message::new(Role::Tool).with_contents(contents).with_id(id),
                finish_reason: FinishReason::Stop {},
                usage: None,
            }
        })
        .boxed()
    })
}

/// The parameters a tool has beside those the model gives.
#[derive(Clone, Copy)]
struct Takes {
    context: Option<Param>,
    cancelled: bool,
}

#[derive(Clone, Copy)]
struct Param {
    has_default: bool,
}

/// `func`'s parameter `name`, or `None` if it has none by keyword or its signature is unknown, as
/// for some built-in functions.
fn param(func: &Bound<'_, PyAny>, name: &str) -> Option<Param> {
    let find = || -> PyResult<Option<Param>> {
        let inspect = func.py().import("inspect")?;
        let params = inspect
            .call_method1("signature", (func,))?
            .getattr("parameters")?;
        let param = params.call_method1("get", (name,))?;
        if param.is_none() {
            return Ok(None);
        }
        let kind: String = param.getattr("kind")?.getattr("name")?.extract()?;
        if kind != "POSITIONAL_OR_KEYWORD" && kind != "KEYWORD_ONLY" {
            return Ok(None);
        }
        let has_default = !param.getattr("default")?.is(&param.getattr("empty")?);
        Ok(Some(Param { has_default }))
    };
    find().ok().flatten()
}

/// A `threading.Event`, set when dropped before the call it was given to is over.
struct Cancelled(Option<Py<PyAny>>);

impl Cancelled {
    fn done(mut self) {
        self.0 = None;
    }
}

impl Drop for Cancelled {
    fn drop(&mut self) {
        if let Some(event) = self.0.take() {
            Python::try_attach(|py| event.call_method0(py, "set").ok());
        }
    }
}

/// The parts `func` returns: a tool message's own, or anything else as one value.
async fn call(
    func: Arc<Py<PyAny>>,
    args: Value,
    takes: Takes,
    context: Option<Py<PyAny>>,
) -> PyResult<Vec<Part>> {
    let event = match takes.cancelled {
        true => Some(Python::attach(|py| -> PyResult<_> {
            Ok(py.import("threading")?.getattr("Event")?.call0()?.unbind())
        })?),
        false => None,
    };
    let cancelled = Cancelled(Python::attach(|py| event.as_ref().map(|e| e.clone_ref(py))));
    let returned = call_py(move |py| {
        let args = to_py(py, &args)?;
        let (positional, kwargs) = match args.cast_into::<PyDict>() {
            Ok(kwargs) => (PyTuple::empty(py), kwargs),
            Err(args) => (PyTuple::new(py, [args.into_inner()])?, PyDict::new(py)),
        };
        if let Some(event) = event {
            kwargs.set_item("cancelled", event)?;
        }
        if let Some(param) = takes.context {
            match context {
                Some(context) => kwargs.set_item("context", context)?,
                // A `context` the model made up never stands in for the run's.
                None if param.has_default => {
                    kwargs.call_method1("pop", ("context", py.None()))?;
                }
                None => kwargs.set_item("context", py.None())?,
            }
        }
        func.call(py, positional, Some(&kwargs))
    })
    .await;
    cancelled.done();
    let returned = returned?;
    Python::attach(|py| {
        let returned = returned.bind(py);
        if let Some(contents) = message_contents(returned)? {
            return from_py(&contents, "a tool message");
        }
        let value: Value = from_py(returned, "a tool result a message can hold")?;
        Ok(vec![Part::value(value)])
    })
}

/// The `contents` of a dict with the role `"tool"`; `None` for anything else.
fn message_contents<'py>(returned: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(dict) = returned.cast::<PyDict>() else {
        return Ok(None);
    };
    match dict.get_item("role")? {
        Some(role) if role.eq("tool")? => dict.get_item("contents"),
        _ => Ok(None),
    }
}

/// Call into Python with `f` and await what it returns if that is awaitable.
///
/// On the blocking pool, so a slow synchronous callable does not starve the turn or the
/// futures beside it. An awaitable is awaited on the turn's event loop, which
/// `pyo3-async-runtimes` puts in the task locals of the enclosing `__anext__`; they are taken
/// before the blocking pool, whose threads are outside the task. A turn driven from outside an
/// event loop has none, which only matters for a callable returning an awaitable.
///
/// Dropping this cancels the awaitable. A synchronous callable already running runs to its end.
pub async fn call_py(
    f: impl FnOnce(Python<'_>) -> PyResult<Py<PyAny>> + Send + 'static,
) -> PyResult<Py<PyAny>> {
    let locals: Option<TaskLocals> = Python::attach(|py| get_current_locals(py).ok());

    let returned = tokio::task::spawn_blocking(move || Python::attach(f).map(Returned::new))
        .await
        .map_err(|e| crate::error::AiloyError::new_err(format!("the call did not finish: {e}")))??
        .take();

    let awaited = Python::attach(|py| -> PyResult<_> {
        let returned = returned.bind(py);
        if !returned.hasattr("__await__")? {
            return Ok(None);
        }
        Ok(Some(awaited(returned, &event_loop(locals.as_ref())?)?))
    })?;
    match awaited {
        Some(fut) => fut.await,
        None => Ok(returned),
    }
}

/// What a callable returned, closed when dropped before it is taken if it is a coroutine: Python
/// warns of one never awaited.
struct Returned(Option<Py<PyAny>>);

impl Returned {
    fn new(returned: Py<PyAny>) -> Self {
        Returned(Some(returned))
    }

    fn take(mut self) -> Py<PyAny> {
        self.0.take().expect("it is taken once")
    }
}

impl Drop for Returned {
    fn drop(&mut self) {
        let Some(returned) = self.0.take() else {
            return;
        };
        Python::try_attach(|py| -> PyResult<()> {
            let returned = returned.bind(py);
            let inspect = py.import("inspect")?;
            if inspect
                .call_method1("iscoroutine", (returned,))?
                .is_truthy()?
            {
                returned.call_method0("close")?;
            }
            Ok(())
        });
    }
}

/// What `awaitable` gives, awaited as a task of `locals`' event loop, which dropping this cancels.
pub fn awaited(
    awaitable: &Bound<'_, PyAny>,
    locals: &TaskLocals,
) -> PyResult<impl Future<Output = PyResult<Py<PyAny>>> + Send + use<>> {
    let py = awaitable.py();
    let awaited = py
        .import("ailoy._awaited")?
        .getattr("Awaited")?
        .call1((awaitable,))?;
    let result = into_future_with_locals(locals, awaited.call_method0("run")?)?;
    let unfinished = Unfinished::new(&awaited, locals);
    Ok(async move {
        let result = result.await;
        unfinished.done();
        result
    })
}

/// An object of `ailoy._awaited` and its event loop, stopped when dropped before it is done.
pub struct Unfinished(Option<(Py<PyAny>, Py<PyAny>)>);

impl Unfinished {
    pub fn new(object: &Bound<'_, PyAny>, locals: &TaskLocals) -> Self {
        let event_loop = locals.event_loop(object.py()).unbind();
        Unfinished(Some((object.clone().unbind(), event_loop)))
    }

    pub fn done(mut self) {
        self.0 = None;
    }
}

impl Drop for Unfinished {
    fn drop(&mut self) {
        if let Some((object, event_loop)) = self.0.take() {
            Python::try_attach(|py| object.call_method1(py, "stop", (event_loop,)).ok());
        }
    }
}

/// The turn's event loop, or the error saying an async callable needs one.
pub fn event_loop(locals: Option<&TaskLocals>) -> PyResult<TaskLocals> {
    locals.cloned().ok_or_else(|| {
        crate::error::AiloyError::new_err(
            "an async callable needs its turn iterated from a running event loop",
        )
    })
}

/// A pre-hook's say over a tool call: [`allow`](Self::allow) it, or [`deny`](Self::deny) it with a
/// reason the model gets as the result. A pre-hook returns one, or `None` to allow.
#[pyclass(name = "ToolVerdict", module = "ailoy", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyToolVerdict {
    /// `None` allows the call; `Some(reason)` refuses it.
    reason: Option<String>,
}

#[pymethods]
impl PyToolVerdict {
    /// Let the call run.
    #[staticmethod]
    fn allow() -> Self {
        PyToolVerdict { reason: None }
    }

    /// Refuse the call; the model gets `reason` as the result and can try something else.
    #[staticmethod]
    fn deny(reason: String) -> Self {
        PyToolVerdict {
            reason: Some(reason),
        }
    }

    fn __repr__(&self) -> String {
        match &self.reason {
            None => "ToolVerdict.allow()".to_owned(),
            Some(reason) => format!("ToolVerdict.deny({reason:?})"),
        }
    }
}

/// A turn hook's say over whether the turn goes on: [`proceed`](Self::proceed) asks the model again,
/// and [`end`](Self::end) does not. A turn hook returns one, or `None` to proceed.
#[pyclass(name = "TurnVerdict", module = "ailoy", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyTurnVerdict(TurnVerdict);

#[pymethods]
impl PyTurnVerdict {
    /// Ask the model again, with the results.
    #[staticmethod]
    fn proceed() -> Self {
        PyTurnVerdict(TurnVerdict::Proceed)
    }

    /// End the turn with the results, without a reply to them.
    #[staticmethod]
    fn end() -> Self {
        PyTurnVerdict(TurnVerdict::End)
    }

    fn __repr__(&self) -> &'static str {
        match self.0 {
            TurnVerdict::Proceed => "TurnVerdict.proceed()",
            TurnVerdict::End => "TurnVerdict.end()",
        }
    }
}

/// Registers the verdicts.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyToolVerdict>()?;
    m.add_class::<PyTurnVerdict>()?;
    Ok(())
}

/// The run's context — what `run`/`run_stream` were given — handed to hooks and tools as the same
/// object.
pub struct Context(pub Py<PyAny>);

/// `env`'s context as a [`Context`] holds it, or `None` when the run had none.
fn context_of(env: ToolEnv<'_>) -> Option<Py<PyAny>> {
    env.context::<Context>()
        .map(|c| Python::attach(|py| c.0.clone_ref(py)))
}

/// The reason a call is refused with when a pre-hook fails.
const FAILED: &str = "a hook failed";

/// A Python callable asked before each tool call runs. One that raises, or returns something that
/// is not a verdict, refuses the call with [`FAILED`], since the error may hold a secret.
pub struct PyPreHook(Arc<Py<PyAny>>);

impl PyPreHook {
    pub fn new(cb: Py<PyAny>) -> Self {
        PyPreHook(Arc::new(cb))
    }
}

impl ToolPreHook for PyPreHook {
    fn before(&self, call: &ToolCall, env: ToolEnv<'_>) -> BoxFuture<'static, ToolVerdict> {
        let cb = self.0.clone();
        let call = call.clone();
        let context = context_of(env);
        async move {
            match call_pre(cb, call, context).await {
                Ok(Some(reason)) => ToolVerdict::Deny(reason),
                Ok(None) => ToolVerdict::Allow,
                Err(_) => ToolVerdict::Deny(FAILED.to_owned()),
            }
        }
        .boxed()
    }
}

/// A Python callable asked after each tool call that was not refused. One that raises, or returns
/// something that is not a message, withholds the result.
pub struct PyPostHook(Arc<Py<PyAny>>);

impl PyPostHook {
    pub fn new(cb: Py<PyAny>) -> Self {
        PyPostHook(Arc::new(cb))
    }
}

impl ToolPostHook for PyPostHook {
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
            match call_post(cb, call.clone(), result.clone(), context).await {
                Ok(Some(message)) => message,
                Ok(None) => result,
                Err(_) => call.post_hook_failed(),
            }
        }
        .boxed()
    }
}

/// A Python callable asked whether the turn goes on once every call of the model's reply has its
/// result. One that raises, or returns something that is not a verdict, ends the turn with that
/// error, which goes to the program and not to the model.
pub struct PyTurnHook(Arc<Py<PyAny>>);

impl PyTurnHook {
    pub fn new(cb: Py<PyAny>) -> Self {
        PyTurnHook(Arc::new(cb))
    }
}

impl TurnHook for PyTurnHook {
    fn after_calls(
        &self,
        results: &[CallResult],
        env: ToolEnv<'_>,
    ) -> BoxFuture<'static, anyhow::Result<TurnVerdict>> {
        let cb = self.0.clone();
        let results = results.to_vec();
        let context = context_of(env);
        async move { Ok(call_turn(cb, results, context).await?) }.boxed()
    }
}

/// The reason `cb` refuses `call` with, or `None` when it allows it.
async fn call_pre(
    cb: Arc<Py<PyAny>>,
    call: ToolCall,
    context: Option<Py<PyAny>>,
) -> Result<Option<String>, String> {
    let returned = call_py(move |py| {
        let call = to_py(py, &call)?;
        let context = context
            .map(|c| c.into_bound(py))
            .unwrap_or_else(|| py.None().into_bound(py));
        cb.call1(py, (call, context))
    })
    .await
    .map_err(|e| e.to_string())?;
    Python::attach(|py| -> PyResult<Option<String>> {
        let returned = returned.bind(py);
        if returned.is_none() {
            return Ok(None);
        }
        let verdict: PyToolVerdict = returned.extract().map_err(|_| {
            PyValueError::new_err("a pre-hook returns ailoy.ToolVerdict.allow()/deny(...) or None")
        })?;
        Ok(verdict.reason)
    })
    .map_err(|e| e.to_string())
}

async fn call_post(
    cb: Arc<Py<PyAny>>,
    call: ToolCall,
    result: Message,
    context: Option<Py<PyAny>>,
) -> Result<Option<Message>, String> {
    let returned = call_py(move |py| {
        let call = to_py(py, &call)?;
        let result = to_py(py, &result)?;
        let context = context
            .map(|c| c.into_bound(py))
            .unwrap_or_else(|| py.None().into_bound(py));
        cb.call1(py, (call, result, context))
    })
    .await
    .map_err(|e| e.to_string())?;
    Python::attach(|py| from_py::<Option<Message>>(returned.bind(py), "a message or None"))
        .map_err(|e| e.to_string())
}

async fn call_turn(
    cb: Arc<Py<PyAny>>,
    results: Vec<CallResult>,
    context: Option<Py<PyAny>>,
) -> PyResult<TurnVerdict> {
    let returned = call_py(move |py| {
        let context = context.unwrap_or_else(|| py.None());
        cb.call1(py, (to_py(py, &results)?, context))
    })
    .await?;
    Python::attach(|py| {
        let returned = returned.bind(py);
        if returned.is_none() {
            return Ok(TurnVerdict::Proceed);
        }
        let verdict: PyTurnVerdict = returned.extract().map_err(|_| {
            PyValueError::new_err("a turn hook returns ailoy.TurnVerdict.proceed()/end() or None")
        })?;
        Ok(verdict.0)
    })
}
