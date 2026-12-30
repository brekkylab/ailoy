//! Python callables bridged into Rust: a tool's [`ToolFunc`], and a tool call's
//! [`ToolPreHook`] and [`ToolPostHook`].
//!
//! A tool func's arguments, a dict whose keys the tool's parameters schema names, are passed as
//! keyword arguments; non-object arguments as the one positional argument. A parameter named
//! `context` is passed the run's context. The callable returns the result or an awaitable of it,
//! and the result must be a tool message, whose parts the model gets as they are, or what a message
//! can hold: `None`, a bool, a number, a string, or a list or dict of those. A Python tool is not
//! handed the sandbox; one that runs commands holds its own `virtx.Sandbox`.
//!
//! A hook is called with the tool call and the run's context, and a post-hook also with the
//! result; see the hook types below for what each returns. Each is bridged the same way a tool
//! func is.

use std::sync::Arc;

use ailoy::{
    datatype::Value,
    message::{FinishReason, Message, MessageOutput, Part, Role},
    tool::{ToolCall, ToolEnv, ToolFunc, ToolPostHook, ToolPreHook, ToolVerdict},
};
use futures::{FutureExt as _, StreamExt as _, future::BoxFuture, stream};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyTuple},
};
use pyo3_async_runtimes::{TaskLocals, into_future_with_locals, tokio::get_current_locals};

use crate::convert::{from_py, to_py};

/// `func` as a tool. If it has a parameter named `context`, that is the run's context, unless
/// `context` is an argument the model gives.
pub fn tool_func(py: Python<'_>, func: Py<PyAny>, models_context: bool) -> ToolFunc {
    let takes = match models_context {
        true => None,
        false => context_param(func.bind(py)),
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

/// A tool's `context` parameter.
#[derive(Clone, Copy)]
struct ContextParam {
    has_default: bool,
}

/// `func`'s `context` parameter, or `None` if it has none by keyword or its signature is unknown,
/// as for some built-in functions.
fn context_param(func: &Bound<'_, PyAny>) -> Option<ContextParam> {
    let find = || -> PyResult<Option<ContextParam>> {
        let inspect = func.py().import("inspect")?;
        let params = inspect
            .call_method1("signature", (func,))?
            .getattr("parameters")?;
        let param = params.call_method1("get", ("context",))?;
        if param.is_none() {
            return Ok(None);
        }
        let kind: String = param.getattr("kind")?.getattr("name")?.extract()?;
        if kind != "POSITIONAL_OR_KEYWORD" && kind != "KEYWORD_ONLY" {
            return Ok(None);
        }
        let has_default = !param.getattr("default")?.is(&param.getattr("empty")?);
        Ok(Some(ContextParam { has_default }))
    };
    find().ok().flatten()
}

/// The parts `func` returns: a tool message's own, or anything else as one value.
async fn call(
    func: Arc<Py<PyAny>>,
    args: Value,
    takes: Option<ContextParam>,
    context: Option<Py<PyAny>>,
) -> PyResult<Vec<Part>> {
    let returned = call_py(move |py| {
        let args = to_py(py, &args)?;
        let (positional, kwargs) = match args.cast_into::<PyDict>() {
            Ok(kwargs) => (PyTuple::empty(py), kwargs),
            Err(args) => (PyTuple::new(py, [args.into_inner()])?, PyDict::new(py)),
        };
        if let Some(param) = takes {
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
    .await?;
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
pub async fn call_py(
    f: impl FnOnce(Python<'_>) -> PyResult<Py<PyAny>> + Send + 'static,
) -> PyResult<Py<PyAny>> {
    let locals: Option<TaskLocals> = Python::attach(|py| get_current_locals(py).ok());

    let returned = tokio::task::spawn_blocking(move || Python::attach(f))
        .await
        .map_err(|e| {
            crate::error::AiloyError::new_err(format!("the call did not finish: {e}"))
        })??;

    let awaited = Python::attach(|py| -> PyResult<_> {
        let returned = returned.bind(py);
        if !returned.hasattr("__await__")? {
            return Ok(None);
        }
        Ok(Some(into_future_with_locals(
            &event_loop(locals.as_ref())?,
            returned.clone(),
        )?))
    })?;
    match awaited {
        Some(fut) => fut.await,
        None => Ok(returned),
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

/// Registers [`PyToolVerdict`].
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyToolVerdict>()?;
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
