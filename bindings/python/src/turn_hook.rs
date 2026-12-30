//! A Python callable bridged into Rust as a [`TurnHook`], and the verdict it returns.
//!
//! It is called with the turn's messages so far and the run's context, the same way a tool func is
//! (see [`crate::tool`]).

use std::{any::Any, sync::Arc};

use ailoy::{
    agent::{TurnHook, TurnVerdict},
    message::Message,
};
use futures::{FutureExt as _, future::BoxFuture};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::{
    convert::to_py,
    tool::{Context, call_py},
};

/// A turn hook's say over whether the turn goes on: [`proceed`](Self::proceed) asks the model again,
/// and [`end`](Self::end) does not. A turn hook returns one, or `None` to proceed.
#[pyclass(
    name = "TurnVerdict",
    module = "ailoy",
    frozen,
    eq,
    hash,
    from_py_object
)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PyTurnVerdict(TurnVerdict);

#[pymethods]
impl PyTurnVerdict {
    /// Ask the model again, with the tool results.
    #[staticmethod]
    fn proceed() -> Self {
        PyTurnVerdict(TurnVerdict::Proceed)
    }

    /// End the turn with the tool results, without a reply to them.
    #[staticmethod]
    fn end() -> Self {
        PyTurnVerdict(TurnVerdict::End)
    }

    /// Whether the turn ends.
    #[getter]
    fn ends(&self) -> bool {
        self.0 == TurnVerdict::End
    }

    fn __repr__(&self) -> &'static str {
        match self.0 {
            TurnVerdict::Proceed => "TurnVerdict.proceed()",
            TurnVerdict::End => "TurnVerdict.end()",
        }
    }
}

/// Registers [`PyTurnVerdict`].
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTurnVerdict>()?;
    Ok(())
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
    fn decide(
        &self,
        messages: &[Message],
        context: Option<&(dyn Any + Send + Sync)>,
    ) -> BoxFuture<'static, anyhow::Result<TurnVerdict>> {
        let cb = self.0.clone();
        let messages = messages.to_vec();
        let context = context
            .and_then(|c| c.downcast_ref::<Context>())
            .map(|c| Python::attach(|py| c.0.clone_ref(py)));
        async move { Ok(call_turn(cb, messages, context).await?) }.boxed()
    }
}

async fn call_turn(
    cb: Arc<Py<PyAny>>,
    messages: Vec<Message>,
    context: Option<Py<PyAny>>,
) -> PyResult<TurnVerdict> {
    let returned = call_py(move |py| {
        let context = context.unwrap_or_else(|| py.None());
        cb.call1(py, (to_py(py, &messages)?, context))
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
