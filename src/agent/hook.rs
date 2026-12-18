//! What a host decides of each tool call an agent makes: whether it runs, and what its result
//! says once it has.
//!
//! An agent given a [`ToolHook`] puts every tool call to [`ToolHook::before`] before it runs,
//! the sandbox tools included, and every result through [`ToolHook::after`] before it reaches the
//! history. A call the hook refuses is not run: its result is the refusal, so the model gets one
//! result per call as ever and can change course.

use futures::future::BoxFuture;

use crate::{datatype::Value, message::Message};

/// One tool call, as a [`ToolHook`] is asked of it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ToolCall {
    /// The call's id, which its result carries.
    pub id: String,
    /// The tool's name.
    pub name: String,
    /// The arguments the model gave.
    pub args: Value,
}

impl ToolCall {
    pub fn new(id: impl Into<String>, name: impl Into<String>, args: Value) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            args,
        }
    }
}

/// Whether a call runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Allow,
    /// Not run; the model is told `reason`.
    Deny(String),
}

/// A host's say over an agent's tool calls. Both methods may wait, on an operator for one.
pub trait ToolHook: Send + Sync {
    /// Whether `call` runs. Allows everything unless overridden.
    fn before(&self, call: &ToolCall) -> BoxFuture<'static, Verdict> {
        let _ = call;
        Box::pin(async { Verdict::Allow })
    }

    /// The result `call` gives the model, from the one its tool gave: `result` unchanged
    /// unless overridden. Not asked of a call [`before`](Self::before) refused.
    fn after(&self, call: &ToolCall, result: Message) -> BoxFuture<'static, Message> {
        let _ = call;
        Box::pin(async move { result })
    }
}
