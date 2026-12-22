//! What a host decides of each tool call an agent makes: whether it runs (a [`ToolPreHook`]), and
//! what its result says once it has (a [`ToolPostHook`]).
//!
//! An agent is given an ordered list of each. Before a call runs — the sandbox tools included — its
//! [`ToolPreHook`]s are asked in order; the first to deny stops it, and the denial is the call's
//! result, so the model gets one result per call as ever and can change course. The result of a
//! call that ran passes through each [`ToolPostHook`] in order before it reaches the history. A
//! hook that cares about only one phase implements only that trait; one that needs both, and to
//! share state across them, implements both and is registered in both lists.

use futures::future::BoxFuture;

use super::ToolEnv;
use crate::{datatype::Value, message::Message};

/// One tool call, as a [`ToolPreHook`] or [`ToolPostHook`] is asked of it.
///
/// [`Serialize`](serde::Serialize)s to `{ id, name, args }`, so a binding can hand it to a hook
/// written in its host language.
#[derive(Clone, Debug, serde::Serialize)]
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
pub enum ToolVerdict {
    Allow,
    /// Not run; the model is told `reason`.
    Deny(String),
}

/// A host's say over whether an agent's tool call runs. Its hooks run in order before the tool,
/// and the first [`ToolVerdict::Deny`] stops the call. May wait, on an operator for one.
pub trait ToolPreHook: Send + Sync {
    /// Whether `call` runs. `env` is what the call would run with — the same
    /// [`ToolEnv`] the tool gets — so the hook can read the run's
    /// [`context`](ToolEnv::context) and decide by it.
    fn before(&self, call: &ToolCall, env: ToolEnv<'_>) -> BoxFuture<'static, ToolVerdict>;
}

/// A host's say over what an agent's tool result says. Its hooks run in order on the result of a
/// call that ran, each rewriting it. Not asked of a call a [`ToolPreHook`] refused. May wait.
pub trait ToolPostHook: Send + Sync {
    /// The result `call` gives the model, from the one it was handed. `env` is the same
    /// [`ToolEnv`] the call ran with, so the hook can read the run's
    /// [`context`](ToolEnv::context) and rewrite by it.
    fn after(
        &self,
        call: &ToolCall,
        result: Message,
        env: ToolEnv<'_>,
    ) -> BoxFuture<'static, Message>;
}
