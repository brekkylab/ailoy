//! What a host decides of each tool call an agent makes: whether it runs (a [`ToolPreHook`]), and
//! what its result says once it has (a [`ToolPostHook`]).
//!
//! An agent is given an ordered list of each, asked of every call, the sandbox tools' included. A
//! refused call still gets one result, the refusal, so the model can change course. A hook that
//! needs both phases implements both traits and is registered in both lists.

use futures::future::BoxFuture;

use super::{ToolEnv, func::tool_error};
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

    /// The result of this call when a [`ToolPostHook`] failed on the one it was handed: an error
    /// saying so, with nothing of that result or of why the hook failed, which may quote it.
    pub fn post_hook_failed(&self) -> Message {
        let reason = format!(
            "tool '{}' ran, but a hook failed on its result, which is withheld",
            self.name
        );
        tool_error(self.id.clone(), reason)
    }
}

/// Whether a call runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolVerdict {
    Allow,
    /// Not run; the model is told `reason`.
    Deny(String),
}

/// A host's say over whether an agent's tool call runs. Its hooks are asked in order before the
/// tool runs, and the first [`ToolVerdict::Deny`] stops the call. May wait, on an operator for one.
/// A hook that panics refuses the call.
pub trait ToolPreHook: Send + Sync {
    /// Whether `call` runs. `env` is what the call would run with, lent until this returns: what
    /// the future needs of it, such as the run's [`context`](ToolEnv::context), is cloned out first.
    fn before(&self, call: &ToolCall, env: ToolEnv<'_>) -> BoxFuture<'static, ToolVerdict>;
}

/// A host's say over what an agent's tool result says. Its hooks run in order, each on what the
/// last returned, for every call no [`ToolPreHook`] refused, one that failed included. May wait.
/// A hook that panics puts [`ToolCall::post_hook_failed`] in the result's place, so one that was to
/// hide something never lets it through; the hooks after it are given that error.
///
/// The first hook is given the tool's result whole: long text is cut and large images are scaled
/// down after the last one.
pub trait ToolPostHook: Send + Sync {
    /// The result `call` gives the model, from the one it was handed. It answers `call` whatever
    /// id and role the message has. `env` is what the call ran with, lent until this returns.
    fn after(
        &self,
        call: &ToolCall,
        result: Message,
        env: ToolEnv<'_>,
    ) -> BoxFuture<'static, Message>;
}
