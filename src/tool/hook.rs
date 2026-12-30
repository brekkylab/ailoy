//! What a host decides as an agent calls tools: whether a call runs (a [`ToolPreHook`]), what its
//! result says once it has (a [`ToolPostHook`]), and whether the turn goes on once every call of the
//! model's reply has its result (a [`TurnHook`]).
//!
//! An agent is given an ordered list of each. The first two are asked of every call, the sandbox
//! tools' included. A refused call still gets one result, the refusal, so the model can change
//! course. A hook that needs several of these implements each trait and is registered in each list.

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
            "a hook failed on the result of '{}', which is withheld",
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

/// One call of the model's reply and the result it got, as a [`TurnHook`] is asked of them.
///
/// [`Serialize`](serde::Serialize)s to `{ call, result }`, as [`ToolCall`] does and for the same
/// reason.
#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct CallResult {
    pub call: ToolCall,
    /// The result as the history has it: past every hook, cut to the size limit.
    pub result: Message,
}

impl CallResult {
    pub fn new(call: ToolCall, result: Message) -> Self {
        Self { call, result }
    }
}

/// Whether a turn goes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnVerdict {
    /// The model is asked again, with the results.
    Proceed,
    /// The model is not asked again: the turn ends with the results, without a reply to them.
    End,
}

/// A host's say over whether an agent's turn goes on. Asked each time the model's reply called
/// tools, once every call has its result, so any number of times in a turn; not asked of a reply
/// that calls none, which ends the turn by itself. Its hooks are asked in order, and the first
/// [`TurnVerdict::End`] ends the turn. May wait.
///
/// A hook that fails or panics ends the turn with an error, since it may be the one that was to end
/// it. Either way the results stay in the history, and the next turn continues from them.
pub trait TurnHook: Send + Sync {
    /// Whether the turn goes on from `results`, which are in the order the model made the calls.
    /// `env` is lent until this returns.
    fn after_calls(
        &self,
        results: &[CallResult],
        env: ToolEnv<'_>,
    ) -> BoxFuture<'static, anyhow::Result<TurnVerdict>>;
}
