//! What a host decides of an agent's turn: whether it goes on once every call of the model's reply
//! has its result. What it decides of each call is in [`tool`](crate::tool): whether it runs, and
//! what its result says.

use std::any::Any;

use futures::future::BoxFuture;

use crate::message::Message;

/// Whether a turn goes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TurnVerdict {
    /// The model is asked again, with the tool results.
    Proceed,
    /// The model is not asked again: the turn ends with the tool results, without a reply to them.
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
    /// Whether the turn goes on. `messages` are the turn's so far, as the history has them: its
    /// query first, and last the results of the calls just made, in the order they finished.
    ///
    /// `context` is what the run was given
    /// ([`Agent::run_with_ctx`](super::Agent::run_with_ctx)), if anything. Both are lent until this
    /// returns: what the future needs of them is cloned out first.
    fn decide(
        &self,
        messages: &[Message],
        context: Option<&(dyn Any + Send + Sync)>,
    ) -> BoxFuture<'static, anyhow::Result<TurnVerdict>>;
}
