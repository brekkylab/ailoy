use std::sync::Arc;

use crate::{browser::BrowserSession, console::Sandbox, message::Message};

/// What an [`Agent`](super::Agent) carries from one turn to the next.
#[derive(Default)]
pub struct AgentState {
    pub history: Vec<Message>,

    /// The sandbox this agent's sandbox tools run in.
    ///
    /// With `None`, pure tools still run and sandbox tools fail with an error; nothing
    /// fills this in, since making a sandbox means choosing a virtx server.
    pub sandbox: Option<Sandbox>,

    /// Input tokens of the last model call, which a
    /// [`ContextManager`](super::ContextManager) checks against its limit as a turn begins.
    pub last_input_tokens: Option<u64>,

    /// The browser this agent drives; `None` means no browser tools.
    pub(crate) browser: Option<Arc<BrowserSession>>,
}

impl AgentState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_history(mut self, history: impl IntoIterator<Item = Message>) -> Self {
        self.history = history.into_iter().collect();
        self
    }

    /// Run sandbox tools in `sandbox`.
    pub fn with_sandbox(mut self, sandbox: Sandbox) -> Self {
        self.sandbox = Some(sandbox);
        self
    }

    pub(crate) fn with_browser(mut self, browser: Arc<BrowserSession>) -> Self {
        self.browser = Some(browser);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{Part, Role};

    #[test]
    fn new_and_default_start_empty_without_sandbox_or_tokens() {
        for state in [AgentState::new(), AgentState::default()] {
            assert!(state.history.is_empty());
            assert!(state.sandbox.is_none());
            assert!(state.last_input_tokens.is_none());
            assert!(state.browser.is_none());
        }
    }

    #[test]
    fn with_history_accepts_vec_and_array_and_preserves_order() {
        let from_vec = AgentState::new().with_history(vec![
            Message::new(Role::System).with_contents([Part::text("sys")]),
            Message::new(Role::User).with_contents([Part::text("first")]),
            Message::new(Role::Assistant).with_contents([Part::text("second")]),
        ]);
        assert_eq!(from_vec.history.len(), 3);
        assert_eq!(from_vec.history[0].role, Role::System);
        assert_eq!(from_vec.history[0].contents, vec![Part::text("sys")]);
        assert_eq!(from_vec.history[1].role, Role::User);
        assert_eq!(from_vec.history[1].contents, vec![Part::text("first")]);
        assert_eq!(from_vec.history[2].role, Role::Assistant);
        assert_eq!(from_vec.history[2].contents, vec![Part::text("second")]);

        let from_array = AgentState::new().with_history([
            Message::new(Role::User).with_contents([Part::text("one")]),
            Message::new(Role::Assistant).with_contents([Part::text("two")]),
        ]);
        assert_eq!(from_array.history.len(), 2);
        assert_eq!(from_array.history[0].role, Role::User);
        assert_eq!(from_array.history[0].contents, vec![Part::text("one")]);
        assert_eq!(from_array.history[1].role, Role::Assistant);
        assert_eq!(from_array.history[1].contents, vec![Part::text("two")]);
    }

    #[test]
    fn with_history_replaces_previous_history() {
        let state = AgentState::new()
            .with_history([
                Message::new(Role::User).with_contents([Part::text("old 1")]),
                Message::new(Role::Assistant).with_contents([Part::text("old 2")]),
            ])
            .with_history([Message::new(Role::User).with_contents([Part::text("new")])]);

        assert_eq!(state.history.len(), 1);
        assert_eq!(state.history[0].role, Role::User);
        assert_eq!(state.history[0].contents, vec![Part::text("new")]);

        let cleared = state.with_history(Vec::new());
        assert!(cleared.history.is_empty());
    }
}
