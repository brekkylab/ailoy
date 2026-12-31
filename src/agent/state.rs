use std::sync::Arc;

use super::hook::TurnHook;
use crate::{
    browser::BrowserSession,
    console::Sandbox,
    message::Message,
    tool::{ToolPostHook, ToolPreHook},
};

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

    /// The hooks of the agent made with this state, which takes them out of it.
    pub(crate) tool_pre_hooks: Vec<Arc<dyn ToolPreHook>>,

    pub(crate) tool_post_hooks: Vec<Arc<dyn ToolPostHook>>,

    pub(crate) turn_hooks: Vec<Arc<dyn TurnHook>>,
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

    /// Ask `hook` whether each tool call runs, after the hooks already added.
    ///
    /// The agent made with this state keeps its hooks for good: replacing
    /// [`Agent::state`](super::Agent::state) leaves them in place and adds none.
    pub fn with_tool_pre_hook(mut self, hook: Arc<dyn ToolPreHook>) -> Self {
        self.tool_pre_hooks.push(hook);
        self
    }

    /// Pass each tool result through `hook`, after the hooks already added. The agent keeps it as
    /// it does a [pre-hook](Self::with_tool_pre_hook).
    pub fn with_tool_post_hook(mut self, hook: Arc<dyn ToolPostHook>) -> Self {
        self.tool_post_hooks.push(hook);
        self
    }

    /// Ask `hook` whether the turn goes on each time every call of the model's reply has its result,
    /// after the hooks already added. The agent keeps it as it does a
    /// [pre-hook](Self::with_tool_pre_hook).
    pub fn with_turn_hook(mut self, hook: Arc<dyn TurnHook>) -> Self {
        self.turn_hooks.push(hook);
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

    /// Each message of `state`'s history as its role and contents.
    fn turns(state: &AgentState) -> Vec<(Role, Vec<Part>)> {
        state
            .history
            .iter()
            .map(|m| (m.role.clone(), m.contents.clone()))
            .collect()
    }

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
        assert_eq!(
            turns(&from_vec),
            [
                (Role::System, vec![Part::text("sys")]),
                (Role::User, vec![Part::text("first")]),
                (Role::Assistant, vec![Part::text("second")]),
            ]
        );

        let from_array = AgentState::new().with_history([
            Message::new(Role::User).with_contents([Part::text("one")]),
            Message::new(Role::Assistant).with_contents([Part::text("two")]),
        ]);
        assert_eq!(
            turns(&from_array),
            [
                (Role::User, vec![Part::text("one")]),
                (Role::Assistant, vec![Part::text("two")]),
            ]
        );
    }

    #[test]
    fn with_history_replaces_previous_history() {
        let state = AgentState::new()
            .with_history([
                Message::new(Role::User).with_contents([Part::text("old 1")]),
                Message::new(Role::Assistant).with_contents([Part::text("old 2")]),
            ])
            .with_history([Message::new(Role::User).with_contents([Part::text("new")])]);

        assert_eq!(turns(&state), [(Role::User, vec![Part::text("new")])]);

        let cleared = state.with_history(Vec::new());
        assert!(cleared.history.is_empty());
    }
}
