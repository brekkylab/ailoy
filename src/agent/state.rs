use std::sync::Arc;

use super::ToolHook;
use crate::{
    browser::BrowserSession,
    console::Sandbox,
    message::Message,
    tool::{ToolDesc, ToolFunc},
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

    /// What every tool call is put to before it runs, and its result after.
    pub(crate) hook: Option<Arc<dyn ToolHook>>,

    /// Tools of this agent alone, bound as they are rather than resolved by name; taken into
    /// the agent as it is built.
    pub(crate) bound_tools: Vec<(ToolDesc, ToolFunc)>,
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

    /// Put every tool call to `hook` before it runs, and its result through it after.
    pub fn with_tool_hook(mut self, hook: Arc<dyn ToolHook>) -> Self {
        self.hook = Some(hook);
        self
    }

    /// Give this agent the tool `desc` runs as `func`, whatever the tool registry has under its
    /// name: a tool bound to what this agent alone works on. One of a name already given
    /// replaces it.
    pub fn with_tool(mut self, desc: ToolDesc, func: ToolFunc) -> Self {
        self.bound_tools.retain(|(d, _)| d.name != desc.name);
        self.bound_tools.push((desc, func));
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
