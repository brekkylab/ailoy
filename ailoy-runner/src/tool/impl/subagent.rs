//! [`Subagents`]: `spawn_agent`, `send_message`, `interrupt_agent` and `kill_agent`, through
//! which a session spawns subagents, gives them work and stops them, by its [`SubagentHost`];
//! and [`to_parent`], `message_parent`, by which a subagent writes to its session.

use std::sync::Arc;

use futures::{StreamExt as _, future::BoxFuture};

use crate::{
    message::{FinishReason, Message, MessageOutput, Part, Role},
    tool::{ToolDesc, ToolDescBuilder, ToolFunc, ToolSet},
};

pub const SPAWN_AGENT: &str = "spawn_agent";
pub const SEND_MESSAGE: &str = "send_message";
pub const INTERRUPT_AGENT: &str = "interrupt_agent";
pub const KILL_AGENT: &str = "kill_agent";
pub const MESSAGE_PARENT: &str = "message_parent";

/// The tools [`Subagents`] makes.
pub fn subagent_tool_names() -> [&'static str; 4] {
    [SPAWN_AGENT, SEND_MESSAGE, INTERRUPT_AGENT, KILL_AGENT]
}

/// Whether a call to the tool `name`, of a session that spawns subagents, is answered by a
/// subagent: its result a detached one's at once, and its answer brought later.
pub fn answered_by_subagent(name: &str) -> bool {
    name == SPAWN_AGENT || name == SEND_MESSAGE
}

/// What runs the subagents of the session a tool is called in, each known by the name the
/// session gave it. An `Err` is what the call's result says went wrong.
pub trait SubagentHost: Send + Sync {
    /// Spawn the agent `agent` as the subagent `name`, and give it `message`, of the call
    /// `call`, whose answer its turn brings.
    fn spawn(
        &self,
        call: String,
        agent: String,
        name: String,
        message: String,
    ) -> BoxFuture<'_, Result<(), String>>;

    /// Give the subagent `to` `message`, of the call `call`: the turn it has running takes it,
    /// or it begins one on it.
    fn send(&self, call: String, to: String, message: String)
    -> BoxFuture<'_, Result<(), String>>;

    /// Stop the turn the subagent `name` has running, its conversation kept.
    fn interrupt(&self, name: String) -> BoxFuture<'_, Result<(), String>>;

    /// Keep the subagent `name`, which has no turn running, no longer.
    fn kill(&self, name: String) -> BoxFuture<'_, Result<(), String>>;
}

/// Makes the tools of [`subagent_tool_names`], each run by the session's [`SubagentHost`].
pub struct Subagents;

impl ToolSet for Subagents {
    fn descs(&self) -> Vec<ToolDesc> {
        let name = crate::to_value!({"type": "string", "description": "The subagent's name."});
        let message = crate::to_value!({
            "type": "string",
            "description": "What it is to do, with all it needs to know: it sees nothing of \
                            your conversation."
        });
        vec![
            ToolDescBuilder::new(SPAWN_AGENT)
                .description(
                    "Spawn a subagent, under a name of your choosing, and give it its first \
                     message. It works apart from you, and its answer comes later in a message \
                     of its own. It cannot ask the user.",
                )
                .parameters(crate::to_value!({
                    "type": "object",
                    "properties": {
                        "agent": {"type": "string", "description": "The agent to spawn."},
                        "name": name.clone(),
                        "message": message.clone()
                    },
                    "required": ["agent", "name", "message"]
                }))
                .build(),
            ToolDescBuilder::new(SEND_MESSAGE)
                .description(
                    "Send a subagent a message. One that is working takes it into its work; \
                     one that is idle starts on it, with what it did before. Its answer comes \
                     later in a message of its own.",
                )
                .parameters(crate::to_value!({
                    "type": "object",
                    "properties": {"to": name.clone(), "message": message},
                    "required": ["to", "message"]
                }))
                .build(),
            ToolDescBuilder::new(INTERRUPT_AGENT)
                .description(
                    "Stop what a working subagent is doing. It keeps its conversation, and \
                     send_message gives it work again.",
                )
                .parameters(crate::to_value!({
                    "type": "object",
                    "properties": {"name": name.clone()},
                    "required": ["name"]
                }))
                .build(),
            ToolDescBuilder::new(KILL_AGENT)
                .description(
                    "Remove an idle subagent, with its conversation. Its name can be used again.",
                )
                .parameters(crate::to_value!({
                    "type": "object",
                    "properties": {"name": name},
                    "required": ["name"]
                }))
                .build(),
        ]
    }

    fn make(&self, name: &str) -> anyhow::Result<ToolFunc> {
        let name = name.to_owned();
        Ok(ToolFunc::new_with_session(move |args, id, cx| {
            let name = name.clone();
            futures::stream::once(async move {
                let arg = |key: &str| {
                    args.pointer(&format!("/{key}"))?
                        .as_str()
                        .map(str::to_owned)
                };
                let host = cx.subagents.as_ref();
                let done = match (host, name.as_str()) {
                    (None, _) => Err("this session spawns no subagents".to_owned()),
                    (Some(host), SPAWN_AGENT) => match (arg("agent"), arg("name"), arg("message")) {
                        (Some(agent), Some(sub), Some(message)) => {
                            let spawned = host.spawn(id.clone(), agent, sub, message).await;
                            spawned.map(|()| None)
                        }
                        _ => Err("spawn_agent takes an `agent`, a `name` and a `message`".into()),
                    },
                    (Some(host), SEND_MESSAGE) => match (arg("to"), arg("message")) {
                        (Some(to), Some(message)) => {
                            host.send(id.clone(), to, message).await.map(|()| None)
                        }
                        _ => Err("send_message takes a `to` and a `message`".into()),
                    },
                    (Some(host), INTERRUPT_AGENT) => match arg("name") {
                        Some(sub) => (host.interrupt(sub.clone()).await)
                            .map(|()| Some(format!("interrupted {sub}"))),
                        None => Err("interrupt_agent takes a `name`".into()),
                    },
                    (Some(host), _) => match arg("name") {
                        Some(sub) => (host.kill(sub.clone()).await)
                            .map(|()| Some(format!("killed {sub}"))),
                        None => Err("kill_agent takes a `name`".into()),
                    },
                };
                let message = match done {
                    // Answered by the subagent, later.
                    Ok(None) => crate::agent::detached_result(id),
                    Ok(Some(text)) => Message::new(Role::Tool)
                        .with_contents([Part::text(text)])
                        .with_id(id),
                    Err(e) => Message::new(Role::Tool)
                        .with_contents([Part::text(format!("error: {e}"))])
                        .with_id(id),
                };
                MessageOutput {
                    message,
                    finish_reason: FinishReason::Stop {},
                    usage: None,
                }
            })
            .boxed()
        }))
    }
}

/// `message_parent`, by which a subagent writes to the session it is of: `write` takes each
/// message.
pub fn to_parent(
    write: Arc<dyn Fn(String) -> BoxFuture<'static, Result<(), String>> + Send + Sync>,
) -> (ToolDesc, ToolFunc) {
    let desc = ToolDescBuilder::new(MESSAGE_PARENT)
        .description(
            "Send the agent that gave you your work a message, before your answer: what it \
             should know now. Your answer goes to it on its own as you end.",
        )
        .parameters(crate::to_value!({
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"]
        }))
        .build();
    let func = ToolFunc::new(move |args, id| {
        let write = write.clone();
        futures::stream::once(async move {
            let message = args.pointer("/message").and_then(|m| m.as_str());
            let sent = match message {
                Some(message) => write(message.to_owned()).await.map(|()| "sent".to_owned()),
                None => Err("message_parent takes a `message`".to_owned()),
            };
            MessageOutput {
                message: Message::new(Role::Tool)
                    .with_contents([Part::text(sent.unwrap_or_else(|e| format!("error: {e}")))])
                    .with_id(id),
                finish_reason: FinishReason::Stop {},
                usage: None,
            }
        })
        .boxed()
    });
    (desc, func)
}
