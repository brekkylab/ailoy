//! [`AskUser`]: `ask_user`, a question to the session's user, answered from outside the agent.

use ailoy_core::agent::OpenCall;
use futures::StreamExt as _;

use crate::{
    message::{FinishReason, Message, MessageOutput, Part, Role},
    tool::{ToolDesc, ToolDescBuilder, ToolFunc, ToolSet},
};

pub const ASK_USER: &str = "ask_user";

/// Whether a call to the tool `name` is answered from outside the agent, by a [`Role::Tool`]
/// message under its id, rather than run.
pub fn answered_from_outside(name: &str) -> bool {
    name == ASK_USER || super::answered_by_subagent(name)
}

/// Makes `ask_user`, which waits for the session's [`Answers`](crate::tool::Answers) to bring
/// its answer.
pub struct AskUser;

impl ToolSet for AskUser {
    fn descs(&self) -> Vec<ToolDesc> {
        vec![
            ToolDescBuilder::new(ASK_USER)
                .description(
                    "Ask the user a question, and wait for their answer, which is the result.",
                )
                .parameters(crate::to_value!({
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "What to ask."}
                    },
                    "required": ["question"]
                }))
                .build(),
        ]
    }

    fn make(&self, _name: &str) -> anyhow::Result<ToolFunc> {
        Ok(ToolFunc::new_with_session(|args, id, cx| {
            let call = OpenCall {
                id: id.clone(),
                name: ASK_USER.to_owned(),
                arguments: args,
            };
            futures::stream::once(async move {
                let message = match cx.answers.wait(call).await {
                    Some(answer) => Message::new(Role::Tool).with_contents(answer.contents),
                    None => Message::new(Role::Tool)
                        .with_contents([Part::text("error: the question went unanswered")]),
                };
                MessageOutput {
                    message: message.with_id(id),
                    finish_reason: FinishReason::Stop {},
                    usage: None,
                }
            })
            .boxed()
        }))
    }
}
