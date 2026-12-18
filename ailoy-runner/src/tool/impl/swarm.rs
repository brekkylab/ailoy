//! The tools a member of a swarm reaches what the swarm shares with: `messenger_post` and
//! `messenger_read`. Each is told the member that calls it by its [`ToolContext`](crate::tool::ToolContext),
//! so no argument says who writes or reads.

use ailoy_core::swarm::{MessengerPostArgs, MessengerReadArgs};
use serde::{Serialize, de::DeserializeOwned};

use crate::{
    datatype::Value,
    swarm::{Author, SwarmMember},
    tool::{__private, ToolDesc, ToolDescBuilder, ToolFunc, ToolSet},
};

/// `messenger_post` and `messenger_read`, for a session that is a member of a swarm.
pub struct SwarmTools;

impl ToolSet for SwarmTools {
    fn descs(&self) -> Vec<ToolDesc> {
        vec![messenger_post_desc(), messenger_read_desc()]
    }

    fn make(&self, name: &str) -> anyhow::Result<ToolFunc> {
        Ok(match name {
            "messenger_post" => member_tool(|args: MessengerPostArgs, member| {
                let author = Author::Member(&member.name);
                let messenger = member.swarm.messenger();
                let message = messenger.post(author, args.tags, &args.text)?;
                Ok(crate::to_value!({"index": message.index}))
            }),
            "messenger_read" => member_tool(|args: MessengerReadArgs, member| {
                let read = member.swarm.messenger().read(Some(&member.name), &args);
                Ok(value_of(&read))
            }),
            _ => anyhow::bail!("'{name}' is no swarm tool"),
        })
    }
}

/// A tool that does `body` with its arguments as `A`, as the member of a swarm its session is:
/// an error result where the arguments are not an `A`, or the session is no member.
fn member_tool<A: DeserializeOwned>(
    body: impl Fn(A, &SwarmMember) -> Result<Value, String> + Send + Sync + 'static,
) -> ToolFunc {
    ToolFunc::new_with_session(move |args, id, cx| {
        let result = match &cx.swarm {
            Some(member) => serde_json::from_value(args.into())
                .map_err(|e| format!("the arguments: {e}"))
                .and_then(|args| body(args, member)),
            None => Err("this session is no member of a swarm".to_owned()),
        };
        __private::message_to_stream(__private::result_message(id, result))
    })
}

fn value_of(output: &impl Serialize) -> Value {
    serde_json::to_value(output).unwrap_or_default().into()
}

fn messenger_post_desc() -> ToolDesc {
    ToolDescBuilder::new("messenger_post")
        .description(
            "Write a message to the swarm's messenger, which every member and the app can \
             read. Answers its index. A message wakes only the members its text names: \
             write @name for each member who has to act on it, or @all for every member.",
        )
        .parameters(crate::to_value!({
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The message, as plain text. Name a message as #17 and a task as T3."
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["note", "result"]},
                    "description": "\"note\": what you found, or an approach that failed and why. \"result\": the overall result, once every task has ended."
                }
            },
            "required": ["text"]
        }))
        .build()
}

fn messenger_read_desc() -> ToolDesc {
    ToolDescBuilder::new("messenger_read")
        .description(
            "Read messages of the swarm's messenger, in the order written. With no `after`, \
             answers the messages you have not read yet and remembers how far you got. \
             `more` says whether messages are left after these.",
        )
        .parameters(crate::to_value!({
            "type": "object",
            "properties": {
                "after": {
                    "type": "integer",
                    "description": "Read from the message after this index instead, without moving how far you got."
                },
                "limit": {
                    "type": "integer",
                    "description": "How many messages at most. Default: 50."
                },
                "tag": {
                    "type": "string",
                    "enum": ["guide", "note", "result", "task"],
                    "description": "Only the messages with this tag, without moving how far you got."
                }
            }
        }))
        .build()
}
