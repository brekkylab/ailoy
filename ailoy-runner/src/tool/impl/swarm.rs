//! The tools a member of a swarm reaches what the swarm shares with: `messenger_post` and
//! `messenger_read`. Each is told the member that calls it by its [`ToolContext`](crate::tool::ToolContext),
//! so no argument says who writes or reads.

use ailoy_core::swarm::{MessengerPostArgs, MessengerReadArgs};
use futures::StreamExt as _;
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

/// The tools a member of a swarm gets without its spec naming them.
pub(crate) fn swarm_tool_names() -> Vec<&'static str> {
    vec!["messenger_post", "messenger_read"]
}

/// A tool that does `body` with its arguments as `A`, as the member of a swarm its session is:
/// an error result where the arguments are not an `A`, or the session is no member. It
/// answers once what it wrote and changed is kept.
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
        let settled = cx.swarm.as_ref().map(|member| member.swarm.settle());
        let message = __private::result_message(id, result);
        let settled = async move {
            if let Some(settled) = settled {
                settled.await;
            }
            message
        };
        (futures::stream::once(settled).flat_map(__private::message_to_stream)).boxed()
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures::StreamExt as _;

    use super::*;
    use crate::{swarm::tests::messenger, tool::ToolContext};

    /// What `tool` answers `args` with, called as the member `name`.
    async fn call(tool: &str, args: Value, cx: &ToolContext) -> Value {
        let tool = SwarmTools.make(tool).unwrap();
        let mut outputs = tool.call_in_session(args, "c1", cx).unwrap();
        let message = outputs.next().await.unwrap().message;
        match &message.contents[0] {
            crate::message::Part::Value { value } => value.clone(),
            part => Value::string(part.as_text().unwrap()),
        }
    }

    /// A member writes as itself and reads on from where it got; what it may not do is an
    /// error result.
    #[tokio::test]
    async fn test_a_member_writes_and_reads_as_itself() {
        let (messenger, notified) = messenger();
        let swarm: Arc<dyn crate::swarm::SwarmHandle> = Arc::new(messenger);
        let as_member = |name: &str| {
            ToolContext::new(format!("session-{name}")).in_swarm(SwarmMember {
                name: name.to_owned(),
                swarm: swarm.clone(),
            })
        };
        let (a, b) = (as_member("a"), as_member("b"));

        let args = crate::to_value!({"text": "@b found it", "tags": ["note"]});
        let posted = call("messenger_post", args, &a).await;
        assert_eq!(
            posted.pointer("/index").and_then(Value::as_unsigned),
            Some(1)
        );
        assert_eq!(notified.lock().unwrap()[0].0, "b");

        let read = call("messenger_read", crate::to_value!({}), &b).await;
        let from = read.pointer("/messages/0/from").and_then(Value::as_str);
        assert_eq!(from, Some("a"));
        assert_eq!(read.pointer("/more").and_then(Value::as_bool), Some(false));
        let again = call("messenger_read", crate::to_value!({}), &b).await;
        assert_eq!(
            again
                .pointer("/messages")
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(0)
        );

        for args in [
            crate::to_value!({"text": "x", "tags": ["guide"]}),
            crate::to_value!({"text": "x", "tags": ["urgent"]}),
            crate::to_value!({}),
        ] {
            let refused = call("messenger_post", args, &a).await;
            assert!(
                refused
                    .as_str()
                    .is_some_and(|text| text.starts_with("error: "))
            );
        }
        let alone = ToolContext::new("alone");
        let refused = call("messenger_post", crate::to_value!({"text": "x"}), &alone).await;
        assert_eq!(
            refused.as_str(),
            Some("error: this session is no member of a swarm")
        );
    }
}
