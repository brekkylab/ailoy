mod provider;

use futures::{
    StreamExt as _, TryFutureExt as _,
    future::BoxFuture,
    stream::{self, BoxStream},
};
pub use provider::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    datatype::Value,
    message::{Message, MessageDeltaOutput, MessageOutput},
    tool::ToolDesc,
};

/// How much a model thinks before it answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingEffort {
    Low,
    Medium,
    High,
}

/// Settings every model can apply, whichever way it is run.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct LangModelOptions {
    /// How much the model thinks; `None` keeps the model's or backend's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_effort: Option<ThinkingEffort>,

    /// JSON schema the output must match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_schema: Option<Value>,
}

/// Which end provides the key an agent's model is called with. The model is called where the
/// agent runs either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ModelKeyProvider {
    /// The agent's project, with the key it keeps for the model's org
    /// ([`ModelKeyPutArgs`]); in a program running agents for itself, its environment's.
    #[default]
    #[serde(alias = "server")]
    Project,
    /// The client, which sends its key with each run, in [`MODEL_KEY_HEADER`].
    Client,
}

/// An org whose models a server makes, as `GET /models` answers it: a spec names one of its
/// models as `<org>/<name>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ModelListOutputItem {
    pub org: String,

    /// How its models are run: `"cli"`, `"api"`, `"bedrock"`, `"openrouter"`,
    /// `"self-hosted"` or `"custom"`.
    pub backend: String,

    /// Whether its models are called with a key given them: the client's, for an agent put with
    /// [`ModelKeyProvider::Client`], or the project's own ([`ModelKeyPutArgs`]).
    pub takes_key: bool,

    /// Whether the project has a key of its own for its models.
    #[serde(default)]
    pub key_set: bool,
}

/// What `PUT /models/{org}/key` takes: the key a project's models of the org are called with.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ModelKeyPutArgs {
    pub key: String,
}

/// The header a client sends its key for an agent's model in, with each run of an agent put
/// with [`ModelKeyProvider::Client`]: given to the model alone, and kept nowhere. A client
/// sends it with every request by the headers it is connected with.
pub const MODEL_KEY_HEADER: &str = "ailoy-model-key";

/// A language model that can be run on a conversation.
pub trait InferLangModel: Send + Sync {
    /// Run the model to completion and return the whole output.
    fn infer(
        &self,
        messages: &[Message],
        tools: &[ToolDesc],
        options: &LangModelOptions,
    ) -> BoxFuture<'static, anyhow::Result<MessageOutput>>;

    /// Yield deltas as the model generates them, or one complete delta from [`Self::infer`] by default.
    fn infer_stream(
        &self,
        messages: &[Message],
        tools: &[ToolDesc],
        options: &LangModelOptions,
    ) -> BoxStream<'static, anyhow::Result<MessageDeltaOutput>> {
        stream_infer_output(self.infer(messages, tools, options))
    }
}

/// [`InferLangModel::infer_stream`]'s default: `output` as a stream of one item, the whole reply
/// as one delta or the error. An override that streams only some of the time can return it.
pub fn stream_infer_output(
    output: BoxFuture<'static, anyhow::Result<MessageOutput>>,
) -> BoxStream<'static, anyhow::Result<MessageDeltaOutput>> {
    stream::once(output.map_ok(MessageDeltaOutput::from)).boxed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{Delta as _, FinishReason, Part, Role, TokenUsage};

    struct InferOnly;

    impl InferLangModel for InferOnly {
        fn infer(
            &self,
            messages: &[Message],
            _: &[ToolDesc],
            _: &LangModelOptions,
        ) -> BoxFuture<'static, anyhow::Result<MessageOutput>> {
            let message = messages.first().cloned();
            Box::pin(async move {
                Ok(MessageOutput {
                    message: message.ok_or_else(|| anyhow::anyhow!("empty input"))?,
                    finish_reason: FinishReason::Stop {},
                    usage: Some(TokenUsage {
                        output_tokens: 3,
                        ..Default::default()
                    }),
                })
            })
        }
    }

    #[tokio::test]
    async fn infer_only_model_streams_one_result() {
        let options = LangModelOptions::default();
        let answer = Message::new(Role::Assistant).with_contents([Part::text("hello")]);
        let mut stream = InferOnly.infer_stream(&[answer], &[], &options);
        let delta = stream.next().await.unwrap().unwrap();
        assert_eq!(delta.finish_reason, Some(FinishReason::Stop {}));
        assert_eq!(delta.usage.unwrap().output_tokens, 3);
        let message = delta.delta.finish().unwrap();
        assert_eq!(message.role, Role::Assistant);
        assert_eq!(message.contents[0].as_text(), Some("hello"));
        assert!(stream.next().await.is_none());

        let mut stream = InferOnly.infer_stream(&[], &[], &options);
        assert_eq!(
            stream.next().await.unwrap().unwrap_err().to_string(),
            "empty input"
        );
        assert!(stream.next().await.is_none());
    }
}
