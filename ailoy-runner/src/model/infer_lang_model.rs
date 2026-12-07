pub use ailoy_core::model::{LangModelOptions, ThinkingEffort};
use futures::{
    StreamExt as _, TryFutureExt as _,
    future::BoxFuture,
    stream::{self, BoxStream},
};

use crate::{
    message::{Message, MessageDeltaOutput, MessageOutput},
    tool::ToolDesc,
};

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

/// A request the model's API refused as sent: a 4xx saying the request itself is wrong,
/// not that the server is busy or the caller unknown. Sending it again as is gains nothing;
/// what is in it has to change.
#[derive(Clone, Debug)]
pub struct RequestRefused {
    pub status: u16,
    pub message: String,
}

impl std::fmt::Display for RequestRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RequestRefused {}

/// The error for a request the API answered with `status`: a [`RequestRefused`] when the
/// status says the request itself was wrong, else a plain error with the same message.
pub(crate) fn api_error(status: u16, message: String) -> anyhow::Error {
    if matches!(status, 400 | 413 | 422) {
        RequestRefused { status, message }.into()
    } else {
        anyhow::anyhow!(message)
    }
}
