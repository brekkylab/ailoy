//! A language model served by TrustedRouter, called through the Chat Completions API it
//! shares with OpenRouter. The requests and the stream are [`OpenRouterApiModel`]'s.

use anyhow::Context as _;
use futures::{future::BoxFuture, stream::BoxStream};

use super::openrouter_api::{OpenRouterApiModel, Router};
use crate::{
    message::{Message, MessageDeltaOutput, MessageOutput},
    model::{InferLangModel, LangModelOptions},
    tool::ToolDesc,
};

static TRUSTEDROUTER: Router = Router {
    name: "TrustedRouter",
    url: "https://api.trustedrouter.com/v1/chat/completions",
    title: Some("Ailoy"),
};

/// Runs a model through TrustedRouter.
#[derive(Clone)]
pub struct TrustedRouterApiModel(OpenRouterApiModel);

// Hand-written so the key stays out of logs.
impl std::fmt::Debug for TrustedRouterApiModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrustedRouterApiModel")
            .field("model", &self.0.model)
            .field("api_key", &"<redacted>")
            .finish()
    }
}

impl TrustedRouterApiModel {
    /// Runs `model`, a TrustedRouter model id (e.g. `"anthropic/claude-sonnet-5.5"`), with
    /// `api_key`.
    pub fn new(model: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self(OpenRouterApiModel::on(&TRUSTEDROUTER, model, api_key))
    }

    /// Runs `model` with the key read from `TRUSTEDROUTER_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> anyhow::Result<Self> {
        let api_key = std::env::var("TRUSTEDROUTER_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .context("TRUSTEDROUTER_API_KEY is not set")?;
        Ok(Self::new(model, api_key))
    }
}

impl InferLangModel for TrustedRouterApiModel {
    fn infer(
        &self,
        messages: &[Message],
        tools: &[ToolDesc],
        options: &LangModelOptions,
    ) -> BoxFuture<'static, anyhow::Result<MessageOutput>> {
        self.0.infer(messages, tools, options)
    }

    fn infer_stream(
        &self,
        messages: &[Message],
        tools: &[ToolDesc],
        options: &LangModelOptions,
    ) -> BoxStream<'static, anyhow::Result<MessageDeltaOutput>> {
        self.0.infer_stream(messages, tools, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_go_to_trustedrouter_with_its_key_and_the_app_name() {
        let model = TrustedRouterApiModel::new("anthropic/claude-sonnet-5.5", "tr-key");
        let request = model.0.request(&serde_json::json!({})).build().unwrap();
        assert_eq!(
            request.url().as_str(),
            "https://api.trustedrouter.com/v1/chat/completions"
        );
        assert_eq!(request.headers()["authorization"], "Bearer tr-key");
        assert_eq!(request.headers()["x-title"], "Ailoy");
        assert!(!format!("{model:?}").contains("tr-key"));

        let model = OpenRouterApiModel::new("anthropic/claude-sonnet-5.5", "or-key");
        let request = model.request(&serde_json::json!({})).build().unwrap();
        assert_eq!(
            request.url().as_str(),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        assert!(!request.headers().contains_key("x-title"));
    }
}
