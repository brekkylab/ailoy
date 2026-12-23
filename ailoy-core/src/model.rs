use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::datatype::Value;

/// How much a model thinks before it answers. As a string, its name in a spec.
#[derive(
    Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema, strum::AsRefStr, strum::Display,
)]
#[serde(rename_all = "lowercase")]
#[strum(serialize_all = "lowercase")]
#[non_exhaustive]
pub enum ThinkingEffort {
    Low,
    Medium,
    High,
    /// One this version does not know, as a server answered it. A server refuses a spec with
    /// one.
    #[serde(untagged)]
    #[strum(transparent)]
    Other(String),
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

/// The header a run carries as `true` to cancel the turn its session has running and begin
/// one in its place.
pub const INTERRUPT_HEADER: &str = "ailoy-interrupt";

/// The header a message sent to a session carries its request id in, which the turn that
/// takes it names in the session's events: the server makes one where none is sent.
pub const REQUEST_HEADER: &str = "ailoy-request";

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn test_an_effort_this_version_does_not_know_is_kept_as_it_was_sent() {
        let effort: ThinkingEffort = serde_json::from_value(json!("ultra")).unwrap();
        assert_eq!(effort, ThinkingEffort::Other("ultra".into()));
        assert_eq!(effort.as_ref(), "ultra");
        assert_eq!(effort.to_string(), "ultra");
        assert_eq!(serde_json::to_value(&effort).unwrap(), "ultra");

        let known: ThinkingEffort = serde_json::from_value(json!("high")).unwrap();
        assert_eq!(known, ThinkingEffort::High);
        assert_eq!(known.as_ref(), "high");
        assert_eq!(known.to_string(), "high");
        assert!(serde_json::from_value::<ThinkingEffort>(json!(3)).is_err());
    }
}
