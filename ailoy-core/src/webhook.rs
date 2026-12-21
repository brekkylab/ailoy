//! A project's webhooks, as data: where it is told of what happens with no one connected.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The header a webhook's request carries its signature in, `t=<seconds>,v1=<hex>`: the
/// HMAC-SHA256, keyed with the webhook's secret, of `<seconds>.<body>`, `<seconds>` being when
/// it was sent, in seconds since the Unix epoch.
pub const SIGNATURE_HEADER: &str = "ailoy-signature";

/// What a session's turn that ended is told as.
pub const TURN_ENDED: &str = "session.turn_ended";

/// What a session's turn that stopped short is told as.
pub const TURN_FAILED: &str = "session.turn_failed";

/// What a session's call that begins waiting for an answer from outside is told as.
pub const CALL_WAITING: &str = "session.waiting";

/// What the completion message of a session's detached call, queued, is told as.
pub const CALL_COMPLETED: &str = "session.completed_call";

/// What keeping a webhook takes: `PUT /webhooks/{name}`'s body.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WebhookPutArgs {
    /// Where each event is sent, as a `POST` of its JSON: an `https` URL at a public address.
    pub url: String,

    /// The types of the events to send: every one, with none given.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<String>,

    /// What each request is signed with, in [`SIGNATURE_HEADER`]. It is in no answer.
    pub secret: String,
}

impl WebhookPutArgs {
    /// Every event sent to `url`, signed with `secret`.
    pub fn new(url: impl Into<String>, secret: impl Into<String>) -> Self {
        WebhookPutArgs {
            url: url.into(),
            events: Vec::new(),
            secret: secret.into(),
        }
    }

    /// Only the events of the types `events`.
    pub fn events(mut self, events: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.events = events.into_iter().map(Into::into).collect();
        self
    }
}

/// A webhook a project keeps, as the server answers it: without its secret.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WebhookListOutputItem {
    pub name: String,

    pub url: String,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<String>,
}
