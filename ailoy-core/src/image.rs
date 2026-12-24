//! The images on a project's virtx, as data: each tag, the agents whose sandboxes are made of
//! it, and the jobs that pull and build them.

use serde::{Deserialize, Serialize};
pub use virtx_core::{ImageJob, ImageJobEnd, ImageJobEntry, ImageJobKind, ImagePruneOutput};

/// A tag on an image of the project's virtx: `GET /images/`'s item.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageListOutputItem {
    /// The tag, as `name:tag`.
    pub reference: String,

    /// The digest of the manifest it points at, as `algorithm:hex`.
    pub digest: String,

    /// The project's agents whose sandboxes are made of it, by name: those whose recipe it was
    /// built of.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub agents: Vec<String>,

    /// The image it was built on, in full, where its agents' recipe says: the base the recipe
    /// names, which virtx lists under this reference once pulled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
}

/// What `POST /images/jobs/pull/` takes: the image to pull from its registry, as it names it
/// (`python:3.12-slim`, `ghcr.io/owner/name:tag`), anonymously.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImagePullArgs {
    pub reference: String,
}

/// What `PUT /images/tags/{target}` takes: the image to point the tag at, as `name:tag` or
/// `name@algorithm:hex`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageTagPutArgs {
    pub source: String,
}

/// An entry of an image job's log, as `GET /images/jobs/{id}/events` sends it: its index, and
/// a line, or how the job ended, last.
pub type ImageJobLogEntry = virtx_core::LogEntry<ImageJobEntry>;
