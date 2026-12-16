//! Where an agent keeps short notes on its user: a folder on the host the agent runs on.

use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The most characters the entries may hold unless [`Memory::with_limit`] says otherwise.
pub const DEFAULT_MEMORY_LIMIT: usize = 3_000;

/// A folder on the host the agent runs on whose `MEMORY.md` an agent keeps short notes on the
/// user in, with the `memory` tool, and that its system message shows. See
/// [`AgentSpec::memory`](super::AgentSpec::memory).
///
/// The notes are entries, paragraphs apart, each led by the host's date when it was last
/// written, as `[2026-11-17] Drinks tea`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Memory {
    /// The folder, relative to the current directory when the agent is built unless absolute.
    dir: PathBuf,

    /// How many characters the entries may hold, with the blank lines between them.
    #[serde(default = "default_limit")]
    limit: usize,
}

fn default_limit() -> usize {
    DEFAULT_MEMORY_LIMIT
}

impl Memory {
    /// The memory kept in the folder `dir`, holding at most 3,000 characters.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            limit: DEFAULT_MEMORY_LIMIT,
        }
    }

    /// How many characters the entries may hold, with the blank lines between them.
    pub fn with_limit(mut self, chars: usize) -> Self {
        self.limit = chars;
        self
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn limit(&self) -> usize {
        self.limit
    }
}

impl From<PathBuf> for Memory {
    fn from(dir: PathBuf) -> Self {
        Self::new(dir)
    }
}

impl From<&Path> for Memory {
    fn from(dir: &Path) -> Self {
        Self::new(dir)
    }
}

impl From<String> for Memory {
    fn from(dir: String) -> Self {
        Self::new(dir)
    }
}

impl From<&str> for Memory {
    fn from(dir: &str) -> Self {
        Self::new(dir)
    }
}
