//! What the members of a swarm share: its [`Messenger`], which its members reach through the
//! tools of [`SwarmTools`](crate::tool::SwarmTools).

mod messenger;

#[cfg(test)]
pub(crate) use messenger::tests;

pub use ailoy_core::swarm::*;
pub use messenger::{ALL, APP, Author, Messenger, is_name_char};

/// What a tool reaches of the swarm its session is a member of.
pub trait SwarmHandle: Send + Sync {
    fn messenger(&self) -> &Messenger;
}

impl SwarmHandle for Messenger {
    fn messenger(&self) -> &Messenger {
        self
    }
}

/// A session as a member of a swarm: what its tools are told of it.
#[derive(Clone)]
pub struct SwarmMember {
    /// The name the member writes and is named by.
    pub name: String,
    /// Whether it reviews the work of the others, and takes no task.
    pub reviewer: bool,
    pub swarm: std::sync::Arc<dyn SwarmHandle>,
}

impl std::fmt::Debug for SwarmMember {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwarmMember")
            .field("name", &self.name)
            .field("reviewer", &self.reviewer)
            .finish_non_exhaustive()
    }
}
