use std::fmt;

/// Why a project did not do what was asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// No agent is kept under this name.
    NoAgent(String),
    /// The agent has no session of this id.
    NoSession(String),
    /// A spec names this tool, and nothing provides it.
    NoTool(String),
    /// A spec names a model of this org, and nothing makes its models.
    NoModel(String),
    /// A spec's model, of this org, is to be called with the client's key, and its models are
    /// made with none.
    NoClientKey(String),
    /// The spec's sandbox mounts a volume named by its user, and the session has none.
    NoUser,
    /// No swarm is kept under this id.
    NoSwarm(String),
    /// No swarm's spec is kept under this name.
    NoSwarmSpec(String),
    /// The session of this id is a swarm's member, which is reached through its messenger.
    SwarmMember(String),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::NoAgent(name) => write!(f, "there is no agent '{name}'"),
            Refusal::NoSession(id) => write!(f, "the agent has no session '{id}'"),
            Refusal::NoTool(name) => write!(f, "nothing provides the tool '{name}'"),
            Refusal::NoModel(org) => write!(f, "nothing makes the models of '{org}'"),
            Refusal::NoClientKey(org) => {
                write!(f, "the models of '{org}' are not made with a client's key")
            }
            Refusal::NoSwarm(id) => write!(f, "there is no swarm '{id}'"),
            Refusal::NoSwarmSpec(name) => write!(f, "there is no swarm spec '{name}'"),
            Refusal::SwarmMember(id) => write!(
                f,
                "the session '{id}' is a swarm's member: write to the swarm's messenger"
            ),
            Refusal::NoUser => write!(
                f,
                "the spec's sandbox mounts a volume of its user, and the session has none"
            ),
        }
    }
}

impl std::error::Error for Refusal {}

/// The header a request names its project in.
pub const PROJECT_HEADER: &str = "ailoy-project";

/// The project a request that names none is of.
pub const DEFAULT_PROJECT: &str = "default";
