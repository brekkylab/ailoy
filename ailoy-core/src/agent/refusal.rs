use std::fmt;

/// Why a project did not do what was asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// No agent is kept under this name.
    NoAgent(String),
    /// The agent of this name keeps no version of this number.
    NoAgentVersion(String, u64),
    /// The agent has no session of this id.
    NoSession(String),
    /// The session of this id has a turn running, which the change would cut into.
    Running(String),
    /// No call of this id in the session waits for an answer from outside.
    NoOpenCall(String),
    /// A spec names this tool, and nothing provides it.
    NoTool(String),
    /// A spec names a model of this org, and nothing makes its models.
    NoModel(String),
    /// A spec's model, of this org, is to be called with the client's key, and its models are
    /// made with none.
    NoClientKey(String),
    /// The spec's sandbox mounts a volume named by its user, and the session has none.
    NoUser,
    /// The session of this id drives its sandbox's browser, not its user's.
    NoUserBrowser(String),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::NoAgent(name) => write!(f, "there is no agent '{name}'"),
            Refusal::NoAgentVersion(name, version) => {
                write!(f, "the agent '{name}' has no version {version}")
            }
            Refusal::NoSession(id) => write!(f, "the agent has no session '{id}'"),
            Refusal::Running(id) => write!(f, "the session '{id}' has a turn running"),
            Refusal::NoOpenCall(id) => write!(f, "no call '{id}' waits for an answer"),
            Refusal::NoTool(name) => write!(f, "nothing provides the tool '{name}'"),
            Refusal::NoModel(org) => write!(f, "nothing makes the models of '{org}'"),
            Refusal::NoClientKey(org) => {
                write!(f, "the models of '{org}' are not made with a client's key")
            }
            Refusal::NoUser => write!(
                f,
                "the spec's sandbox mounts a volume of its user, and the session has none"
            ),
            Refusal::NoUserBrowser(id) => {
                write!(
                    f,
                    "the session '{id}' drives its sandbox's browser, not its user's"
                )
            }
        }
    }
}

impl std::error::Error for Refusal {}

/// The header a request names its project in.
pub const PROJECT_HEADER: &str = "ailoy-project";

/// The project a request that names none is of.
pub const DEFAULT_PROJECT: &str = "default";
