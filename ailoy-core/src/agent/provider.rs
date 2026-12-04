use std::fmt;

use crate::{
    agent::AgentPutArgs,
    model::{LangModelProvider, ModelKeyProvider},
    tool::ToolProvider,
};

/// Why an [`AgentProvider`] did not do what was asked.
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
    /// The session has a turn running.
    Busy(String),
    /// A spec's model, of this org, is to be called with the client's key, and its models are
    /// made with none.
    NoClientKey(String),
    /// The spec's sandbox mounts a volume named by its user, and the session has none.
    NoUser,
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
            Refusal::Busy(id) => write!(f, "the session '{id}' has a turn running"),
            Refusal::NoUser => write!(
                f,
                "the spec's sandbox mounts a volume of its user, and the session has none"
            ),
        }
    }
}

impl std::error::Error for Refusal {}

/// The header a request names its project in: each project on a server has an
/// [`AgentProvider`] of its own.
pub const PROJECT_HEADER: &str = "ailoy-project";

/// The project a request that names none is of.
pub const DEFAULT_PROJECT: &str = "default";

/// What an agent runs with where it runs, one project's on a server: the providers of the models
/// and tools a spec names, and the virtx server the sandbox it names is made on.
#[derive(Default)]
pub struct AgentProvider {
    pub tools: ToolProvider,
    pub models: LangModelProvider,
    /// A client of the virtx server that makes the sandboxes of the sessions, and their
    /// volumes.
    pub virtx: Option<virtx::Client>,
}

impl AgentProvider {
    pub fn new() -> Self {
        Self::default()
    }

    /// Refused when the agent `args` describes names a model or a tool nothing here provides,
    /// or its model is to be called with the client's key and is made with none.
    pub fn check_agent(&self, args: &AgentPutArgs) -> Result<(), Refusal> {
        let spec = &args.spec;
        let org = (spec.model.split_once('/')).map_or(&*spec.model, |(org, _)| org);
        let Some(set) = self.models.get(&spec.model) else {
            return Err(Refusal::NoModel(org.to_owned()));
        };
        if args.model_key_provider == ModelKeyProvider::Client && !set.takes_key(org) {
            return Err(Refusal::NoClientKey(org.to_owned()));
        }
        if let Some(tool) = spec.tools.iter().find(|t| !self.tools.contains(t)) {
            return Err(Refusal::NoTool(tool.clone()));
        }
        Ok(())
    }
}
