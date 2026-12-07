use ailoy_core::{
    agent::{AgentPutArgs, Refusal},
    model::ModelKeyProvider,
};

use crate::{model::LangModelProvider, tool::ToolProvider};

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
