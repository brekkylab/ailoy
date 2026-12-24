//! An agent on [`model`](crate::model): a spec's model is a desc built through
//! [`create_lang_model`](crate::model::create_lang_model), and each tool it names is made
//! through [`default_provider`].
//!
//! ```ignore
//! use ailoy_runner::agent::*;
//!
//! let spec = AgentSpec::new("anthropic/claude-sonnet-5-5")
//!     .instruction("Be brief.")
//!     .sandbox(virtx::SandboxCreateArgs::new("python:3.12-slim"));
//! let mut agent = AgentRuntime::try_with_state(spec, AgentState::new(), Some(sandbox)).await?;
//! let mut turn = agent.run(Message::new(Role::User).with_contents([Part::text("Hi")]));
//! while let Some(output) = turn.next().await { /* … */ }
//! ```

mod image;
mod memory;
mod provider;
mod rt;
mod skill;
mod state;
mod store;

use std::sync::{Arc, LazyLock, RwLock};

pub use ailoy_core::agent::{
    AgentListOutputItem, AgentPutArgs, AgentSpec, AgentState, AppSessionCreateArgs, Memory,
    Refusal, SandboxSpec, SessionCreateArgs, SessionListOutputItem, TruncationPolicy,
};
pub use provider::*;
pub use rt::*;
pub use store::*;

use crate::{
    model::{Backend, LoginOrKey},
    tool::{AskUser, Browser, Console, Subagents, Web},
};

/// A provider of the console, web and browser tools, running Claude and GPT through their CLI
/// when it is logged in, else their API when its key is set ([`LoginOrKey`]), Gemini through its
/// CLI and the other orgs through their API, and keeping its agents in memory: what [`default_provider`]
/// starts as, and what a server of its own starts from.
pub fn builtin_provider() -> AgentProvider {
    let mut provider = AgentProvider::new();
    provider.tools.set(Console);
    provider.tools.set(Web::default());
    provider.tools.set(Browser);
    provider.tools.set(AskUser);
    provider.tools.set(Subagents);
    provider.models.set("anthropic", LoginOrKey::new());
    provider.models.set("openai", LoginOrKey::new());
    for (org, backend) in [
        ("google", Backend::Cli),
        ("deepseek-ai", Backend::Api),
        ("moonshotai", Backend::Api),
        ("zai-org", Backend::Api),
        ("Qwen", Backend::Api),
        ("LGAI-EXAONE", Backend::Api),
    ] {
        provider.models.set(org, backend);
    }
    provider
}

/// The provider of this process, which an [`AgentRuntime`] makes the model and tools its spec
/// names through unless given another, and which a router may serve: the
/// [`builtin_provider`], as it is set from then on.
pub fn default_provider() -> &'static Arc<RwLock<AgentProvider>> {
    static PROVIDER: LazyLock<Arc<RwLock<AgentProvider>>> =
        LazyLock::new(|| Arc::new(RwLock::new(builtin_provider())));
    &PROVIDER
}

/// Make each sandbox of the [`default_provider`]'s agents with `client` from now on; with `None`,
/// make none, and an agent whose spec uses a sandbox is refused.
pub fn set_virtx(client: impl Into<Option<virtx::Client>>) {
    let provider = default_provider();
    let before = std::mem::replace(&mut provider.write().unwrap().virtx, client.into());
    // Let go of the one before off this thread: a last hold waits there for its session to end.
    std::thread::spawn(move || drop(before));
}
