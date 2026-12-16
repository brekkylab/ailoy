//! Ailoy is an open-source, model-agnostic agent SDK with the sandbox built in. Name a model
//! (Claude, GPT, Gemini, DeepSeek, Kimi, GLM, Qwen, EXAONE, or one on your own server), give the
//! agent tools, and Ailoy runs the agent loop. Give it a
//! [virtx](https://docs.rs/virtx/latest/virtx/) sandbox and its shell and file tools run in a Linux
//! microVM of its own, which on your own machine can use the host GPU through Vulkan. The same SDK
//! is on PyPI as `ailoy-py` and on npm as `@brekkylab/ailoy`.
//!
//! Start with [`Agent::from_spec`]. See the
//! [Rust quickstart in the README](https://github.com/brekkylab/ailoy#quickstart),
//! [how an agent works](https://ailoy.co/docs/concepts/) and the [guides](https://ailoy.co/docs/).
//!
//! An [`Agent`] is reached over HTTP, from a server in this process that serves the
//! [`default_provider`](agent::default_provider): its model and tools are made there, its
//! sandbox is made there on the provider's `virtx`, and its turns run there. What is set on that
//! provider, a tool of this process, a model of its own or the virtx client, is what the agent
//! gets. The data an agent is made of and says is `ailoy-core`'s, shown here at the same paths
//! as `ailoy-runner`'s modules.

pub use ailoy_core::Error;
use ailoy_core::{
    Client,
    agent::{AgentPutArgs, AgentSpec, DEFAULT_PROJECT, SessionCreateArgs},
    message::{Message, MessageDeltaOutput, MessageOutput, into_messages},
};
pub use ailoy_runner::{
    agent, console, datatype, message, model, project, to_value, tool, tool_func,
};
use futures::{Stream, StreamExt as _};
use project::{Project, Projects};
use std::sync::Arc;

/// An agent of a spec, with one session: what it says and does in each turn, the history it
/// keeps between turns, and the sandbox it works in, are the server's.
pub struct Agent {
    client: Client,
    /// The name the agent is kept under, made for it.
    name: String,
    /// Its session's id.
    session: String,
    /// The id of the sandbox made for its session, if its spec uses one.
    sandbox_id: Option<String>,
}

impl Agent {
    /// An agent of `spec`, whose session starts with `history` and works in the sandbox the
    /// spec names, made on the provider's virtx. Refused when the spec names a model or a tool
    /// nothing provides, or a volume of its user, which this agent has none of; and as virtx
    /// refuses making the sandbox. Must be called inside a tokio runtime.
    pub async fn from_spec(spec: AgentSpec, history: Vec<Message>) -> Result<Self, Error> {
        let provider = agent::default_provider().clone();
        let projects = Projects::one(Project::new(DEFAULT_PROJECT, provider));
        let client = Client::embed(ailoy_runner::admin_router(Arc::new(projects)));

        let name = uuid::Uuid::new_v4().to_string();
        client.put_agent(&name, &AgentPutArgs::new(spec)).await?;
        let args = SessionCreateArgs::new().history(history);
        let session = match client.create_session(&name, &args).await {
            Ok(session) => session,
            Err(e) => {
                client.remove_agent(&name).await.ok();
                return Err(e);
            }
        };
        Ok(Self {
            client,
            name,
            session: session.id,
            sandbox_id: session.sandbox_id,
        })
    }

    /// The id of the sandbox made for the agent, on the provider's virtx, where a client of it
    /// reaches the sandbox's files.
    pub fn sandbox_id(&self) -> Option<&str> {
        self.sandbox_id.as_deref()
    }

    /// Run one turn on `query`, and stream what it produces: the model's output as it is
    /// generated, and each tool's result whole, one delta each. One turn at a time: another
    /// while one runs is refused.
    pub fn run_stream(
        &self,
        query: &Message,
    ) -> impl Stream<Item = Result<MessageDeltaOutput, Error>> + Send + '_ {
        self.client.run_stream(&self.name, &self.session, query)
    }

    /// Run one turn on `query`, and stream each message it produces whole, the model's and each
    /// tool's.
    pub fn run(
        &self,
        query: &Message,
    ) -> impl Stream<Item = anyhow::Result<MessageOutput>> + Send + '_ {
        into_messages(self.run_stream(query).map(|delta| Ok(delta?)))
    }

    /// The conversation so far.
    pub async fn history(&self) -> Result<Vec<Message>, Error> {
        let session = self.client.get_session(&self.name, &self.session).await?;
        Ok(session.history)
    }

    /// Let go of the agent and its session, on the server, and remove its sandbox.
    pub async fn close(&self) -> Result<(), Error> {
        self.client.remove_agent(&self.name).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ailoy_core::{
        agent::SandboxSpec,
        message::{FinishReason, Part, Role},
        model::{InferLangModel, LangModelOptions},
        tool::ToolDesc,
    };
    use futures::{future::BoxFuture, stream::BoxStream};

    use super::*;

    /// Answers `pong` whatever it is asked.
    struct Parrot;

    impl InferLangModel for Parrot {
        fn infer(
            &self,
            _: &[Message],
            _: &[ToolDesc],
            _: &LangModelOptions,
        ) -> BoxFuture<'static, anyhow::Result<MessageOutput>> {
            unimplemented!("a turn streams")
        }

        fn infer_stream(
            &self,
            _: &[Message],
            _: &[ToolDesc],
            _: &LangModelOptions,
        ) -> BoxStream<'static, anyhow::Result<MessageDeltaOutput>> {
            let output = MessageOutput {
                message: Message::new(Role::Assistant).with_contents([Part::text("pong")]),
                finish_reason: FinishReason::Stop {},
                usage: None,
            };
            Box::pin(futures::stream::once(async move { Ok(output.into()) }))
        }
    }

    #[tokio::test]
    async fn test_an_agent_runs_on_this_process_s_provider_and_keeps_its_history() {
        agent::default_provider().write().unwrap().models.set(
            "facade-parrot",
            |_: &str, _: Option<&str>| -> anyhow::Result<Arc<dyn InferLangModel>> {
                Ok(Arc::new(Parrot))
            },
        );
        let spec = AgentSpec::new("facade-parrot/x").instruction("Be brief.");
        let agent = Agent::from_spec(spec, Vec::new()).await.unwrap();

        let ping = Message::new(Role::User).with_contents([Part::text("ping")]);
        let messages: Vec<_> = agent.run(&ping).collect().await;
        let messages: Vec<_> = messages.into_iter().map(Result::unwrap).collect();
        assert_eq!(messages[0].message.contents[0].as_text(), Some("pong"));

        let roles: Vec<Role> = agent
            .history()
            .await
            .unwrap()
            .into_iter()
            .map(|message| message.role)
            .collect();
        assert_eq!(roles, [Role::System, Role::User, Role::Assistant]);

        agent.close().await.unwrap();
        assert!(agent.history().await.is_err());
    }

    #[tokio::test]
    async fn test_an_agent_of_a_model_nothing_makes_is_refused() {
        let spec = AgentSpec::new("nobody/x");
        let error = Agent::from_spec(spec, Vec::new()).await.err().unwrap();
        assert_eq!(error.code(), Some("unknown_model"));
    }

    /// The sandbox is made for the agent on the provider's virtx, its image built where virtx
    /// has none, and goes with it.
    #[tokio::test]
    async fn test_an_agent_s_sandbox_is_made_for_it_and_goes_with_it() {
        const IMAGE: &str = "python:3.12-slim";
        let virtx = virtx::Client::spawn_virtx([] as [&str; 0]).await.unwrap();
        {
            let mut provider = agent::default_provider().write().unwrap();
            provider.virtx = Some(virtx.clone());
            provider.models.set(
                "sandboxed-parrot",
                |_: &str, _: Option<&str>| -> anyhow::Result<Arc<dyn InferLangModel>> {
                    Ok(Arc::new(Parrot))
                },
            );
        }

        let mut made = SandboxSpec::new(virtx::Recipe::new(IMAGE));
        made.memory_mib = Some(1024);
        let spec = AgentSpec::new("sandboxed-parrot/x").sandbox(made);
        let agent = Agent::from_spec(spec, Vec::new()).await.unwrap();
        let id = agent.sandbox_id().unwrap().to_owned();
        assert!(virtx.get_sandbox(&id).await.is_ok());

        agent.close().await.unwrap();
        let gone = virtx.get_sandbox(&id).await.err().unwrap();
        assert_eq!(gone.status(), Some(404));
    }
}
