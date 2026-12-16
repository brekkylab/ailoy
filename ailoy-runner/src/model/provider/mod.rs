//! Builds language models from a desc, choosing how each one runs.
//!
//! A desc is `<org>/<name>`, or `<org>` alone for a CLI's default model. The provider set
//! for the org decides how it runs: its CLI, its own API, Bedrock, OpenRouter or a server
//! you run yourself.
//!
//! ```ignore
//! use ailoy_runner::model::*;
//!
//! // By default, Claude and GPT run through their CLI when it is logged in, else through
//! // their API when its key is set; Gemini runs through its CLI.
//! let model = create_lang_model("anthropic/claude-sonnet-5-5").await?;
//! let output = model.infer(&messages, &tools, &LangModelOptions::default()).await?;
//!
//! // Run Claude through the API instead; the same desc now builds a `ClaudeApiModel`.
//! set_lang_model_provider("anthropic", Backend::Api);
//! let model = create_lang_model("anthropic/claude-sonnet-5-5").await?;
//!
//! // Or on Bedrock, which runs `global.anthropic.claude-sonnet-5-5`.
//! set_lang_model_provider("anthropic", Backend::Bedrock);
//! let model = create_lang_model("anthropic/claude-sonnet-5-5").await?;
//!
//! // Or on a server of your own, one per org: here Ollama, which serves Llama 3.3 as
//! // `llama3.3:70b`.
//! set_lang_model_provider("meta-llama", LangModelServer::new("http://localhost:11434/v1")?.with_model("Llama-3.3-70B-Instruct", "llama3.3:70b"));
//! let model = create_lang_model("meta-llama/Llama-3.3-70B-Instruct").await?;
//!
//! // A model of your own.
//! set_lang_model_provider("mine", |_: &str, name: Option<&str>| -> anyhow::Result<Arc<dyn InferLangModel>> { Ok(Arc::new(MyModel::new(name))) });
//! ```
//!
//! # Naming
//!
//! A desc names a model as the one who makes it does, and the same desc runs it through
//! every backend:
//!
//! | Models               | Naming                          | Desc                                 |
//! |----------------------|---------------------------------|--------------------------------------|
//! | Claude               | `anthropic/<official API id>`   | `anthropic/claude-sonnet-5-5`        |
//! | GPT                  | `openai/<official API id>`      | `openai/gpt-6.1-sol`                 |
//! | Gemini               | `google/<official API id>`      | `google/gemini-3.1-pro`              |
//! | DeepSeek             | Hugging Face repo id            | `deepseek-ai/DeepSeek-V3.2`          |
//! | Kimi                 | Hugging Face repo id            | `moonshotai/Kimi-K2-Thinking`        |
//! | GLM                  | Hugging Face repo id            | `zai-org/GLM-4.6`                    |
//! | Qwen                 | Hugging Face repo id            | `Qwen/Qwen3-235B-A22B-Instruct-2507` |
//! | EXAONE's API         | `LGAI-EXAONE/<official API id>` | `LGAI-EXAONE/k-exaone_v2.5`          |
//!
//! `<org>` alone runs the CLI's default model.
//!
//! # Backends
//!
//! | Org           | CLI                | APIs                                                                                         |
//! |---------------|--------------------|----------------------------------------------------------------------------------------------|
//! | `anthropic`   | [`ClaudeCliModel`] | [`ClaudeApiModel`], [`BedrockApiModel`], [`OpenRouterApiModel`], [`OpenAiCompatibleModel`]   |
//! | `openai`      | [`CodexCliModel`]  | [`GptApiModel`], [`BedrockApiModel`], [`OpenRouterApiModel`], [`OpenAiCompatibleModel`]      |
//! | `google`      | [`GeminiCliModel`] | [`GeminiApiModel`], [`OpenRouterApiModel`], [`OpenAiCompatibleModel`]                        |
//! | `deepseek-ai` | —                  | [`DeepSeekApiModel`], [`BedrockApiModel`], [`OpenRouterApiModel`], [`OpenAiCompatibleModel`] |
//! | `moonshotai`  | —                  | [`KimiApiModel`], [`BedrockApiModel`], [`OpenRouterApiModel`], [`OpenAiCompatibleModel`]     |
//! | `zai-org`     | —                  | [`GlmApiModel`], [`BedrockApiModel`], [`OpenRouterApiModel`], [`OpenAiCompatibleModel`]      |
//! | `Qwen`        | —                  | [`QwenApiModel`], [`BedrockApiModel`], [`OpenRouterApiModel`], [`OpenAiCompatibleModel`]     |
//! | `LGAI-EXAONE` | —                  | [`OpenAiCompatibleModel`], [`BedrockApiModel`], [`OpenRouterApiModel`]                       |
//! | any other     | —                  | [`BedrockApiModel`], [`OpenRouterApiModel`], [`OpenAiCompatibleModel`]                       |
//!
//! `cli` and `api` know the orgs in the table; `bedrock`, `openrouter` and `self-hosted` build
//! a model for any org. An org without a provider set takes its default (see
//! [`get_lang_model_provider`]). Claude Code and Codex run on their login, not on keys in the
//! environment.
//! The own APIs read their key from `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
//! `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `KIMI_API_KEY`, `ZAI_API_KEY`, `DASHSCOPE_API_KEY`
//! and `EXAONE_API_KEY`; Bedrock from `AWS_BEARER_TOKEN_BEDROCK` (and `AWS_REGION`);
//! OpenRouter from `OPENROUTER_API_KEY`; a server you run yourself from
//! `SELF_HOSTED_BASE_URL`, with `SELF_HOSTED_API_KEY` if it is set. A [`LangModelServer`]
//! names the server instead, one per org. EXAONE's API speaks the OpenAI-compatible Chat
//! Completions API those servers do, so its models are [`OpenAiCompatibleModel`]s too. All
//! but the CLIs need a name in the desc.

mod catalog;

use std::{collections::HashMap, sync::Arc};

pub use ailoy_core::model::{LangModelProvider, LangModelSet};
use futures::future::BoxFuture;

use anyhow::{Context as _, bail};

use super::{
    BedrockApiModel, ClaudeApiModel, ClaudeCliModel, CodexCliModel, DeepSeekApiModel,
    GeminiApiModel, GeminiCliModel, GlmApiModel, GptApiModel, InferLangModel, KimiApiModel,
    OpenAiCompatibleModel, OpenRouterApiModel, QwenApiModel,
    r#impl::{bedrock_region, env_key_and_region},
};
use crate::agent::default_provider;

/// How a model is run, spelled `"cli"`, `"api"`, `"bedrock"`, `"openrouter"` or
/// `"self-hosted"` in its serde form.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, strum::Display,
)]
#[serde(rename_all = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum Backend {
    /// The org's CLI: Claude Code, Codex or Gemini CLI.
    Cli,
    /// The org's own API.
    Api,
    Bedrock,
    OpenRouter,
    /// A server you run yourself: vLLM, llama-server, Ollama, LM Studio or SGLang, through
    /// the OpenAI-compatible Chat Completions API they serve. Another endpoint serving that
    /// API, such as a LiteLLM gateway, runs here too. The desc stays the model's name;
    /// [`LangModelServer`] finds the id the server serves it as.
    #[serde(rename = "self-hosted")]
    #[strum(serialize = "self-hosted")]
    SelfHosted,
}

/// [`Backend::SelfHosted`] on a server you name, instead of the one in the environment, so
/// each org can run on its own server. In serde form, `{"backend": "self-hosted",
/// "base_url": "http://localhost:11434/v1"}`, with an `api_key` if the server wants one and
/// `models`, a map from a name to the id the server serves it as.
///
/// A desc names the model as its maker does, whatever the server calls it. The id sent is
/// the one `models` maps the name to; else, among the ids the server lists at `/models`, the
/// one equal to `<org>/<name>` or to `<name>` alone, ignoring case; else `<org>/<name>` as it
/// is, the Hugging Face repo id vLLM serves. So `Qwen/Qwen3-0.6B` runs as LM Studio's
/// `qwen/qwen3-0.6b` with nothing mapped, while Ollama's `llama3.3:70b` takes
/// `with_model("Llama-3.3-70B-Instruct", "llama3.3:70b")`.
#[derive(Clone, serde::Deserialize)]
#[serde(try_from = "LangModelServerFields")]
pub struct LangModelServer {
    base_url: String,
    api_key: Option<String>,
    models: HashMap<String, String>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LangModelServerFields {
    backend: Backend,
    base_url: String,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    models: HashMap<String, String>,
}

impl TryFrom<LangModelServerFields> for LangModelServer {
    type Error = anyhow::Error;

    fn try_from(fields: LangModelServerFields) -> anyhow::Result<Self> {
        if fields.backend != Backend::SelfHosted {
            bail!(
                "a server runs the 'self-hosted' backend, not '{}'",
                fields.backend
            );
        }
        let mut server = Self::new(fields.base_url)?;
        server.api_key = fields.api_key;
        server.models = fields.models;
        Ok(server)
    }
}

// Hand-written so the key stays out of logs.
impl std::fmt::Debug for LangModelServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LangModelServer")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("models", &self.models)
            .finish()
    }
}

impl LangModelServer {
    /// The server at `base_url` (`"http://localhost:8000/v1"`); a blank URL is an error.
    pub fn new(base_url: impl Into<String>) -> anyhow::Result<Self> {
        let base_url = base_url.into();
        if base_url.trim().is_empty() {
            bail!("a server needs a base_url");
        }
        Ok(Self {
            base_url,
            api_key: None,
            models: HashMap::new(),
        })
    }

    /// The server the environment names: `SELF_HOSTED_BASE_URL`, with `SELF_HOSTED_API_KEY`
    /// if it is set. A blank variable is unset.
    pub fn from_env() -> anyhow::Result<Self> {
        let mut server =
            Self::new(env_var("SELF_HOSTED_BASE_URL").context("SELF_HOSTED_BASE_URL is not set")?)?;
        server.api_key = env_var("SELF_HOSTED_API_KEY");
        Ok(server)
    }

    /// Sends `api_key` as a bearer token.
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Runs `name`, the part of a desc after the org, as `id`, the id this server serves it
    /// as.
    pub fn with_model(mut self, name: impl Into<String>, id: impl Into<String>) -> Self {
        self.models.insert(name.into(), id.into());
        self
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The id this server serves `name` of `org` as, found as the type's doc says. A name
    /// `models` maps is not looked up on the server.
    async fn model_id(&self, org: &str, name: &str) -> String {
        if let Some(id) = self.models.get(name) {
            return id.clone();
        }
        let listed = catalog::server_models(&self.base_url, self.api_key.as_deref()).await;
        listed_id(&listed, org, name)
    }

    /// Builds `name` of `org` on this server, as [`model_id`](Self::model_id) names it.
    async fn build(
        &self,
        org: &str,
        name: Option<&str>,
    ) -> anyhow::Result<Arc<dyn InferLangModel>> {
        let id = self.model_id(org, required(name)?).await;
        let model = OpenAiCompatibleModel::new(id, &self.base_url);
        Ok(Arc::new(match &self.api_key {
            Some(api_key) => model.with_api_key(api_key),
            None => model,
        }))
    }
}

/// The id a server listing `ids` serves `name` of `org` as: the one equal to `<org>/<name>`,
/// else the one equal to `name` alone, both ignoring case; else `<org>/<name>` as it is.
fn listed_id(ids: &[String], org: &str, name: &str) -> String {
    let desc = format!("{org}/{name}");
    ids.iter()
        .find(|id| id.eq_ignore_ascii_case(&desc))
        .or_else(|| ids.iter().find(|id| id.eq_ignore_ascii_case(name)))
        .cloned()
        .unwrap_or(desc)
}

/// The environment variable `name`, `None` when it is unset or blank.
fn env_var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// EXAONE's API, which serves the OpenAI-compatible Chat Completions API.
const EXAONE_API_URL: &str = "https://api.exaone.ai/v1";

impl LangModelSet for Backend {
    fn name(&self) -> String {
        self.to_string()
    }

    fn make(
        &self,
        org: &str,
        name: Option<&str>,
    ) -> BoxFuture<'static, anyhow::Result<Arc<dyn InferLangModel>>> {
        let (backend, org, name) = (*self, org.to_owned(), name.map(str::to_owned));
        Box::pin(async move { build(backend, &org, name.as_deref(), None).await })
    }

    /// Each backend but a CLI, which signs in on its own.
    fn takes_key(&self, _org: &str) -> bool {
        *self != Backend::Cli
    }

    fn make_with_key(
        &self,
        org: &str,
        name: Option<&str>,
        key: &str,
    ) -> BoxFuture<'static, anyhow::Result<Arc<dyn InferLangModel>>> {
        let (backend, org, name) = (*self, org.to_owned(), name.map(str::to_owned));
        let key = Some(key.to_owned());
        Box::pin(async move { build(backend, &org, name.as_deref(), key).await })
    }
}

impl LangModelSet for LangModelServer {
    fn name(&self) -> String {
        Backend::SelfHosted.to_string()
    }

    fn make(
        &self,
        org: &str,
        name: Option<&str>,
    ) -> BoxFuture<'static, anyhow::Result<Arc<dyn InferLangModel>>> {
        let (server, org, name) = (self.clone(), org.to_owned(), name.map(str::to_owned));
        Box::pin(async move { server.build(&org, name.as_deref()).await })
    }

    fn takes_key(&self, _org: &str) -> bool {
        true
    }

    fn make_with_key(
        &self,
        org: &str,
        name: Option<&str>,
        key: &str,
    ) -> BoxFuture<'static, anyhow::Result<Arc<dyn InferLangModel>>> {
        let server = self.clone().with_api_key(key);
        let (org, name) = (org.to_owned(), name.map(str::to_owned));
        Box::pin(async move { server.build(&org, name.as_deref()).await })
    }
}

/// Whether the org's models are closed, named by their official API id; the rest are
/// open-weight, named by their Hugging Face repo id, or by their API id where there is none.
fn is_closed(org: &str) -> bool {
    matches!(org, "anthropic" | "openai" | "google")
}

/// The vendor that makes the org's models, as Bedrock names it.
fn bedrock_vendor(org: &str) -> &str {
    match org {
        "deepseek-ai" => "deepseek",
        "moonshotai" => "moonshot",
        "zai-org" => "zai",
        "Qwen" => "qwen",
        other => other,
    }
}

/// The vendor that makes the org's models, as OpenRouter names it.
fn openrouter_vendor(org: &str) -> &str {
    match org {
        "deepseek-ai" => "deepseek",
        "zai-org" => "z-ai",
        "Qwen" => "qwen",
        other => other,
    }
}

/// The Bedrock id `name` of `org` runs as when there is no catalog to look it up in.
fn bedrock_rule(org: &str, name: &str) -> String {
    let vendor = bedrock_vendor(org);
    if is_closed(org) {
        format!("global.{vendor}.{name}")
    } else {
        format!("{vendor}.{}", name.to_lowercase())
    }
}

/// The OpenRouter id `name` of `org` runs as when there is no catalog to look it up in.
fn openrouter_rule(org: &str, name: &str) -> String {
    let name = name.to_lowercase();
    let name = match org {
        // OpenRouter dots Claude's versions: `claude-sonnet-5.5`.
        "anthropic" => catalog::normalize(&name),
        _ => name,
    };
    format!("{}/{name}", openrouter_vendor(org))
}

fn required(name: Option<&str>) -> anyhow::Result<&str> {
    name.context("this backend needs a model name, as in \"<org>/<name>\"")
}

/// Builds `name` of `org` to run through `backend`, as the id that backend knows it by:
///
/// - CLI: `name`, as `--model`.
/// - Own API: `name`, lowercased for open-weight models (`glm-4.6`). DeepSeek's names no
///   version, so it takes its own names (`deepseek-ai/deepseek-chat`), not Hugging Face's.
///   EXAONE's is an [`OpenAiCompatibleModel`] on [`EXAONE_API_URL`], sent `name` as it is.
/// - Bedrock: looked up in the region's catalog (see [`catalog::BedrockCatalog::find`]),
///   else [`bedrock_rule`]: `claude-sonnet-5-5` runs `global.anthropic.claude-sonnet-5-5`,
///   and with the catalog `claude-sonnet-4-5` runs
///   `global.anthropic.claude-sonnet-4-5-20250929-v1:0`.
/// - OpenRouter: looked up in OpenRouter's catalog (see
///   [`catalog::OpenRouterCatalog::find`]), else [`openrouter_rule`]: `claude-sonnet-5-5`
///   runs `anthropic/claude-sonnet-5.5`.
/// - Self-hosted: as [`LangModelServer`] says, on the server [`LangModelServer::from_env`]
///   reads.
///
/// Each but a CLI is called with `key` where it is given, in place of the environment's;
/// Bedrock's region is the environment's either way.
///
/// The catalogs are fetched once per process; to run an id as is, build the model directly
/// (`BedrockApiModel::from_env("arn:…")`).
async fn build(
    backend: Backend,
    org: &str,
    name: Option<&str>,
    key: Option<String>,
) -> anyhow::Result<Arc<dyn InferLangModel>> {
    if backend == Backend::Cli && key.is_some() {
        bail!("'{org}' runs on its CLI, which takes no key");
    }
    Ok(match (backend, org) {
        (Backend::Cli, "anthropic") => {
            let model = ClaudeCliModel::new();
            Arc::new(match name {
                Some(name) => model.with_model(name),
                None => model,
            })
        }
        (Backend::Cli, "openai") => {
            let model = CodexCliModel::new();
            Arc::new(match name {
                Some(name) => model.with_model(name),
                None => model,
            })
        }
        (Backend::Cli, "google") => {
            let model = GeminiCliModel::new();
            Arc::new(match name {
                Some(name) => model.with_model(name),
                None => model,
            })
        }
        (Backend::Cli, _) => bail!("'{org}' has no CLI"),

        (Backend::Api, "anthropic") => {
            let name = required(name)?;
            Arc::new(match key {
                Some(key) => ClaudeApiModel::new(name, key),
                None => ClaudeApiModel::from_env(name)?,
            })
        }
        (Backend::Api, "openai") => {
            let name = required(name)?;
            Arc::new(match key {
                Some(key) => GptApiModel::new(name, key),
                None => GptApiModel::from_env(name)?,
            })
        }
        (Backend::Api, "google") => {
            let name = required(name)?;
            Arc::new(match key {
                Some(key) => GeminiApiModel::new(name, key),
                None => GeminiApiModel::from_env(name)?,
            })
        }
        (Backend::Api, "deepseek-ai") => {
            let name = required(name)?.to_lowercase();
            Arc::new(match key {
                Some(key) => DeepSeekApiModel::new(name, key),
                None => DeepSeekApiModel::from_env(name)?,
            })
        }
        (Backend::Api, "moonshotai") => {
            let name = required(name)?.to_lowercase();
            Arc::new(match key {
                Some(key) => KimiApiModel::new(name, key),
                None => KimiApiModel::from_env(name)?,
            })
        }
        (Backend::Api, "zai-org") => {
            let name = required(name)?.to_lowercase();
            Arc::new(match key {
                Some(key) => GlmApiModel::new(name, key),
                None => GlmApiModel::from_env(name)?,
            })
        }
        (Backend::Api, "Qwen") => {
            let name = required(name)?.to_lowercase();
            Arc::new(match key {
                Some(key) => QwenApiModel::new(name, key),
                None => QwenApiModel::from_env(name)?,
            })
        }
        (Backend::Api, "LGAI-EXAONE") => {
            let name = required(name)?;
            let api_key = match key {
                Some(key) => key,
                None => env_var("EXAONE_API_KEY").context("EXAONE_API_KEY is not set")?,
            };
            Arc::new(OpenAiCompatibleModel::new(name, EXAONE_API_URL).with_api_key(api_key))
        }
        (Backend::Api, _) => bail!("'{org}' has no API of its own"),

        (Backend::Bedrock, _) => {
            let name = required(name)?;
            let (api_key, region) = match key {
                Some(key) => (key, bedrock_region()),
                None => env_key_and_region()?,
            };
            let id = catalog::bedrock_catalog(&region, &api_key)
                .await
                .and_then(|c| c.find(bedrock_vendor(org), name))
                .unwrap_or_else(|| bedrock_rule(org, name));
            Arc::new(BedrockApiModel::new(id, api_key, region))
        }
        (Backend::OpenRouter, _) => {
            let name = required(name)?;
            let id = catalog::openrouter_catalog()
                .await
                .and_then(|c| c.find(org, openrouter_vendor(org), name))
                .unwrap_or_else(|| openrouter_rule(org, name));
            Arc::new(match key {
                Some(key) => OpenRouterApiModel::new(id, key),
                None => OpenRouterApiModel::from_env(id)?,
            })
        }
        (Backend::SelfHosted, _) => {
            let server = LangModelServer::from_env()?;
            let server = match key {
                Some(key) => server.with_api_key(key),
                None => server,
            };
            server.build(org, name).await?
        }
    })
}

/// The backend an org with a CLI and an API of its own runs through by default: the CLI when
/// it is logged in, else the API when its key is set, else the CLI.
fn default_backend(org: &str) -> Backend {
    let (logged_in, key) = match org {
        "anthropic" => (ClaudeCliModel::new().logged_in(), "ANTHROPIC_API_KEY"),
        "openai" => (CodexCliModel::new().logged_in(), "OPENAI_API_KEY"),
        _ => return Backend::Cli,
    };
    choose_backend(logged_in, env_var(key).is_some())
}

fn choose_backend(logged_in: bool, has_key: bool) -> Backend {
    if !logged_in && has_key {
        Backend::Api
    } else {
        Backend::Cli
    }
}

/// The models of an org run through its [`default_backend`], decided on the set's first use
/// and kept: what Claude and GPT start with in the
/// [`builtin_provider`](crate::agent::builtin_provider).
#[derive(Clone, Debug, Default)]
pub struct LoginOrKey(Arc<std::sync::OnceLock<Backend>>);

impl LoginOrKey {
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs the CLI on the first call, so an async caller goes through `spawn_blocking`.
    fn backend(&self, org: &str) -> Backend {
        *self.0.get_or_init(|| default_backend(org))
    }

    async fn decided(&self, org: &str) -> anyhow::Result<Backend> {
        let (set, org) = (self.clone(), org.to_owned());
        Ok(tokio::task::spawn_blocking(move || set.backend(&org)).await?)
    }
}

impl LangModelSet for LoginOrKey {
    /// `"cli"` until its first use decides.
    fn name(&self) -> String {
        self.0.get().copied().unwrap_or(Backend::Cli).to_string()
    }

    fn make(
        &self,
        org: &str,
        name: Option<&str>,
    ) -> BoxFuture<'static, anyhow::Result<Arc<dyn InferLangModel>>> {
        let (set, org, name) = (self.clone(), org.to_owned(), name.map(str::to_owned));
        Box::pin(async move {
            let backend = set.decided(&org).await?;
            build(backend, &org, name.as_deref(), None).await
        })
    }

    /// A caller's key goes to the API whatever the default is.
    fn takes_key(&self, _org: &str) -> bool {
        true
    }

    fn make_with_key(
        &self,
        org: &str,
        name: Option<&str>,
        key: &str,
    ) -> BoxFuture<'static, anyhow::Result<Arc<dyn InferLangModel>>> {
        Backend::Api.make_with_key(org, name, key)
    }
}

/// Makes the models of `org` through `set` in the
/// [`default_provider`](crate::agent::default_provider), in place of the set it had: a
/// [`Backend`], a [`LangModelServer`], or a function of your own.
pub fn set_lang_model_provider(org: impl Into<String>, set: impl LangModelSet + 'static) {
    default_provider().write().unwrap().models.set(org, set);
}

/// The set a desc's model is made through in the
/// [`default_provider`](crate::agent::default_provider), the one for its org, if there is one.
/// The desc is as [`create_lang_model`] takes it: `<org>` or `<org>/<name>`.
pub fn get_lang_model_provider(desc: &str) -> Option<Arc<dyn LangModelSet>> {
    default_provider().read().unwrap().models.get(desc)
}

/// Stop making the models of `org` in the [`default_provider`](crate::agent::default_provider).
/// Answers whether there was a set for it.
pub fn remove_lang_model_provider(org: &str) -> bool {
    default_provider().write().unwrap().models.remove(org)
}

/// Builds a model from a desc of the form `<org>` or `<org>/<name>`, e.g. `"anthropic"` or
/// `"openai/gpt-6.1-sol"`, through the set for `<org>` in the
/// [`default_provider`](crate::agent::default_provider). Claude, GPT and Gemini are named by
/// their official API id, open-weight models by their Hugging Face repo id, and a model with no
/// repo, such as EXAONE's `k-exaone_v2.5`, by its API id.
pub async fn create_lang_model(desc: &str) -> anyhow::Result<Arc<dyn InferLangModel>> {
    // Taken out of the lock before it is awaited.
    let made = default_provider()
        .read()
        .unwrap()
        .models
        .create(desc, None)?;
    made.await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rules_without_a_catalog() {
        assert_eq!(
            bedrock_rule("anthropic", "claude-sonnet-5-5"),
            "global.anthropic.claude-sonnet-5-5"
        );
        assert_eq!(
            bedrock_rule("openai", "gpt-6.1-sol"),
            "global.openai.gpt-6.1-sol"
        );
        assert_eq!(
            bedrock_rule("moonshotai", "Kimi-K2-Thinking"),
            "moonshot.kimi-k2-thinking"
        );
        assert_eq!(
            openrouter_rule("anthropic", "claude-sonnet-5-5"),
            "anthropic/claude-sonnet-5.5"
        );
        assert_eq!(
            openrouter_rule("openai", "gpt-6.1-sol"),
            "openai/gpt-6.1-sol"
        );
        assert_eq!(openrouter_rule("zai-org", "GLM-4.6"), "z-ai/glm-4.6");
    }

    #[test]
    fn test_the_default_takes_the_api_only_for_a_key_without_a_login() {
        assert_eq!(choose_backend(true, true), Backend::Cli);
        assert_eq!(choose_backend(true, false), Backend::Cli);
        assert_eq!(choose_backend(false, true), Backend::Api);
        assert_eq!(choose_backend(false, false), Backend::Cli);
    }

    #[test]
    fn test_a_provider_reads_back_as_it_was_set() {
        let is = |org| get_lang_model_provider(org).map(|set| set.name());
        // The default depends on the CLI's login and the key, but is kept once decided.
        let default = is("anthropic");
        assert!(
            matches!(default.as_deref(), Some("cli" | "api")),
            "{default:?}"
        );
        assert_eq!(is("anthropic/claude-sonnet-5-5"), default);
        assert_eq!(is("LGAI-EXAONE/k-exaone_v2.5").as_deref(), Some("api"));
        for backend in [
            Backend::Cli,
            Backend::Api,
            Backend::Bedrock,
            Backend::OpenRouter,
            Backend::SelfHosted,
        ] {
            assert_eq!(serde_json::to_value(backend).unwrap(), backend.to_string());
        }
        assert_eq!(Backend::SelfHosted.to_string(), "self-hosted");
        set_lang_model_provider("provider-read-back", Backend::Bedrock);
        assert_eq!(
            is("provider-read-back/some-model").as_deref(),
            Some("bedrock")
        );
        remove_lang_model_provider("provider-read-back");
        assert!(get_lang_model_provider("provider-read-back").is_none());
    }

    #[test]
    fn test_a_server_is_the_self_hosted_backend_on_a_url() {
        let server = LangModelServer::new("http://localhost:1/v1").unwrap();
        assert_eq!(server.base_url(), "http://localhost:1/v1");
        assert!(LangModelServer::new(" ").is_err());

        let server: LangModelServer = serde_json::from_value(serde_json::json!({
            "backend": "self-hosted",
            "base_url": "http://localhost:11434/v1",
            "api_key": "k",
            "models": {"Llama-3.3-70B-Instruct": "llama3.3:70b"},
        }))
        .unwrap();
        assert_eq!(server.api_key.as_deref(), Some("k"));
        assert_eq!(
            server
                .models
                .get("Llama-3.3-70B-Instruct")
                .map(String::as_str),
            Some("llama3.3:70b")
        );
        let err = serde_json::from_value::<LangModelServer>(
            serde_json::json!({"backend": "cli", "base_url": "http://localhost:1/v1"}),
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("self-hosted"), "{err}");
        for fields in [
            serde_json::json!({"backend": "vllm", "base_url": "http://localhost:1/v1"}),
            serde_json::json!({"backend": "openai-compatible", "base_url": "http://localhost:1/v1"}),
            serde_json::json!({"backend": "self-hosted"}),
            serde_json::json!({"backend": "self-hosted", "base_url": " "}),
            serde_json::json!({"backend": "self-hosted", "base_url": "http://localhost:1/v1", "key": "k"}),
            serde_json::json!({"backend": "self-hosted", "base_url": "http://localhost:1/v1", "models": ["a"]}),
        ] {
            assert!(
                serde_json::from_value::<LangModelServer>(fields.clone()).is_err(),
                "{fields}"
            );
        }
    }

    #[test]
    fn test_a_listed_id_is_the_desc_or_the_name_ignoring_case() {
        let listed = |ids: &[&str], org, name| {
            let ids: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
            listed_id(&ids, org, name)
        };
        // vLLM lists Hugging Face repo ids: the desc as it is.
        assert_eq!(
            listed(&["zai-org/GLM-4.6"], "zai-org", "GLM-4.6"),
            "zai-org/GLM-4.6"
        );
        // LM Studio lists the repo id in lower case.
        assert_eq!(
            listed(&["qwen3.5-27b", "qwen/qwen3-8b"], "Qwen", "Qwen3-8B"),
            "qwen/qwen3-8b"
        );
        // A server that lists the name without its org.
        assert_eq!(
            listed(&["qwen3.5-27b"], "Qwen", "Qwen3.5-27B"),
            "qwen3.5-27b"
        );
        // The whole desc wins over the name alone.
        assert_eq!(
            listed(&["qwen3-8b", "qwen/qwen3-8b"], "Qwen", "Qwen3-8B"),
            "qwen/qwen3-8b"
        );
        // Nothing listed, or nothing like it: the desc as it is.
        assert_eq!(
            listed(&[], "meta-llama", "Llama-3.3-70B-Instruct"),
            "meta-llama/Llama-3.3-70B-Instruct"
        );
        assert_eq!(
            listed(&["llama3.3:70b"], "meta-llama", "Llama-3.3-70B-Instruct"),
            "meta-llama/Llama-3.3-70B-Instruct"
        );
    }

    #[tokio::test]
    async fn test_a_server_maps_a_name_and_asks_for_the_rest() {
        // Nothing listens on port 1, so the server lists nothing.
        let server = LangModelServer::new("http://127.0.0.1:1/v1")
            .unwrap()
            .with_model("Llama-3.3-70B-Instruct", "llama3.3:70b");
        assert_eq!(
            server
                .model_id("meta-llama", "Llama-3.3-70B-Instruct")
                .await,
            "llama3.3:70b"
        );
        assert_eq!(server.model_id("Qwen", "Qwen3-8B").await, "Qwen/Qwen3-8B");
        let err = server.build("meta-llama", None).await.err().unwrap();
        assert!(err.to_string().contains("needs a model name"), "{err}");

        set_lang_model_provider(
            "server-read-back",
            LangModelServer::new("http://localhost:1/v1").unwrap(),
        );
        let set = get_lang_model_provider("server-read-back/x").unwrap();
        assert_eq!(set.name(), "self-hosted");
        remove_lang_model_provider("server-read-back");
    }

    #[tokio::test]
    async fn test_exaone_runs_on_its_own_api() {
        let err = build(Backend::Api, "LGAI-EXAONE", None, None)
            .await
            .err()
            .unwrap();
        assert!(err.to_string().contains("needs a model name"), "{err}");
        // Built when the key is set; otherwise the key is what is missing.
        if let Err(err) = build(Backend::Api, "LGAI-EXAONE", Some("k-exaone_v2.5"), None).await {
            assert!(env_var("EXAONE_API_KEY").is_none());
            assert!(err.to_string().contains("EXAONE_API_KEY"), "{err}");
        }
    }

    #[tokio::test]
    async fn test_unknown_org_and_missing_cli() {
        let err = create_lang_model("nobody/model").await.err().unwrap();
        assert!(err.to_string().contains("nobody"), "{err}");

        let err = build(Backend::Cli, "zai-org", Some("GLM-4.6"), None)
            .await
            .err()
            .unwrap();
        assert!(err.to_string().contains("no CLI"), "{err}");
    }

    /// A caller's key makes a model where the environment has none, but not on a CLI.
    #[tokio::test]
    async fn test_a_caller_s_key_makes_a_model_but_on_a_cli() {
        for (backend, org) in [(Backend::Api, "openai"), (Backend::Api, "moonshotai")] {
            let key = Some("sk-caller".to_owned());
            assert!(build(backend, org, Some("x"), key).await.is_ok());
        }
        let key = Some("sk-caller".to_owned());
        let err = build(Backend::Cli, "anthropic", None, key)
            .await
            .err()
            .unwrap();
        assert!(err.to_string().contains("takes no key"), "{err}");
        assert!(!Backend::Cli.takes_key("anthropic"));
        assert!(Backend::Api.takes_key("anthropic"));
    }
}
