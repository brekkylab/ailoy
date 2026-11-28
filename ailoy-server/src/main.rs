//! `ailoy-server serve --config <file>`: the projects of its config served as an
//! [`ailoy_runner::Server`], its admin let in with `AILOY_ADMIN_TOKEN`, each project the
//! built-in provider, keeping its agents and sessions in files ([`FileStore`]). What it keeps
//! outlives it: the agents and sessions in its store, and each session's sandbox on virtx,
//! reached again as the session's next turn begins.
//!
//! The config file:
//!
//! ```json
//! {
//!   "listen": "127.0.0.1:8480",
//!   "admin_listen": "127.0.0.1:8481",
//!   "home": "/var/lib/ailoy",
//!   "tls": { "cert": "cert.pem", "key": "key.pem" },
//!   "virtx": { "url": "https://virtx.example", "auth": { "type": "bearer", "token": "..." } },
//!   "models": { "anthropic": "api" },
//!   "projects": {
//!     "default": {},
//!     "acme": {
//!       "app_users": { "issuer": "https://accounts.example", "audience": "my-app" },
//!       "server_model_keys": false
//!     }
//!   }
//! }
//! ```
//!
//! - `home` is the directory the agents and sessions are kept in, as files ([`FileStore`]), each
//!   project's under `projects/<name>/`; the user's local data directory's `ailoy`, unless given.
//!   A server keeping them elsewhere, as in a database, is a binary of its own: an
//!   `ailoy_runner::Server` of projects whose providers have an `AgentStore` of their own.
//! - `tls` serves both listeners over TLS; without it, each must be on this machine's loopback,
//!   as a client sends a token in the clear to no other host.
//! - `virtx` is the server sessions' sandboxes, and the volumes they mount, are made on, as
//!   `auth` and `project` let in. Without it, a session of an agent that uses a sandbox is
//!   refused.
//! - `models` runs an org's models on the backend it names, in place of the default's, in every
//!   project.
//! - `projects` are the projects here, by name, `default` among them whether or not it is given:
//!   a request naming another is refused. A name is lower-case letters, digits, `.`, `_` and
//!   `-`, starting with neither `.` nor `-`. A project's `app_users` is who an app's user of it
//!   is: one whose bearer token is a JSON Web Token `issuer` signed for `audience`, by its
//!   `sub`, the issuer's keys found through its OpenID Connect discovery document, or at
//!   `jwks_uri` where given. Without it, no app's user of the project is let in. Its
//!   `server_model_keys`, `true` unless given, is whether its models of an org it has set no key
//!   for (`PUT /models/{org}/key`) are called with the server's: without it, they are refused.

use std::{
    collections::BTreeMap,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
};

use ailoy_core::agent::DEFAULT_PROJECT;
use ailoy_runner::{Jwt, Server, Tls, agent::builtin_provider, model::Backend, project::Projects};
use anyhow::Context as _;
use clap::Parser;
use serde::Deserialize;

mod store;
use store::FileStore;

/// The config file, as the crate's docs show it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    /// Where an app's users reach the sessions they start.
    listen: SocketAddr,
    /// Where the code that manages the server reaches the agents it keeps.
    admin_listen: SocketAddr,
    /// The directory the agents and sessions are kept in.
    #[serde(default)]
    home: Option<PathBuf>,
    /// The certificate and key both listeners are served over TLS with.
    #[serde(default)]
    tls: Option<TlsConfig>,
    /// The virtx server sessions' sandboxes are made on.
    #[serde(default)]
    virtx: Option<VirtxConfig>,
    /// The backend each org's models run on, in place of the default's.
    #[serde(default)]
    models: BTreeMap<String, Backend>,
    /// The projects here, by name.
    #[serde(default)]
    projects: BTreeMap<String, ProjectConfig>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectConfig {
    /// Who an app's user of the project is.
    #[serde(default)]
    app_users: Option<AppUsersConfig>,
    /// Whether its models with no key of its own are called with the server's.
    #[serde(default = "yes")]
    server_model_keys: bool,
}

impl Default for ProjectConfig {
    fn default() -> Self {
        ProjectConfig {
            app_users: None,
            server_model_keys: true,
        }
    }
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TlsConfig {
    /// The certificate chain, in PEM.
    cert: PathBuf,
    /// Its private key, in PEM.
    key: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VirtxConfig {
    /// Its base `http` or `https` URL.
    url: String,
    /// The credentials the sessions' sandboxes and volumes are made with.
    #[serde(default)]
    auth: virtx::Auth,
    /// The project they are made in: the credentials' user's own without one.
    #[serde(default)]
    project: Option<String>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct AppUsersConfig {
    /// The issuer of their tokens, as the tokens' `iss` has it.
    issuer: String,
    /// What the tokens' `aud` is, or holds.
    audience: String,
    /// Where the issuer's keys are, as a JWK set, for an issuer with no discovery document.
    #[serde(default)]
    jwks_uri: Option<String>,
}

impl Config {
    /// The config at `path`.
    fn read(path: &Path) -> anyhow::Result<Config> {
        let read = || -> anyhow::Result<Config> {
            let mut config: Config = serde_json::from_slice(&std::fs::read(path)?)?;
            config
                .projects
                .entry(DEFAULT_PROJECT.to_owned())
                .or_default();
            for name in config.projects.keys() {
                let named = !name.starts_with(['.', '-'])
                    && (name.bytes())
                        .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'));
                anyhow::ensure!(
                    named && !name.is_empty(),
                    "{name:?} is not a project's name"
                );
            }
            Ok(config)
        };
        read().with_context(|| format!("reading {}", path.display()))
    }
}

#[derive(Parser)]
enum Command {
    /// Serve the agents and their sessions as `--config` says, until interrupted or terminated.
    Serve {
        #[arg(long)]
        config: PathBuf,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let Command::Serve { config } = Command::parse();
    let config = Config::read(&config)?;
    let token = std::env::var("AILOY_ADMIN_TOKEN")
        .context("AILOY_ADMIN_TOKEN is not set: the token the code managing this server sends")?;

    let home = match config.home {
        Some(home) => home,
        None => dirs::data_local_dir()
            .context("this user has no local data directory: give `home`")?
            .join("ailoy"),
    };
    let mut virtx_client = None;
    if let Some(virtx) = config.virtx {
        let url = virtx.url.clone();
        // Connecting blocks until the client is made.
        let client = tokio::task::spawn_blocking(move || {
            let headers: [(&str, &str); 0] = [];
            virtx::Client::connect(&virtx.url, virtx.auth, virtx.project.as_deref(), headers)
        })
        .await?
        .with_context(|| format!("reaching virtx at {url}"))?;
        virtx_client = Some(client);
    }

    // Each project the built-in provider, its own store and sign-in, and the server's virtx.
    let (models, projects) = (config.models, config.projects);
    let projects = Projects::new(move |name: &str| {
        let Some(project) = projects.get(name) else {
            return Ok(None);
        };
        let mut provider = builtin_provider();
        provider.store = Arc::new(FileStore::new(home.join("projects").join(name)));
        provider.virtx = virtx_client.clone();
        if let Some(users) = project.app_users.clone() {
            let users = Jwt::new(users.issuer, users.audience, users.jwks_uri);
            provider.app_users = Some(Arc::new(users));
        }
        for (org, backend) in &models {
            provider.models.set(org.clone(), *backend);
        }
        provider.models.server_keys = project.server_model_keys;
        Ok(Some(provider))
    });

    let tls = (config.tls).map(|tls| Tls::new(tls.cert, tls.key));
    let (listen, admin_listen) = (config.listen, config.admin_listen);
    let server = Server::bind(Arc::new(projects), listen, admin_listen, token, tls).await?;
    eprintln!(
        "serving apps on {} and the admin on {}",
        server.local_addr()?,
        server.admin_addr()?
    );
    server.run(stopped()).await
}

/// Completes on Ctrl-C, or on `SIGTERM` where there is one.
async fn stopped() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut terminated = signal(SignalKind::terminate()).expect("a SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = terminated.recv() => {}
        }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
}
