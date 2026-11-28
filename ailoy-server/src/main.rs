//! `ailoy-server serve --config <file>`: its projects served as an [`ailoy_runner::Server`], its
//! admin let in with `AILOY_ADMIN_TOKEN` and the projects' members with the members' sign-in,
//! each project the built-in provider, keeping it and its members ([`FileMembership`]), its
//! agents and sessions ([`FileStore`]) in files. What it keeps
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
//!   "members": { "issuer": "https://accounts.example", "audience": "ailoy-console" },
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
//! - `members` is who a project's members are, signed in to the admin's listener: one whose
//!   bearer token is a JSON Web Token `issuer` signed for `audience`, by its verified `email`,
//!   or the `claim` given; the issuer's keys as `app_users`' below. A member makes projects,
//!   which they own (`POST /projects/`), and reaches those they have a role in. Without it, the
//!   admin alone is let in.
//! - `projects` are the projects made as the server starts, where they are not here, with no
//!   members, by name, `default` among them whether or not it is given; and how each is set up.
//!   A project a member made is set up as one given `{}`. A name is lower-case letters, digits,
//!   `.`, `_` and `-`, starting with neither `.` nor `-`. A project's `app_users` is who an app's user of it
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

use ailoy_core::{
    agent::{AgentProvider, DEFAULT_PROJECT},
    project::is_project_name,
};
use ailoy_runner::{
    Jwt, Server, Tls,
    agent::builtin_provider,
    membership::{Membership, ProjectRecord},
    model::Backend,
    project::{ProjectMaker, Projects},
};
use anyhow::Context as _;
use clap::Parser;
use serde::Deserialize;

mod membership;
mod store;
use membership::FileMembership;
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
    /// The projects made as the server starts, where they are not here, and set up so, by name.
    #[serde(default)]
    projects: BTreeMap<String, ProjectConfig>,
    /// Who the projects' members are.
    #[serde(default)]
    members: Option<MembersConfig>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MembersConfig {
    /// The issuer of their tokens, as the tokens' `iss` has it.
    issuer: String,
    /// What the tokens' `aud` is, or holds.
    audience: String,
    /// Where the issuer's keys are, as a JWK set, for an issuer with no discovery document.
    #[serde(default)]
    jwks_uri: Option<String>,
    /// The claim that names a member: `email`, taken only verified, unless given.
    #[serde(default = "email")]
    claim: String,
}

fn email() -> String {
    "email".to_owned()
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
                anyhow::ensure!(is_project_name(name), "{name:?} is not a project's name");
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

    let membership = Arc::new(FileMembership::new(home.join("projects")));
    for name in config.projects.keys() {
        let project = ProjectRecord {
            name: name.clone(),
            members: Default::default(),
        };
        membership.create(&project).await?;
    }
    let maker = ProjectsAt {
        home,
        virtx: virtx_client,
        models: config.models,
        projects: config.projects,
    };
    let projects = Projects::new(membership, maker);

    let tls = (config.tls).map(|tls| Tls::new(tls.cert, tls.key));
    let (listen, admin_listen) = (config.listen, config.admin_listen);
    let mut server = Server::bind(Arc::new(projects), listen, admin_listen, token, tls).await?;
    if let Some(members) = config.members {
        let jwt = Jwt::new(members.issuer, members.audience, members.jwks_uri);
        server = server.members(Arc::new(jwt.claim(members.claim)));
    }
    eprintln!(
        "serving apps on {} and the admin on {}",
        server.local_addr()?,
        server.admin_addr()?
    );
    server.run(stopped()).await
}

/// Each project the built-in provider, with its files under `home/projects/<name>/`, the
/// server's virtx and models, and as its config sets it up, where it is in the config.
struct ProjectsAt {
    home: PathBuf,
    virtx: Option<virtx::Client>,
    models: BTreeMap<String, Backend>,
    projects: BTreeMap<String, ProjectConfig>,
}

impl ProjectMaker for ProjectsAt {
    fn make(&self, name: &str) -> anyhow::Result<AgentProvider> {
        let config = self.projects.get(name).cloned().unwrap_or_default();
        let mut provider = builtin_provider();
        provider.store = Arc::new(FileStore::new(self.home.join("projects").join(name)));
        provider.virtx = self.virtx.clone();
        if let Some(users) = config.app_users {
            let users = Jwt::new(users.issuer, users.audience, users.jwks_uri);
            provider.app_users = Some(Arc::new(users));
        }
        for (org, backend) in &self.models {
            provider.models.set(org.clone(), *backend);
        }
        provider.models.server_keys = config.server_model_keys;
        Ok(provider)
    }

    fn remove(&self, name: &str) -> anyhow::Result<()> {
        let dir = self.home.join("projects").join(name);
        match std::fs::remove_dir_all(&dir) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                Err(e).with_context(|| format!("removing {}", dir.display()))
            }
            _ => Ok(()),
        }
    }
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
