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
//!     "acme": { "app_auth": { "issuer": "https://accounts.example", "audience": "my-app" } }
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
//!   or the `claim` given; the issuer's keys as `app_auth`' below. A member makes projects,
//!   which they own (`POST /projects/`), and reaches those they have a role in. Without it, the
//!   admin alone is let in.
//! - `projects` are the projects made as the server starts, where they are not here, with no
//!   members, by name, `default` among them whether or not it is given. A name is lower-case
//!   letters, digits, `.`, `_` and `-`, starting with neither `.` nor `-`. A project's
//!   `app_auth` is how an app's user of it signs in, set in place of how it was
//!   (`PUT /projects/{name}/app-auth`, which its owner sets otherwise): one whose bearer token
//!   is a JSON Web Token `issuer` signed for `audience`, by its `sub`, the issuer's keys found
//!   through its OpenID Connect discovery document, or at `jwks_uri` where given. A project with
//!   none lets no app's user in.
//!
//! What it does is logged to stderr, by `RUST_LOG` (`info` unless given). Where
//! `OTEL_EXPORTER_OTLP_ENDPOINT` is set, it also sends its traces, metrics and logs there over
//! OTLP (HTTP), as the `OTEL_SERVICE_NAME` (`ailoy-server` unless given): a span for each turn
//! (`invoke_agent`), with one under it for each of its model's calls (`chat`), their usage among
//! them, and each of its tools' (`execute_tool`), and the tokens each model is called with and
//! answers in as the `gen_ai.client.token.usage` metric. The other `OTEL_*` variables of the
//! OpenTelemetry SDK apply.
//!
//! A project's models are called with its own keys (`PUT /models/{org}/key`), or a client's, sent
//! with a run: never with a key of the server's environment, nor a CLI's login, so the
//! `anthropic`, `openai` and `google` models run on their APIs unless `models` says otherwise.

use std::{
    collections::BTreeMap,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};

use ailoy_core::{
    agent::DEFAULT_PROJECT,
    project::{AppAuth, is_project_name},
};
use ailoy_runner::{
    Jwt, Server, Tls,
    agent::{METRICS_TARGET, builtin_provider},
    membership::{Membership, ProjectRecord},
    model::Backend,
    project::{Project, ProjectMaker, Projects},
};
use anyhow::Context as _;
use clap::Parser;
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_appender_tracing::layer::OpenTelemetryTracingBridge;
use opentelemetry_sdk::{
    Resource, logs::SdkLoggerProvider, metrics::SdkMeterProvider, trace::SdkTracerProvider,
};
use serde::Deserialize;
use tracing_opentelemetry::MetricsLayer;
use tracing_subscriber::{
    EnvFilter, Layer as _,
    filter::{FilterExt as _, filter_fn},
    layer::SubscriberExt as _,
    util::SubscriberInitExt as _,
};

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

#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectConfig {
    /// How an app's user of the project signs in, in place of how it was set
    /// (`PUT /projects/{name}/app-auth`).
    #[serde(default)]
    app_auth: Option<AppAuth>,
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
    // Logged to stderr, and sent over OTLP where `OTEL_EXPORTER_OTLP_ENDPOINT` is set, as the
    // crate's docs say.
    let directives = std::env::var("RUST_LOG").unwrap_or_else(|_| "info".to_owned());
    // The metrics' events go to the meter alone.
    let logged = || EnvFilter::new(&directives).and(filter_fn(|m| m.target() != METRICS_TARGET));
    let stderr = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr)
        .with_filter(logged())
        .boxed();
    let mut telemetry = None;
    if std::env::var_os("OTEL_EXPORTER_OTLP_ENDPOINT").is_none() {
        tracing_subscriber::registry().with(stderr).try_init()?;
    } else {
        let mut resource = Resource::builder();
        if std::env::var_os("OTEL_SERVICE_NAME").is_none() {
            resource = resource.with_service_name("ailoy-server");
        }
        let resource = resource.build();
        let spans = opentelemetry_otlp::SpanExporter::builder()
            .with_http()
            .build()?;
        let tracer = SdkTracerProvider::builder()
            .with_batch_exporter(spans)
            .with_resource(resource.clone())
            .build();
        let metrics = opentelemetry_otlp::MetricExporter::builder()
            .with_http()
            .build()?;
        let meter = SdkMeterProvider::builder()
            .with_periodic_exporter(metrics)
            .with_resource(resource.clone())
            .build();
        let logs = opentelemetry_otlp::LogExporter::builder()
            .with_http()
            .build()?;
        let logger = SdkLoggerProvider::builder()
            .with_batch_exporter(logs)
            .with_resource(resource)
            .build();

        let traces = tracing_opentelemetry::layer()
            .with_tracer(tracer.tracer("ailoy"))
            .with_filter(logged())
            .boxed();
        let metrics = MetricsLayer::new(meter.clone())
            .with_filter(filter_fn(|m| m.target() == METRICS_TARGET))
            .boxed();
        // Not what the exporter's own HTTP client logs, which would be sent in turn.
        let logs = OpenTelemetryTracingBridge::new(&logger).with_filter(
            EnvFilter::new(format!(
                "{directives},hyper=off,h2=off,reqwest=off,opentelemetry=off"
            ))
            .and(filter_fn(|m| m.target() != METRICS_TARGET)),
        );
        let layers = vec![stderr, traces, metrics, logs.boxed()];
        tracing_subscriber::registry().with(layers).try_init()?;
        telemetry = Some((tracer, meter, logger));
    }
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
            virtx::Client::connect(&virtx.url, virtx.auth, virtx.project.as_deref())
        })
        .await?
        .with_context(|| format!("reaching virtx at {url}"))?;
        virtx_client = Some(client);
    }

    let membership = Arc::new(FileMembership::new(home.join("projects")));
    for (name, project) in config.projects {
        let mut kept = match membership.project(&name).await? {
            Some(kept) => kept,
            None => {
                let made = ProjectRecord {
                    name,
                    members: Default::default(),
                    app_auth: None,
                };
                membership.create(&made).await?;
                made
            }
        };
        if let Some(auth) = project.app_auth {
            kept.app_auth = Some(auth);
            membership.update(&kept).await?;
        }
    }
    let maker = ProjectsAt {
        home,
        virtx: virtx_client,
        models: config.models,
    };
    let projects = Projects::new(membership, maker);
    // The swarms each project keeps go on from here, with no request to wait for.
    if let Err(e) = projects.reach_all().await {
        eprintln!("reaching the projects: {e:#}");
    }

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
    let served = server.run(stopped()).await;
    // What the exporters hold is sent as they shut down.
    if let Some((tracer, meter, logger)) = telemetry {
        for shut in [tracer.shutdown(), meter.shutdown(), logger.shutdown()] {
            if let Err(e) = shut {
                eprintln!("shutting telemetry down: {e}");
            }
        }
    }
    served
}

/// Each project the built-in provider, with its files under `home/projects/<name>/`, and the
/// server's virtx and models; its app auth is its record's, which `Projects` sets.
struct ProjectsAt {
    home: PathBuf,
    virtx: Option<virtx::Client>,
    models: BTreeMap<String, Backend>,
}

impl ProjectMaker for ProjectsAt {
    fn make(&self, name: &str) -> anyhow::Result<Project> {
        let mut provider = builtin_provider();
        provider.virtx = self.virtx.clone();
        // A CLI runs as the login of this machine: the server's, which no project's is.
        for org in ["anthropic", "openai", "google"] {
            provider.models.set(org, Backend::Api);
        }
        for (org, backend) in &self.models {
            provider.models.set(org.clone(), *backend);
        }
        provider.models.env_keys = false;
        let store = FileStore::new(self.home.join("projects").join(name));
        Ok(Project::new(name, Arc::new(RwLock::new(provider))).with_store(Arc::new(store)))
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
