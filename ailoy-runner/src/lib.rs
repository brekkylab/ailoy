//! Where an agent runs: the run loop ([`agent`]), the models it calls ([`model`]), the tools it
//! makes ([`tool`]) and the sandbox it works in ([`console`]). An
//! [`AgentProvider`](agent::AgentProvider) is what one [`project`]'s agents run with, and [`Projects`](project::Projects)
//! are served over HTTP by two routers: [`admin_router`], to `ailoy_core::Client`, and
//! [`router`], to `ailoy_core::AppClient`, beside which [`mcp_router`] serves each project's
//! agents to an MCP client as tools; and over TCP to a program elsewhere by a [`Server`] of the
//! three.
//!
//! The data an agent is made of and says, [`datatype`] and [`message`], is `ailoy-core`'s.

pub mod agent;
pub mod console;
pub mod events;
mod macros;
mod mcp;
pub mod membership;
pub mod model;
pub mod project;
mod router;
mod serve;
pub mod tool;
mod user_browser;
pub mod webhook;

pub use ailoy_core::{datatype, message, to_value};
pub use mcp::mcp_router;
pub use router::{admin_router, router};
pub use serve::{AppAuthenticator, Jwt, Server, Tls};

/// A sandbox of its own, for tests, on one virtx server per test process.
///
/// The server is virtx's default, `$VIRTX_STDIO` when set, and `.env` is read for it; the image
/// is pulled once. Panics on failure: a sandbox that cannot be made should stop the test run
/// loudly.
#[cfg(test)]
pub(crate) async fn test_sandbox() -> TestSandbox {
    test_sandbox_with(&[], 1024).await
}

/// [`test_sandbox`], with the abins `abins` and `memory_mib` of memory.
#[cfg(test)]
pub(crate) async fn test_sandbox_with(abins: &[&str], memory_mib: u32) -> TestSandbox {
    const IMAGE: &str = "python:3.12-slim";
    static CLIENT: tokio::sync::OnceCell<virtx::Client> = tokio::sync::OnceCell::const_new();
    let client = CLIENT
        .get_or_init(|| async {
            dotenvy::dotenv().ok();
            let client = virtx::Client::spawn_virtx([] as [&str; 0])
                .await
                .unwrap_or_else(|e| panic!("starting the virtx server: {e}"));
            client
                .pull_image(IMAGE, None)
                .complete(false)
                .await
                .unwrap_or_else(|e| panic!("pulling {IMAGE}: {e}"));
            client
        })
        .await;
    let mut args = virtx::SandboxCreateArgs::new(IMAGE);
    args.memory_mib = Some(memory_mib);
    args.abins = abins.iter().map(|abin| abin.to_string()).collect();
    client
        .create_sandbox(&args)
        .await
        .map(TestSandbox)
        .unwrap_or_else(|e| panic!("making a test sandbox: {e}"))
}

/// A test's sandbox, removed when the test drops it, so its machine is alive only while the test
/// runs.
///
/// virtx leaves a dropped `virtx::Sandbox` as it is, so a run's machines would add up until the
/// test process ends, and a GitHub-hosted `ubuntu-24.04` runner that is an AWS machine fails VM
/// entries with `KVM_EXIT_FAIL_ENTRY` once enough are alive together, ending a machine before it
/// is up or after. Measured 2026-12-01: none with 8 kept alive, some with 16.
#[cfg(test)]
pub(crate) struct TestSandbox(virtx::Sandbox);

#[cfg(test)]
impl std::ops::Deref for TestSandbox {
    type Target = virtx::Sandbox;

    fn deref(&self) -> &virtx::Sandbox {
        &self.0
    }
}

#[cfg(test)]
impl Drop for TestSandbox {
    fn drop(&mut self) {
        // The virtx library runs its calls itself, so waiting here needs no runtime of the test's.
        let _ = futures::executor::block_on(self.0.remove());
    }
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn test_a_test_sandbox_is_removed_when_dropped() {
        let made = super::test_sandbox().await;
        let (client, id) = (made.client().clone(), made.id().to_owned());
        assert!(client.get_sandbox(&id).await.is_ok());
        drop(made);
        let gone = client.get_sandbox(&id).await.map(|_| ()).unwrap_err();
        assert_eq!(gone.code(), Some("not_found"));
    }
}
