//! Ailoy is an open-source, model-agnostic agent SDK with the sandbox built in. Name a model
//! (Claude, GPT, Gemini, DeepSeek, Kimi, GLM, Qwen, EXAONE, or one on your own server), give the
//! agent tools, and Ailoy runs the agent loop. Give it a
//! [virtx](https://docs.rs/virtx/latest/virtx/) sandbox and its shell and file tools run in a Linux
//! microVM of its own, which on your own machine can use the host GPU through Vulkan. The same SDK
//! is on PyPI as `ailoy-py` and on npm as `@brekkylab/ailoy`.
//!
//! Start with [`agent::AgentBuilder`]. See the
//! [Rust quickstart in the README](https://github.com/brekkylab/ailoy#quickstart),
//! [how an agent works](https://ailoy.co/docs/concepts/) and the [guides](https://ailoy.co/docs/).

// Lets proc-macro expansions use the `ailoy::` prefix inside this crate.
extern crate self as ailoy;

pub mod agent;
pub mod browser;
pub mod console;
pub mod datatype;
mod macros;
pub mod message;
pub mod model;
pub mod tool;

/// For [`to_value!`], whose expansion names `IndexMap` in the caller's crate, which need not
/// depend on `indexmap` itself.
#[doc(hidden)]
pub use indexmap as __indexmap;

/// A sandbox of its own, for tests, on one virtx server per test process.
///
/// The server is virtx's default, `$VIRTX_STDIO` when set, and `.env` is read for it; the image
/// is pulled once. Panics on failure: a sandbox that cannot be made should stop the test run
/// loudly.
#[cfg(test)]
pub(crate) async fn test_sandbox() -> TestSandbox {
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
    args.memory_mib = Some(1024);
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
