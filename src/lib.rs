//! Ailoy is an open-source SDK for building AI agents that work in their own Linux VM sandboxes.
//!
//! Start with [`agent::AgentBuilder`]. See the
//! [Rust quickstart in the README](https://github.com/brekkylab/ailoy#quickstart)
//! and the [guides](https://ailoy.co/docs/).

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
/// is pulled once. A machine that did not boot is booted again a second later, as `booted` has
/// it. Panics on failure: a sandbox that cannot be made should stop the test run loudly.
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
    // Stderr itself, which shows in a passing test's run too: the test harness keeps what
    // `eprintln!` prints unless the test fails.
    booted(
        || client.create_sandbox(&args),
        || tokio::time::sleep(std::time::Duration::from_secs(1)),
        std::io::stderr(),
    )
    .await
    .map(TestSandbox)
    .unwrap_or_else(|e| panic!("making a test sandbox: {e}"))
}

/// A test's sandbox, removed when the test drops it: the suite keeps a machine alive for each
/// test that is running, and none for a test that is done.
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

/// What `boot` answers, called `BOOTS` times at most: again while it answers `boot_failed`, each
/// time after a line to `log` and then `pause`.
///
/// On GitHub's `ubuntu-24.04` runner a sandbox's machine now and then ends before it is up, with
/// `KVM_EXIT_FAIL_ENTRY`, and a machine booted right after it has ended the same way: `pause`
/// keeps the boots apart.
#[cfg(test)]
async fn booted<T, F, P>(
    mut boot: impl FnMut() -> F,
    mut pause: impl FnMut() -> P,
    mut log: impl std::io::Write,
) -> Result<T, virtx::Error>
where
    F: Future<Output = Result<T, virtx::Error>>,
    P: Future<Output = ()>,
{
    const BOOTS: u32 = 5;
    let mut nth = 1;
    loop {
        match boot().await {
            Err(e) if e.code() == Some("boot_failed") && nth < BOOTS => {
                let _ = writeln!(
                    log,
                    "test sandbox: boot {nth} of {BOOTS} failed, booting again: {e}"
                );
                pause().await;
                nth += 1;
            }
            answer => return answer,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::booted;

    fn refused(code: &str) -> virtx::Error {
        virtx::Error::Status {
            status: 500,
            code: Some(code.into()),
            message: format!("refused with {code}"),
            written: None,
        }
    }

    /// What `booted` answers when its boots answer `answers` in turn, the boots and pauses it
    /// made, in order, and what it logged.
    async fn boots(
        answers: &[Result<u8, virtx::Error>],
    ) -> (Result<u8, virtx::Error>, Vec<&'static str>, String) {
        let (made, mut answers, mut log) = (RefCell::new(Vec::new()), answers.iter(), Vec::new());
        let answer = booted(
            || {
                made.borrow_mut().push("boot");
                std::future::ready(answers.next().unwrap().clone())
            },
            || {
                made.borrow_mut().push("pause");
                std::future::ready(())
            },
            &mut log,
        )
        .await;
        (answer, made.into_inner(), String::from_utf8(log).unwrap())
    }

    #[tokio::test]
    async fn test_a_machine_that_did_not_boot_is_booted_again_after_a_pause() {
        let failed = Err(refused("boot_failed"));
        let (answer, made, log) = boots(&[failed.clone(), failed, Ok(7)]).await;
        assert_eq!(answer, Ok(7));
        assert_eq!(made, ["boot", "pause", "boot", "pause", "boot"]);
        assert_eq!(
            log,
            "test sandbox: boot 1 of 5 failed, booting again: refused with boot_failed\n\
             test sandbox: boot 2 of 5 failed, booting again: refused with boot_failed\n"
        );
    }

    #[tokio::test]
    async fn test_the_fifth_boot_answers_its_failure() {
        let failed = Err(refused("boot_failed"));
        let mut answers = vec![failed.clone(); 5];
        answers.push(Ok(7));
        let (answer, made, log) = boots(&answers).await;
        assert_eq!(answer, failed);
        assert_eq!(
            made,
            [
                "boot", "pause", "boot", "pause", "boot", "pause", "boot", "pause", "boot"
            ]
        );
        assert_eq!(log.lines().count(), 4);
    }

    #[tokio::test]
    async fn test_another_failure_is_not_booted_again() {
        let (answer, made, log) = boots(&[Err(refused("not_found")), Ok(7)]).await;
        assert_eq!(answer, Err(refused("not_found")));
        assert_eq!((made, log.as_str()), (vec!["boot"], ""));
    }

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
