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
/// is pulled once. A machine that did not boot is booted again, as `booted` has it. Panics on
/// failure: a sandbox that cannot be made should stop the test run loudly.
#[cfg(test)]
pub(crate) async fn test_sandbox() -> virtx::Sandbox {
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
    booted(|| client.create_sandbox(&args), std::io::stderr())
        .await
        .unwrap_or_else(|e| panic!("making a test sandbox: {e}"))
}

/// What `boot` answers, called `BOOTS` times at most: again while it answers `boot_failed`, after
/// a line to `log` each time.
///
/// On GitHub's `ubuntu-24.04` runner a sandbox's machine now and then ends before it is up, with
/// `KVM_EXIT_FAIL_ENTRY`.
#[cfg(test)]
async fn booted<T, F>(
    mut boot: impl FnMut() -> F,
    mut log: impl std::io::Write,
) -> Result<T, virtx::Error>
where
    F: Future<Output = Result<T, virtx::Error>>,
{
    const BOOTS: u32 = 3;
    let mut nth = 1;
    loop {
        match boot().await {
            Err(e) if e.code() == Some("boot_failed") && nth < BOOTS => {
                let _ = writeln!(
                    log,
                    "test sandbox: boot {nth} of {BOOTS} failed, booting again: {e}"
                );
                nth += 1;
            }
            answer => return answer,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::booted;

    fn refused(code: &str) -> virtx::Error {
        virtx::Error::Status {
            status: 500,
            code: Some(code.into()),
            message: format!("refused with {code}"),
            written: None,
        }
    }

    /// What `booted` answers when its boots answer `answers` in turn, how many it made and what
    /// it logged.
    async fn boots(
        answers: &[Result<u8, virtx::Error>],
    ) -> (Result<u8, virtx::Error>, usize, String) {
        let (mut made, mut log) = (0, Vec::new());
        let answer = booted(
            || {
                made += 1;
                std::future::ready(answers[made - 1].clone())
            },
            &mut log,
        )
        .await;
        (answer, made, String::from_utf8(log).unwrap())
    }

    #[tokio::test]
    async fn test_a_machine_that_did_not_boot_is_booted_again() {
        let failed = Err(refused("boot_failed"));
        let (answer, made, log) = boots(&[failed.clone(), failed, Ok(7)]).await;
        assert_eq!((answer, made), (Ok(7), 3));
        assert_eq!(
            log,
            "test sandbox: boot 1 of 3 failed, booting again: refused with boot_failed\n\
             test sandbox: boot 2 of 3 failed, booting again: refused with boot_failed\n"
        );
    }

    #[tokio::test]
    async fn test_the_last_boot_answers_its_failure() {
        let failed = Err(refused("boot_failed"));
        let (answer, made, _) =
            boots(&[failed.clone(), failed.clone(), failed.clone(), Ok(7)]).await;
        assert_eq!((answer, made), (failed, 3));
    }

    #[tokio::test]
    async fn test_another_failure_is_not_booted_again() {
        let (answer, made, log) = boots(&[Err(refused("not_found")), Ok(7)]).await;
        assert_eq!(
            (answer, made, log.as_str()),
            (Err(refused("not_found")), 1, "")
        );
    }
}
