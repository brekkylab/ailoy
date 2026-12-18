//! The sandbox a tool runs commands in, and what its tools do with it.
//!
//! A tool takes the agent's [`Sandbox`] as virtx makes it. What the console tools need beyond
//! it is here: a command's whole output, and a path as the files API names it.

use futures::StreamExt;
pub use virtx::{Error, Sandbox, SandboxJobEndReason};
use virtx::{Files as _, SandboxExecArgs, SandboxJobEntry, Source};

/// What a command printed, line by line, and how it ended.
#[derive(Clone, Debug, Default)]
pub struct ExecOutput {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
    /// The server stopped keeping its output partway.
    pub truncated: bool,
    /// It was killed for running past the timeout it was given: `reason` is `Timeout`.
    pub timed_out: bool,
    /// Why the server killed it; `None` when it ended by itself.
    pub reason: Option<SandboxJobEndReason>,
}

/// Run `argv` in `sandbox`, without a shell, and wait for it to end; killed after
/// `timeout_ms`, or as this is dropped before it ends.
pub async fn exec<I, S>(
    sandbox: &Sandbox,
    argv: I,
    timeout_ms: Option<u64>,
) -> Result<ExecOutput, Error>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut args = SandboxExecArgs::new(argv);
    args.timeout_ms = timeout_ms;
    let mut running = Running {
        log: sandbox.exec(&args).log(),
        ended: false,
    };
    let mut out = ExecOutput::default();
    while let Some(entry) = running.log.next().await {
        match entry?.entry {
            SandboxJobEntry::Stdout(line) => push_line(&mut out.stdout, &line),
            SandboxJobEntry::Stderr(line) => push_line(&mut out.stderr, &line),
            SandboxJobEntry::Truncated {} => out.truncated = true,
            SandboxJobEntry::End(end) => {
                out.code = end.code;
                out.timed_out = end.reason == Some(SandboxJobEndReason::Timeout);
                out.reason = end.reason;
                running.ended = true;
                return Ok(out);
            }
            // An entry of a kind newer than this client says nothing a command's output holds.
            _ => {}
        }
    }
    Err(Error::Call(
        Source::Transport,
        "the command's log ended before it did".into(),
    ))
}

/// A command followed by its log, killed where this is dropped before it ended.
struct Running {
    log: virtx::JobLog<virtx::SandboxJob, SandboxJobEntry>,
    ended: bool,
}

impl Drop for Running {
    fn drop(&mut self) {
        let (false, Some(job)) = (self.ended, self.log.job()) else {
            return;
        };
        let kill = job.signal("SIGKILL");
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move { drop(kill.await) });
        }
    }
}

/// The whole file at `path` in `sandbox`, as a command names it.
pub async fn read(sandbox: &Sandbox, path: &str) -> Result<Vec<u8>, Error> {
    let path = resolve(sandbox, path).await?;
    sandbox.read_file(path, 0, None).await
}

/// Write `content` as the whole file at `path` in `sandbox`, as a command names it, making its
/// directory if it is not there.
pub async fn write(sandbox: &Sandbox, path: &str, content: impl AsRef<[u8]>) -> Result<(), Error> {
    let path = resolve(sandbox, path).await?;
    if let Some((parent, _)) = path.rsplit_once('/') {
        sandbox.create_dir_all(parent).await?;
    }
    sandbox.write_file(path, content, None).await
}

/// `path` as the files API names it: from the root, without its leading `/`. A relative one is
/// from the directory commands run in, as a command would read it.
pub async fn resolve(sandbox: &Sandbox, path: &str) -> Result<String, Error> {
    let absolute = if path.starts_with('/') {
        path.to_owned()
    } else {
        let workdir = exec(sandbox, ["pwd"], Some(10_000)).await?.stdout;
        format!("{}/{path}", workdir.trim().trim_end_matches('/'))
    };
    Ok(absolute.trim_start_matches('/').to_owned())
}

fn push_line(into: &mut String, line: &str) {
    into.push_str(line);
    into.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A command whose `exec` is given up is killed in the sandbox.
    #[tokio::test]
    async fn test_a_command_given_up_is_killed() {
        let sandbox = crate::test_sandbox().await;
        let nap = exec(&sandbox, ["sleep", "321"], None);
        let gave_up = tokio::time::timeout(std::time::Duration::from_secs(2), nap).await;
        assert!(gave_up.is_err());

        // `[p]` keeps the search from finding itself.
        let search = "cat /proc/[0-9]*/cmdline 2>/dev/null | tr '\\0' ' ' | grep -c 'slee[p] 321'";
        let mut left = String::new();
        for _ in 0..20 {
            left = (exec(&sandbox, ["sh", "-c", search], None).await)
                .unwrap()
                .stdout;
            if left.trim() == "0" {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        }
        assert_eq!(left.trim(), "0");
    }
}
