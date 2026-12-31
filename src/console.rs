//! The sandbox a tool runs commands in, and what its tools do with it.
//!
//! A tool takes the agent's [`Sandbox`] as virtx makes it. What the built-in tools need beyond
//! it is here: a command's whole output, and a path as the files API names it.

use futures::StreamExt;
use tokio::runtime::Handle;
pub use virtx::{Error, Sandbox, SandboxJobEndReason};
use virtx::{Files as _, SandboxExecArgs, SandboxJob, SandboxJobEntry, Source, StartedJob};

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

/// The job [`exec_in`] waits on, stopped in the background when dropped before it ended: dropping a
/// log leaves its job running.
struct Running(Option<Job>);

enum Job {
    Starting(StartedJob<SandboxJob, SandboxJobEntry>),
    Started(SandboxJob),
}

impl Running {
    async fn started(&mut self) -> Result<SandboxJob, Error> {
        let started = match &mut self.0 {
            Some(Job::Starting(start)) => start.await,
            _ => unreachable!("a job is started once"),
        };
        self.0 = started.as_ref().ok().cloned().map(Job::Started);
        started
    }

    fn ended(mut self) {
        self.0 = None;
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let Some(job) = self.0.take() else { return };
        let stop = async move {
            let job = match job {
                // The server may have launched it, and only its answer says which job it is.
                Job::Starting(start) => start.await?,
                Job::Started(job) => job,
            };
            job.remove().await
        };
        let stop = async move {
            if let Err(error) = stop.await {
                log::warn!("a command left behind could not be stopped: {error}");
            }
        };
        match Handle::try_current() {
            Ok(runtime) => drop(runtime.spawn(stop)),
            Err(_) => drop(std::thread::spawn(|| futures::executor::block_on(stop))),
        }
    }
}

/// Run `argv` in `sandbox`, without a shell, and wait for it to end; killed after
/// `timeout_ms`, or when the call is dropped. Runs with the sandbox's own environment and
/// working directory; see [`exec_in`] to add environment or choose a directory.
pub async fn exec<I, S>(
    sandbox: &Sandbox,
    argv: I,
    timeout_ms: Option<u64>,
) -> Result<ExecOutput, Error>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    exec_in(sandbox, argv, timeout_ms, Vec::new(), None).await
}

/// Like [`exec`], but with extra `env` set for the command (on top of the sandbox's own) and a
/// working directory `cwd` to run it in, created in the sandbox if it is not there yet.
pub async fn exec_in<I, S>(
    sandbox: &Sandbox,
    argv: I,
    timeout_ms: Option<u64>,
    env: Vec<(String, String)>,
    cwd: Option<String>,
) -> Result<ExecOutput, Error>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut args = SandboxExecArgs::new(argv);
    args.timeout_ms = timeout_ms;
    args.env = env.into_iter().collect();
    args.cwd = cwd;
    let mut running = Running(Some(Job::Starting(sandbox.exec(&args))));
    let mut log = running.started().await?.log(None);
    let mut out = ExecOutput::default();
    while let Some(entry) = log.next().await {
        match entry?.entry {
            SandboxJobEntry::Stdout(line) => push_line(&mut out.stdout, &line),
            SandboxJobEntry::Stderr(line) => push_line(&mut out.stderr, &line),
            SandboxJobEntry::Truncated {} => out.truncated = true,
            SandboxJobEntry::End(end) => {
                out.code = end.code;
                out.timed_out = end.reason == Some(SandboxJobEndReason::Timeout);
                out.reason = end.reason;
                running.ended();
                return Ok(out);
            }
            // A kind a later protocol adds: passed over.
            _ => {}
        }
    }
    Err(Error::Call(
        Source::Transport,
        "the command's log ended before it did".into(),
    ))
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
/// from the sandbox's own working directory, as a command run by [`exec`] would read it; a directory
/// given to [`exec_in`] does not count.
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
    use std::time::Duration;

    use super::*;

    async fn running(sandbox: &Sandbox) -> usize {
        let jobs = sandbox.jobs().await.unwrap();
        jobs.iter().filter(|job| job.info().running).count()
    }

    /// Waits up to 10 s for `count` jobs to be running.
    async fn settles_at(sandbox: &Sandbox, count: usize) -> bool {
        for _ in 0..100 {
            if running(sandbox).await == count {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        false
    }

    #[tokio::test]
    async fn test_a_dropped_exec_stops_its_command_and_no_other() {
        let sandbox = crate::test_sandbox().await;
        let other = SandboxExecArgs::new(["sleep", "300"]);
        let _other = sandbox.exec(&other).await.unwrap();

        let mut started = Box::pin(exec(&sandbox, ["sleep", "300"], None));
        assert!(futures::poll!(&mut started).is_pending());
        let both = tokio::select! {
            _ = &mut started => unreachable!(),
            both = settles_at(&sandbox, 2) => both,
        };
        assert!(both, "the command did not start");
        drop(started);
        assert!(settles_at(&sandbox, 1).await, "the command runs on");

        // Dropped before the server has said which job it started.
        let mut starting = Box::pin(exec(
            &sandbox,
            ["sh", "-c", "touch /tmp/ran; sleep 300"],
            None,
        ));
        assert!(futures::poll!(&mut starting).is_pending());
        drop(starting);
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(settles_at(&sandbox, 1).await, "the command runs on");
    }

    #[tokio::test]
    async fn test_a_command_is_stopped_from_outside_a_runtime() {
        let sandbox = crate::test_sandbox().await;
        let running = Running(Some(Job::Started(
            sandbox
                .exec(&SandboxExecArgs::new(["sleep", "300"]))
                .await
                .unwrap(),
        )));
        std::thread::spawn(move || drop(running)).join().unwrap();
        assert!(settles_at(&sandbox, 0).await, "the command runs on");
    }
}
