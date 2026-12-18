//! The sandbox a tool runs commands in, and what its tools do with it.
//!
//! A tool takes the agent's [`Sandbox`] as virtx makes it. What the console tools need beyond
//! it is here: a command's whole output, and a path as the files API names it.

use std::{
    collections::BTreeMap,
    future::Future,
    sync::{Arc, Mutex},
};

use ailoy_core::agent::SeenFile;
use futures::StreamExt;
pub use virtx::{Error, Sandbox, SandboxJobEndReason};
use virtx::{Files as _, SandboxExecArgs, SandboxJobEntry, Source};

/// The files a session's file tools read or wrote, each by its path from the root, as it was
/// then. Others change the files of a sandbox too, a volume's from another sandbox among them,
/// so a tool changes a file only as the session last saw it.
#[derive(Clone, Debug, Default)]
pub struct FileMemory(Arc<Mutex<BTreeMap<String, SeenFile>>>);

impl FileMemory {
    /// What is remembered now.
    pub fn seen(&self) -> BTreeMap<String, SeenFile> {
        self.0.lock().unwrap().clone()
    }

    /// Remember `seen`, and nothing else.
    pub fn set(&self, seen: BTreeMap<String, SeenFile>) {
        *self.0.lock().unwrap() = seen;
    }
}

tokio::task_local! {
    /// The memory of the session a tool is called in, and the id of the call.
    static SEEING: (FileMemory, String);
}

/// Run `call`, a tool's call of the id `id`, with `memory` as what its session remembers of
/// its files: [`read_noting`] adds to it, and [`write`] and [`check_seen`] go by it.
pub async fn seeing<F: Future>(memory: FileMemory, id: String, call: F) -> F::Output {
    SEEING.scope((memory, id), call).await
}

/// Why a file is not changed.
#[derive(Debug, thiserror::Error)]
pub enum WriteError {
    #[error("it was not read: read it first, then change it")]
    Unread,
    #[error("it changed since it was read: read it again, then change it")]
    Changed,
    #[error(transparent)]
    Sandbox(#[from] Error),
}

/// The entity tag of the file at `path`, from the root, in `sandbox`: none where there is no
/// file, or the server gives it none.
async fn etag(sandbox: &Sandbox, path: &str) -> Result<Option<Option<String>>, Error> {
    match sandbox.stat_file(path).await {
        Ok(file) => Ok(Some(file.etag)),
        Err(e) if e.status() == Some(404) => Ok(None),
        Err(e) => Err(e),
    }
}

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

/// [`read`], for a tool that shows the file to the model: its session remembers the file as
/// it is, to change it by. A file that changes as it is read is not remembered.
pub async fn read_noting(sandbox: &Sandbox, path: &str) -> Result<Vec<u8>, Error> {
    let path = resolve(sandbox, path).await?;
    let Ok((memory, call)) = SEEING.try_with(Clone::clone) else {
        return sandbox.read_file(path, 0, None).await;
    };
    let before = etag(sandbox, &path).await?;
    let bytes = sandbox.read_file(path.clone(), 0, None).await?;
    let after = etag(sandbox, &path).await?;
    let mut seen = memory.0.lock().unwrap();
    match (before, after) {
        (Some(Some(before)), Some(Some(after))) if before == after => {
            let read_by = Some(call);
            seen.insert(
                path,
                SeenFile {
                    etag: after,
                    read_by,
                },
            );
        }
        _ => drop(seen.remove(&path)),
    }
    Ok(bytes)
}

/// Write `content` as the whole file at `path` in `sandbox`, as a command names it, making its
/// directory if it is not there. Called by a tool whose session remembers its files, a file
/// that is there is written only as the session last read or wrote it, and the session
/// remembers it as written.
pub async fn write(
    sandbox: &Sandbox,
    path: &str,
    content: impl AsRef<[u8]>,
) -> Result<(), WriteError> {
    let path = resolve(sandbox, path).await?;
    let Ok((memory, call)) = SEEING.try_with(Clone::clone) else {
        if let Some((parent, _)) = path.rsplit_once('/') {
            sandbox.create_dir_all(parent).await?;
        }
        return Ok(sandbox.write_file(path, content, None).await?);
    };
    let remembered = memory.0.lock().unwrap().get(&path).cloned();
    let if_match = match (etag(sandbox, &path).await?, remembered) {
        // No file: it is made, with its directory.
        (None, _) => {
            if let Some((parent, _)) = path.rsplit_once('/') {
                sandbox.create_dir_all(parent).await?;
            }
            None
        }
        (Some(_), None) => return Err(WriteError::Unread),
        // A server that tags no file gives nothing to go by.
        (Some(None), Some(_)) => None,
        (Some(Some(_)), Some(seen)) => Some(seen.etag),
    };
    match (sandbox.write_file(path.clone(), content, if_match.as_deref())).await {
        Ok(()) => {}
        Err(e) if e.status() == Some(412) => {
            memory.0.lock().unwrap().remove(&path);
            return Err(WriteError::Changed);
        }
        Err(e) => return Err(e.into()),
    }
    let read_by = Some(call);
    match etag(sandbox, &path).await? {
        Some(Some(etag)) => {
            let seen = SeenFile { etag, read_by };
            memory.0.lock().unwrap().insert(path, seen);
        }
        _ => drop(memory.0.lock().unwrap().remove(&path)),
    }
    Ok(())
}

/// Whether the file at `path` in `sandbox` is as the session a tool is called in last read or
/// wrote it, for a tool about to remove or move it: the session then remembers it no longer.
/// With no session's memory, it is.
pub async fn check_seen(sandbox: &Sandbox, path: &str) -> Result<(), WriteError> {
    let path = resolve(sandbox, path).await?;
    let Ok((memory, _)) = SEEING.try_with(Clone::clone) else {
        return Ok(());
    };
    let remembered = memory.0.lock().unwrap().remove(&path);
    match (etag(sandbox, &path).await?, remembered) {
        (None, _) | (Some(None), Some(_)) => Ok(()),
        (Some(_), None) => Err(WriteError::Unread),
        (Some(Some(now)), Some(seen)) if now == seen.etag => Ok(()),
        (Some(Some(_)), Some(_)) => Err(WriteError::Changed),
    }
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

    /// A session's tools change a file only as the session last read or wrote it: one that is
    /// there unread, or that another changed since, is left alone until it is read again; a
    /// new file is made, and what a tool wrote it goes on from. With no session, a file is
    /// written whatever it is.
    #[tokio::test]
    async fn test_a_file_is_changed_only_as_it_was_last_seen() {
        let sandbox = crate::test_sandbox().await;
        let (a, b) = (FileMemory::default(), FileMemory::default());
        let wrote = |memory: &FileMemory, path: &'static str, content: &'static str| {
            let (sandbox, memory) = ((*sandbox).clone(), memory.clone());
            async move { seeing(memory, "c1".to_owned(), write(&sandbox, path, content)).await }
        };
        let noted = |memory: &FileMemory, path: &'static str| {
            let (sandbox, memory) = ((*sandbox).clone(), memory.clone());
            async move {
                let read = seeing(memory, "r1".to_owned(), read_noting(&sandbox, path)).await;
                String::from_utf8(read.unwrap()).unwrap()
            }
        };
        const PATH: &str = "/work/shared/notes.txt";

        // A new file is made, with its directory, and written on from there.
        wrote(&a, PATH, "one").await.unwrap();
        wrote(&a, PATH, "two").await.unwrap();
        assert_eq!(
            a.seen()["work/shared/notes.txt"].read_by.as_deref(),
            Some("c1")
        );

        // Another session has not read it, then has; the first's next write finds it changed.
        assert!(matches!(
            wrote(&b, PATH, "x").await,
            Err(WriteError::Unread)
        ));
        assert_eq!(noted(&b, PATH).await, "two");
        wrote(&b, PATH, "three").await.unwrap();
        assert!(matches!(
            wrote(&a, PATH, "y").await,
            Err(WriteError::Changed)
        ));
        assert!(matches!(
            wrote(&a, PATH, "y").await,
            Err(WriteError::Unread)
        ));
        assert_eq!(noted(&a, PATH).await, "three");
        wrote(&a, PATH, "four").await.unwrap();
        assert_eq!(read(&sandbox, PATH).await.unwrap(), b"four");

        // What a command or no session's tool wrote is a change as any other's.
        write(&sandbox, PATH, "the fifth").await.unwrap();
        assert!(matches!(
            wrote(&a, PATH, "z").await,
            Err(WriteError::Changed)
        ));

        // Removing goes by the same memory, which then lets the file go.
        let check = |memory: &FileMemory| {
            let (sandbox, memory) = ((*sandbox).clone(), memory.clone());
            async move { seeing(memory, "c2".to_owned(), check_seen(&sandbox, PATH)).await }
        };
        assert!(matches!(check(&a).await, Err(WriteError::Unread)));
        noted(&a, PATH).await;
        check(&a).await.unwrap();
        assert!(a.seen().is_empty());
        check_seen(&sandbox, PATH).await.unwrap();
    }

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
