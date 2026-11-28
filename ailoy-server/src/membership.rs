//! [`FileMembership`]: the projects, each with its members, as a file in its own directory.
//!
//! ```text
//! <root>/<name>/project.json
//! ```
//!
//! A project's name is a path segment as it is: no name a project may have is `.` or `..`, nor
//! holds a separator. The rest of its directory is its [`FileStore`](crate::store::FileStore)'s.

use std::{
    io,
    path::{Path, PathBuf},
};

use ailoy_core::project::is_project_name;
use ailoy_runner::membership::{Membership, ProjectRecord};
use anyhow::Context as _;
use futures::future::{BoxFuture, FutureExt as _};
use tokio::sync::Mutex;

/// The projects kept as files under a directory, one writer at a time.
pub struct FileMembership {
    root: PathBuf,
    /// Held by each change, so that two projects are not made of one name.
    writing: Mutex<()>,
}

impl FileMembership {
    /// The projects under `root`, made as it is first written.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        FileMembership {
            root: root.into(),
            writing: Mutex::new(()),
        }
    }

    /// `f` of the root, on a thread that may block, holding the writer's lock if `writes`.
    fn run<'a, T: Send + 'static>(
        &'a self,
        writes: bool,
        f: impl FnOnce(&Path) -> anyhow::Result<T> + Send + 'static,
    ) -> BoxFuture<'a, anyhow::Result<T>> {
        let root = self.root.clone();
        async move {
            let _writing = match writes {
                true => Some(self.writing.lock().await),
                false => None,
            };
            tokio::task::spawn_blocking(move || f(&root)).await?
        }
        .boxed()
    }
}

/// Where the project `name` is kept: none, for a name no project may have.
fn path(root: &Path, name: &str) -> Option<PathBuf> {
    is_project_name(name).then(|| root.join(name).join("project.json"))
}

/// The project the file at `path` holds; `None` where there is none.
fn read(path: &Path) -> anyhow::Result<Option<ProjectRecord>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(
            serde_json::from_slice(&bytes)
                .with_context(|| format!("reading {}", path.display()))?,
        )),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

/// Write `project` to the file at `path` whole, its directory made if it is not there.
fn write(path: &Path, project: &ProjectRecord) -> anyhow::Result<()> {
    let written = || -> io::Result<()> {
        let dir = path.parent().expect("a file is in a directory");
        std::fs::create_dir_all(dir)?;
        let beside = dir.join(".project.json.tmp");
        std::fs::write(&beside, serde_json::to_vec_pretty(project)?)?;
        std::fs::rename(&beside, path)
    };
    written().with_context(|| format!("writing {}", path.display()))
}

impl Membership for FileMembership {
    fn project<'a>(
        &'a self,
        name: &'a str,
    ) -> BoxFuture<'a, anyhow::Result<Option<ProjectRecord>>> {
        let path = path(&self.root, name);
        self.run(false, move |_| match path {
            Some(path) => read(&path),
            None => Ok(None),
        })
    }

    fn projects(&self) -> BoxFuture<'_, anyhow::Result<Vec<ProjectRecord>>> {
        self.run(false, |root| {
            let entries = match std::fs::read_dir(root) {
                Ok(entries) => entries,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
                Err(e) => return Err(e).with_context(|| format!("reading {}", root.display())),
            };
            let mut all = Vec::new();
            for entry in entries {
                if let Some(project) = read(&entry?.path().join("project.json"))? {
                    all.push(project);
                }
            }
            all.sort_by(|a, b| a.name.cmp(&b.name));
            Ok(all)
        })
    }

    fn create<'a>(&'a self, project: &'a ProjectRecord) -> BoxFuture<'a, anyhow::Result<bool>> {
        let (path, project) = (path(&self.root, &project.name), project.clone());
        self.run(true, move |_| {
            let path = path.context("not a project's name")?;
            if read(&path)?.is_some() {
                return Ok(false);
            }
            write(&path, &project)?;
            Ok(true)
        })
    }

    fn update<'a>(&'a self, project: &'a ProjectRecord) -> BoxFuture<'a, anyhow::Result<bool>> {
        let (path, project) = (path(&self.root, &project.name), project.clone());
        self.run(true, move |_| {
            let Some(path) = path else { return Ok(false) };
            if read(&path)?.is_none() {
                return Ok(false);
            }
            write(&path, &project)?;
            Ok(true)
        })
    }

    fn remove<'a>(&'a self, name: &'a str) -> BoxFuture<'a, anyhow::Result<bool>> {
        let path = path(&self.root, name);
        self.run(true, move |_| {
            let Some(path) = path else { return Ok(false) };
            match std::fs::remove_file(&path) {
                Ok(()) => Ok(true),
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
                Err(e) => Err(e).with_context(|| format!("removing {}", path.display())),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use ailoy_core::project::Role;

    use super::*;

    /// A project is made once under its name, changed in place, listed by name, and removed.
    #[tokio::test]
    async fn test_a_project_is_made_once_changed_and_removed() {
        let dir = tempfile::tempdir().unwrap();
        let membership = FileMembership::new(dir.path());
        let mut acme = ProjectRecord {
            name: "acme".to_owned(),
            members: [("alice".to_owned(), Role::Owner)].into(),
            app_sign_in: None,
        };
        assert!(membership.create(&acme).await.unwrap());
        assert!(!membership.create(&acme).await.unwrap());
        let other = ProjectRecord {
            name: "a.b".to_owned(),
            members: Default::default(),
            app_sign_in: None,
        };
        assert!(membership.create(&other).await.unwrap());
        let bad = ProjectRecord {
            name: "../x".to_owned(),
            members: Default::default(),
            app_sign_in: None,
        };
        assert!(membership.create(&bad).await.is_err());

        acme.members.insert("bob".to_owned(), Role::Member);
        assert!(membership.update(&acme).await.unwrap());
        assert_eq!(membership.project("acme").await.unwrap(), Some(acme));
        let names: Vec<_> = (membership.projects().await.unwrap().into_iter())
            .map(|project| project.name)
            .collect();
        assert_eq!(names, ["a.b", "acme"]);

        assert!(membership.remove("acme").await.unwrap());
        assert!(!membership.remove("acme").await.unwrap());
        assert!(membership.project("acme").await.unwrap().is_none());
    }
}
