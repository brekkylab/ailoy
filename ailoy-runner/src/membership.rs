//! Who reaches a project: [`Caller`], who a request to the admin's API is from, and
//! [`Membership`], the projects a server has and each one's members, as the server keeps them:
//! in memory ([`MemoryMembership`]), in files or in a database. What a caller may do in a
//! project is its role there, which [`Projects`](crate::project::Projects) asks of it.

use std::{collections::BTreeMap, sync::Mutex};

use ailoy_core::project::{AppAuth, Role};
use futures::future::{BoxFuture, FutureExt as _};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

/// Who a request to the admin's API is from: the server's admin, who reaches every project, or
/// a user the server's sign-in names, who reaches the projects they have a role in.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Caller {
    Admin,
    User(String),
}

impl Caller {
    /// Whether this caller may do in `project` what takes `role`: the admin anything, a user
    /// what their role there is at least `role` for.
    pub fn may(&self, project: &ProjectRecord, role: Role) -> bool {
        match self {
            Caller::Admin => true,
            Caller::User(user) => project.members.get(user).is_some_and(|had| *had >= role),
        }
    }
}

/// A project as its server keeps it: its name, each member's role, by user, and how its app
/// users sign in. One the admin made may have no members.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectRecord {
    pub name: String,
    #[serde(default)]
    pub members: BTreeMap<String, Role>,
    /// How its app users sign in: none lets no app's user in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_auth: Option<AppAuth>,
}

/// The projects a server has, each with its members. An `Err` is the keeper's own failure, not
/// a refusal: what is not there is `None`, or `false`.
pub trait Membership: Send + Sync {
    /// The project `name`.
    fn project<'a>(&'a self, name: &'a str)
    -> BoxFuture<'a, anyhow::Result<Option<ProjectRecord>>>;

    /// Every project, by name.
    fn projects(&self) -> BoxFuture<'_, anyhow::Result<Vec<ProjectRecord>>>;

    /// Keep `project` as a new one: `false`, keeping nothing, where one has its name.
    fn create<'a>(&'a self, project: &'a ProjectRecord) -> BoxFuture<'a, anyhow::Result<bool>>;

    /// Keep `project` in place of the one of its name: `false`, keeping nothing, where there is
    /// none.
    fn update<'a>(&'a self, project: &'a ProjectRecord) -> BoxFuture<'a, anyhow::Result<bool>>;

    /// Keep the project `name` no longer: `false` where there is none.
    fn remove<'a>(&'a self, name: &'a str) -> BoxFuture<'a, anyhow::Result<bool>>;
}

/// Projects kept in memory, gone with the process.
#[derive(Default)]
pub struct MemoryMembership {
    projects: Mutex<IndexMap<String, ProjectRecord>>,
}

impl MemoryMembership {
    /// The projects `names`, each with no members.
    pub fn of(names: impl IntoIterator<Item = impl Into<String>>) -> MemoryMembership {
        let projects = names.into_iter().map(|name| {
            let name = name.into();
            let members = BTreeMap::new();
            let project = ProjectRecord {
                name: name.clone(),
                members,
                app_auth: None,
            };
            (name, project)
        });
        MemoryMembership {
            projects: Mutex::new(projects.collect()),
        }
    }

    /// Answer `f` of the projects, as a future that is ready.
    fn with<'a, T: Send + 'a>(
        &'a self,
        f: impl FnOnce(&mut IndexMap<String, ProjectRecord>) -> T,
    ) -> BoxFuture<'a, anyhow::Result<T>> {
        let answer = f(&mut self.projects.lock().unwrap());
        futures::future::ready(Ok(answer)).boxed()
    }
}

impl Membership for MemoryMembership {
    fn project<'a>(
        &'a self,
        name: &'a str,
    ) -> BoxFuture<'a, anyhow::Result<Option<ProjectRecord>>> {
        self.with(|projects| projects.get(name).cloned())
    }

    fn projects(&self) -> BoxFuture<'_, anyhow::Result<Vec<ProjectRecord>>> {
        self.with(|projects| {
            let mut all: Vec<_> = projects.values().cloned().collect();
            all.sort_by(|a, b| a.name.cmp(&b.name));
            all
        })
    }

    fn create<'a>(&'a self, project: &'a ProjectRecord) -> BoxFuture<'a, anyhow::Result<bool>> {
        self.with(|projects| match projects.contains_key(&project.name) {
            true => false,
            false => {
                projects.insert(project.name.clone(), project.clone());
                true
            }
        })
    }

    fn update<'a>(&'a self, project: &'a ProjectRecord) -> BoxFuture<'a, anyhow::Result<bool>> {
        self.with(|projects| match projects.get_mut(&project.name) {
            Some(kept) => {
                *kept = project.clone();
                true
            }
            None => false,
        })
    }

    fn remove<'a>(&'a self, name: &'a str) -> BoxFuture<'a, anyhow::Result<bool>> {
        self.with(|projects| projects.shift_remove(name).is_some())
    }
}
