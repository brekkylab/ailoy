//! Projects on a server, and their members, as the server answers them and what making and
//! changing them takes: what everything a server keeps belongs to, named by each request in
//! [`PROJECT_HEADER`](crate::agent::PROJECT_HEADER), and reached by whom it gives a [`Role`].

use std::cmp::Ordering;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What a member of a project may do there: an `Owner` all a `Member` may, and more, so it
/// orders above it. A role this version does not know orders below both and beside any other
/// such role, so it lets its member do nothing.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Role {
    /// Reaches everything the project keeps: its agents, their sessions, its MCP servers and
    /// its model keys; and reads its members.
    Member,
    /// Also gives and takes members' roles, and removes the project.
    Owner,
    /// One this version does not know, as a server answered it. A server refuses giving a
    /// member one.
    #[serde(untagged)]
    Other(String),
}

impl PartialOrd for Role {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self == other {
            Some(Ordering::Equal)
        } else if matches!((self, other), (Self::Other(_), Self::Other(_))) {
            None
        } else if matches!(self, Self::Other(_)) || *other == Self::Owner {
            Some(Ordering::Less)
        } else {
            Some(Ordering::Greater)
        }
    }
}

/// A project, as the server answers it, with the role of whoever asked: none for the server's
/// admin, who reaches every project.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectListOutputItem {
    /// What names it on the server, unique there.
    pub name: String,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<Role>,
}

/// What making a project takes: `POST /projects/`'s body. Its maker is its owner.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectCreateArgs {
    /// Lower-case letters, digits, `.`, `_` and `-`, starting with neither `.` nor `-`: no
    /// project's on the server.
    pub name: String,
}

/// A member of a project, as the server answers it: the user as the server's sign-in names
/// them, such as an email address, and their role.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectMemberListOutputItem {
    pub user: String,
    pub role: Role,
}

/// What giving a user a role in a project takes: `PUT /projects/{name}/members/{user}`'s body.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectMemberSetArgs {
    pub role: Role,
}

/// How a project's app users sign in: `PUT /projects/{name}/app-auth`'s body, and as the
/// server answers it. An app's user is one whose bearer token is a JSON Web Token `issuer`
/// signed for `audience`, by its `sub`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AppAuth {
    /// The issuer, as its tokens' `iss` has it: an `https` URL, or an `http` one on the server's
    /// loopback, its keys found through the OpenID Connect discovery document under it, which
    /// names it, unless `jwks_uri` is given.
    pub issuer: String,

    /// What the tokens' `aud` is, or holds.
    pub audience: String,

    /// Where the issuer's keys are, as a JWK set: an `https` URL, or an `http` one on the
    /// server's loopback, for an issuer with no discovery document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jwks_uri: Option<String>,
}

impl AppAuth {
    /// The users of `issuer` in tokens for `audience`.
    pub fn new(issuer: impl Into<String>, audience: impl Into<String>) -> AppAuth {
        AppAuth {
            issuer: issuer.into(),
            audience: audience.into(),
            jwks_uri: None,
        }
    }
}

/// Whether `name` can name a project: lower-case letters, digits, `.`, `_` and `-`, at most 64,
/// starting with neither `.` nor `-`.
pub fn is_project_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && !name.starts_with(['.', '-'])
        && (name.bytes()).all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_a_role_is_spelled_in_lower_case_and_an_owner_outranks_a_member() {
        assert_eq!(serde_json::to_value(Role::Owner).unwrap(), "owner");
        assert!(Role::Owner > Role::Member);
    }

    #[test]
    fn test_a_role_this_version_does_not_know_is_kept_and_ranks_below_a_member() {
        let role: Role = serde_json::from_value(serde_json::json!("viewer")).unwrap();
        assert_eq!(role, Role::Other("viewer".into()));
        assert_eq!(serde_json::to_value(&role).unwrap(), "viewer");
        assert!(role < Role::Member && role < Role::Owner);
        assert!(Role::Member > role && Role::Owner > role);
        let writer = Role::Other("writer".into());
        assert_eq!(role.partial_cmp(&writer), None);
        assert_eq!(writer.partial_cmp(&role), None);
    }

    #[test]
    fn test_a_project_s_name_is_lower_case_and_a_path_segment() {
        for name in ["default", "acme-2", "a.b_c"] {
            assert!(is_project_name(name), "{name}");
        }
        for name in ["", "Acme", ".hidden", "-x", "a/b", "..", &"x".repeat(65)] {
            assert!(!is_project_name(name), "{name}");
        }
    }
}
