//! The volumes on a project's virtx, as data: each with the agents whose sandboxes mount it, and
//! the entries of its directories.

use serde::{Deserialize, Serialize};
pub use virtx_core::{DirEntry, Metadata};

use crate::agent::spelled;

/// A volume of the project's virtx: `GET /volumes/`'s item.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VolumeListOutputItem {
    pub name: String,

    /// The bytes its files take on virtx.
    pub size: u64,

    /// The project's agents whose sandboxes mount it, each where.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub agents: Vec<VolumeAgent>,

    /// The name its agents' specs give it, `{user}` in it, where it is one user's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pattern: Option<String>,
}

/// An agent whose sandboxes mount a volume, and where.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VolumeAgent {
    pub agent: String,
    pub path: String,
    pub readonly: bool,
}

/// What `POST /volumes/` takes: the name to keep it under, or none for virtx to pick.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VolumeCreateArgs {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Whether the volume `name` is one `declared`, a sandbox spec's volume name, makes in
/// `project`: itself, or with each `{user}` replaced by `<project>.<user>` for one user, as
/// [`AgentSpec::sandbox_of`](crate::agent::AgentSpec::sandbox_of) spells them.
pub fn is_volume_of(declared: &str, project: &str, name: &str) -> bool {
    let slots = declared.matches("{user}").count();
    if slots == 0 {
        return declared == name;
    }
    // Every slot holds the same user, so its length follows from the name's.
    let fixed = declared.len() - slots * "{user}".len();
    let project = spelled(project);
    let Some(per_slot) = name.len().checked_sub(fixed).map(|n| n / slots) else {
        return false;
    };
    let Some(user_len) = per_slot.checked_sub(project.len() + 1).filter(|n| *n > 0) else {
        return false;
    };
    let start = declared.find("{user}").unwrap() + project.len() + 1;
    let Some(user) = name.get(start..start + user_len) else {
        return false;
    };
    is_spelled(user) && declared.replace("{user}", &format!("{project}.{user}")) == name
}

/// Whether `name` is one [`spelled`] answers: letters, digits and `_xx`.
fn is_spelled(name: &str) -> bool {
    let hex = |b: Option<u8>| b.is_some_and(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    let mut bytes = name.bytes();
    while let Some(b) = bytes.next() {
        let ok = match b {
            b'_' => hex(bytes.next()) && hex(bytes.next()),
            _ => b.is_ascii_alphanumeric(),
        };
        if !ok {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed name is its volume alone; one with `{user}` is each user's of its project.
    #[test]
    fn test_a_volume_of_a_spec_s_name() {
        let cases = [
            ("shared", "p", "shared", true),
            ("shared", "p", "shared2", false),
            ("home-{user}", "p", "home-p.u1", true),
            ("home-{user}", "my.app", "home-my_2eapp.auth0_7ca_5fb", true),
            ("home-{user}", "p", "home-q.u1", false),
            ("home-{user}", "p", "home-p.", false),
            ("home-{user}", "p", "home-p.u-1", false),
            ("home-{user}", "p", "home-p.u_zz", false),
            ("{user}-data", "p", "p.u1-data", true),
            ("{user}-data", "p", "p.u1-data2", false),
            ("{user}/{user}", "p", "p.a/p.a", true),
            ("{user}/{user}", "p", "p.a/p.b", false),
        ];
        for (declared, project, name, expected) in cases {
            let got = is_volume_of(declared, project, name);
            assert_eq!(got, expected, "{declared} {project} {name}");
        }
    }
}
