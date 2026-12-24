//! A swarm: several agents on one job, each a [`Member`] with a session of its own, sharing a
//! [`Messenger`], which they reach through the tools of [`SwarmTools`](crate::tool::SwarmTools).
//! A [`Project`](crate::project::Project) keeps its swarms while this process runs.

mod messenger;

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

pub use ailoy_core::swarm::{
    Member, MemberInfo, MemberSpec, MessageTag, MessengerPostArgs, MessengerReadArgs,
    MessengerReadOutput, SwarmEvent, SwarmInfo, SwarmMessage, SwarmRecord, SwarmSpec,
    SwarmSpecListOutputItem, SwarmState, TagSpec,
};
use futures::{
    FutureExt as _,
    channel::{mpsc, oneshot},
    future::BoxFuture,
};
#[cfg(test)]
pub(crate) use messenger::tests;
pub use messenger::{ALL, APP, Author, Messenger, is_name_char};

use crate::message::Message;

/// The guide a swarm's messenger starts with, unless given another.
const GUIDE: &str = include_str!("guide.md");

/// What a tool reaches of the swarm its session is a member of.
pub trait SwarmHandle: Send + Sync {
    fn messenger(&self) -> &Messenger;

    /// Wait until what was written and changed so far is kept and those it concerns are told.
    fn settle(&self) -> BoxFuture<'static, ()>;
}

impl SwarmHandle for Messenger {
    fn messenger(&self) -> &Messenger {
        self
    }

    fn settle(&self) -> BoxFuture<'static, ()> {
        futures::future::ready(()).boxed()
    }
}

/// A session as a member of a swarm: what its tools are told of it.
#[derive(Clone)]
pub struct SwarmMember {
    /// The name the member writes and is named by.
    pub name: String,
    pub swarm: Arc<dyn SwarmHandle>,
}

impl std::fmt::Debug for SwarmMember {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwarmMember")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

/// What a swarm hands on, in order, to be kept and to its members' queues.
pub enum Notice {
    /// A message written to its messenger, to keep.
    Keep(SwarmMessage),
    /// The swarm, but its messages, changed: to keep as it is now.
    Save,
    /// `message`, for the queue of the member `member`, once what came before it is kept.
    Notify { member: String, message: Message },
    /// Answered once everything before it is handed on.
    Flush(oneshot::Sender<()>),
}

/// A swarm as it runs: its members, which stay as made, and what they share.
pub struct Swarm {
    pub id: String,
    /// The name of the spec it is made of.
    pub spec: String,
    pub members: Vec<Member>,
    /// The tags its messages may carry, beyond `guide`.
    pub tags: Vec<TagSpec>,
    messenger: Messenger,
    notices: mpsc::UnboundedSender<Notice>,
    /// While set, a message notifies nobody: the swarm is being cancelled.
    quiet: Arc<AtomicBool>,
    /// Why the turns of each member that gave up on them failed, by its name.
    errors: Mutex<HashMap<String, String>>,
    /// Whether it was cancelled, and no member has been told of anything since.
    stopped: AtomicBool,
    /// Whether a member has run since it was last found idle.
    active: AtomicBool,
    /// Told each time it is found idle, to those subscribed to it.
    idled: tokio::sync::broadcast::Sender<()>,
}

impl Swarm {
    /// The swarm `id` of the spec `spec`, of `members`, its messenger started with `guide`, or
    /// the default one, followed by its members and tags, which notifies nobody; and what it
    /// hands on, in order.
    pub fn new(
        id: String,
        spec: String,
        members: Vec<Member>,
        tags: Vec<TagSpec>,
        guide: Option<&str>,
    ) -> (Swarm, mpsc::UnboundedReceiver<Notice>) {
        let guide = format!(
            "{}\n\n{}",
            guide.unwrap_or(GUIDE).trim_end(),
            listed(&members, &tags)
        );
        let record = SwarmRecord {
            id,
            spec,
            members,
            tags,
            ..Default::default()
        };
        let (swarm, handed) = Swarm::restore(record, Vec::new());
        swarm.set_quiet(true);
        (swarm
            .messenger
            .post(Author::App, vec![MessageTag::Guide], &guide))
        .expect("the app's tag");
        swarm.set_quiet(false);
        (swarm, handed)
    }

    /// The swarm kept as `record`, its messenger holding `messages`; and what it hands on, in
    /// order, from now.
    pub fn restore(
        record: SwarmRecord,
        messages: Vec<SwarmMessage>,
    ) -> (Swarm, mpsc::UnboundedReceiver<Notice>) {
        let SwarmRecord {
            id,
            spec,
            members,
            read,
            stopped,
            tags,
        } = record;
        let (notices, handed) = mpsc::unbounded();
        let quiet = Arc::new(AtomicBool::new(false));
        let messenger = {
            let (notices, quiet) = (notices.clone(), quiet.clone());
            let names = members.iter().map(|member| member.name.clone());
            let kept = notices.clone();
            Messenger::new(names, move |member: &str, message: Message| {
                if !quiet.load(Ordering::SeqCst) {
                    let member = member.to_owned();
                    let _ = notices.unbounded_send(Notice::Notify { member, message });
                }
            })
            .with_tags(tags.iter().map(|tag| MessageTag::named(&tag.name)))
            .on_post(move |message| drop(kept.unbounded_send(Notice::Keep(message.clone()))))
            .restored(messages, read)
        };
        let swarm = Swarm {
            id,
            spec,
            members,
            tags,
            messenger,
            notices,
            quiet,
            errors: Default::default(),
            stopped: AtomicBool::new(stopped),
            active: AtomicBool::new(false),
            idled: tokio::sync::broadcast::channel(8).0,
        };
        (swarm, handed)
    }

    /// The member whose session is `session`.
    pub fn member_of(&self, session: &str) -> Option<&Member> {
        self.members.iter().find(|member| member.session == session)
    }

    /// The member `name`.
    pub fn member(&self, name: &str) -> Option<&Member> {
        self.members.iter().find(|member| member.name == name)
    }

    /// Why the turns of the member `name` failed, if it gave up on them and has ended none
    /// since.
    pub fn error(&self, name: &str) -> Option<String> {
        self.errors.lock().unwrap().get(name).cloned()
    }

    /// The member `name` gave up on its turns for `why`, or, with none, ended one.
    pub fn set_error(&self, name: &str, why: Option<String>) {
        let mut errors = self.errors.lock().unwrap();
        match why {
            Some(why) => errors.insert(name.to_owned(), why),
            None => errors.remove(name),
        };
    }

    /// Whether it was cancelled, and no member has been told of anything since.
    pub fn stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    /// It was cancelled, or, not `stopped`, a member is told of something.
    pub fn set_stopped(&self, stopped: bool) {
        self.stopped.store(stopped, Ordering::SeqCst);
    }

    /// A member runs.
    pub fn set_active(&self) {
        self.active.store(true, Ordering::SeqCst);
    }

    /// It is found idle: whether a member ran since it last was, which those subscribed to it
    /// are then told.
    pub fn idled(&self) -> bool {
        let ran = self.active.swap(false, Ordering::SeqCst);
        if ran {
            let _ = self.idled.send(());
        }
        ran
    }

    /// Each time it is found idle from now, until it is dropped.
    pub fn idles(&self) -> impl futures::Stream<Item = ()> + Send + use<> {
        let idled = self.idled.subscribe();
        futures::stream::unfold(idled, |mut idled| async move {
            use tokio::sync::broadcast::error::RecvError;
            match idled.recv().await {
                Ok(()) | Err(RecvError::Lagged(_)) => Some(((), idled)),
                Err(RecvError::Closed) => None,
            }
        })
    }

    /// The swarm as it is kept, as it is now.
    pub fn record(&self) -> SwarmRecord {
        SwarmRecord {
            id: self.id.clone(),
            spec: self.spec.clone(),
            members: self.members.clone(),
            read: self.messenger.positions(),
            stopped: self.stopped(),
            tags: self.tags.clone(),
        }
    }

    /// From now on a message notifies nobody, or, not `quiet`, the members it names again.
    pub fn set_quiet(&self, quiet: bool) {
        self.quiet.store(quiet, Ordering::SeqCst);
    }

    /// Wait until every notice sent so far is handed on.
    pub async fn flush(&self) {
        let (done, flushed) = oneshot::channel();
        if self.notices.unbounded_send(Notice::Flush(done)).is_ok() {
            let _ = flushed.await;
        }
    }
}

impl SwarmHandle for Swarm {
    fn messenger(&self) -> &Messenger {
        &self.messenger
    }

    fn settle(&self) -> BoxFuture<'static, ()> {
        let notices = self.notices.clone();
        async move {
            let (done, settled) = oneshot::channel();
            let sent = notices.unbounded_send(Notice::Save).is_ok()
                && notices.unbounded_send(Notice::Flush(done)).is_ok();
            if sent {
                let _ = settled.await;
            }
        }
        .boxed()
    }
}

/// Why `tags` are not a swarm's tags, if they are not: a name a tag may not have, or two tags
/// of one name.
pub fn check_tags(tags: &[TagSpec]) -> Result<(), String> {
    for (at, tag) in tags.iter().enumerate() {
        let name = tag.name.as_str();
        if name.is_empty() || !name.chars().all(is_name_char) || ["guide", "task"].contains(&name) {
            return Err(format!(
                "{name:?} is no tag's name: letters, digits, '-' and '_', and neither 'guide' \
                 nor 'task'"
            ));
        }
        if tags[..at].iter().any(|other| other.name == name) {
            return Err(format!("two tags are named {name:?}"));
        }
    }
    Ok(())
}

/// Why `members` make no swarm, if they do not: a name no member may have or two have, or no
/// member at all.
pub fn check_members(members: &[MemberSpec]) -> Result<(), String> {
    for (at, member) in members.iter().enumerate() {
        let name = member.name.as_str();
        if name.is_empty() || !name.chars().all(is_name_char) || [ALL, APP].contains(&name) {
            return Err(format!(
                "{name:?} is no member's name: letters, digits, '-' and '_', and neither \
                 'all' nor 'app'"
            ));
        }
        if members[..at].iter().any(|other| other.name == name) {
            return Err(format!("two members are named {name:?}"));
        }
    }
    match members.is_empty() {
        true => Err("a swarm needs a member".to_owned()),
        false => Ok(()),
    }
}

/// What a member's system message says of its swarm: that it has a messenger, to read the
/// guide first, and the member's name.
pub fn system_note(member: &str) -> String {
    format!(
        "You are the member `{member}` of a swarm: several agents working on one job. The \
         swarm has a messenger that every member and the app write to and read, with the tools \
         `messenger_post` and `messenger_read`. Before you do anything else, read the \
         messenger's first message, the guide, with `messenger_read`, and follow it."
    )
}

/// The sections the guide is followed by: the members, and the tags with what each means.
fn listed(members: &[Member], tags: &[TagSpec]) -> String {
    let mut listed = String::from("## Members\n");
    for member in members {
        listed.push_str(&format!("\n- {}", member.name));
    }
    listed.push_str("\n\n## Tags\n");
    if tags.is_empty() {
        listed.push_str("\nA message carries no tag.");
    }
    for tag in tags {
        match tag.means.as_str() {
            "" => listed.push_str(&format!("\n- \"{}\"", tag.name)),
            means => listed.push_str(&format!("\n- \"{}\": {means}", tag.name)),
        }
    }
    listed
}

#[cfg(test)]
mod swarm_tests {
    use super::*;

    #[test]
    fn test_members_need_names_of_their_own() {
        let member = |name: &str| MemberSpec::new(name, "agent");
        assert!(check_members(&[member("a"), member("b")]).is_ok());
        assert!(check_members(&[member("a")]).is_ok());
        assert!(check_members(&[]).is_err());
        for name in ["", "all", "app", "a b", "a@b"] {
            assert!(check_members(&[member(name)]).is_err(), "{name}");
        }
        assert!(check_members(&[member("a"), member("a")]).is_err());
    }

    /// A swarm's messenger starts with the guide, its members and tags listed after it, and
    /// wakes nobody by it.
    #[test]
    fn test_a_swarm_starts_with_its_guide() {
        let member = |name: &str| Member {
            name: name.to_owned(),
            agent: "agent".to_owned(),
            session: format!("s-{name}"),
        };
        let members = vec![member("a"), member("r")];
        let (swarm, mut handed) = Swarm::new(
            "id".to_owned(),
            "spec".to_owned(),
            members.clone(),
            TagSpec::defaults(),
            None,
        );
        let read = swarm.messenger().read(None, &Default::default());
        let guide = &read.messages[0];
        assert_eq!((guide.index, guide.from.as_str()), (1, APP));
        assert_eq!(guide.tags, [MessageTag::Guide]);
        assert!(
            guide
                .text
                .contains("\n\n## Members\n\n- a\n- r\n\n## Tags\n\n- \"note\": "),
            "{}",
            guide.text
        );
        // Handed on to keep, and to notify nobody.
        assert!(matches!(handed.try_recv(), Ok(Notice::Keep(kept)) if kept.index == 1));
        assert!(handed.try_recv().is_err());

        let tags = vec![TagSpec::new("fact", "checked")];
        let (swarm, _) = Swarm::new(
            "id".to_owned(),
            "spec".to_owned(),
            members,
            tags,
            Some("Do as @all say."),
        );
        let read = swarm.messenger().read(None, &Default::default());
        assert_eq!(
            read.messages[0].text,
            "Do as @all say.\n\n## Members\n\n- a\n- r\n\n## Tags\n\n- \"fact\": checked"
        );
        assert_eq!(swarm.member_of("s-r").map(|m| m.name.as_str()), Some("r"));
    }
}
