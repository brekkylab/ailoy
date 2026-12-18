use std::{collections::HashMap, sync::Mutex};

use ailoy_core::{
    message::{Message, Part, Role},
    swarm::{MessageTag, MessengerReadArgs, MessengerReadOutput, SwarmMessage},
};

/// Whom every member but the writer is named by, in a message's text.
pub const ALL: &str = "all";

/// The name a message of the app's is from.
pub const APP: &str = "app";

/// How many messages a read answers with, unless told.
const DEFAULT_LIMIT: usize = 50;

/// Who writes a message, which decides the tags it may carry.
#[derive(Clone, Copy, Debug)]
pub enum Author<'a> {
    /// The member of this name: `note` and `result`.
    Member(&'a str),
    /// The app, or the runner writing the guide for it: `guide`, `note` and `result`.
    App,
    /// The task list, for the member or the app that changed a task: `task`.
    Tasks(&'a str),
}

impl Author<'_> {
    /// The name its messages are from.
    fn name(&self) -> &str {
        match self {
            Author::Member(name) | Author::Tasks(name) => name,
            Author::App => APP,
        }
    }

    fn may_tag(&self, tag: &MessageTag) -> bool {
        match (self, tag) {
            (Author::Tasks(_), tag) => *tag == MessageTag::Task,
            (_, MessageTag::Note | MessageTag::Result) => true,
            (Author::App, MessageTag::Guide) => true,
            _ => false,
        }
    }
}

/// Told each member a message names, with the notification for its queue.
type Notify = Box<dyn Fn(&str, Message) + Send + Sync>;

/// A swarm's messenger: the messages its members and the app write, in the order written,
/// none changed or removed, and how far each member has read. A member a message names as
/// `@name` in its text is notified of it.
pub struct Messenger {
    members: Vec<String>,
    notify: Notify,
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    messages: Vec<SwarmMessage>,
    /// The index of the last message each member has read, by its name.
    read: HashMap<String, u64>,
}

impl Messenger {
    /// A messenger with no message, of the members `members`, each told of a message that
    /// names it through `notify`.
    pub fn new(
        members: impl IntoIterator<Item = impl Into<String>>,
        notify: impl Fn(&str, Message) + Send + Sync + 'static,
    ) -> Messenger {
        Messenger {
            members: members.into_iter().map(Into::into).collect(),
            notify: Box::new(notify),
            inner: Default::default(),
        }
    }

    /// Write `text`, marked with `tags`, as `author`'s, and notify the members it names.
    /// Refused, with why, for a tag `author` may not mark a message with.
    pub fn post(
        &self,
        author: Author<'_>,
        tags: Vec<MessageTag>,
        text: &str,
    ) -> Result<SwarmMessage, String> {
        if let Some(tag) = tags.iter().find(|tag| !author.may_tag(tag)) {
            let tag = serde_json::to_value(tag).unwrap_or_default();
            let from = author.name();
            return Err(format!("'{from}' may not tag a message {tag}"));
        }
        let message = {
            let mut inner = self.inner.lock().unwrap();
            let message = SwarmMessage {
                index: inner.messages.len() as u64 + 1,
                time: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
                from: author.name().to_owned(),
                tags,
                text: text.to_owned(),
            };
            inner.messages.push(message.clone());
            message
        };
        for member in self.named(&message) {
            (self.notify)(member, notification(&message));
        }
        Ok(message)
    }

    /// The messages `args` asks for, in order. With no `after`, `reader`, a member, gets those
    /// it has not read, and has read them then; with a `tag` alone it has read nothing more.
    /// The app, no `reader`, reads from the first.
    pub fn read(&self, reader: Option<&str>, args: &MessengerReadArgs) -> MessengerReadOutput {
        let mut inner = self.inner.lock().unwrap();
        let unread = reader.and_then(|reader| inner.read.get(reader).copied());
        let after = args.after.unwrap_or(unread.unwrap_or(0));
        let limit = args.limit.unwrap_or(DEFAULT_LIMIT);
        let mut asked = (inner.messages.iter())
            .filter(|message| message.index > after)
            .filter(|message| (args.tag.as_ref()).is_none_or(|tag| message.tags.contains(tag)));
        let messages: Vec<_> = asked.by_ref().take(limit).cloned().collect();
        let more = asked.next().is_some();

        if let (Some(reader), None, None, Some(last)) =
            (reader, args.after, &args.tag, messages.last())
        {
            inner.read.insert(reader.to_owned(), last.index);
        }
        MessengerReadOutput { messages, more }
    }

    /// The members `message` names in its text, each once, but for the one it is from.
    fn named(&self, message: &SwarmMessage) -> Vec<&str> {
        let mentions: Vec<&str> = mentions(&message.text).collect();
        let named = |member: &&String| {
            let all = mentions.contains(&ALL);
            **member != message.from && (all || mentions.contains(&member.as_str()))
        };
        (self.members.iter().filter(named))
            .map(String::as_str)
            .collect()
    }
}

/// Whether `c` may be in a member's name.
pub fn is_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '-' || c == '_'
}

/// Each name `text` has after an `@` that begins a word.
fn mentions(text: &str) -> impl Iterator<Item = &str> {
    text.match_indices('@').filter_map(move |(at, _)| {
        let begins = text[..at]
            .chars()
            .next_back()
            .is_none_or(|c| !is_name_char(c));
        let rest = &text[at + 1..];
        let end = rest.find(|c| !is_name_char(c)).unwrap_or(rest.len());
        (begins && end > 0).then(|| &rest[..end])
    })
}

/// What a member `message` names gets in its queue: its index, who it is from and its tags,
/// then its text.
fn notification(message: &SwarmMessage) -> Message {
    let mut head = format!("[messenger #{} from {}", message.index, message.from);
    for tag in &message.tags {
        let tag = serde_json::to_value(tag).unwrap_or_default();
        head.push_str(&format!(", {}", tag.as_str().unwrap_or_default()));
    }
    let text = format!("{head}]\n{}", message.text);
    Message::new(Role::User).with_contents([Part::text(text)])
}
