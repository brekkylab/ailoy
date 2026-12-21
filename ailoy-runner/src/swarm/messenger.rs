use std::{
    collections::{BTreeMap, HashMap},
    sync::Mutex,
};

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

    /// Whether it may mark a message with `tag`, of the tags a member may use `tags`.
    fn may_tag(&self, tag: &MessageTag, tags: &[MessageTag]) -> bool {
        match (self, tag) {
            (Author::Tasks(_), tag) => *tag == MessageTag::Task,
            (Author::App, MessageTag::Guide) => true,
            (_, MessageTag::Guide | MessageTag::Task) => false,
            (_, tag) => tags.contains(tag),
        }
    }
}

/// Told each member a message names, with the notification for its queue.
type Notify = Box<dyn Fn(&str, Message) + Send + Sync>;

/// Told each message as it is written, in the order written.
type Posted = Box<dyn Fn(&SwarmMessage) + Send + Sync>;

/// A swarm's messenger: the messages its members and the app write, in the order written,
/// none changed or removed, and how far each member has read. A member a message names as
/// `@name` in its text is notified of it.
pub struct Messenger {
    members: Vec<String>,
    /// The tags a message may carry, beyond `guide` and `task`.
    tags: Vec<MessageTag>,
    notify: Notify,
    posted: Option<Posted>,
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
            tags: vec![MessageTag::Note, MessageTag::Result],
            notify: Box::new(notify),
            posted: None,
            inner: Default::default(),
        }
    }

    /// Let a message carry the tags `tags`, beyond `guide` and `task`, in place of `note` and
    /// `result`.
    pub fn with_tags(mut self, tags: impl IntoIterator<Item = MessageTag>) -> Self {
        self.tags = tags.into_iter().collect();
        self
    }

    /// Tell `posted` each message as it is written, in the order written, before any member
    /// it names is notified.
    pub fn on_post(mut self, posted: impl Fn(&SwarmMessage) + Send + Sync + 'static) -> Self {
        self.posted = Some(Box::new(posted));
        self
    }

    /// Begin with `messages`, as written before, and each member as far as `read` says it
    /// read: none of them is told as written again, nor notifies anyone.
    pub fn restored(self, messages: Vec<SwarmMessage>, read: BTreeMap<String, u64>) -> Self {
        *self.inner.lock().unwrap() = Inner {
            messages,
            read: read.into_iter().collect(),
        };
        self
    }

    /// The index of the last message each member has read, by its name.
    pub fn positions(&self) -> BTreeMap<String, u64> {
        let inner = self.inner.lock().unwrap();
        (inner.read.iter())
            .map(|(member, index)| (member.clone(), *index))
            .collect()
    }

    /// Write `text`, marked with `tags`, as `author`'s, and notify the members it names.
    /// Refused, with why, for a tag `author` may not mark a message with.
    pub fn post(
        &self,
        author: Author<'_>,
        tags: Vec<MessageTag>,
        text: &str,
    ) -> Result<SwarmMessage, String> {
        if let Some(tag) = tags.iter().find(|tag| !author.may_tag(tag, &self.tags)) {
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
            // Under the lock, so that the messages are told in the order of their indexes.
            if let Some(posted) = &self.posted {
                posted(&message);
            }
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

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use super::*;

    type Notified = Arc<Mutex<Vec<(String, String)>>>;

    /// A messenger of `a`, `b` and `c`, and each notification it sends, as the member and
    /// the text.
    pub(crate) fn messenger() -> (Messenger, Notified) {
        let notified = Notified::default();
        let noting = notified.clone();
        let messenger = Messenger::new(["a", "b", "c"], move |member: &str, message: Message| {
            let text = message.contents[0].as_text().unwrap().to_owned();
            noting.lock().unwrap().push((member.to_owned(), text));
        });
        (messenger, notified)
    }

    fn read(
        after: Option<u64>,
        limit: Option<usize>,
        tag: Option<MessageTag>,
    ) -> MessengerReadArgs {
        MessengerReadArgs { after, limit, tag }
    }

    fn indexes(output: &MessengerReadOutput) -> Vec<u64> {
        output
            .messages
            .iter()
            .map(|message| message.index)
            .collect()
    }

    #[test]
    fn test_messages_are_numbered_as_written_and_read_in_that_order() {
        let (messenger, _) = messenger();
        for (author, text) in [(Author::Member("a"), "one"), (Author::App, "two")] {
            messenger.post(author, Vec::new(), text).unwrap();
        }
        let note = vec![MessageTag::Note];
        messenger.post(Author::Member("b"), note, "three").unwrap();

        let all = messenger.read(None, &read(None, None, None));
        let said: Vec<_> = (all.messages.iter())
            .map(|m| (m.index, m.from.as_str(), m.text.as_str()))
            .collect();
        assert_eq!(
            said,
            [(1, "a", "one"), (2, "app", "two"), (3, "b", "three")]
        );
        assert!(!all.more);

        let some = messenger.read(Some("c"), &read(Some(1), Some(1), None));
        assert_eq!((indexes(&some), some.more), (vec![2], true));
        let notes = messenger.read(None, &read(None, None, Some(MessageTag::Note)));
        assert_eq!(indexes(&notes), [3]);
    }

    /// A read with no index gives a member what it has not read and remembers how far it got;
    /// one with an index or a tag moves nothing.
    #[test]
    fn test_a_member_reads_on_from_where_it_got() {
        let (messenger, _) = messenger();
        for text in ["one", "two", "three"] {
            messenger
                .post(Author::Member("a"), Vec::new(), text)
                .unwrap();
        }
        let first = messenger.read(Some("b"), &read(None, Some(2), None));
        assert_eq!((indexes(&first), first.more), (vec![1, 2], true));
        messenger.read(Some("b"), &read(Some(0), None, None));
        messenger.read(Some("b"), &read(None, None, Some(MessageTag::Note)));

        messenger
            .post(Author::Member("b"), Vec::new(), "four")
            .unwrap();
        let second = messenger.read(Some("b"), &read(None, None, None));
        assert_eq!(indexes(&second), [3, 4]);
        assert!(
            messenger
                .read(Some("b"), &read(None, None, None))
                .messages
                .is_empty()
        );
    }

    /// Messages written at once get an index each, and are told as written in that order.
    #[test]
    fn test_messages_written_at_once_are_told_in_the_order_of_their_indexes() {
        let told = Arc::new(Mutex::new(Vec::new()));
        let telling = told.clone();
        let messenger = Messenger::new(["a", "b"], |_: &str, _: Message| {})
            .on_post(move |message| telling.lock().unwrap().push(message.index));
        std::thread::scope(|scope| {
            for name in ["a", "b", "a", "b"] {
                let messenger = &messenger;
                scope.spawn(move || {
                    for _ in 0..50 {
                        (messenger.post(Author::Member(name), Vec::new(), "x")).unwrap();
                    }
                });
            }
        });
        let all: Vec<u64> = (1..=200).collect();
        assert_eq!(*told.lock().unwrap(), all);
        assert_eq!(
            indexes(&messenger.read(None, &read(None, Some(500), None))),
            all
        );
    }

    #[test]
    fn test_a_tag_is_refused_whom_it_is_not_for() {
        let (messenger, _) = messenger();
        let post = |author, tag| messenger.post(author, vec![tag], "x").is_ok();
        assert!(post(Author::Member("a"), MessageTag::Note));
        assert!(post(Author::Member("a"), MessageTag::Result));
        assert!(!post(Author::Member("a"), MessageTag::Guide));
        assert!(!post(Author::Member("a"), MessageTag::Task));
        assert!(!post(Author::Member("a"), MessageTag::Other("todo".into())));
        assert!(post(Author::App, MessageTag::Guide));
        assert!(!post(Author::App, MessageTag::Task));
        assert!(post(Author::Tasks("a"), MessageTag::Task));
        assert!(!post(Author::Tasks("a"), MessageTag::Note));
        assert_eq!(
            messenger.read(None, &read(None, None, None)).messages.len(),
            4
        );
    }

    /// The members a text names are notified, each once and never the writer; a name that is
    /// no member's is plain text.
    #[test]
    fn test_the_members_a_message_names_are_notified() {
        let (messenger, notified) = messenger();
        let post = |author, text| {
            messenger.post(author, Vec::new(), text).unwrap();
            let notified = std::mem::take(&mut *notified.lock().unwrap());
            notified
                .into_iter()
                .map(|(member, _)| member)
                .collect::<Vec<_>>()
        };
        assert!(post(Author::Member("a"), "nobody is named").is_empty());
        assert_eq!(post(Author::Member("a"), "@b look, @b. And @a"), ["b"]);
        assert_eq!(post(Author::Member("a"), "@all read #1"), ["b", "c"]);
        assert_eq!(post(Author::App, "(@c) and @all"), ["a", "b", "c"]);
        assert!(post(Author::Member("a"), "@bb, x@b, @ b and @d").is_empty());

        let note = vec![MessageTag::Note];
        messenger.post(Author::Member("c"), note, "@a see").unwrap();
        let (member, text) = notified.lock().unwrap().pop().unwrap();
        assert_eq!(member, "a");
        assert_eq!(text, "[messenger #6 from c, note]\n@a see");
    }
}
