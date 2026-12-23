//! What happens in a project's sessions, told to those subscribed to each.

use std::{collections::HashMap, sync::Mutex};

use ailoy_core::{
    agent::SessionEvent,
    message::{Delta as _, MessageDeltaOutput},
};
use futures::{Stream, StreamExt as _};
use tokio::sync::broadcast;

/// How many events one subscribed may fall behind before its stream ends.
const BEHIND: usize = 1024;

/// The events of a project's sessions, each sent to those subscribed to its session then. One
/// that falls behind has its stream ended, to subscribe again from a fresh snapshot.
#[derive(Default)]
pub struct Events {
    /// Each session with a turn running or one subscribed, by its id.
    sessions: Mutex<HashMap<String, Live>>,
}

/// A session as its events have told it so far.
#[derive(Default)]
struct Live {
    /// Where its events are sent, while any is subscribed.
    sender: Option<broadcast::Sender<SessionEvent>>,
    running: bool,
    /// The output of the message its model is producing, accumulated.
    partial: Option<MessageDeltaOutput>,
}

impl Live {
    fn note(&mut self, event: &SessionEvent) {
        match event {
            SessionEvent::TurnStarted { .. } => (self.running, self.partial) = (true, None),
            SessionEvent::TurnEnded | SessionEvent::TurnFailed { .. } => {
                (self.running, self.partial) = (false, None)
            }
            SessionEvent::Output(delta) => {
                let acc = self.partial.take().unwrap_or_default();
                self.partial = acc
                    .accumulate(delta.clone())
                    .ok()
                    .filter(|acc| acc.finish_reason.is_none());
            }
            _ => {}
        }
    }
}

impl Events {
    /// Tell those subscribed to the session `id` of `event`.
    pub fn publish(&self, id: &str, event: SessionEvent) {
        let mut sessions = self.sessions.lock().unwrap();
        let live = sessions.entry(id.to_owned()).or_default();
        live.note(&event);
        if let Some(sender) = &live.sender
            && sender.send(event).is_err()
        {
            // The last subscribed to it is gone.
            live.sender = None;
        }
        if live.sender.is_none() && !live.running {
            sessions.remove(id);
        }
    }

    /// The session `id` as of now, then its events from now, until it is
    /// [`close`](Self::close)d or the stream falls behind.
    pub fn subscribe(&self, id: &str) -> impl Stream<Item = SessionEvent> + Send + use<> {
        let mut sessions = self.sessions.lock().unwrap();
        let live = sessions.entry(id.to_owned()).or_default();
        let events = live
            .sender
            .get_or_insert_with(|| broadcast::channel(BEHIND).0)
            .subscribe();
        let snapshot = SessionEvent::Snapshot {
            running: live.running,
            partial: live.partial.clone(),
        };
        let after = futures::stream::unfold(events, |mut events| async move {
            // Lagged or closed, either ends it.
            let event = events.recv().await.ok()?;
            Some((event, events))
        });
        futures::stream::once(async { snapshot })
            .chain(after)
            .boxed()
    }

    /// The session `id` is gone: the streams of those subscribed to it end.
    pub fn close(&self, id: &str) {
        self.sessions.lock().unwrap().remove(id);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ailoy_core::message::{FinishReason, Message, MessageOutput, Part, Role};

    use super::*;

    fn started() -> SessionEvent {
        SessionEvent::TurnStarted {
            requests: vec!["r".to_owned()],
        }
    }

    /// Each one subscribed to a session gets a snapshot, then its events from then, in order,
    /// and none of another's; its stream ends as the session is closed.
    #[tokio::test]
    async fn test_those_subscribed_to_a_session_get_its_events() {
        let events = Events::default();
        events.publish("s", started());
        let (mut first, mut second) = (events.subscribe("s"), events.subscribe("s"));
        let mut other = events.subscribe("t");
        events.publish("s", SessionEvent::TurnEnded);
        for stream in [&mut first, &mut second] {
            let snapshot = stream.next().await.unwrap();
            assert!(matches!(
                snapshot,
                SessionEvent::Snapshot { running: true, .. }
            ));
            assert!(matches!(stream.next().await, Some(SessionEvent::TurnEnded)));
        }
        events.close("s");
        assert!(first.next().await.is_none());
        let snapshot = other.next().await.unwrap();
        assert!(matches!(
            snapshot,
            SessionEvent::Snapshot { running: false, .. }
        ));
        events.close("t");
        assert!(other.next().await.is_none());
    }

    /// A snapshot has the message being produced as far as it is, and none once it is whole.
    #[tokio::test]
    async fn test_a_snapshot_has_the_message_being_produced() {
        let events = Events::default();
        events.publish("s", started());
        let mut delta = MessageDeltaOutput::from(MessageOutput {
            message: Message::new(Role::Assistant).with_contents([Part::text("po")]),
            finish_reason: FinishReason::Stop {},
            usage: None,
        });
        delta.finish_reason = None;
        events.publish("s", SessionEvent::Output(delta.clone()));
        let snapshot = events.subscribe("s").next().await.unwrap();
        let SessionEvent::Snapshot { partial, .. } = snapshot else {
            panic!("{snapshot:?}");
        };
        let partial = serde_json::to_value(partial.unwrap()).unwrap();
        assert_eq!(partial, serde_json::to_value(&delta).unwrap());

        delta.finish_reason = Some(FinishReason::Stop {});
        events.publish("s", SessionEvent::Output(delta));
        let snapshot = events.subscribe("s").next().await.unwrap();
        assert!(matches!(
            snapshot,
            SessionEvent::Snapshot {
                partial: None,
                running: true
            }
        ));
    }

    /// One who subscribes while a message is produced gets it whole: what the snapshot has of
    /// it, then each delta after, with none missed or told twice, wherever it subscribes.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_a_snapshot_and_the_events_after_it_leave_no_gap() {
        const PIECES: usize = 2000;
        let text = |delta: &MessageDeltaOutput| -> String {
            let value = serde_json::to_value(delta).unwrap();
            let contents = value["delta"]["contents"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            contents
                .iter()
                .filter_map(|part| part["text"].as_str())
                .collect()
        };
        let piece = |i: usize, last: bool| {
            let mut delta = MessageDeltaOutput::from(MessageOutput {
                message: Message::new(Role::Assistant).with_contents([Part::text(format!("{i},"))]),
                finish_reason: FinishReason::Stop {},
                usage: None,
            });
            if !last {
                delta.finish_reason = None;
            }
            delta
        };
        let whole: String = (0..PIECES).map(|i| format!("{i},")).collect();

        let events = Arc::new(Events::default());
        events.publish("s", started());
        let publisher = {
            let events = events.clone();
            tokio::spawn(async move {
                for i in 0..PIECES {
                    events.publish("s", SessionEvent::Output(piece(i, i == PIECES - 1)));
                    if i % 50 == 0 {
                        tokio::task::yield_now().await;
                    }
                }
                events.publish("s", SessionEvent::TurnEnded);
            })
        };
        let subscribers: Vec<_> = (0..64)
            .map(|n| {
                let events = events.clone();
                tokio::spawn(async move {
                    for _ in 0..n {
                        tokio::task::yield_now().await;
                    }
                    let mut stream = events.subscribe("s");
                    let Some(SessionEvent::Snapshot { running, partial }) = stream.next().await
                    else {
                        panic!("no snapshot");
                    };
                    // One subscribed after the turn ended is told nothing more.
                    if !running {
                        return (String::new(), false, 0);
                    }
                    let mut seen = partial.as_ref().map(text).unwrap_or_default();
                    let joined = seen.len();
                    // One subscribed once the message was whole sees only the turn's end.
                    let mut finished = false;
                    while let Some(event) = stream.next().await {
                        match event {
                            SessionEvent::Output(delta) => {
                                seen.push_str(&text(&delta));
                                finished = delta.finish_reason.is_some();
                            }
                            SessionEvent::TurnEnded => break,
                            _ => {}
                        }
                    }
                    (seen, finished, joined)
                })
            })
            .collect();
        publisher.await.unwrap();
        let mut midway = 0;
        for subscriber in subscribers {
            let (seen, finished, joined) = subscriber.await.unwrap();
            match finished {
                true => assert_eq!(seen, whole),
                false => assert!(seen.is_empty(), "{seen}"),
            }
            midway += usize::from(joined > 0);
        }
        // Some subscribed partway, their snapshots holding part of the message.
        assert!(midway > 0);
    }

    /// One that falls behind has its stream ended.
    #[tokio::test]
    async fn test_one_that_falls_behind_is_ended() {
        let events = Events::default();
        let mut stream = events.subscribe("s");
        for _ in 0..=BEHIND {
            events.publish("s", SessionEvent::TurnEnded);
        }
        assert!(matches!(
            stream.next().await,
            Some(SessionEvent::Snapshot { .. })
        ));
        assert!(stream.next().await.is_none());
    }
}
