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
}
