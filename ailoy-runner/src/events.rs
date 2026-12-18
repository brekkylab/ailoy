//! What happens in a project's sessions, told to those subscribed to each.

use std::{collections::HashMap, sync::Mutex};

use ailoy_core::agent::SessionEvent;
use futures::{Stream, StreamExt as _};
use tokio::sync::broadcast;

/// How many events one subscribed may fall behind before it misses the oldest.
const BEHIND: usize = 1024;

/// The events of a project's sessions, each sent to those subscribed to its session then. One
/// that falls behind misses what it did not take in time, and goes on from what is next.
#[derive(Default)]
pub struct Events {
    /// Where each session's events are sent, by its id, while any is subscribed to it.
    sessions: Mutex<HashMap<String, broadcast::Sender<SessionEvent>>>,
}

impl Events {
    /// Tell those subscribed to the session `id` of `event`.
    pub fn publish(&self, id: &str, event: SessionEvent) {
        let mut sessions = self.sessions.lock().unwrap();
        if let Some(sender) = sessions.get(id)
            && sender.send(event).is_err()
        {
            // The last subscribed to it is gone.
            sessions.remove(id);
        }
    }

    /// The events of the session `id` from now, until it is [`close`](Self::close)d.
    pub fn subscribe(&self, id: &str) -> impl Stream<Item = SessionEvent> + Send + use<> {
        let mut sessions = self.sessions.lock().unwrap();
        let sender = sessions.entry(id.to_owned());
        let events = sender
            .or_insert_with(|| broadcast::channel(BEHIND).0)
            .subscribe();
        futures::stream::unfold(events, |mut events| async move {
            loop {
                match events.recv().await {
                    Ok(event) => return Some((event, events)),
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => return None,
                }
            }
        })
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

    /// Each one subscribed to a session gets its events from then, in order, and none of
    /// another's; its stream ends as the session is closed.
    #[tokio::test]
    async fn test_those_subscribed_to_a_session_get_its_events() {
        let events = Events::default();
        events.publish("s", SessionEvent::TurnStarted);
        let (mut first, mut second) = (events.subscribe("s"), events.subscribe("s"));
        let mut other = events.subscribe("t");
        events.publish("s", SessionEvent::TurnStarted);
        events.publish("s", SessionEvent::TurnEnded);
        events.publish("t", SessionEvent::TurnEnded);
        events.close("s");
        for stream in [&mut first, &mut second] {
            let got: Vec<_> = stream.map(|event| event.name()).collect().await;
            assert_eq!(got, [Some("turn_started"), Some("turn_ended")]);
        }
        assert_eq!(other.next().await.unwrap().name(), Some("turn_ended"));

        // With none subscribed, an event is sent to no one, and nothing is held for the session.
        drop(other);
        events.publish("t", SessionEvent::TurnEnded);
        assert!(events.sessions.lock().unwrap().is_empty());
    }
}
