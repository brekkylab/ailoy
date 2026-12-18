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
