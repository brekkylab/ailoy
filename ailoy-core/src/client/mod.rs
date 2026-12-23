//! The two clients of an Ailoy server: [`Client`], for the code that manages it, the agents it
//! keeps and their sessions, and [`AppClient`], for an app's user, who reaches the one session
//! they start with its grant alone. Each reaches a server in this process (`embed`, the `embed`
//! feature) or one at a URL (`connect`); a `Client` also a child process (`spawn`).

mod admin;
mod app;

pub use admin::Client;
pub use app::AppClient;
use futures::{Stream, StreamExt as _};
use http_over_x::{Error, Members, full, http, json, refused};
use sse_stream::SseStream;

use crate::{
    agent::{Accepted, SessionEvent},
    message::{Message, MessageDeltaOutput},
};

/// Run one turn of the session at `path` on `query`, through `inner`, and stream what it
/// produces, one delta each, ending on the error a turn that fails partway ends with. If
/// `interrupt`, the turn the session has running is cancelled first.
///
/// The session is subscribed to first, then `query` is sent with a request id of its own: what
/// is streamed is the output of the turn that names it, as it begins or takes `query` while it
/// runs. An answer its call takes where it waits streams nothing.
fn run_stream<'a>(
    inner: &'a http_over_x::Client,
    path: String,
    query: &Message,
    interrupt: bool,
) -> impl Stream<Item = Result<MessageDeltaOutput, Error>> + Send + 'a {
    let body = serde_json::to_vec(query);
    async_stream::try_stream! {
        let body = body.map_err(|e| Error::Client(e.to_string()))?;
        let mut events = Box::pin(session_events(inner, format!("{path}/events")));
        // The snapshot comes once the subscription is in place.
        match events.next().await {
            Some(Ok(SessionEvent::Snapshot { .. })) => {}
            Some(Err(e)) => Err(e)?,
            _ => Err(Error::Transport(format!("no snapshot from {path}/events")))?,
        }
        let request = uuid::Uuid::new_v4().simple().to_string();
        let sent = http::Request::post(&path)
            .header(http::header::ACCEPT, "application/json")
            .header(http::header::CONTENT_TYPE, "application/json")
            .header(crate::model::INTERRUPT_HEADER, interrupt.to_string())
            .header(crate::model::REQUEST_HEADER, &request)
            .body(full(body))
            .map_err(|e| Error::Client(format!("not a request: {e}")))?;
        let response = inner.send(sent).await?;
        let response = match response.status().is_success() {
            true => response,
            false => Err(refused(response).await)?,
        };
        let accepted: Accepted = json(response).await?;
        if accepted.request.is_some() {
            let mut mine = false;
            loop {
                let Some(event) = events.next().await else {
                    Err(Error::Transport(format!("{path}/events ended before its turn did")))?;
                    break;
                };
                match event? {
                    SessionEvent::TurnStarted { requests } | SessionEvent::Took { requests }
                        if requests.contains(&request) =>
                    {
                        mine = true
                    }
                    SessionEvent::Output(delta) if mine => yield delta,
                    SessionEvent::TurnEnded if mine => break,
                    SessionEvent::TurnFailed { code, message, requests, waiting } => {
                        if mine || requests.contains(&request) {
                            Err(stopped(&code, &message))?;
                        }
                        if waiting.contains(&request) {
                            let message = format!("the turn before this one did not end: {message}");
                            Err(stopped(&code, &message))?;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// What happens at `path`, through `inner`, from now until the stream is dropped or the server
/// ends it: each event's name, none for a turn's output, and its data.
fn events<'a>(
    inner: &'a http_over_x::Client,
    path: String,
) -> impl Stream<Item = Result<(Option<String>, serde_json::Value), Error>> + Send + 'a {
    async_stream::try_stream! {
        let request = http::Request::get(&path)
            .header(http::header::ACCEPT, "text/event-stream")
            .body(full(Vec::new()))
            .map_err(|e| Error::Client(format!("not a request: {e}")))?;
        let response = inner.send(request).await?;
        let response = match response.status().is_success() {
            true => response,
            false => Err(refused(response).await)?,
        };
        let mut events = SseStream::new(response.into_body());
        while let Some(event) = events.next().await {
            let event = event.map_err(|e| Error::Transport(format!("reading {path}: {e}")))?;
            let Some(data) = event.data else {
                continue;
            };
            let data = serde_json::from_str(&data).map_err(|e| Error::Client(e.to_string()))?;
            yield (event.event, data);
        }
    }
}

/// [`events`] of a session, those this client knows.
fn session_events<'a>(
    inner: &'a http_over_x::Client,
    path: String,
) -> impl Stream<Item = Result<SessionEvent, Error>> + Send + 'a {
    events(inner, path).filter_map(|event| async move {
        match event {
            Ok((name, data)) => SessionEvent::of(name.as_deref(), data).map(Ok),
            Err(e) => Some(Err(e)),
        }
    })
}

/// The error a turn ended on partway, of the `code` and `message` of its `error` event.
fn stopped(code: &str, message: &str) -> Error {
    Error::Status(500, format!("{code}: {message}"), Members::new())
}
