//! A session's user browser: the user's Chrome, which the Ailoy extension connects to the
//! session (`GET /browser`), reached by the sandbox at `10.0.2.2:9222`. The port's target is a
//! listener of this process that serves `/json/version` and the WebSocket [`CDP_PATH`]; the CDP
//! messages of the one client there go to the extension and back as they are.
//!
//! Besides CDP the server sends the extension, as messages with no id: `Ailoy.attached`, with
//! the session's id and the token it reconnects with (`GET /browser?resume=`), first;
//! `Ailoy.ping` every [`PING`]; and `Ailoy.clientConnected` and `Ailoy.clientDisconnected` as
//! the sandbox's client comes and goes.

use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, Weak},
    time::{Duration, Instant},
};

use ailoy_core::browser::{BrowserCode, USER_BROWSER_PORT};
use axum::{
    Json, Router,
    extract::{
        State,
        ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, header},
    response::Response,
    routing::get,
};
use futures::{SinkExt as _, StreamExt as _, channel::mpsc};
use serde_json::json;
use tokio::net::TcpListener;

use crate::tool::CdpEndpoint;

/// The path of the browser's WebSocket on the sandbox's port.
pub(crate) const CDP_PATH: &str = "/devtools/browser/ailoy";

/// How often the extension is sent `Ailoy.ping`: Chrome stops an extension's service worker
/// that has had no message for 30 seconds.
pub(crate) const PING: Duration = Duration::from_secs(20);

/// The close code the extension is sent as its session is removed.
pub(crate) const SESSION_REMOVED: u16 = 4000;
/// The close code the extension is sent as another connects to the session in its place.
pub(crate) const REPLACED: u16 = 4001;
/// The close code for a code, or resume token, that connects to no session.
pub(crate) const UNKNOWN_KEY: u16 = 4003;
/// The close code while too many wrong codes have been sent.
pub(crate) const TOO_MANY_WRONG: u16 = 4029;

/// The characters of a code: Crockford's Base32, which leaves out `I`, `L`, `O` and `U`.
const CODE_ALPHABET: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
/// How many characters a code has.
const CODE_LENGTH: usize = 6;
/// How long a code is valid for.
const CODE_VALID: Duration = Duration::from_secs(10 * 60);
/// How many wrong codes are taken in [`WRONG_WINDOW`] before every code is refused.
const WRONG_CODES: usize = 10;
const WRONG_WINDOW: Duration = Duration::from_secs(60);

/// One session's user browser: the extension connected to it and the sandbox's client, if any,
/// and the way the sandbox reaches it.
#[derive(Default)]
pub(crate) struct UserBrowser {
    peers: Mutex<Peers>,
    reached: tokio::sync::Mutex<Option<Reached>>,
}

#[derive(Default)]
struct Peers {
    extension: Option<Peer>,
    client: Option<Peer>,
    next: u64,
}

/// A WebSocket connected, by what is sent to it.
struct Peer {
    id: u64,
    to: mpsc::UnboundedSender<Message>,
}

/// The port of a sandbox forwarded to a listener of this process.
struct Reached {
    sandbox: String,
    _forwarder: virtx::PortForwarder,
    serving: tokio::task::JoinHandle<()>,
}

impl Drop for Reached {
    fn drop(&mut self) {
        self.serving.abort();
    }
}

/// Which end of the pipe a socket is.
#[derive(Clone, Copy)]
enum Side {
    Extension,
    Client,
}

impl UserBrowser {
    /// Take `socket` as the extension connected to the session `session`, in the place of any
    /// before it, told the token `resume` it reconnects with: answers once it is closed.
    pub(crate) async fn extension(
        self: &Arc<Self>,
        socket: WebSocket,
        session: &str,
        resume: &str,
    ) {
        let (id, queued) = self.join(Side::Extension);
        // The sessions of a client before it were another extension's.
        let _ = self.send(Side::Client, Message::Close(None));
        let attached = json!({"session": session, "resume": resume});
        let _ = self.send(Side::Extension, ailoy("Ailoy.attached", attached));
        pipe(socket, queued, true, |text| {
            let _ = self.send(Side::Client, Message::Text(text));
        })
        .await;
        if self.leave(Side::Extension, id) {
            // Its client reconnects, to the next extension, on its next call.
            let _ = self.send(Side::Client, Message::Close(None));
        }
    }

    /// Take `socket` as the sandbox's client of the browser, in the place of any before it:
    /// answers once it is closed. Closed at once where no extension is connected.
    async fn client(self: &Arc<Self>, mut socket: WebSocket) {
        if !self.connected() {
            let _ = socket
                .send(close(1013, "the user's browser is not connected"))
                .await;
            return;
        }
        let (id, queued) = self.join(Side::Client);
        let _ = self.send(Side::Extension, ailoy("Ailoy.clientConnected", json!({})));
        pipe(socket, queued, false, |text| {
            let _ = self.send(Side::Extension, Message::Text(text));
        })
        .await;
        if self.leave(Side::Client, id) {
            let _ = self.send(
                Side::Extension,
                ailoy("Ailoy.clientDisconnected", json!({})),
            );
        }
    }

    /// Close both ends, the extension's as its session is removed, and the way to the browser.
    pub(crate) async fn end(&self) {
        let _ = self.send(Side::Extension, close(SESSION_REMOVED, "session removed"));
        let _ = self.send(Side::Client, Message::Close(None));
        self.reached.lock().await.take();
    }

    /// Whether an extension is connected.
    fn connected(&self) -> bool {
        self.peers.lock().unwrap().extension.is_some()
    }

    /// A new peer on `side`, by its id and what is queued for it; the one before it closed.
    fn join(&self, side: Side) -> (u64, mpsc::UnboundedReceiver<Message>) {
        let (to, queued) = mpsc::unbounded();
        let mut peers = self.peers.lock().unwrap();
        peers.next += 1;
        let peer = Peer { id: peers.next, to };
        let id = peer.id;
        if let Some(before) = peers.side(side).replace(peer) {
            let _ = before.to.unbounded_send(close(REPLACED, "replaced"));
        }
        (id, queued)
    }

    /// Forget the peer `id` on `side`, answering whether it was still there.
    fn leave(&self, side: Side, id: u64) -> bool {
        let mut peers = self.peers.lock().unwrap();
        let slot = peers.side(side);
        let current = slot.as_ref().is_some_and(|peer| peer.id == id);
        if current {
            *slot = None;
        }
        current
    }

    /// Queue `message` for the peer on `side`: an `Err` where there is none.
    fn send(&self, side: Side, message: Message) -> Result<(), ()> {
        let mut peers = self.peers.lock().unwrap();
        let peer = peers.side(side).as_ref().ok_or(())?;
        peer.to.unbounded_send(message).map_err(|_| ())
    }

    /// The URL of the browser's WebSocket in `sandbox`, its port forwarded here where it is not
    /// yet: an `Err` where no extension is connected.
    async fn reach(self: &Arc<Self>, sandbox: &virtx::Sandbox) -> Result<String, String> {
        if !self.connected() {
            return Err(
                "the user's browser is not connected: the Ailoy extension in their \
                        Chrome is not connected to the session"
                    .to_owned(),
            );
        }
        let mut reached = self.reached.lock().await;
        if reached.as_ref().is_none_or(|r| r.sandbox != sandbox.id()) {
            reached.take();
            let listener = (TcpListener::bind("127.0.0.1:0").await)
                .map_err(|e| format!("taking the sandbox's connections: {e}"))?;
            let at = listener.local_addr().map_err(|e| e.to_string())?;
            let router = cdp_router(Arc::downgrade(self));
            let serving = tokio::spawn(async move {
                let _ = http_over_x::serve_tcp(router, listener).await;
            });
            let at = at.to_string();
            let forwarder = virtx::PortForwarder::open(
                sandbox,
                USER_BROWSER_PORT,
                virtx::PortSide::Local,
                Some(&at),
            );
            let forwarder = forwarder.await.map_err(|e| {
                serving.abort();
                format!("forwarding the sandbox's port {USER_BROWSER_PORT}: {e}")
            })?;
            *reached = Some(Reached {
                sandbox: sandbox.id().to_owned(),
                _forwarder: forwarder,
                serving,
            });
        }
        Ok(format!("ws://10.0.2.2:{USER_BROWSER_PORT}{CDP_PATH}"))
    }
}

impl Peers {
    fn side(&mut self, side: Side) -> &mut Option<Peer> {
        match side {
            Side::Extension => &mut self.extension,
            Side::Client => &mut self.client,
        }
    }
}

impl CdpEndpoint for Arc<UserBrowser> {
    fn reach<'a>(
        &'a self,
        sandbox: &'a virtx::Sandbox,
    ) -> futures::future::BoxFuture<'a, Result<String, String>> {
        Box::pin(UserBrowser::reach(self, sandbox))
    }
}

/// Send what is `queued` to `socket`, and `Ailoy.ping` every [`PING`] where `pings`, and give
/// each text it sends to `came`, until either end closes it.
async fn pipe(
    socket: WebSocket,
    mut queued: mpsc::UnboundedReceiver<Message>,
    pings: bool,
    came: impl Fn(axum::extract::ws::Utf8Bytes),
) {
    let (mut sink, mut stream) = socket.split();
    let write = async {
        let mut every = tokio::time::interval_at(tokio::time::Instant::now() + PING, PING);
        loop {
            let message = tokio::select! {
                message = queued.next() => match message {
                    Some(message) => message,
                    None => break,
                },
                _ = every.tick(), if pings => ailoy("Ailoy.ping", json!({})),
            };
            let closing = matches!(message, Message::Close(_));
            if sink.send(message).await.is_err() || closing {
                break;
            }
        }
    };
    let read = async {
        while let Some(Ok(message)) = stream.next().await {
            match message {
                Message::Text(text) => came(text),
                Message::Close(_) => break,
                _ => {}
            }
        }
    };
    tokio::select! {
        () = write => {}
        () = read => {}
    }
}

fn ailoy(method: &str, params: serde_json::Value) -> Message {
    let message = json!({"method": method, "params": params});
    Message::Text(message.to_string().into())
}

pub(crate) fn close(code: u16, reason: &str) -> Message {
    let reason = reason.to_owned().into();
    Message::Close(Some(CloseFrame { code, reason }))
}

/// What the sandbox's port serves: the browser's version, as Chrome's remote debugging port
/// does, and its WebSocket.
fn cdp_router(browser: Weak<UserBrowser>) -> Router {
    Router::new()
        .route("/json/version", get(version))
        .route(CDP_PATH, get(cdp))
        .with_state(browser)
}

async fn version(headers: HeaderMap) -> Json<serde_json::Value> {
    let host = (headers.get(header::HOST))
        .and_then(|host| host.to_str().ok())
        .unwrap_or("10.0.2.2:9222");
    Json(json!({
        "Browser": "Ailoy/user",
        "Protocol-Version": "1.3",
        "webSocketDebuggerUrl": format!("ws://{host}{CDP_PATH}"),
    }))
}

async fn cdp(State(browser): State<Weak<UserBrowser>>, upgrade: WebSocketUpgrade) -> Response {
    upgrade.on_upgrade(move |socket| async move {
        if let Some(browser) = browser.upgrade() {
            browser.client(socket).await;
        }
    })
}

/// What the extension connects to a session by: codes, each taken once while it is valid, and
/// the tokens it reconnects with; and the wrong ones sent of late.
#[derive(Default)]
pub(crate) struct BrowserKeys {
    keys: HashMap<String, BrowserKey>,
    wrong: VecDeque<Instant>,
}

/// The session a key connects to.
#[derive(Clone)]
pub(crate) struct BrowserKey {
    pub project: String,
    pub agent: String,
    pub session: String,
    /// A code's end; a resume token has none.
    expires: Option<Instant>,
}

impl BrowserKeys {
    /// A new code for the session `session` of the agent `agent` of the project `project`.
    pub(crate) fn code(&mut self, project: &str, agent: &str, session: &str) -> BrowserCode {
        let now = Instant::now();
        (self.keys).retain(|_, key| key.expires.is_none_or(|expires| expires > now));
        let code = loop {
            // Each byte, taken modulo 32, which divides 256, picks a character evenly.
            let random = uuid::Uuid::new_v4();
            let code: String = (random.as_bytes()[..CODE_LENGTH].iter())
                .map(|byte| CODE_ALPHABET[usize::from(byte % 32)] as char)
                .collect();
            if !self.keys.contains_key(&code) {
                break code;
            }
        };
        let key = BrowserKey {
            project: project.to_owned(),
            agent: agent.to_owned(),
            session: session.to_owned(),
            expires: Some(now + CODE_VALID),
        };
        self.keys.insert(code.clone(), key);
        BrowserCode {
            code,
            expires_in: CODE_VALID.as_secs(),
        }
    }

    /// The session `code` connects to, the code taken, with the token that reconnects to it;
    /// or the session the token `resume` reconnects to. An `Err` is the close code and reason.
    pub(crate) fn take(
        &mut self,
        code: Option<&str>,
        resume: Option<&str>,
    ) -> Result<(BrowserKey, String), (u16, &'static str)> {
        let now = Instant::now();
        while self
            .wrong
            .front()
            .is_some_and(|at| now - *at > WRONG_WINDOW)
        {
            self.wrong.pop_front();
        }
        if self.wrong.len() >= WRONG_CODES {
            return Err((
                TOO_MANY_WRONG,
                "too many wrong codes: try again in a minute",
            ));
        }
        let found = match (code, resume) {
            (Some(code), None) => (self.keys.remove(&typed_code(code)))
                .filter(|key| key.expires.is_some_and(|expires| expires > now))
                .map(|key| {
                    let resume = format!(
                        "{}{}",
                        uuid::Uuid::new_v4().simple(),
                        uuid::Uuid::new_v4().simple()
                    );
                    let token = BrowserKey {
                        expires: None,
                        ..key.clone()
                    };
                    self.keys.insert(resume.clone(), token);
                    (key, resume)
                }),
            (None, Some(resume)) => (self.keys.get(resume))
                .filter(|key| key.expires.is_none())
                .map(|key| (key.clone(), resume.to_owned())),
            _ => None,
        };
        found.ok_or_else(|| {
            self.wrong.push_back(now);
            (UNKNOWN_KEY, "the code is wrong or expired")
        })
    }

    /// Forget the token `resume`, of a session no longer kept.
    pub(crate) fn forget(&mut self, resume: &str) {
        self.keys.remove(resume);
    }
}

/// `code` as a code is kept, read as Crockford's Base32 is: in any case, `O` as `0`, `I` and
/// `L` as `1`, and hyphens and spaces left out.
fn typed_code(code: &str) -> String {
    (code.chars())
        .filter(|c| *c != '-' && !c.is_whitespace())
        .map(|c| match c.to_ascii_uppercase() {
            'O' => '0',
            'I' | 'L' => '1',
            c => c,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A code is taken once, for a token taken as often as it is sent; a wrong one counts.
    #[test]
    fn test_a_code_is_taken_once_and_its_token_again() {
        let mut keys = BrowserKeys::default();
        let code = keys.code("p", "a", "s").code;
        let (key, resume) = keys.take(Some(&code), None).ok().unwrap();
        assert_eq!((key.project.as_str(), key.session.as_str()), ("p", "s"));
        assert_eq!(keys.take(Some(&code), None).err().unwrap().0, UNKNOWN_KEY);
        assert_eq!(keys.take(None, Some(&code)).err().unwrap().0, UNKNOWN_KEY);
        for _ in 0..3 {
            let (key, again) = keys.take(None, Some(&resume)).ok().unwrap();
            assert_eq!((key.agent.as_str(), again), ("a", resume.clone()));
        }
        keys.forget(&resume);
        assert_eq!(keys.take(None, Some(&resume)).err().unwrap().0, UNKNOWN_KEY);
    }

    /// A code is six characters of Crockford's Base32, taken as typed in any case, with `O`,
    /// `I` and `L` read as the digits they look like.
    #[test]
    fn test_a_code_is_taken_as_typed() {
        let mut keys = BrowserKeys::default();
        let code = keys.code("p", "a", "s").code;
        assert_eq!(code.len(), CODE_LENGTH);
        assert!(code.bytes().all(|c| CODE_ALPHABET.contains(&c)));
        let typed = format!("{}-{}", &code[..3], &code[3..])
            .to_lowercase()
            .replace('0', "o")
            .replace('1', "l");
        assert!(keys.take(Some(&typed), None).is_ok());
    }

    /// Past [`WRONG_CODES`] wrong codes, every code is refused for a while, a right one too.
    #[test]
    fn test_too_many_wrong_codes_refuse_every_code() {
        let mut keys = BrowserKeys::default();
        let code = keys.code("p", "a", "s").code;
        let wrong = if code == "000000" { "000001" } else { "000000" };
        for _ in 0..WRONG_CODES {
            assert_eq!(keys.take(Some(wrong), None).err().unwrap().0, UNKNOWN_KEY);
        }
        assert_eq!(
            keys.take(Some(&code), None).err().unwrap().0,
            TOO_MANY_WRONG
        );
        keys.wrong.iter_mut().for_each(|at| *at -= WRONG_WINDOW * 2);
        assert!(keys.take(Some(&code), None).is_ok());
    }
}
