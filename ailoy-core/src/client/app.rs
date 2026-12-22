use futures::Stream;
use http_over_x::{Auth, Error, http::HeaderMap, segment};

use crate::{
    agent::{AgentState, AppSessionCreateArgs, HistoryPage, HistoryQuery, SessionEvent},
    browser::BrowserCode,
    message::{Message, MessageDeltaOutput},
};

/// One session an app's user starts of an agent a server keeps in a project, as the user, whose
/// credentials it sends with each request, and in the project the `ailoy-project` header among
/// the headers given names, the default project without one: the turns run in it, and its state, through this; and removed,
/// with its sandbox, by [`close`](Self::close), or on a task of its own as this drops. The
/// server lets the user reach their own sessions alone.
pub struct AppClient {
    /// The client of the server, sending the user's credentials; until the session is removed.
    inner: Option<http_over_x::Client>,
    /// The session's id.
    id: String,
}

impl AppClient {
    /// Start a session on the server at `url`, its base `http` or `https` URL, as `args` says,
    /// sending `auth`, the app's user's credentials, and `headers`, whatever else it asks of
    /// each request. Its sandbox is the one the agent's spec names, made on the server's virtx,
    /// mounting the user's own volumes: refused, `401`, for credentials the server's sign-in
    /// names no user by, and as virtx refuses making the sandbox. Must be called inside a tokio
    /// runtime.
    pub async fn connect(
        url: &str,
        auth: Auth,
        headers: HeaderMap,
        args: &AppSessionCreateArgs,
    ) -> Result<AppClient, Error> {
        let inner = http_over_x::Client::connect(url, auth, headers)?;
        AppClient::over(inner, args).await
    }

    /// Serve `service` in this process, and start a session on it as `args` says, talking to
    /// it over an in-memory pipe: `service` is the server's router. No credentials are sent, as
    /// over stdio: a header set on a client given to [`over`](Self::over) is. Must be called
    /// inside a tokio runtime.
    #[cfg(feature = "embed")]
    pub async fn embed<S, B>(service: S, args: &AppSessionCreateArgs) -> Result<AppClient, Error>
    where
        S: tower_service::Service<
                http_over_x::http::Request<hyper::body::Incoming>,
                Response = http_over_x::http::Response<B>,
            > + Clone
            + Send
            + 'static,
        S::Future: Send + 'static,
        S::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
        B: http_body::Body<Data = bytes::Bytes> + Send + 'static,
        B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        AppClient::over(http_over_x::Client::embed(service), args).await
    }

    /// Start a session as `args` says on the server `inner` reaches, however it was made, with
    /// the credentials it sends, over either transport.
    pub async fn over(
        inner: http_over_x::Client,
        args: &AppSessionCreateArgs,
    ) -> Result<AppClient, Error> {
        let made: AgentState = inner.post("/sessions/", args).await?;
        Ok(AppClient {
            inner: Some(inner),
            id: made.id,
        })
    }

    /// The session's id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The session's state.
    pub async fn get_session(&self) -> Result<AgentState, Error> {
        self.inner().get(&self.path()).await
    }

    /// Cancel the turn running in the session: answers once it has none running, its turn's
    /// stream ended on an error of code `cancelled`.
    pub async fn cancel(&self) -> Result<(), Error> {
        let path = format!("{}/cancel", self.path());
        self.inner().post_empty(&path, &()).await
    }

    /// Run one turn on `query`, and stream what it produces: the model's output as it is
    /// generated, and each tool's result whole, one delta each. The server keeps the session's
    /// history once the turn ends, read or not. Sent while the session has a turn running, `query`
    /// waits and what is streamed is the turn that takes it.
    pub fn run_stream<'a>(
        &'a self,
        query: &Message,
    ) -> impl Stream<Item = Result<MessageDeltaOutput, Error>> + Send + 'a {
        super::run_stream(self.inner(), self.path(), query, false)
    }

    /// What happens in the session from now, whoever begins its turns: each turn's start, what
    /// it produces, and its end. Nothing before is sent again, and the stream stays open, with
    /// no turn running too, until dropped or the session is removed.
    pub fn subscribe<'a>(&'a self) -> impl Stream<Item = Result<SessionEvent, Error>> + Send + 'a {
        super::session_events(self.inner(), format!("{}/events", self.path()))
    }

    /// The messages of the session's history that `query` asks for, with their positions there.
    pub async fn get_history(&self, query: &HistoryQuery) -> Result<HistoryPage, Error> {
        (self.inner())
            .get(&super::history_path(&self.path(), query))
            .await
    }

    /// The session as [`subscribe`](Self::subscribe) streams it, with each message of its
    /// history after the position `after`, or from its first, as [`SessionEvent::Kept`], once
    /// each and in order: those kept already, then each as it is kept. Subscribed again from
    /// the last message given as the subscription ends, each time beginning with its snapshot,
    /// until the session is removed.
    pub fn follow<'a>(
        &'a self,
        after: Option<u64>,
    ) -> impl Stream<Item = Result<SessionEvent, Error>> + Send + 'a {
        super::follow(self.inner(), self.path(), after)
    }

    /// [`run_stream`](Self::run_stream), the turn the session has running cancelled first: its
    /// stream ends as cancelled, and the turn on `query` takes its place.
    pub fn interrupt_stream<'a>(
        &'a self,
        query: &Message,
    ) -> impl Stream<Item = Result<MessageDeltaOutput, Error>> + Send + 'a {
        super::run_stream(self.inner(), self.path(), query, true)
    }

    /// A code that connects the Ailoy extension in the user's Chrome to the session, for an
    /// agent whose sandbox's browser is the user's: shown to the user, or put in the link that
    /// opens the extension's `connect.html`.
    pub async fn browser_code(&self) -> Result<BrowserCode, Error> {
        let path = format!("{}/browser/code", self.path());
        self.inner().post(&path, &()).await
    }

    /// Remove the session, and with it its sandbox, answering once they are.
    pub async fn close(mut self) -> Result<(), Error> {
        let inner = self
            .inner
            .take()
            .expect("an app client holds its client until it drops");
        inner.delete(&self.path()).await
    }

    fn inner(&self) -> &http_over_x::Client {
        (self.inner.as_ref()).expect("an app client holds its client until it drops")
    }

    fn path(&self) -> String {
        format!("/sessions/{}", segment(&self.id))
    }
}

/// Removes the session, as [`AppClient::close`] does, on a task of its own: unawaited, and not
/// at all outside a tokio runtime.
impl Drop for AppClient {
    fn drop(&mut self) {
        let Some(inner) = self.inner.take() else {
            return;
        };
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let path = self.path();
        runtime.spawn(async move {
            let _ = inner.delete(&path).await;
        });
    }
}
