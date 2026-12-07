//! [`Server`]: [`Projects`] served over TCP to a program elsewhere, [`router`] to an app's users
//! on one listener and [`admin_router`] to the code that manages them on another, let in with
//! the admin token alone. What a project keeps is its store's: a server keeps it in files, or a
//! database, by the [`AgentStore`](crate::agent::AgentStore) it sets each project. An app's user is who the project's [`AppAuthenticator`] says, such as [`Jwt`]'s.

use std::{
    future::Future,
    io,
    net::SocketAddr,
    sync::Arc,
    time::{Duration, Instant},
};

use ailoy_core::project::AppAuth;
use anyhow::{Context as _, bail};
use axum::{
    Json, Router,
    extract::{Request, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
};
use futures::future::{BoxFuture, FutureExt as _};
pub use http_over_x::Tls;
use jsonwebtoken::{DecodingKey, Validation, jwk::JwkSet};
use serde_json::{Map, Value, json};
use tokio::{net::TcpListener, sync::Mutex};

use crate::{admin_router, mcp_router, membership::Caller, project::Projects, router};

/// Projects served over TCP, their listeners bound, until they [`run`](Self::run).
pub struct Server {
    projects: Arc<Projects>,
    app: TcpListener,
    admin: TcpListener,
    sign_in: AdminSignIn,
    tls: Option<Tls>,
}

/// Who a request to the admin's listener is from, by the bearer token it sends: the admin, for
/// the admin token, or a user the members' sign-in names.
#[derive(Clone)]
struct AdminSignIn {
    admin_token: Arc<str>,
    /// Who the projects' members are: none lets in the admin alone.
    members: Option<Arc<dyn AppAuthenticator>>,
}

impl AdminSignIn {
    /// The caller `token` names: none, for a token that is neither the admin's nor a member's.
    /// An `Err` is the members' sign-in's own failure.
    async fn caller(&self, token: &str) -> anyhow::Result<Option<Caller>> {
        if same(token.as_bytes(), self.admin_token.as_bytes()) {
            return Ok(Some(Caller::Admin));
        }
        match &self.members {
            Some(members) => Ok(members.authenticate(token).await?.map(Caller::User)),
            None => Ok(None),
        }
    }
}

impl Server {
    /// Bind `listen`, where an app's users reach the sessions they start, and an MCP client their
    /// agents at `/mcp` ([`mcp_router`]), and `admin_listen`,
    /// where the code that manages `projects` reaches them with `admin_token` alone; both over
    /// `tls` where it is given. Refused for an empty token, and for a listener off this
    /// machine's loopback without TLS, as a client sends a token in the clear to no other host.
    pub async fn bind(
        projects: Arc<Projects>,
        listen: SocketAddr,
        admin_listen: SocketAddr,
        admin_token: String,
        tls: Option<Tls>,
    ) -> anyhow::Result<Server> {
        if admin_token.is_empty() {
            bail!("the admin token is empty");
        }
        if tls.is_none() {
            for addr in [listen, admin_listen] {
                if !addr.ip().is_loopback() {
                    bail!("{addr} is not on this machine's loopback: serve it over TLS");
                }
            }
        }
        let bind = |addr: SocketAddr| async move {
            TcpListener::bind(addr)
                .await
                .with_context(|| format!("listening on {addr}"))
        };
        Ok(Server {
            projects,
            app: bind(listen).await?,
            admin: bind(admin_listen).await?,
            sign_in: AdminSignIn {
                admin_token: admin_token.into(),
                members: None,
            },
            tls,
        })
    }

    /// Let in to the admin's listener, beside the admin, each user `members` names by the bearer
    /// token they send, to reach the projects they have a role in.
    pub fn members(mut self, members: Arc<dyn AppAuthenticator>) -> Server {
        self.sign_in.members = Some(members);
        self
    }

    /// Where an app's users reach it.
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.app.local_addr()
    }

    /// Where the code that manages it reaches it.
    pub fn admin_addr(&self) -> io::Result<SocketAddr> {
        self.admin.local_addr()
    }

    /// Serve both listeners until `shutdown` completes. What the provider keeps stays, for a
    /// server started again on its store to go on with. An `Err` is a listener's, or of the
    /// TLS files, read as serving starts.
    pub async fn run(self, shutdown: impl Future<Output = ()>) -> anyhow::Result<()> {
        let app = router(self.projects.clone()).merge(mcp_router(self.projects.clone()));
        let identified = middleware::from_fn_with_state(self.sign_in, identify);
        let admin = admin_router(self.projects).layer(identified);
        let served = async {
            tokio::try_join!(
                serve(app, self.app, self.tls.as_ref()),
                serve(admin, self.admin, self.tls.as_ref()),
            )
        };
        tokio::select! {
            served = served => served.map(|_| ()).map_err(Into::into),
            () = shutdown => Ok(()),
        }
    }
}

async fn serve(router: Router, listener: TcpListener, tls: Option<&Tls>) -> io::Result<()> {
    match tls {
        Some(tls) => http_over_x::serve_tls(router, listener, tls).await,
        None => http_over_x::serve_tcp(router, listener).await,
    }
}

/// Let the request through as the [`Caller`] its bearer token names: the admin, for the admin
/// token, or the user the members' sign-in names; `401` for a token that is neither, `503`
/// where the sign-in fails.
async fn identify(
    State(sign_in): State<AdminSignIn>,
    mut request: Request,
    next: Next,
) -> Response {
    let sent = (request.headers().get(header::AUTHORIZATION))
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .map(str::to_owned);
    let caller = match sent {
        Some(sent) => match sign_in.caller(&sent).await {
            Ok(caller) => caller,
            Err(e) => {
                let why = format!("the members' sign-in: {e:#}");
                let body = json!({"error": {"code": "sign_in", "message": why}});
                return (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
            }
        },
        None => None,
    };
    if let Some(caller) = caller {
        request.extensions_mut().insert(caller);
        return next.run(request).await;
    }
    let why = "neither the admin token nor a member's is sent";
    let body = json!({"error": {"code": "unauthorized", "message": why}});
    let challenge = [(header::WWW_AUTHENTICATE, "Bearer")];
    (StatusCode::UNAUTHORIZED, challenge, Json(body)).into_response()
}

/// Whether `sent` is `token`, in a time that does not tell how much of it matched.
fn same(sent: &[u8], token: &[u8]) -> bool {
    let differ = (sent.iter().zip(token)).fold(0, |differ, (a, b)| differ | (a ^ b));
    sent.len() == token.len() && differ == 0
}

/// Who a user is, by the bearer token their requests send: a project's app users, or a
/// server's members, as a sign-in such as an issuer of JSON Web Tokens ([`Jwt`]) names them. A
/// function of the token is one, for a sign-in that needs no waiting.
pub trait AppAuthenticator: Send + Sync {
    /// The user `token` names, by an id unique among this sign-in's users: `None` for a token
    /// that names none. An `Err` is the sign-in's own failure, as its keys not fetched.
    fn authenticate<'a>(&'a self, token: &'a str) -> BoxFuture<'a, anyhow::Result<Option<String>>>;
}

impl<F: Fn(&str) -> Option<String> + Send + Sync> AppAuthenticator for F {
    fn authenticate<'a>(&'a self, token: &'a str) -> BoxFuture<'a, anyhow::Result<Option<String>>> {
        futures::future::ready(Ok(self(token))).boxed()
    }
}

/// The users of an issuer of JSON Web Tokens, as a project's app users or a server's members
/// sign in: a token the issuer signed for `audience`, and not expired, names its user by its
/// `sub`, or by another claim it is told ([`claim`](Self::claim)).
///
/// The issuer's keys are found through its OpenID Connect discovery document, or at the
/// `jwks_uri` given, and kept; a token signed with a key not among them has them fetched again,
/// at most once a minute.
pub struct Jwt {
    issuer: String,
    audience: String,
    /// The claim that names the user.
    claim: String,
    /// Where the keys are fetched from: the discovery document's, unless given; none, for keys
    /// given once.
    fetch: Option<Option<String>>,
    http: reqwest::Client,
    /// The keys, and when they were last fetched.
    keys: Mutex<(JwkSet, Option<Instant>)>,
}

impl Jwt {
    /// The users of `issuer`, as its tokens' `iss` has it, in tokens for `audience`, their
    /// `aud`; its keys at `jwks_uri`, or found through its discovery document without one.
    pub fn new(issuer: String, audience: String, jwks_uri: Option<String>) -> Jwt {
        Jwt {
            issuer,
            audience,
            claim: "sub".to_owned(),
            fetch: Some(jwks_uri),
            // An issuer that does not answer fails the sign-in, not holds it.
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .build()
                .expect("an HTTP client is made"),
            keys: Mutex::new((JwkSet { keys: Vec::new() }, None)),
        }
    }

    /// The users of `issuer` in tokens for `audience`, signed with one of `keys` alone.
    pub fn with_keys(issuer: String, audience: String, keys: JwkSet) -> Jwt {
        Jwt {
            issuer,
            audience,
            claim: "sub".to_owned(),
            fetch: None,
            http: reqwest::Client::new(),
            keys: Mutex::new((keys, None)),
        }
    }

    /// Name the user by `claim` in place of `sub`: `email` is taken only with `email_verified`
    /// `true`, as the members of a project are given their roles by it.
    pub fn claim(mut self, claim: impl Into<String>) -> Jwt {
        self.claim = claim.into();
        self
    }

    /// Fetch the issuer's keys now, and keep them: refused where they are not fetched, where its
    /// discovery document names another issuer, or where they are none. Keys given once are
    /// taken as they are.
    pub async fn check(&self) -> anyhow::Result<()> {
        let Some(jwks_uri) = &self.fetch else {
            return Ok(());
        };
        let set = self.fetch_keys(jwks_uri.as_deref()).await?;
        if set.keys.is_empty() {
            bail!("the issuer's key set has no key");
        }
        *self.keys.lock().await = (set, Some(Instant::now()));
        Ok(())
    }

    /// The issuer's keys, fetched from `jwks_uri`, or from where its discovery document says
    /// without one: refused where the document names another issuer.
    async fn fetch_keys(&self, jwks_uri: Option<&str>) -> anyhow::Result<JwkSet> {
        let uri = match jwks_uri {
            Some(uri) => uri.to_owned(),
            None => {
                let issuer = self.issuer.trim_end_matches('/');
                let discovery = format!("{issuer}/.well-known/openid-configuration");
                let document: Value = (self.http.get(&discovery).send().await)
                    .and_then(|response| response.error_for_status())
                    .with_context(|| format!("fetching {discovery}"))?
                    .json()
                    .await
                    .with_context(|| format!("{discovery} is no discovery document"))?;
                if document["issuer"].as_str() != Some(self.issuer.as_str()) {
                    bail!(
                        "{discovery} names the issuer {}, not {:?}",
                        document["issuer"],
                        self.issuer
                    );
                }
                let uri = document["jwks_uri"].as_str();
                uri.with_context(|| format!("{discovery} names no jwks_uri"))?
                    .to_owned()
            }
        };
        (self.http.get(&uri).send().await)
            .and_then(|response| response.error_for_status())
            .with_context(|| format!("fetching {uri}"))?
            .json()
            .await
            .with_context(|| format!("{uri} is no JWK set"))
    }

    /// The key `kid` names, of the keys kept or, where they have it not, fetched again.
    async fn key(&self, kid: Option<&str>) -> anyhow::Result<Option<DecodingKey>> {
        const REFETCH_AFTER: Duration = Duration::from_secs(60);
        let mut keys = self.keys.lock().await;
        let find = |set: &JwkSet| match kid {
            Some(kid) => set.find(kid).cloned(),
            None if set.keys.len() == 1 => set.keys.first().cloned(),
            None => None,
        };
        let mut found = find(&keys.0);
        let stale = keys
            .1
            .is_none_or(|fetched| fetched.elapsed() >= REFETCH_AFTER);
        if let (None, Some(jwks_uri), true) = (&found, &self.fetch, stale) {
            keys.1 = Some(Instant::now());
            keys.0 = self.fetch_keys(jwks_uri.as_deref()).await?;
            found = find(&keys.0);
        }
        Ok(found.map(|jwk| DecodingKey::from_jwk(&jwk)).transpose()?)
    }
}

/// The users of a project's app, as its owner set its app auth.
impl From<&AppAuth> for Jwt {
    fn from(auth: &AppAuth) -> Jwt {
        Jwt::new(
            auth.issuer.clone(),
            auth.audience.clone(),
            auth.jwks_uri.clone(),
        )
    }
}

impl AppAuthenticator for Jwt {
    fn authenticate<'a>(&'a self, token: &'a str) -> BoxFuture<'a, anyhow::Result<Option<String>>> {
        async move {
            let Ok(header) = jsonwebtoken::decode_header(token) else {
                return Ok(None);
            };
            let Some(key) = self.key(header.kid.as_deref()).await? else {
                return Ok(None);
            };
            let mut validation = Validation::new(header.alg);
            validation.set_issuer(&[&self.issuer]);
            validation.set_audience(&[&self.audience]);
            validation.set_required_spec_claims(&["exp", "iss", "aud", "sub"]);
            // A key decodes only tokens of its own family's algorithms: `none` is no algorithm.
            let Ok(data) = jsonwebtoken::decode::<Map<String, Value>>(token, &key, &validation)
            else {
                return Ok(None);
            };
            let verified = data.claims.get("email_verified") == Some(&Value::Bool(true));
            if self.claim == "email" && !verified {
                return Ok(None);
            }
            let user = data.claims.get(&self.claim).and_then(Value::as_str);
            Ok(user.map(str::to_owned))
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use ailoy_core::{
        AppClient, Auth, Client,
        agent::{AgentPutArgs, AgentSpec, AppSessionCreateArgs, SessionCreateArgs},
        message::{FinishReason, Message, MessageDeltaOutput, MessageOutput, Part, Role},
        model::LangModelOptions,
        tool::ToolDesc,
    };
    use futures::{
        StreamExt as _,
        future::BoxFuture,
        stream::{self, BoxStream},
    };
    use http_over_x::http::HeaderMap;
    use tokio::sync::oneshot;

    use std::sync::RwLock;

    use ailoy_core::agent::DEFAULT_PROJECT;

    use super::*;
    use crate::{
        agent::AgentProvider, membership::MemoryMembership, model::InferLangModel, project::Project,
    };

    const TOKEN: &str = "admin-secret";

    /// Answers `pong` whatever it is asked.
    struct Parrot;

    impl InferLangModel for Parrot {
        fn infer(
            &self,
            _: &[Message],
            _: &[ToolDesc],
            _: &LangModelOptions,
        ) -> BoxFuture<'static, anyhow::Result<MessageOutput>> {
            unimplemented!("a turn streams")
        }

        fn infer_stream(
            &self,
            _: &[Message],
            _: &[ToolDesc],
            _: &LangModelOptions,
        ) -> BoxStream<'static, anyhow::Result<MessageDeltaOutput>> {
            let output = MessageOutput {
                message: Message::new(Role::Assistant).with_contents([Part::text("pong")]),
                finish_reason: FinishReason::Stop {},
                usage: None,
            };
            Box::pin(stream::once(async move { Ok(output.into()) }))
        }
    }

    fn ping() -> Message {
        Message::new(Role::User).with_contents([Part::text("ping")])
    }

    /// The default project, whose `parrot` org's models are [`Parrot`]s, and whose apps' users
    /// are those [`jwt`] signs for.
    fn parrots() -> Project {
        let mut provider = AgentProvider::new();
        provider.models.set(
            "parrot",
            |_: &str, _: Option<&str>| -> anyhow::Result<Arc<dyn InferLangModel>> {
                Ok(Arc::new(Parrot))
            },
        );
        Project::new(DEFAULT_PROJECT, Arc::new(RwLock::new(provider)))
            .with_app_authenticator(Arc::new(users()))
    }

    fn loopback() -> SocketAddr {
        "127.0.0.1:0".parse().unwrap()
    }

    /// `project` served on this machine's loopback until the sender is dropped or sent; and
    /// the base URLs of its app's and its admin's listeners.
    async fn served(project: Project) -> (oneshot::Sender<()>, String, String) {
        let token = TOKEN.to_owned();
        let projects = Arc::new(Projects::one(project));
        let server = Server::bind(projects, loopback(), loopback(), token, None)
            .await
            .unwrap();
        let url = |addr: SocketAddr| format!("http://{addr}");
        let app = url(server.local_addr().unwrap());
        let admin = url(server.admin_addr().unwrap());
        let (stop, stopped) = oneshot::channel();
        tokio::spawn(server.run(async move {
            let _ = stopped.await;
        }));
        (stop, app, admin)
    }

    fn admin(url: &str) -> Client {
        Client::connect(url, Auth::bearer(TOKEN), HeaderMap::new()).unwrap()
    }

    #[tokio::test]
    async fn test_the_admin_runs_a_session_s_turn_with_the_admin_token() {
        let (_stop, _, url) = served(parrots()).await;
        let client = admin(&url);
        let spec = AgentSpec::new("parrot/x");
        client
            .put_agent("a", &AgentPutArgs::new(spec))
            .await
            .unwrap();
        let args = SessionCreateArgs::new();
        let session = client.create_session("a", &args).await.unwrap();
        let deltas: Vec<_> = client.run_stream("a", &session.id, &ping()).collect().await;
        assert!(deltas.iter().all(Result::is_ok), "{deltas:?}");

        let history = client.get_session("a", &session.id).await.unwrap().history;
        assert_eq!(history.last().unwrap().contents[0].as_text(), Some("pong"));
    }

    #[tokio::test]
    async fn test_the_admin_listener_refuses_any_other_token() {
        let (_stop, _, url) = served(parrots()).await;
        for auth in [
            Auth::None,
            Auth::bearer("admin-secreT"),
            Auth::bearer("admin"),
        ] {
            let client = Client::connect(&url, auth, HeaderMap::new()).unwrap();
            let error = client.list_tool().await.err().unwrap();
            assert_eq!(error.status(), Some(401));
        }
    }

    /// An app's user starts a session with no admin token, and reaches only it, on its own
    /// listener, which serves none of the admin's paths.
    #[tokio::test]
    async fn test_an_app_runs_its_session_on_its_own_listener() {
        let (_stop, app, url) = served(parrots()).await;
        let spec = AgentSpec::new("parrot/x");
        admin(&url)
            .put_agent("b", &AgentPutArgs::new(spec))
            .await
            .unwrap();

        let args = AppSessionCreateArgs::new("b");
        let token = jwt(json!({"iss": ISSUER, "aud": "app", "sub": "u1", "exp": later()}));
        let session = AppClient::connect(&app, Auth::bearer(token), HeaderMap::new(), &args)
            .await
            .unwrap();
        let deltas: Vec<_> = session.run_stream(&ping()).collect().await;
        assert!(deltas.iter().all(Result::is_ok), "{deltas:?}");
        assert_eq!(session.get_session().await.unwrap().history.len(), 2);

        let on_app = admin(&app);
        assert_eq!(on_app.list_agent().await.err().unwrap().status(), Some(404));
        session.close().await.unwrap();
    }

    /// What the project keeps outlives a server of it, for the next to go on with.
    #[tokio::test]
    async fn test_what_is_kept_outlives_the_server() {
        let project = parrots();
        let (stop, _, url) = served(project.clone()).await;
        let client = admin(&url);
        let spec = AgentSpec::new("parrot/x");
        client
            .put_agent("c", &AgentPutArgs::new(spec))
            .await
            .unwrap();
        let args = SessionCreateArgs::new();
        let session = client.create_session("c", &args).await.unwrap();
        stop.send(()).unwrap();

        let (_stop, _, url) = served(project).await;
        let deltas: Vec<_> = admin(&url)
            .run_stream("c", &session.id, &ping())
            .collect()
            .await;
        assert!(deltas.iter().all(Result::is_ok), "{deltas:?}");
    }

    const ISSUER: &str = "https://issuer.example";
    const SECRET: &[u8] = b"a secret long enough for HS256 to take";

    /// [`Jwt`]'s users of [`ISSUER`] for the audience `app`, signed with [`SECRET`] as the key
    /// `k1`.
    fn users() -> Jwt {
        let key = base64::Engine::encode(&base64::engine::general_purpose::URL_SAFE_NO_PAD, SECRET);
        let keys = json!({"keys": [{"kty": "oct", "kid": "k1", "alg": "HS256", "k": key}]});
        let keys = serde_json::from_value(keys).unwrap();
        Jwt::with_keys(ISSUER.to_owned(), "app".to_owned(), keys)
    }

    /// `claims`, signed with [`SECRET`] as the key `k1`.
    fn jwt(claims: Value) -> String {
        let mut header = jsonwebtoken::Header::new(jsonwebtoken::Algorithm::HS256);
        header.kid = Some("k1".to_owned());
        let key = jsonwebtoken::EncodingKey::from_secret(SECRET);
        jsonwebtoken::encode(&header, &claims, &key).unwrap()
    }

    /// An hour from now, as a token's `exp`.
    fn later() -> u64 {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        now.unwrap().as_secs() + 3600
    }

    /// A token the issuer signed for the audience, unexpired, names its `sub`; any other names
    /// no one.
    #[tokio::test]
    async fn test_a_jwt_names_its_sub_where_the_issuer_signed_it_for_the_audience() {
        let users = users();
        let claims = json!({"iss": ISSUER, "aud": "app", "sub": "u1", "exp": later()});
        let user = users.authenticate(&jwt(claims.clone())).await.unwrap();
        assert_eq!(user.as_deref(), Some("u1"));

        let mut refused = Vec::new();
        for (key, value) in [
            ("iss", json!("https://other.example")),
            ("aud", json!("another app")),
            ("exp", json!(1)),
        ] {
            let mut claims = claims.clone();
            claims[key] = value;
            refused.push(jwt(claims));
        }
        let mut no_sub = claims.clone();
        no_sub.as_object_mut().unwrap().remove("sub");
        refused.push(jwt(no_sub));
        let mut other_key = jsonwebtoken::Header::new(jsonwebtoken::Algorithm::HS256);
        other_key.kid = Some("k1".to_owned());
        let key = jsonwebtoken::EncodingKey::from_secret(b"not the secret, though as long");
        refused.push(jsonwebtoken::encode(&other_key, &claims, &key).unwrap());
        refused.push("not a token".to_owned());
        for token in refused {
            assert_eq!(users.authenticate(&token).await.unwrap(), None, "{token}");
        }
    }

    /// A member signs in to the admin's listener by the members' sign-in, by a verified email,
    /// makes a project they own, and reaches it where another member does not; the admin
    /// reaches every project.
    #[tokio::test]
    async fn test_a_member_reaches_the_projects_they_have_a_role_in() {
        let membership = Arc::new(MemoryMembership::of([DEFAULT_PROJECT]));
        let projects = Projects::new(membership, |name: &str| {
            let mut provider = AgentProvider::new();
            let parrot = |_: &str, _: Option<&str>| -> anyhow::Result<Arc<dyn InferLangModel>> {
                Ok(Arc::new(Parrot))
            };
            provider.models.set("parrot", parrot);
            Ok(Project::new(name, Arc::new(RwLock::new(provider))))
        });
        let server = Server::bind(
            Arc::new(projects),
            loopback(),
            loopback(),
            TOKEN.into(),
            None,
        );
        let server = server
            .await
            .unwrap()
            .members(Arc::new(users().claim("email")));
        let url = format!("http://{}", server.admin_addr().unwrap());
        let (_stop, stopped) = oneshot::channel::<()>();
        tokio::spawn(server.run(async move {
            let _ = stopped.await;
        }));
        let member = |email: &str, verified: bool| {
            let claims = json!({
                "iss": ISSUER, "aud": "app", "sub": "s", "exp": later(),
                "email": email, "email_verified": verified,
            });
            Client::connect(&url, Auth::bearer(jwt(claims)), HeaderMap::new()).unwrap()
        };

        let alice = member("alice@example.com", true);
        alice.create_project("acme").await.unwrap();
        let listed = alice.list_project().await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].role, Some(ailoy_core::project::Role::Owner));
        alice.set_project(Some("acme")).unwrap();
        let spec = AgentSpec::new("parrot/x");
        alice
            .put_agent("a", &AgentPutArgs::new(spec))
            .await
            .unwrap();

        let bob = member("bob@example.com", true);
        bob.set_project(Some("acme")).unwrap();
        assert_eq!(bob.list_agent().await.err().unwrap().status(), Some(403));
        // Nor the default project, which the admin made and gave no one a role in.
        let bob_default = member("bob@example.com", true);
        assert_eq!(
            bob_default.list_agent().await.err().unwrap().status(),
            Some(403)
        );

        let names: Vec<_> = (admin(&url).list_project().await.unwrap().into_iter())
            .map(|project| project.name)
            .collect();
        assert_eq!(names, ["acme", "default"]);

        let unverified = member("carol@example.com", false);
        assert_eq!(
            unverified.list_project().await.err().unwrap().status(),
            Some(401)
        );
    }

    #[tokio::test]
    async fn test_a_listener_off_the_loopback_needs_tls() {
        let anywhere = "0.0.0.0:0".parse().unwrap();
        let token = TOKEN.to_owned();
        let bound = Server::bind(
            Arc::new(Projects::one(parrots())),
            anywhere,
            loopback(),
            token,
            None,
        )
        .await;
        assert!(bound.err().unwrap().to_string().contains("TLS"));
    }

    #[tokio::test]
    async fn test_an_empty_admin_token_is_refused() {
        let bound = Server::bind(
            Arc::new(Projects::one(parrots())),
            loopback(),
            loopback(),
            String::new(),
            None,
        )
        .await;
        assert!(bound.is_err());
    }
}
