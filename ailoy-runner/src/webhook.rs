//! A project's webhooks: each event sent to those that take its type, signed, in the order it
//! happened, and again where it was not taken.

use std::{
    collections::HashMap,
    sync::Mutex,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use ailoy_core::webhook::{SIGNATURE_HEADER, WebhookListOutputItem, WebhookPutArgs};
use futures::{StreamExt as _, channel::mpsc};
use hmac::{Hmac, Mac as _};
use serde_json::{Value, json};
use sha2::Sha256;

use crate::tool::r#impl::web::fetch::net_guard;

/// How many times an event is sent before it is given up.
const ATTEMPTS: u32 = 5;

/// How long to wait before an event is sent the second time: twice as long each time after.
#[cfg(not(test))]
const BACKOFF: Duration = Duration::from_secs(1);
#[cfg(test)]
const BACKOFF: Duration = Duration::from_millis(10);

/// How long a webhook has to answer.
const TIMEOUT: Duration = Duration::from_secs(10);

/// The webhooks of the project `project`, and what waits to be sent to each: held in this
/// process alone, so an event not yet taken as it stops is not sent.
pub struct Webhooks {
    project: String,
    client: wreq::Client,
    /// Whether a webhook must be `https` at a public address.
    guarded: bool,
    /// Each webhook, by its name, and where its events are queued.
    hooks: Mutex<HashMap<String, (WebhookPutArgs, mpsc::UnboundedSender<Value>)>>,
}

impl Webhooks {
    /// No webhook yet, of the project `project`. A request follows no redirect, and reaches
    /// no address that is not public, as a name's turns out to be when it is sent too.
    pub fn new(project: &str) -> Webhooks {
        let client = wreq::Client::builder()
            .dns_resolver(net_guard::PublicOnlyResolver::default())
            .redirect(wreq::redirect::Policy::none())
            .timeout(TIMEOUT);
        Webhooks::with(project, client, true)
    }

    /// [`new`](Self::new), but a webhook may be anywhere: for tests, which serve one on the
    /// loopback.
    #[cfg(test)]
    pub(crate) fn unguarded(project: &str) -> Webhooks {
        let client = wreq::Client::builder()
            .redirect(wreq::redirect::Policy::none())
            .timeout(TIMEOUT);
        Webhooks::with(project, client, false)
    }

    fn with(project: &str, client: wreq::ClientBuilder, guarded: bool) -> Webhooks {
        Webhooks {
            project: project.to_owned(),
            client: client.build().expect("a client of these settings"),
            guarded,
            hooks: Default::default(),
        }
    }

    /// Why `args` make no webhook, if they do not: a URL that is not `https`, or at an address
    /// written out that is not public, or no secret.
    pub fn check(&self, args: &WebhookPutArgs) -> Result<(), String> {
        let url =
            url::Url::parse(&args.url).map_err(|e| format!("{:?} is no URL: {e}", args.url))?;
        if args.secret.is_empty() {
            return Err("a webhook needs a secret to sign with".to_owned());
        }
        if !self.guarded {
            return Ok(());
        }
        if url.scheme() != "https" {
            return Err(format!("{:?} is not an https URL", args.url));
        }
        let host = url.host_str().ok_or("the URL has no host")?;
        net_guard::check_host(host).map_err(|e| e.to_string())
    }

    /// Send the events `args` takes to it under `name`, in place of one already there.
    pub fn set(&self, name: &str, args: WebhookPutArgs) {
        let (queue, mut queued) = mpsc::unbounded::<Value>();
        let (client, to) = (self.client.clone(), args.clone());
        let named = name.to_owned();
        tokio::spawn(async move {
            // One at a time, so that they arrive in the order they happened.
            while let Some(event) = queued.next().await {
                if let Err(e) = deliver(&client, &to, &event).await {
                    log::warn!("the webhook '{named}' did not take {}: {e}", event["id"]);
                }
            }
        });
        (self.hooks.lock().unwrap()).insert(name.to_owned(), (args, queue));
    }

    /// Send nothing more to the webhook `name`: `false` where there is none.
    pub fn remove(&self, name: &str) -> bool {
        self.hooks.lock().unwrap().remove(name).is_some()
    }

    /// Each webhook, by name.
    pub fn list(&self) -> Vec<WebhookListOutputItem> {
        let hooks = self.hooks.lock().unwrap();
        let mut listed: Vec<_> = (hooks.iter())
            .map(|(name, (args, _))| WebhookListOutputItem {
                name: name.clone(),
                url: args.url.clone(),
                events: args.events.clone(),
            })
            .collect();
        listed.sort_by(|a, b| a.name.cmp(&b.name));
        listed
    }

    /// Tell each webhook that takes the type `kind` of an event of it, `about` with an id of
    /// its own, its type, the project and when it happened.
    pub fn send(&self, kind: &str, about: Value) {
        let hooks = self.hooks.lock().unwrap();
        let mut event = json!({
            "id": format!("evt_{}", uuid::Uuid::new_v4().simple()),
            "type": kind,
            "project": self.project,
            "time": chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        });
        if let (Some(event), Value::Object(about)) = (event.as_object_mut(), about) {
            event.extend(about);
        }
        for (args, queue) in hooks.values() {
            if args.events.is_empty() || args.events.iter().any(|taken| taken == kind) {
                let _ = queue.unbounded_send(event.clone());
            }
        }
    }
}

/// `POST` `event` to the webhook `to`, signed, until it answers with a success: the same body
/// each time, so the same id.
async fn deliver(client: &wreq::Client, to: &WebhookPutArgs, event: &Value) -> Result<(), String> {
    let body = event.to_string();
    let mut failed = String::new();
    for attempt in 0..ATTEMPTS {
        if attempt > 0 {
            tokio::time::sleep(BACKOFF * 2u32.pow(attempt - 1)).await;
        }
        let sent = (client.post(&to.url))
            .header("content-type", "application/json")
            .header(SIGNATURE_HEADER, signature(&to.secret, &body))
            .body(body.clone())
            .send();
        failed = match sent.await {
            Ok(answer) if answer.status().is_success() => return Ok(()),
            Ok(answer) => format!("it answered {}", answer.status()),
            Err(e) => match net_guard::blocked_reason(&e) {
                Some(blocked) => blocked,
                None => e.to_string(),
            },
        };
    }
    Err(failed)
}

/// What signs `body` with `secret`, sent now: [`SIGNATURE_HEADER`]'s value.
fn signature(secret: &str, body: &str) -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let now = now.map_or(0, |now| now.as_secs());
    format!("t={now},v1={}", signed(secret, now, body))
}

/// The HMAC-SHA256, keyed with `secret`, of `<at>.<body>`, in hex.
pub fn signed(secret: &str, at: u64, body: &str) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).expect("a key of any length");
    mac.update(format!("{at}.{body}").as_bytes());
    hex::encode(mac.finalize().into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A signature is the HMAC-SHA256 of when it was sent and the body, which another key or
    /// body does not make.
    #[test]
    fn test_a_body_is_signed_with_the_secret_and_when_it_was_sent() {
        // RFC 4231's second test case, its data as `<at>.<body>`.
        let of = signed("Jefe", 0, "x");
        assert_eq!(of.len(), 64);
        assert_eq!(of, signed("Jefe", 0, "x"));
        for other in [
            signed("Jefa", 0, "x"),
            signed("Jefe", 1, "x"),
            signed("Jefe", 0, "y"),
        ] {
            assert_ne!(of, other);
        }
        let mut mac = Hmac::<Sha256>::new_from_slice(b"Jefe").unwrap();
        mac.update(b"what do ya want for nothing?");
        let known = "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843";
        assert_eq!(hex::encode(mac.finalize().into_bytes()), known);

        let header = signature("Jefe", "x");
        let (at, v1) = header.split_once(",v1=").unwrap();
        let at: u64 = at.strip_prefix("t=").unwrap().parse().unwrap();
        assert_eq!(v1, signed("Jefe", at, "x"));
    }

    /// A webhook is an `https` URL at an address that is public where it is written out, with
    /// a secret.
    #[tokio::test]
    async fn test_a_webhook_is_https_at_a_public_address_with_a_secret() {
        let hooks = Webhooks::new("p");
        let check = |url: &str, secret: &str| hooks.check(&WebhookPutArgs::new(url, secret));
        assert!(check("https://hooks.example.com/ailoy", "s").is_ok());
        assert!(check("https://93.184.216.34/ailoy", "s").is_ok());
        for url in [
            "http://hooks.example.com/",
            "https://127.0.0.1/",
            "https://10.0.0.8:8443/",
            "https://[::1]/",
            "https://169.254.169.254/latest",
            "ftp://hooks.example.com/",
            "not a url",
        ] {
            assert!(check(url, "s").is_err(), "{url}");
        }
        assert!(check("https://hooks.example.com/", "").is_err());
        assert!(
            Webhooks::unguarded("p")
                .check(&WebhookPutArgs::new("http://127.0.0.1:1/", "s"))
                .is_ok()
        );
    }
}
