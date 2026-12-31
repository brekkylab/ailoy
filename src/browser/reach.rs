//! Where an agent's browser may go.
//!
//! The browser runs on this host, so a page the model is talked into opening could be a file
//! here, a service on this machine or its network, or the cloud's metadata service, which hands
//! out the machine's credentials. [`Reach::check`] answers for a URL before the browser is sent
//! there. A page also gets to places by itself, and a name can resolve differently for the
//! browser than it did here, so [`Reach::check_address`] answers for the address a page did come
//! from.

use std::{
    net::{IpAddr, Ipv4Addr},
    time::Duration,
};

use anyhow::{Context as _, bail};
use url::{Host, Url};

use crate::tool::r#impl::net_guard;

/// How long a host name may take to resolve before its page is left to
/// [`Reach::check_address`].
const LOOKUP_WAIT: Duration = Duration::from_secs(3);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reach {
    /// The public internet only.
    Public,
    /// This machine and its network as well, but not [`net_guard::is_metadata`].
    Private,
}

impl Reach {
    /// Refuses a page at `ip` if this browser may not open it.
    pub fn check_address(self, ip: IpAddr) -> anyhow::Result<()> {
        if net_guard::is_metadata(ip) {
            bail!(
                "blocked: {ip} is a link-local or cloud metadata address, which the browser tools \
                 do not open"
            );
        }
        if self == Self::Public && !net_guard::is_public(ip) {
            bail!(
                "blocked: {ip} is not a public address, and this browser opens only the public \
                 internet unless the app sets `Browser::private_network`"
            );
        }
        Ok(())
    }

    /// Refuses what `url` shows by itself: a page that is not the web's, or an address.
    pub fn check_url(self, url: &str) -> anyhow::Result<Url> {
        let parsed = Url::parse(url).with_context(|| format!("{url:?} is not a URL"))?;
        match parsed.scheme() {
            "http" | "https" => {}
            "data" | "blob" => return Ok(parsed),
            "about" if parsed.path() == "blank" => return Ok(parsed),
            scheme => bail!("blocked: the browser tools open web pages, not `{scheme}:` URLs"),
        }
        match parsed.host() {
            Some(Host::Ipv4(ip)) => self.check_address(ip.into())?,
            Some(Host::Ipv6(ip)) => self.check_address(ip.into())?,
            // A browser takes these for this machine without asking DNS.
            Some(Host::Domain(name)) if is_localhost(name) => self
                .check_address(Ipv4Addr::LOCALHOST.into())
                .with_context(|| name.to_string())?,
            _ => {}
        }
        Ok(parsed)
    }

    /// [`Self::check_url`], and where its host name resolves. A name that does not resolve here
    /// passes: behind a proxy it may be only the proxy that knows it.
    pub async fn check(self, url: &str) -> anyhow::Result<()> {
        let url = self.check_url(url)?;
        let Some(Host::Domain(name)) = url.host() else {
            return Ok(());
        };
        let port = url.port_or_known_default().unwrap_or_default();
        let lookup = tokio::net::lookup_host((name, port));
        if let Ok(Ok(found)) = tokio::time::timeout(LOOKUP_WAIT, lookup).await {
            for at in found {
                self.check_address(at.ip())
                    .with_context(|| name.to_string())?;
            }
        }
        Ok(())
    }
}

fn is_localhost(name: &str) -> bool {
    let name = name.strip_suffix('.').unwrap_or(name);
    name == "localhost" || name.ends_with(".localhost")
}

/// `url` as a person types one: `https://` goes before one that names no scheme.
pub(super) fn complete(url: &str) -> String {
    let schemes = ["about:", "data:", "file:", "blob:"];
    if url.contains("://") || schemes.iter().any(|s| url.starts_with(s)) {
        url.to_string()
    } else {
        format!("https://{url}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_web_pages_are_opened() {
        for url in [
            "file:///etc/passwd",
            "FILE:///etc/passwd",
            " file:///etc/passwd",
            "fi\nle:///etc/passwd",
            "file:/etc/passwd",
            "view-source:file:///etc/passwd",
            "chrome://version",
            "about:version",
            "javascript:location.href='http://127.0.0.1/'",
        ] {
            for reach in [Reach::Public, Reach::Private] {
                let refused = reach.check_url(&complete(url)).unwrap_err().to_string();
                assert!(refused.starts_with("blocked:"), "{url:?}: {refused}");
            }
        }
        for url in [
            "example.com",
            "https://example.com:8443/a?b#c",
            "http://93.184.215.14/",
            "about:blank",
            "about:blank#popup",
            "data:text/html,<p>file:///etc/passwd</p>",
            "blob:https://example.com/0b2f",
        ] {
            assert!(Reach::Public.check_url(&complete(url)).is_ok(), "{url:?}");
        }
    }

    #[test]
    fn this_machine_and_its_network_need_private_reach() {
        for url in [
            "http://127.0.0.1:8000/",
            "http://2130706433/",
            "http://0x7f.1/",
            "http://[::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://10.0.0.5/",
            "http://192.168.0.1/",
            "http://[fd12:3456::1]/",
            "localhost:3000",
            "http://app.localhost/",
            "http://LOCALHOST./",
        ] {
            let url = complete(url);
            assert!(Reach::Public.check_url(&url).is_err(), "{url}");
            assert!(Reach::Private.check_url(&url).is_ok(), "{url}");
        }
    }

    #[test]
    fn metadata_services_are_out_of_every_reach() {
        for url in [
            "http://169.254.169.254/latest/meta-data/",
            "http://2852039166/",
            "http://[::ffff:169.254.169.254]/",
            "http://169.254.170.2/",
            "http://100.100.100.200/",
            "http://[fd00:ec2::254]/",
            "http://[fd20:ce::254]/",
            "http://[fd00:c1::a9fe:a9fe]/",
            "http://[fe80::1]/",
        ] {
            assert!(Reach::Public.check_url(url).is_err(), "{url}");
            assert!(Reach::Private.check_url(url).is_err(), "{url}");
        }
    }

    #[tokio::test]
    async fn a_name_that_does_not_resolve_is_left_to_the_browser() {
        assert!(
            Reach::Public
                .check("https://nowhere.invalid/")
                .await
                .is_ok()
        );
    }
}
