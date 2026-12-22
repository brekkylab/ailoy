//! A session's user browser: the user's own Chrome, which the Ailoy extension connects to the
//! server, driven by the session's browser tools.
//!
//! The app asks for a code (`POST /sessions/{id}/browser/code`) and hands it to the extension:
//! the web app opens the extension's `connect.html#server=<url>&code=<code>`, or the user types
//! it into its popup. The extension opens the WebSocket `GET /browser?code=<code>`, kept open
//! while the session lasts.

use serde::{Deserialize, Serialize};

/// The port in the sandbox the user's browser is reached at, at `10.0.2.2`.
pub const USER_BROWSER_PORT: u16 = 9222;

/// A code that connects the Ailoy extension to one session, once, while it is valid.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowserCode {
    /// Six characters of Crockford's Base32, upper case: taken in any case, `O` as `0`, `I`
    /// and `L` as `1`.
    pub code: String,
    /// Seconds it is valid for.
    pub expires_in: u64,
}
