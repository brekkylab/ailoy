//! The `browser` abin of the sandbox, virtx's Chromium driven by agent-browser, as a tool for
//! each thing done in it: `browser_navigate`, `browser_click` and the others of
//! [`browser_tool_names`]. Each checks its args before it runs a command, and a command that
//! fails is an error result, as a ref a page no longer has is. Where the session's browser is
//! its user's ([`browsing`]), the abin drives that one, over CDP, instead of its own Chromium.

use futures::StreamExt as _;
use virtx::Sandbox;

use super::image_mime;
use crate::{
    datatype::{Bytes, Value},
    message::{FinishReason, Message, MessageOutput, Part, Role},
    tool::{ToolDesc, ToolDescBuilder, ToolFunc, ToolSet},
    tool_func,
};

/// The abin these tools run, by the name virtx gives it in a sandbox.
pub const BROWSER_ABIN: &str = "browser";

/// How long one command may take: a page that never settles should not hold the turn.
const TIMEOUT_MS: u64 = 120_000;

/// Each sandbox's browser, held by the call that drives it, by the sandbox's id. A sandbox has
/// one browser, and the calls of one message run at once: each takes its turn, in the order
/// it first asks, so that a click comes after the typing asked before it.
static DRIVING: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<String, std::sync::Weak<tokio::sync::Mutex<()>>>>,
> = std::sync::LazyLock::new(Default::default);

/// A session's user browser, as its sandbox reaches it.
pub trait CdpEndpoint: Send + Sync {
    /// The URL of the browser's CDP WebSocket in `sandbox`: an `Err`, the call's error, where
    /// it is not connected.
    fn reach<'a>(
        &'a self,
        sandbox: &'a Sandbox,
    ) -> futures::future::BoxFuture<'a, Result<String, String>>;
}

tokio::task_local! {
    /// The user's browser of the session a tool is called in.
    static USER_BROWSER: Option<std::sync::Arc<dyn CdpEndpoint>>;
}

/// Run `call` with `browser` as the session's user browser: the browser tools drive it, not
/// the sandbox's own, where there is one.
pub(crate) async fn browsing<F: Future>(
    browser: Option<std::sync::Arc<dyn CdpEndpoint>>,
    call: F,
) -> F::Output {
    USER_BROWSER.scope(browser, call).await
}

/// The abin's words before a command's: `--cdp` and the user's browser where the session's is
/// theirs.
async fn driven(sandbox: &Sandbox) -> Result<Vec<String>, String> {
    let browser = USER_BROWSER.try_with(Clone::clone).ok().flatten();
    let mut argv = vec![BROWSER_ABIN.to_owned()];
    if let Some(browser) = browser {
        argv.extend(["--cdp".to_owned(), browser.reach(sandbox).await?]);
    }
    Ok(argv)
}

/// The browser of `sandbox`, once the calls that asked for it before have let it go.
async fn drive(sandbox: &Sandbox) -> tokio::sync::OwnedMutexGuard<()> {
    let browser = {
        let mut driving = DRIVING.lock().unwrap();
        driving.retain(|_, browser| browser.strong_count() > 0);
        let held = driving.get(sandbox.id()).and_then(std::sync::Weak::upgrade);
        held.unwrap_or_else(|| {
            let browser = std::sync::Arc::new(tokio::sync::Mutex::new(()));
            driving.insert(sandbox.id().to_owned(), std::sync::Arc::downgrade(&browser));
            browser
        })
    };
    browser.lock_owned().await
}

/// The tools of [`browser_tool_names`], over the sandbox's `browser` abin.
pub struct Browser;

impl ToolSet for Browser {
    fn descs(&self) -> Vec<ToolDesc> {
        browser_tool_names().into_iter().map(desc).collect()
    }

    fn make(&self, name: &str) -> anyhow::Result<ToolFunc> {
        Ok(match name {
            "browser_take_screenshot" => screenshot_tool_func(),
            _ if browser_tool_names().contains(&name) => command_tool_func(name),
            _ => anyhow::bail!("'{name}' is no browser tool"),
        })
    }
}

/// The tools a spec using a browser brings.
pub(crate) fn browser_tool_names() -> Vec<&'static str> {
    vec![
        "browser_navigate",
        "browser_navigate_back",
        "browser_snapshot",
        "browser_click",
        "browser_type",
        "browser_press_key",
        "browser_select_option",
        "browser_hover",
        "browser_scroll",
        "browser_wait_for",
        "browser_tabs",
        "browser_take_screenshot",
    ]
}

/// The tool `name` of [`browser_tool_names`], as a model is told of it.
fn desc(name: &str) -> ToolDesc {
    let r#ref = crate::to_value!({
        "type": "string",
        "description": "The element's ref, as the latest browser_snapshot gives it: `e3`"
    });
    let (about, properties, required): (&str, Value, &[&str]) = match name {
        "browser_navigate" => (
            "Open a URL in the current tab.",
            crate::to_value!({"url": {"type": "string", "description": "The URL to open"}}),
            &["url"],
        ),
        "browser_navigate_back" => ("Go back to the previous page.", crate::to_value!({}), &[]),
        "browser_snapshot" => (
            "Read the current page as an accessibility tree, each element that can be acted on \
             with its ref. Take one again after anything changes the page: a ref is good only \
             until then.",
            crate::to_value!({}),
            &[],
        ),
        "browser_click" => (
            "Click an element.",
            crate::to_value!({"ref": r#ref}),
            &["ref"],
        ),
        "browser_type" => (
            "Clear an editable element and type text into it.",
            crate::to_value!({
                "ref": r#ref,
                "text": {"type": "string", "description": "The text to type"},
                "submit": {"type": "boolean", "description": "Press Enter after typing"}
            }),
            &["ref", "text"],
        ),
        "browser_press_key" => (
            "Press a key, or a combination of keys.",
            crate::to_value!({"key": {
                "type": "string",
                "description": "The key, as `Enter`, `ArrowDown` or `a`, or a combination, as `Control+a`"
            }}),
            &["key"],
        ),
        "browser_select_option" => (
            "Select options in a select element.",
            crate::to_value!({
                "ref": r#ref,
                "values": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "The options to select, each by its value or its label"
                }
            }),
            &["ref", "values"],
        ),
        "browser_hover" => (
            "Move the pointer over an element.",
            crate::to_value!({"ref": r#ref}),
            &["ref"],
        ),
        "browser_scroll" => (
            "Scroll the page.",
            crate::to_value!({
                "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                "amount": {"type": "integer", "minimum": 1, "description": "How far, in pixels: 300 unless given"}
            }),
            &["direction"],
        ),
        "browser_wait_for" => (
            "Wait for text to appear on the page, or for the URL to match a pattern, or for a \
             time: exactly one of them.",
            crate::to_value!({
                "text": {"type": "string", "description": "The text to wait for"},
                "url": {"type": "string", "description": "A URL pattern to wait for, as `**/dashboard`"},
                "time": {"type": "number", "exclusiveMinimum": 0, "description": "The seconds to wait"}
            }),
            &[],
        ),
        "browser_tabs" => (
            "List the browser's tabs, open a new one, switch to one, or close one. A tab is \
             named by its id, as `t2`, which the list gives.",
            crate::to_value!({
                "action": {"type": "string", "enum": ["list", "new", "select", "close"]},
                "tab": {"type": "string", "description": "The tab to switch to or close: the current one to close, unless given"},
                "url": {"type": "string", "description": "The URL a new tab opens"}
            }),
            &["action"],
        ),
        _ => (
            "See the current page as an image. Prefer browser_snapshot, which is smaller and \
             says what can be acted on; take a screenshot for what only shows when seen: layout, \
             images, charts.",
            crate::to_value!({
                "full": {"type": "boolean", "description": "The whole height of the page rather than what is in view"},
                "annotate": {"type": "boolean", "description": "Label each element with its ref"}
            }),
            &[],
        ),
    };
    ToolDescBuilder::new(name)
        .description(about)
        .parameters(crate::to_value!({
            "type": "object",
            "properties": properties,
            "required": required.iter().map(|key| Value::from(*key)).collect::<Vec<_>>(),
            "additionalProperties": false
        }))
        .build()
}

/// A call's args, checked against what its tool takes.
struct Args<'a>(&'a indexmap::IndexMap<String, Value>);

impl<'a> Args<'a> {
    /// `args`, an object of no field but `taken`.
    fn of(args: &'a Value, taken: &[&str]) -> Result<Self, String> {
        let args = args.as_object().ok_or("the args are not an object")?;
        match args.keys().find(|key| !taken.contains(&key.as_str())) {
            Some(key) => Err(format!("`{key}` is no argument of this tool")),
            None => Ok(Args(args)),
        }
    }

    /// The optional arg `key`, where it is given: `null` or `""` is not, as some models send
    /// for each arg they leave out.
    fn given(&self, key: &str) -> Option<&'a Value> {
        let value = self.0.get(key)?;
        (!value.is_null() && value.as_str() != Some("")).then_some(value)
    }

    fn optional_str(&self, key: &str) -> Result<Option<&'a str>, String> {
        match self.given(key) {
            None => Ok(None),
            Some(value) => value
                .as_str()
                .map(Some)
                .ok_or(format!("`{key}` is not a string")),
        }
    }

    fn str(&self, key: &str) -> Result<Option<&'a str>, String> {
        match self.0.get(key) {
            None => Ok(None),
            Some(value) => value
                .as_str()
                .map(Some)
                .ok_or(format!("`{key}` is not a string")),
        }
    }

    fn needed(&self, key: &str) -> Result<&'a str, String> {
        self.str(key)?.ok_or(format!("`{key}` is missing"))
    }

    fn bool(&self, key: &str) -> Result<bool, String> {
        match self.given(key) {
            None => Ok(false),
            Some(value) => value.as_bool().ok_or(format!("`{key}` is not a boolean")),
        }
    }

    /// The ref `key` names, as the abin takes it: `@e3`.
    fn r#ref(&self, key: &str) -> Result<String, String> {
        let given = self.needed(key)?;
        let id = given.strip_prefix('@').unwrap_or(given);
        let digits = id.strip_prefix('e').filter(|n| !n.is_empty());
        match digits.is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit())) {
            true => Ok(format!("@{id}")),
            false => Err(format!(
                "`{given}` is no ref: a snapshot names each as `e3`"
            )),
        }
    }
}

/// The commands of the abin a call to the tool `name` with `args` runs, in order: an `Err` says
/// what is wrong with the args.
fn commands(name: &str, args: &Value) -> Result<Vec<Vec<String>>, String> {
    let own = |words: &[&str]| {
        words
            .iter()
            .map(|word| word.to_string())
            .collect::<Vec<_>>()
    };
    let one = |words: Vec<String>| Ok(vec![words]);
    match name {
        "browser_navigate" => {
            let args = Args::of(args, &["url"])?;
            one(own(&["open", args.needed("url")?]))
        }
        "browser_navigate_back" => {
            Args::of(args, &[])?;
            one(own(&["back"]))
        }
        "browser_snapshot" => {
            Args::of(args, &[])?;
            one(own(&["snapshot"]))
        }
        "browser_click" | "browser_hover" => {
            let args = Args::of(args, &["ref"])?;
            let verb = if name == "browser_click" {
                "click"
            } else {
                "hover"
            };
            one(vec![verb.to_owned(), args.r#ref("ref")?])
        }
        "browser_type" => {
            let args = Args::of(args, &["ref", "text", "submit"])?;
            let (r#ref, text) = (args.r#ref("ref")?, args.needed("text")?);
            // What follows `--` is typed as it is, even where it looks like a flag.
            let mut commands = vec![own(&["fill", &r#ref, "--", text])];
            if args.bool("submit")? {
                commands.push(own(&["press", "Enter"]));
            }
            Ok(commands)
        }
        "browser_press_key" => {
            let args = Args::of(args, &["key"])?;
            one(own(&["press", args.needed("key")?]))
        }
        "browser_select_option" => {
            let args = Args::of(args, &["ref", "values"])?;
            let r#ref = args.r#ref("ref")?;
            let values = (args.0.get("values").and_then(Value::as_array))
                .ok_or("`values` is missing, or not an array")?;
            let values: Option<Vec<&str>> = values.iter().map(Value::as_str).collect();
            let values = values.ok_or("each of `values` has to be a string")?;
            if values.is_empty() {
                return Err("`values` is empty".to_owned());
            }
            let mut words = vec!["select".to_owned(), r#ref];
            words.extend(values.iter().map(|value| value.to_string()));
            one(words)
        }
        "browser_scroll" => {
            let args = Args::of(args, &["direction", "amount"])?;
            let direction = args.needed("direction")?;
            if !["up", "down", "left", "right"].contains(&direction) {
                return Err(format!(
                    "`{direction}` is no direction: up, down, left or right"
                ));
            }
            let mut words = own(&["scroll", direction]);
            if let Some(amount) = args.given("amount") {
                let amount = (amount.as_unsigned().filter(|n| *n > 0))
                    .ok_or("`amount` is not a positive integer")?;
                words.push(amount.to_string());
            }
            one(words)
        }
        "browser_wait_for" => {
            let args = Args::of(args, &["text", "url", "time"])?;
            let words = match (
                args.optional_str("text")?,
                args.optional_str("url")?,
                args.given("time"),
            ) {
                (Some(text), None, None) => own(&["wait", "--text", text]),
                (None, Some(url), None) => own(&["wait", "--url", url]),
                (None, None, Some(time)) => {
                    let seconds = (time.as_float().filter(|s| *s > 0.0))
                        .ok_or("`time` is not a positive number")?;
                    own(&["wait", &((seconds * 1000.0).round() as u64).to_string()])
                }
                _ => return Err("give exactly one of `text`, `url` and `time`".to_owned()),
            };
            one(words)
        }
        "browser_tabs" => {
            let args = Args::of(args, &["action", "tab", "url"])?;
            let (tab, url) = (args.optional_str("tab")?, args.optional_str("url")?);
            let words = match (args.needed("action")?, tab, url) {
                ("list", None, None) => own(&["tab"]),
                ("new", None, url) => own(&["tab", "new"])
                    .into_iter()
                    .chain(url.map(str::to_owned))
                    .collect(),
                ("select", Some(tab), None) => own(&["tab", tab]),
                ("close", tab, None) => own(&["tab", "close"])
                    .into_iter()
                    .chain(tab.map(str::to_owned))
                    .collect(),
                ("list" | "new" | "select" | "close", ..) => {
                    return Err("`select` takes a `tab`, `close` may, `new` may take a `url`, and `list` takes neither".to_owned());
                }
                (action, ..) => {
                    return Err(format!(
                        "`{action}` is no action: list, new, select or close"
                    ));
                }
            };
            one(words)
        }
        _ => Err(format!("'{name}' is no browser tool")),
    }
}

/// The tool `name`, whose call runs the [`commands`] its args make, one after another, its
/// result what the last printed: an error result where its args are wrong, which runs nothing,
/// or where a command fails, which runs none after it.
fn command_tool_func(name: &str) -> ToolFunc {
    let name = name.to_owned();
    ToolFunc::new_with_sandbox(move |args, id, sandbox| {
        let commands = commands(&name, &args);
        futures::stream::once(async move {
            let message = match run(commands, sandbox).await {
                Ok(text) => Message::new(Role::Tool).with_contents([Part::text(text)]),
                Err(e) => {
                    Message::new(Role::Tool).with_contents([Part::text(format!("error: {e}"))])
                }
            };
            MessageOutput {
                message: message.with_id(id),
                finish_reason: FinishReason::Stop {},
                usage: None,
            }
        })
        .boxed()
    })
}

/// Run `commands` of the abin in `sandbox`, answering what the last printed.
async fn run(
    commands: Result<Vec<Vec<String>>, String>,
    sandbox: &Sandbox,
) -> Result<String, String> {
    let commands = commands?;
    let _browser = drive(sandbox).await;
    let abin = driven(sandbox).await?;
    let mut printed = String::new();
    for words in commands {
        let argv = abin.iter().cloned().chain(words);
        let out = crate::console::exec(sandbox, argv, Some(TIMEOUT_MS)).await;
        let out = out.map_err(|e| e.to_string())?;
        if out.timed_out {
            return Err("the browser did not answer in time".to_owned());
        }
        if out.code != 0 {
            let why = if out.stderr.trim().is_empty() {
                &out.stdout
            } else {
                &out.stderr
            };
            return Err(why.trim().trim_start_matches('✗').trim().to_owned());
        }
        printed = out.stdout.trim().trim_start_matches('✓').trim().to_owned();
    }
    Ok(if printed.is_empty() {
        "done".to_owned()
    } else {
        printed
    })
}

fn error_message(id: String, msg: impl std::fmt::Display) -> Message {
    Message::new(Role::Tool)
        .with_contents([Part::text(format!("error: {msg}"))])
        .with_id(id)
}

/// `browser_take_screenshot`: the page as an image, with the legend of its labels where asked.
fn screenshot_tool_func() -> ToolFunc {
    tool_func!(
        async |args: Value, id: String, sandbox: &Sandbox| -> Message {
            if let Err(e) = Args::of(&args, &["full", "annotate"])
                .and_then(|a| a.bool("full").and(a.bool("annotate")))
            {
                return error_message(id, e);
            }
            let _browser = drive(sandbox).await;
            let mut argv = match driven(sandbox).await {
                Ok(abin) => abin,
                Err(e) => return error_message(id, e),
            };
            let path = format!("/tmp/ailoy-screenshot-{}.png", uuid::Uuid::new_v4());
            argv.extend(["screenshot".into(), path.clone()]);
            for flag in ["full", "annotate"] {
                if args.pointer(&format!("/{flag}")).and_then(|v| v.as_bool()) == Some(true) {
                    argv.push(format!("--{flag}"));
                }
            }

            let out = match crate::console::exec(sandbox, argv, Some(TIMEOUT_MS)).await {
                Ok(out) if out.timed_out => return error_message(id, "the screenshot timed out"),
                Ok(out) if out.code != 0 => {
                    let why = if out.stderr.trim().is_empty() {
                        out.stdout
                    } else {
                        out.stderr
                    };
                    return error_message(id, why.trim().to_owned());
                }
                Ok(out) => out,
                Err(e) => return error_message(id, e.to_string()),
            };
            let read = crate::console::read(sandbox, &path).await;
            // Left behind, it would fill the sandbox's disk over a long run.
            let _ = crate::console::exec(sandbox, ["rm", "-f", path.as_str()], None).await;
            let bytes = match read {
                Ok(bytes) => bytes,
                Err(e) => return error_message(id, format!("reading the screenshot: {e}")),
            };
            let Some(mime) = image_mime(&bytes) else {
                return error_message(id, "the screenshot is not an image");
            };

            let image = Part::image_embedded(mime, Bytes::from(bytes))
                .expect("image_embedded always succeeds");
            let mut contents = vec![image];
            // `--annotate` prints the legend of the labels.
            if !out.stdout.trim().is_empty() {
                contents.push(Part::text(out.stdout.trim()));
            }
            Message::new(Role::Tool).with_contents(contents).with_id(id)
        }
    )
}

#[cfg(test)]
mod tests {
    use futures::StreamExt;

    use super::*;
    use crate::{test_sandbox, to_value};

    /// A 1x1 PNG.
    const PNG: &[u8] = &[
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8,
        0xCF, 0xC0, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0xE2, 0x21, 0xBC, 0x33, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ];

    /// A sandbox whose `browser` prints its arguments, one per line, and for `screenshot`
    /// writes [`PNG`] where it is told and says so: the tools are checked against what they
    /// run, not against Chromium.
    async fn sandbox_with_fake_browser() -> crate::TestSandbox {
        let sandbox = test_sandbox().await;
        crate::console::write(&sandbox, "/tmp/shot.png", PNG)
            .await
            .unwrap();
        let script = concat!(
            "#!/bin/sh\n",
            "touch /tmp/ran\n",
            "if [ \"$2\" = @e1 ]; then sleep 1; fi\n",
            "echo \"$@\" >> /tmp/driven\n",
            "if [ \"$1\" = screenshot ]; then cp /tmp/shot.png \"$2\"; echo legend; exit 0; fi\n",
            "if [ \"$2\" = @e9 ]; then echo '✗ Unknown ref: e9' >&2; exit 1; fi\n",
            "for a in \"$@\"; do echo \"$a\"; done\n",
        );
        crate::console::write(&sandbox, "/usr/local/bin/browser", script)
            .await
            .unwrap();
        crate::console::exec(&sandbox, ["chmod", "+x", "/usr/local/bin/browser"], None)
            .await
            .unwrap();
        sandbox
    }

    /// The text of the result of a call to the tool `name` with `args` in `sandbox`.
    async fn called(name: &str, args: Value, sandbox: &Sandbox) -> String {
        let out = (Browser.make(name).unwrap())
            .call(args, "1", sandbox)
            .next()
            .await
            .unwrap()
            .message;
        out.contents[0].as_text().unwrap().to_owned()
    }

    /// Each tool runs its command, each arg as it is, and a command that fails is an error
    /// result with what it said.
    #[tokio::test]
    async fn test_each_tool_runs_its_command() {
        let sandbox = sandbox_with_fake_browser().await;
        let cases = [
            (
                "browser_navigate",
                to_value!({"url": "https://a.b/?q=1"}),
                "open\nhttps://a.b/?q=1",
            ),
            ("browser_navigate_back", to_value!({}), "back"),
            ("browser_snapshot", to_value!({}), "snapshot"),
            ("browser_click", to_value!({"ref": "e3"}), "click\n@e3"),
            ("browser_hover", to_value!({"ref": "@e4"}), "hover\n@e4"),
            (
                "browser_type",
                to_value!({"ref": "e2", "text": "--two words; $HOME", "submit": true}),
                "press\nEnter",
            ),
            (
                "browser_type",
                to_value!({"ref": "e2", "text": "-x"}),
                "fill\n@e2\n--\n-x",
            ),
            (
                "browser_press_key",
                to_value!({"key": "Control+a"}),
                "press\nControl+a",
            ),
            (
                "browser_select_option",
                to_value!({"ref": "e5", "values": ["a", "Bee"]}),
                "select\n@e5\na\nBee",
            ),
            (
                "browser_scroll",
                to_value!({"direction": "down"}),
                "scroll\ndown",
            ),
            (
                "browser_scroll",
                to_value!({"direction": "up", "amount": 50}),
                "scroll\nup\n50",
            ),
            (
                "browser_wait_for",
                to_value!({"text": "Saved"}),
                "wait\n--text\nSaved",
            ),
            (
                "browser_wait_for",
                to_value!({"url": "**/done"}),
                "wait\n--url\n**/done",
            ),
            ("browser_wait_for", to_value!({"time": 1.5}), "wait\n1500"),
            ("browser_tabs", to_value!({"action": "list"}), "tab"),
            (
                "browser_tabs",
                to_value!({"action": "new", "url": "https://a.b"}),
                "tab\nnew\nhttps://a.b",
            ),
            (
                "browser_tabs",
                to_value!({"action": "select", "tab": "t2"}),
                "tab\nt2",
            ),
            ("browser_tabs", to_value!({"action": "close"}), "tab\nclose"),
            (
                "browser_tabs",
                to_value!({"action": "list", "tab": "", "url": ""}),
                "tab",
            ),
            (
                "browser_click",
                to_value!({"ref": "e9"}),
                "error: Unknown ref: e9",
            ),
        ];
        for (name, args, said) in cases {
            assert_eq!(called(name, args, &sandbox).await, said, "{name}");
        }
    }

    /// Calls made at once drive the browser one after another, in the order they were made.
    #[tokio::test]
    async fn test_calls_made_at_once_drive_the_browser_in_turn() {
        let sandbox = sandbox_with_fake_browser().await;
        let calls: futures::stream::FuturesUnordered<_> = ["e1", "e2"]
            .into_iter()
            .map(|r#ref| called("browser_click", to_value!({"ref": r#ref}), &sandbox))
            .collect();
        calls.collect::<Vec<_>>().await;
        let driven = crate::console::read(&sandbox, "/tmp/driven").await.unwrap();
        assert_eq!(String::from_utf8(driven).unwrap(), "click @e1\nclick @e2\n");
    }

    /// A call whose args the tool does not take is an error result, and runs nothing.
    #[tokio::test]
    async fn test_a_call_with_wrong_args_runs_nothing() {
        let sandbox = sandbox_with_fake_browser().await;
        let cases = [
            ("browser_navigate", to_value!({})),
            ("browser_navigate", to_value!({"url": 3})),
            ("browser_click", to_value!({"ref": "#submit"})),
            ("browser_click", to_value!({"ref": "e1", "force": true})),
            ("browser_type", to_value!({"ref": "e1"})),
            (
                "browser_select_option",
                to_value!({"ref": "e1", "values": []}),
            ),
            ("browser_scroll", to_value!({"direction": "sideways"})),
            (
                "browser_scroll",
                to_value!({"direction": "up", "amount": -1}),
            ),
            ("browser_wait_for", to_value!({})),
            ("browser_wait_for", to_value!({"text": "a", "time": 1})),
            ("browser_tabs", to_value!({"action": "select"})),
            ("browser_tabs", to_value!({"action": "open"})),
            ("browser_take_screenshot", to_value!({"full": "yes"})),
        ];
        for (name, args) in cases {
            let said = called(name, args, &sandbox).await;
            assert!(said.starts_with("error: "), "{name}: {said}");
        }
        let ran = crate::console::exec(&sandbox, ["test", "-e", "/tmp/ran"], None).await;
        assert_ne!(ran.unwrap().code, 0, "the browser was run");
    }

    /// Through the real abin: a page opened, read, typed in and clicked, and a ref of a page
    /// left behind an error result.
    #[tokio::test]
    async fn test_a_page_is_opened_typed_in_and_clicked() {
        // A browser takes up to 550 MB.
        let sandbox = crate::test_sandbox_with(&[BROWSER_ABIN], 2048).await;
        let one = concat!(
            "<html><body><input placeholder='Query'>",
            "<a href='/tmp/two.html'>next</a></body></html>",
        );
        crate::console::write(&sandbox, "/tmp/one.html", one)
            .await
            .unwrap();
        crate::console::write(&sandbox, "/tmp/two.html", "<h1>Two</h1>")
            .await
            .unwrap();

        called(
            "browser_navigate",
            to_value!({"url": "file:///tmp/one.html"}),
            &sandbox,
        )
        .await;
        let tree = called("browser_snapshot", to_value!({}), &sandbox).await;
        assert!(tree.contains("textbox \"Query\" [ref=e1]"), "{tree}");
        assert!(tree.contains("link \"next\" [ref=e2]"), "{tree}");
        let typed = called(
            "browser_type",
            to_value!({"ref": "e1", "text": "ailoy"}),
            &sandbox,
        );
        assert_eq!(typed.await, "Done");
        let tree = called("browser_snapshot", to_value!({}), &sandbox).await;
        assert!(tree.contains("ailoy"), "{tree}");
        called("browser_click", to_value!({"ref": "e2"}), &sandbox).await;
        let waited = called("browser_wait_for", to_value!({"text": "Two"}), &sandbox).await;
        assert!(!waited.starts_with("error"), "{waited}");
        let stale = called("browser_click", to_value!({"ref": "e1"}), &sandbox).await;
        assert!(stale.starts_with("error: "), "{stale}");
    }

    #[tokio::test]
    async fn test_screenshot_is_an_image_with_its_legend() {
        let sandbox = sandbox_with_fake_browser().await;
        let args = to_value!({ "annotate": true });
        let out = screenshot_tool_func()
            .call(args, "1", &sandbox)
            .next()
            .await
            .unwrap()
            .message;
        assert!(out.contents[0].is_image(), "{out:?}");
        assert_eq!(out.contents[1].as_text(), Some("legend"));
        let left = crate::console::exec(&sandbox, ["sh", "-c", "ls /tmp/ailoy-screenshot-*"], None)
            .await
            .unwrap();
        assert_ne!(left.code, 0, "the screenshot is removed: {}", left.stdout);
    }
}
