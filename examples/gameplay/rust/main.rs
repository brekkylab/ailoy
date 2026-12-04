//! An agent that plays OpenTTD, running in a sandbox, while you watch it over VNC.
//!
//! ```sh
//! cargo run --example gameplay
//! cargo run --example gameplay -- "Connect every town over 1000 people by air"
//! ```
//!
//! [OpenTTD](https://www.openttd.org) is the open-source game after Transport Tycoon Deluxe,
//! and with OpenGFX, OpenSFX and OpenMSX, everything it needs is free: there is nothing to
//! bring. The sandbox's image installs it all from Debian, and the sandbox runs the game as a
//! dedicated server, in which the agent runs a company: it looks at towns and industries, builds stations, roads
//! and airports, buys vehicles and lets time pass, and sees from the company's books what
//! earns.
//!
//! **One sandbox**: the agent's, made as its spec says. The game runs in it as a process the
//! spec starts in the background, and the agent's commands beside it.
//!
//! **How it plays**: the skill's `ttd.py` speaks to the server's admin port, and the
//! `AiloyBridge` Game Script inside the game takes what it says as commands and carries them
//! out for the company. The script finds roads and places for stations itself, so the agent
//! decides what to connect and not which tile each piece goes on. The company is opened by
//! the `AiloyCompany` AI, which does nothing else: an AI is the one way to open a company
//! on a dedicated server. The game stands paused between the agent's commands, and runs
//! while one is carried out and while the agent waits.
//!
//! The agent plays in rounds: each ends when it stops to answer, and the next begins with
//! the date, until the game has run for `OPENTTD_YEARS` years. Older command output drops out
//! of its context as it goes, and its notes in `artifacts/notes.md` carry what it knows.
//!
//! **Ports**: `ttd.py` reaches the game's admin port at `127.0.0.1` in the sandbox, and takes
//! screenshots with virtx's `display`, the abin the viewer runs on. Only the VNC server's port is opened, and forwarded to an
//! address on this machine's loopback, which the program prints.
//!
//! **Watching**: open that address as `vnc://127.0.0.1:PORT` (Screen Sharing on macOS, or any
//! VNC viewer) with the password `openttd`: a client of the
//! game there spectates, and its view follows what the agent builds. You can start a company
//! of your own from its menu and play against the agent.
//!
//! * The volume `ailoy-gameplay` at `/skills/openttd`, read-only — `../shared/`, put there each
//!   run: the skill (`SKILL.md`, `ttd.py`, `admin.py`) and, in `server/`, `start.sh`, the Game
//!   Script and the AI.
//! * `/artifacts` in the sandbox — the agent's notes, the screenshots it took, the saved games
//!   in `user/openttd/save/` (the last as `ailoy-final.sav`), and the logs, copied to
//!   `artifacts/` beside this file at the end.
//!
//! Environment, also read from `.env`:
//!
//! * `AILOY_MODEL` — the agent's model, `anthropic/claude-sonnet-5` by default; its org's backend
//!   has to be set up as `docs/content/guides/model-providers.mdx` says. It reads
//!   screenshots when it looks, so it should take images.
//! * `OPENTTD_YEARS` — how many years of the game the agent plays, `3` by default. A game
//!   month takes a minute to pass.
//! * `OPENTTD_SEED`, `OPENTTD_YEAR`, `OPENTTD_MAP_X`, `OPENTTD_MAP_Y` — the new game's random
//!   seed, its first year (`1950`), and its size as powers of two (`8`, 256 tiles).
//! * `OPENTTD_SIZE` — the viewer's display, `1280x720` by default.
//! * `OPENTTD_VNC_PASSWORD` — the viewer's password, `openttd` by default.

use std::{io::Write as _, path::Path};

use ailoy::{
    Agent,
    agent::{AgentSpec, SandboxSpec, TruncationPolicy, default_provider},
    console::exec,
    message::{FinishReason, Message, Part, Role},
};
use anyhow::{Context as _, bail};
use futures::StreamExt as _;
use virtx::{Client, Files as _, PortForwarder, PortSide, Recipe};

/// The VNC server's port in the sandbox.
const VNC_PORT: u16 = 5900;

/// The goal when none is given.
const GOAL: &str = "Make Ailoy Transport as valuable as you can: build routes that earn, \
    grow the ones that work, and have the loan paid back by the end if you can.";

/// Rounds at most, so that an agent that answers at once each time does not go on forever.
const MAX_ROUNDS: usize = 200;

/// The settings `start.sh` reads, passed on to it when they are set here.
const GAME_SETTINGS: [&str; 5] = [
    "OPENTTD_SEED",
    "OPENTTD_YEAR",
    "OPENTTD_MAP_X",
    "OPENTTD_MAP_Y",
    "OPENTTD_ADMIN_PASSWORD",
];

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    let goal = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    let goal = if goal.is_empty() {
        GOAL.to_string()
    } else {
        goal
    };
    let years: i32 = std::env::var("OPENTTD_YEARS")
        .ok()
        .map(|y| y.parse())
        .transpose()
        .with_context(|| "OPENTTD_YEARS is a number of years")?
        .unwrap_or(3);
    let size = std::env::var("OPENTTD_SIZE").unwrap_or_else(|_| "1280x720".to_string());
    let password = std::env::var("OPENTTD_VNC_PASSWORD").unwrap_or_else(|_| "openttd".to_string());
    let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/gameplay");

    // The virtx server, fetched into virtx's cache the first time: a host that installed only
    // ailoy has none. The sandboxes it holds go when this program does.
    let client = Client::spawn_virtx([] as [&str; 0]).await?;
    default_provider().write().unwrap().virtx = Some(client.clone());

    // The volume, made the first time and kept on the server: `409` says it is there already.
    let files = match client.create_volume(Some("ailoy-gameplay")).await {
        Err(e) if e.status() == Some(409) => client.get_volume("ailoy-gameplay").await?,
        made => made?,
    };

    // `shared/`, every file of it, onto it.
    let mut dirs = vec![(here.join("shared"), String::new())];
    while let Some((dir, at)) = dirs.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let to = format!("{at}{}", entry.file_name().to_string_lossy());
            if entry.file_type()?.is_dir() {
                files.create_dir_all(to.clone()).await?;
                dirs.push((entry.path(), format!("{to}/")));
            } else {
                files
                    .write_file(to, std::fs::read(entry.path())?, None)
                    .await?;
            }
        }
    }

    // The game, started in the background as the sandbox is made, for as long as the game runs.
    // A process takes no environment of its own, so the settings go through `env`. `start.sh`
    // says `ready` once the game is up, into `/tmp/start.log`, and `exited` follows if it ends.
    let mut start = vec!["env".to_string()];
    for name in GAME_SETTINGS {
        if let Ok(value) = std::env::var(name) {
            start.push(format!("{name}={value}"));
        }
    }
    start.extend([
        "sh".to_string(),
        "-c".to_string(),
        "sh /skills/openttd/server/start.sh \"$@\" >/tmp/start.log 2>&1; \
         echo exited >>/tmp/start.log"
            .to_string(),
        "start.sh".to_string(),
        size,
        password.clone(),
    ]);

    // The image: the game, and the free graphics, sounds and music it needs, and Python for
    // `ttd.py`. The viewer's screen and its screenshots are the `display` abin's. Built the
    // first time a sandbox needs it, and kept on the virtx server for the next.
    let recipe = Recipe::new("debian:trixie-slim").step(
        "apt-get update \
        && apt-get install -y --no-install-recommends \
            openttd openttd-opengfx openttd-opensfx openttd-openmsx python3 \
        && rm -rf /var/lib/apt/lists/*",
    );
    let sandbox = SandboxSpec::new(recipe)
        .process(start)
        .readonly_volume(files.name(), "/skills/openttd")
        .port(VNC_PORT)
        .abin("display")
        .vcpus(2)
        .memory_mib(2048);
    let spec = AgentSpec::new(
        std::env::var("AILOY_MODEL").unwrap_or_else(|_| "anthropic/claude-sonnet-5".to_string()),
    )
    .instruction(concat!(
        "You play OpenTTD: a game is running in your sandbox, and one company in it is yours. ",
        "Read the openttd skill before anything else, and play with its `ttd.py`.\n\n",
        "You play in rounds. In each, look at how the company is doing, decide what to build or ",
        "change, do it, and let time pass with `wait`, a month or two at a time, checking the ",
        "report each time. End a round with a few lines on what you did and how it is going; the ",
        "next begins with the date.\n\n",
        "# Artifacts\n\n",
        "Path: `/artifacts`\n\n",
        "Keep your notes in `/artifacts/notes.md`: the routes, their stations, depots and ",
        "vehicles, what each earns, and your plan. Update them as you go. Command output from ",
        "earlier rounds drops out of what you remember; the notes do not.",
    ))
    .sandbox(sandbox)
    .skill("/skills/openttd")
    // Many commands a round, each with its output: keep the last two rounds' results whole,
    // and of the screenshots the agent reads, the latest ten once more than thirty have
    // built up.
    .truncation(TruncationPolicy {
        max_input_tokens: 80_000,
        preserve_recent_turns: 2,
        ..Default::default()
    });
    println!("Making the sandbox; the first time, its image is built, which takes a few minutes.");
    let agent = Agent::from_spec(spec, Vec::new()).await?;
    let sandbox = client
        .get_sandbox(agent.sandbox_id().context("the agent has a sandbox")?)
        .await?;

    let wait = "until grep -qx ready /tmp/start.log 2>/dev/null; do \
        grep -qx exited /tmp/start.log 2>/dev/null && exit 1; sleep 0.5; done";
    if exec(&sandbox, ["sh", "-c", wait], Some(300_000))
        .await?
        .code
        != 0
    {
        let log = exec(&sandbox, ["cat", "/tmp/start.log"], None).await?;
        bail!("OpenTTD did not start:\n{}", log.stdout);
    }
    let viewer = PortForwarder::open(&sandbox, VNC_PORT, PortSide::Sandbox, None).await?;
    println!(
        "OpenTTD is running. Watch it at vnc://{} (password: {password}).",
        viewer.local()
    );

    let mut date = game_date(&sandbox).await?;
    let until = year_of(&date)? + years;

    let mut prompt = format!(
        "It is {date}, and the game is yours until {until}-01-01. {goal}\n\n\
        Start by reading the skill, then look at the company, the largest towns and the \
        industries, and build a first route that will earn."
    );
    for round in 1..=MAX_ROUNDS {
        println!("\n=== Round {round}: {date} ===\n");
        play(&agent, &prompt).await?;

        date = game_date(&sandbox).await?;
        if year_of(&date)? >= until {
            println!("\n=== The game has reached {date} ===");
            break;
        }
        prompt = format!(
            "It is {date}; the game is yours until {until}-01-01. Go on: read your notes, check \
            the report, then fix what needs fixing, grow what earns, and let time pass."
        );
    }

    let out = exec(
        &sandbox,
        ["python3", "/skills/openttd/ttd.py", "save", "ailoy-final"],
        Some(60_000),
    )
    .await?;
    print!("{}", out.stdout);

    // The sandbox's `/artifacts`, every file of it, to `artifacts/` here.
    let mut dirs = vec![String::new()];
    while let Some(at) = dirs.pop() {
        std::fs::create_dir_all(here.join("rust/artifacts").join(&at))?;
        for entry in sandbox.read_dir(format!("artifacts/{at}")).await? {
            let from = format!("{at}{}", entry.name);
            if entry.metadata.is_dir {
                dirs.push(format!("{from}/"));
            } else {
                let bytes = sandbox
                    .read_file(format!("artifacts/{from}"), 0, None)
                    .await?;
                std::fs::write(here.join("rust/artifacts").join(&from), bytes)?;
            }
        }
    }
    // The sandbox goes as the agent closes, and the game with it.
    println!("The game is still there to look at. Press Enter to stop.");
    tokio::task::spawn_blocking(|| std::io::stdin().read_line(&mut String::new())).await??;
    drop(viewer);
    agent.close().await?;
    Ok(())
}

/// Run one round of the agent, printing what it says and does.
async fn play(agent: &Agent, prompt: &str) -> anyhow::Result<()> {
    let query = Message::new(Role::User).with_contents([Part::text(prompt)]);
    let mut stream = std::pin::pin!(agent.run(&query));
    while let Some(output) = stream.next().await {
        let output = output?;
        // The run ends on any other reason as well, and without this it ends in silence.
        if matches!(output.finish_reason, FinishReason::Length {}) {
            eprintln!("(the reply was cut off at the token limit)");
        }
        let message = output.message;
        match message.role {
            Role::Assistant => {
                for text in message.contents.iter().filter_map(Part::as_text) {
                    println!("{text}");
                }
                for call in message.tool_calls.iter().flatten() {
                    if let Some((_, name, args)) = call.as_function() {
                        println!("→ {name} {}", serde_json::to_string(args)?);
                    }
                }
            }
            // A screenshot is an image part: its bytes are no use on a terminal. And the
            // rest only as much as shows what came back.
            Role::Tool => {
                for part in &message.contents {
                    if part.is_image() {
                        println!("← [image]");
                    } else {
                        let text = serde_json::to_string(part)?;
                        let cut: String = text.chars().take(600).collect();
                        let more = if cut.len() < text.len() { " …" } else { "" };
                        println!("← {cut}{more}");
                    }
                }
            }
            _ => {}
        }
        std::io::stdout().flush()?;
    }
    Ok(())
}

/// The game's date, as `YYYY-MM-DD`.
async fn game_date(sandbox: &virtx::Sandbox) -> anyhow::Result<String> {
    let out = exec(
        sandbox,
        ["python3", "/skills/openttd/ttd.py", "--json", "status"],
        Some(60_000),
    )
    .await?;
    if out.code != 0 {
        bail!("asking the game its date:\n{}", out.stderr);
    }
    let status: serde_json::Value =
        serde_json::from_str(&out.stdout).with_context(|| "reading the game's status")?;
    status["date"]
        .as_str()
        .map(str::to_string)
        .context("the game's status has no date")
}

fn year_of(date: &str) -> anyhow::Result<i32> {
    date.split('-')
        .next()
        .and_then(|y| y.parse().ok())
        .with_context(|| format!("{date} is not a date"))
}
