> [!WARNING]
> Ailoy and Brekkylab have NOT launched any token. The "AILOY" token on Base (`0xaEA9FABB4E940FE0790C83A073A547788222Ecab`) is not affiliated with us and uses our name and links without permission. We will never ask you to buy a token. Please be careful.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brekkylab/ailoy/main/docs/public/img/ailoy-logo-signature-white.svg">
    <img alt="Ailoy" src="https://raw.githubusercontent.com/brekkylab/ailoy/main/docs/public/img/ailoy-logo-signature-black.svg" width="352" style="max-width: 50%;">
  </picture>
</p>

<h3 align="center">The open-source agent SDK that gives every agent its own VM.</h3>

<p align="center">
  <img src="https://cdn.simpleicons.org/rust/000000/ffffff" width="16"/> <a href="https://crates.io/crates/ailoy"><img src="https://img.shields.io/crates/v/ailoy?label=ailoy&color=dea584" alt="crates.io"></a>
  <img src="https://cdn.simpleicons.org/python" width="16"/> <a href="https://pypi.org/project/ailoy-py/"><img src="https://img.shields.io/pypi/v/ailoy-py?color=blue&label=ailoy-py" alt="PyPI"></a>
  <img src="https://cdn.simpleicons.org/nodedotjs" width="16"/> <a href="https://www.npmjs.com/package/@brekkylab/ailoy"><img src="https://img.shields.io/npm/v/@brekkylab/ailoy?label=@brekkylab/ailoy&color=339933" alt="npm node"></a>
</p>

<p align="center">
  <a href="https://ailoy.co/docs/"><img src="https://img.shields.io/badge/docs-eng-5a9cae" alt="Documentation"></a>
  <!-- <a href="https://docs.rs/ailoy"><img src="https://img.shields.io/docsrs/ailoy?label=docs.rs" alt="docs.rs"></a> -->
  <a href="https://discord.gg/27rx3EJy3P"><img src="https://img.shields.io/badge/Discord-7289DA?logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://x.com/brekkylab"><img src="https://img.shields.io/badge/X-000000?logo=x&logoColor=white" alt="X"></a>
</p>

<br>

Ailoy is an open-source, model-agnostic agent SDK for Python, Node.js and Rust, with the sandbox built in. Every agent gets a Linux microVM of its own, so it can install software, write and run code, use the GPU and keep files without touching your machine. The sandbox is part of how you build the agent, not a separate service you wire in.

<table align="center">
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/brekkylab/ailoy/main/docs/images/ailoy-cad.gif" alt="CAD modeling"><br><sub><a href="https://ailoy.co/use-cases/cad/">CAD modeling</a></sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/brekkylab/ailoy/main/docs/images/ailoy-sam3-video.gif" alt="Image editing"><br><sub><a href="https://ailoy.co/use-cases/sam3/">Image editing</a></sub></td>
  </tr>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/brekkylab/ailoy/main/docs/images/ailoy-openttd.gif" alt="Gameplay"><br><sub><a href="https://ailoy.co/use-cases/gameplay/">Gameplay</a></sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/brekkylab/ailoy/main/docs/images/ailoy-laya.gif" alt="Laya(JEV)"><br><sub><a href="https://ailoy.co/use-cases/laya/">Laya(JEV)</a></sub></td>
  </tr>
</table>

It supports <img src="https://cdn.simpleicons.org/python" width="16"/> Python, <img src="https://cdn.simpleicons.org/javascript" width="16"/> JavaScript (<img src="https://cdn.simpleicons.org/typescript" width="16"/> TypeScript), and <img src="https://cdn.simpleicons.org/rust/000000/ffffff" width="16"/> Rust APIs, and works on <img src="https://cdn.simpleicons.org/linux/000000/ffffff" width="16"/> Linux, <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/windows11/windows11-original.svg" width="16"/> Windows, and <img src="https://cdn.simpleicons.org/apple/000000/ffffff" width="16"/> macOS.

> [!WARNING]
> Ailoy is under active development, and its API may change between versions.
>
> Ailoy 0.3 is a different library from Ailoy 0.2: code that uses `ailoy-node` or `ailoy-web`, or runs models inside Ailoy itself, is for 0.2 (see the [changelog](https://ailoy.co/docs/changelog/)).

## Why Ailoy

- **A model-agnostic alternative to the Claude Agent SDK and the OpenAI Agents SDK.** The agent loop, shell and file tools, MCP, skills and memory are there, and [the model is one string](https://ailoy.co/features/models/): `anthropic/claude-haiku-5-5`, `openai/gpt-6-luna`, `google/gemini-3.1-pro`, `deepseek-ai/deepseek-chat`, or a model on your own server.
- **The sandbox is built in and runs on your machine.** Each agent's commands and files live in [its own microVM](https://ailoy.co/features/agent-machine/), run by [virtx](https://github.com/brekkylab/virtx), with no Docker, no daemon to set up and no sandbox account. The VM can use [the host GPU](https://ailoy.co/features/gpu/) through Vulkan.
- **One API in Python, Node.js and Rust.** The same builder and run loop in all three, from one Rust core.
- **Runs on the CLI login you already have.** Claude and GPT go through your logged-in Claude Code or Codex by default, so an agent you run yourself on a Claude or ChatGPT plan needs no API key. Gemini goes through Gemini CLI, whose Google sign-in now works only with a Gemini Code Assist license; with a Gemini API key, switch `google` to the `api` backend as [Quickstart](#quickstart) shows. For a product other people use, Anthropic's terms call for an API key, which Ailoy also takes.
- **Where something else fits better:** if you need hosted, autoscaled sandboxes, or CUDA inside the sandbox (the guest GPU is Vulkan).

[How Ailoy compares with the Claude Agent SDK, the OpenAI Agents SDK, OpenHands and Deep Agents](https://ailoy.co/docs/compare/).

[What the Ailoy agent SDK does](https://ailoy.co/agent-sdk/).

## Requirements

The Python and Node.js packages need no system dependencies. Building the Rust crate compiles BoringSSL, so the machine also needs [CMake](https://cmake.org/download/) and libclang ([bindgen's requirements](https://rust-lang.github.io/rust-bindgen/requirements.html) show how to install it on each OS).

Your agent's model needs a way to run: by default its provider's CLI (Claude Code, Codex or Gemini CLI), or its API with a key.

On Windows, the sandbox's microVM runs on the *Windows Hypervisor Platform*, which is off by default.
Turn the optional feature on from an administrator PowerShell and restart, with virtualization enabled in the firmware:

```powershell
Enable-WindowsOptionalFeature -Online -FeatureName HypervisorPlatform
```

## Quickstart

The full walkthrough is in the [quick start](https://ailoy.co/docs/guides/quick-start/), and [Give an agent a sandbox](https://ailoy.co/docs/guides/sandbox/) covers the VM's image, volumes and resources.

By default, Claude, GPT and Gemini run through their CLIs, so install and log in to the one for your model: [Claude Code](https://code.claude.com/docs/en/overview) (`claude`), [Codex](https://github.com/openai/codex) (`codex`) or [Gemini CLI](https://github.com/google-gemini/gemini-cli) (`gemini`, whose Google sign-in needs a Gemini Code Assist license).

To call the provider's API instead, set its key and switch the org to the `api` backend before making the agent, e.g. `ailoy.set_lang_model_provider("anthropic", "api")` in Python (`setLangModelProvider` in Node.js, `ailoy::model::set_lang_model_provider` in Rust):

```sh
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY, GEMINI_API_KEY
```

Amazon Bedrock, OpenRouter and a server you run yourself (vLLM, llama-server, Ollama, LM Studio) are backends too; see the [model providers guide](https://ailoy.co/docs/guides/model-providers/).

Then build your agent with this simple API in your preferred language:

<details>
<summary><b>Python</b></summary>

```sh
pip install ailoy-py
```

```python
import asyncio
from pathlib import Path

import ailoy
from ailoy import Agent
from virtx import Client


async def main() -> None:
    # Starts virtx's server, fetched into its cache the first time.
    with Client.spawn() as client:
        # Each agent's sandbox is made on this server, its image built the first time, and
        # removed as the agent closes.
        ailoy.set_virtx(client)

        spec = {
            # For openai, use "openai/gpt-6-luna"
            "model": "anthropic/claude-haiku-5-5",
            "instruction": "Write what you are asked for into /artifacts.",
            "sandbox": {"image": {"v": 1, "base": "python:3.12-slim-trixie", "steps": []}},
        }
        async with await Agent.from_spec(spec) as agent:
            async for output in agent.run("Create a bar chart comparing the populations of European countries and save it as population.png."):
                for part in output["message"]["contents"]:
                    if part["type"] == "text":
                        print(part["text"])

            # The sandbox's files are reachable until the agent closes.
            sandbox = await client.get_sandbox(agent.sandbox_id)
            Path("population.png").write_bytes(await sandbox.read_file("artifacts/population.png"))


asyncio.run(main())
```

`agent.run` yields one complete message for each step of the tool loop, and `agent.run_stream` streams each message token by token as the model writes it.

</details>

<details>
<summary><b>Node.js</b></summary>

```sh
npm install @brekkylab/ailoy
```

This also installs `@brekkylab/virtx`, the package you use to create sandboxes. If you use pnpm, add `@brekkylab/virtx` yourself, because pnpm only lets your code import packages you list.

```js
const { writeFileSync } = require('node:fs')
const { Agent, setVirtx } = require('@brekkylab/ailoy')
const { Client } = require('@brekkylab/virtx')

async function main() {
  // Starts virtx's server, fetched into its cache the first time.
  const client = Client.spawn()
  try {
    // Each agent's sandbox is made on this server, its image built the first time, and
    // removed as the agent closes.
    setVirtx(client)

    const agent = await Agent.fromSpec({
      // For openai, use "openai/gpt-6-luna"
      model: 'anthropic/claude-haiku-5-5',
      instruction: 'Write what you are asked for into /artifacts.',
      sandbox: { image: { v: 1, base: 'python:3.12-slim-trixie', steps: [] } },
    })
    try {
      for await (const { message } of agent.run('Create a bar chart comparing the populations of European countries and save it as population.png.')) {
        for (const part of message.contents) {
          if (part.type === 'text') console.log(part.text)
        }
      }

      // The sandbox's files are reachable until the agent closes.
      const sandbox = await client.getSandbox(agent.sandboxId)
      writeFileSync('population.png', await sandbox.readFile('artifacts/population.png'))
    } finally {
      await agent.close()
    }
  } finally {
    await client.close()
  }
}

main()
```

`agent.run` yields one complete message for each step of the tool loop, and `agent.runStream` streams each message token by token as the model writes it.

</details>

<details>
<summary><b>Rust</b></summary>

```toml
[dependencies]
ailoy = "0.3"
virtx = "0.3"
futures = "0.3"
anyhow = "1"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

```rust
use ailoy::{
    Agent,
    agent::{AgentSpec, SandboxSpec, default_provider},
    message::{Message, Part, Role},
};
use futures::StreamExt as _;
use virtx::{Client, Files as _, Recipe};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Starts virtx's server, fetched into its cache the first time.
    let client = Client::spawn_virtx([] as [&str; 0]).await?;
    // Each agent's sandbox is made on this server, its image built the first time, and
    // removed as the agent closes.
    default_provider().write().unwrap().virtx = Some(client.clone());

    // For openai, use "openai/gpt-6-luna"
    let spec = AgentSpec::new("anthropic/claude-haiku-5-5")
        .instruction("Write what you are asked for into /artifacts.")
        .sandbox(SandboxSpec::new(Recipe::new("python:3.12-slim-trixie")));
    let agent = Agent::from_spec(spec, Vec::new()).await?;

    let query = Message::new(Role::User).with_contents([Part::text("Create a bar chart comparing the populations of European countries and save it as population.png.")]);
    let mut stream = std::pin::pin!(agent.run(&query));
    while let Some(output) = stream.next().await {
        let message = output?.message;
        if message.role == Role::Assistant {
            for text in message.contents.iter().filter_map(Part::as_text) {
                println!("{text}");
            }
        }
    }

    let sandbox = client.get_sandbox(agent.sandbox_id().unwrap()).await?;
    let png = sandbox.read_file("artifacts/population.png", 0, None).await?;
    std::fs::write("population.png", png)?;
    agent.close().await?;
    Ok(())
}
```

`agent.run` yields one complete message for each step of the tool loop, and `agent.run_stream` streams each message token by token as the model writes it.

</details>


...Or skip the reading: point your coding agent (Claude Code, Codex, Cursor, ...) at this README and tell it what agent you want to build. This repo is its own plugin marketplace, so the [agent skill](https://github.com/brekkylab/ailoy/blob/main/skills/ailoy/SKILL.md) installs with no clone first:

```bash
claude plugin marketplace add brekkylab/ailoy && claude plugin install ailoy@brekkylab
codex plugin marketplace add brekkylab/ailoy && codex plugin add ailoy@brekkylab
```

## What can an agent do?

The examples live in [ailoy-examples](https://github.com/brekkylab/ailoy-examples), each in Rust, Python and Node, with the commands to run them in their READMEs.

> You'll need a GPU (any GPU that supports Vulkan, or Metal on Macs) for the examples that run ML models.

| Example | Description | Use case |
| --- | --- | --- |
| [cad](https://github.com/brekkylab/ailoy-examples/tree/main/cad) | Writes CadQuery, renders the model from four sides, looks at the renders and iterates | [CAD designer](https://ailoy.co/use-cases/cad/) |
| [offshore_leaks](https://github.com/brekkylab/ailoy-examples/tree/main/offshore_leaks) | Analyses the ICIJ Offshore Leaks database with SQL and Python that the agent writes itself | [Data detective](https://ailoy.co/use-cases/offshore-leaks/) |
| [retail_bench](https://github.com/brekkylab/ailoy-examples/tree/main/retail_bench) | Runs a supermarket simulator, one day per turn | [Store manager](https://ailoy.co/use-cases/retail-bench/) |
| [gameplay](https://github.com/brekkylab/ailoy-examples/tree/main/gameplay) | Plays OpenTTD (Transport Tycoon Deluxe) while you watch over VNC | [Game player](https://ailoy.co/use-cases/gameplay/) |
| [sam3](https://github.com/brekkylab/ailoy-examples/tree/main/sam3) | Segments images and videos with SAM3 on the guest GPU (ncnn + Vulkan) | [Video segmenter](https://ailoy.co/use-cases/sam3/) |
| [tts](https://github.com/brekkylab/ailoy-examples/tree/main/tts) | Speaks text in a voice described in words, using Qwen3-TTS | [Voice actor](https://ailoy.co/use-cases/tts/) |
| [laya](https://github.com/brekkylab/ailoy-examples/tree/main/laya) | Answers typed decision questions with a local model on the GPU | [Decision helper](https://ailoy.co/use-cases/laya/) |
| [browser-use](https://github.com/brekkylab/ailoy-examples/tree/main/browser-use) | Waits for what you ask of it, in a window of your own browser | |

Small examples that each show one thing stay here in [`examples/`](https://github.com/brekkylab/ailoy/tree/main/examples). The first, [hello](https://github.com/brekkylab/ailoy/tree/main/examples/hello), is one turn with no tools and no sandbox:

```sh
cargo run --example hello                           # Rust
cd examples/hello/python && uv run main.py          # Python
cd examples/hello/node && npm install && npm start  # Node
```

## How it works

Ailoy gives the agent **a computer of its own**.

Agent stacks are often put together from separate pieces: a library that runs the loop around the model, a hosted service that provides the sandbox, and glue code between the two. Ailoy keeps the loop and the sandbox in one SDK:

- The **Ailoy SDK** runs the agent loop on your host. It sends the prompt to the model, runs the tool calls the model asks for, feeds the results back, and decides when the agent is done.
- **[virtx](https://github.com/brekkylab/virtx)** gives each agent a Linux VM of its own, built on krun, with no separate VM daemon to install. Ailoy makes the VM as the agent starts, of the image and volumes its spec names, and removes it as the agent closes. The VM is the agent's sandbox: its commands and file tools run inside it, and files go in and out of it through virtx, never through your machine's own folders.

That lets you build agents that do more than call predefined tools. Inside its VM an agent can install and use software, write its own scripts and work in a general-purpose computing environment. The VM supports the GPU too, so an agent can run ML models, or even games, in there.

[Concepts](https://ailoy.co/docs/concepts/) explains how the agent, its model, its tools and its sandbox fit together. The [docs](https://ailoy.co/docs/) cover the VM's image, volumes and resources, and the [virtx](https://github.com/brekkylab/virtx) README covers the VM layer itself.

## Building from source

```sh
git clone https://github.com/brekkylab/ailoy
cd ailoy
cargo build
```

For the bindings:

```sh
cd ailoy-py && uv run maturin develop            # Python
cd ailoy-node && npm install && npm run build    # Node.js
```

## Contributing

Bug reports, ideas and pull requests are welcome. [CONTRIBUTING.md](https://github.com/brekkylab/ailoy/blob/main/CONTRIBUTING.md) covers setup, tests and how to open a PR. Questions and show-and-tell go on [Discord](https://discord.gg/27rx3EJy3P).

## License

Apache-2.0. See [LICENSE.md](https://github.com/brekkylab/ailoy/blob/main/LICENSE.md).
