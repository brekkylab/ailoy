---
title: Changelog
description: "What changed in each Ailoy release, newest first."
tableOfContents:
  maxHeadingLevel: 2
---

What changed in each release of Ailoy, newest first. Each release's full notes and the PRs behind them are on [GitHub releases](https://github.com/brekkylab/ailoy/releases).

## v0.4.0

*December 31, 2026*

:::caution[Breaking changes]
- **The sandbox comes from virtx 0.4.** Move your own virtx dependency to 0.4 as well. In Python, `VolumeMount(path, volume)` takes the place of `SandboxVolume(volume, path)`; the rest is in virtx's [v0.4.0 release notes](https://github.com/brekkylab/virtx/releases/tag/v0.4.0). (#772)
- **An isolated browser opens only the public internet.** To have it open `localhost` or your private network, pass `private_network`. With either browser, the tools refuse local files, the browser's own pages, and link-local and cloud metadata addresses. See [Use a separate browser](/docs/guides/using-browser/#use-a-separate-browser). (#788)
- **Your own errors come back as you raised them.** What a custom model or a provider's factory raises ends the turn or `build()` as that error, not as an `AiloyError`. (#781)
- **Python: `run.aclose()` has to be awaited** to close the turn. (#781)
- **Rust: a `ToolFunc` takes a `ToolEnv`.** The closure of `ToolFunc::new` has it as a third argument, and `ToolFunc::call` takes it in place of `&Sandbox`. `call_pure` returns the stream itself, and `needs_sandbox` is gone. Tools written with `tool_func!` do not change. (#761)
- **Rust: `LangModelOptions` has a new field, `openai`.** A literal that names every field needs `openai: None`, or `..Default::default()`. (#773)
:::

### New features

- **Hooks.** A pre-hook refuses a tool call, a post-hook rewrites its result, and a turn hook ends the turn, for every tool an agent has. See [Hooks](/docs/guides/tools/#hooks). (#757, #763, #778, #781)
- **A context for each run.** `run(query, context=...)` in Python and `run(query, { context })` in Node.js hand a value to the turn's hooks and tools, which the model does not see. See [The run context](/docs/guides/tools/#the-run-context). (#761, #763)
- **Images from your own tools.** A Python or Node.js function can return a tool message with an image part. See [Show the model an image](/docs/guides/tools/#show-the-model-an-image). (#774)
- **OpenAI's `fast` tier**, with `openai_options`. See [Options for OpenAI's API](/docs/guides/model-providers/#options-for-openais-api). (#773)
- **The built-in `shell` tool with an environment and a working directory of your own**, for Rust programs: `get_shell_tool_func_in`. (#758)

### Behaviour changes

- **Stopping a turn stops its work.** `aclose()` and `return()` no longer wait for the step under way: the tool, the model call and the sandbox command are stopped with the turn. A Python turn whose `__anext__()` is cancelled is over. (#775)
- **Claude reads earlier turns from the prompt cache**, on the Anthropic API and Bedrock, as the thinking of those turns is sent again. `usage.input_tokens` is larger for it, and a `max_input_tokens` limit is reached sooner. (#770)
- **A tool that returns an object with the role `"tool"` and `contents`** gives the model that message, not the object as data. (#774)
- **A Python tool's parameters named `context` and `cancelled`** are filled in by Ailoy, unless its schema has an argument of that name. (#763, #775)

### Fixes

- The Claude Code and Gemini CLI backends read the earlier part of a conversation from the prompt cache. (#760)
- Claude Code runs in an empty directory of its own, so the project your program runs in no longer reaches the model. The CLI backends also start a CLI given by a relative path. (#755)
- A refusal or a length limit that cuts a tool call short is reported as such, not as invalid JSON. (#752)
- OpenAI models on Bedrock take `thinking_effort`, and see the images in tool results. (#766, #768)
- `apply_patch` changes and removes whole lines only. (#786)
- On Windows, `browser_upload_file` keeps a sandbox file in the session's upload directory whatever the file is called. ([6988de4](https://github.com/brekkylab/ailoy/commit/6988de44ab60e94488a7ae44c3069910368733c7))
- A Rust project on edition 2021 builds with Rust 1.95 to 1.98. Cargo gave it a version of `html-to-markdown-rs` that needs Rust 1.99. (#789)
- `edit` refuses an empty `old_string`. (#748)
- `read` and `read_file` point the model at the shell tool for a file over 10 MiB. (#746)

### Docs

- [Compare Ailoy](/docs/compare/) with other agent SDKs, and [Ailoy and virtx](/docs/concepts/ailoy-and-virtx/). (#733, #734)
- The licence Gemini CLI's Google sign-in needs. (#737)

## v0.3.4

*December 14, 2026*

:::caution[Breaking changes]
- **The sandbox comes from virtx 0.3.** Ailoy takes virtx 0.3.0 from crates.io, PyPI and npm, so move your own virtx dependency to 0.3 as well. A Rust program that still lists virtx 0.2 fails with `mismatched types` at `.sandbox(...)`; see [Installation](/docs/guides/installation/). (#722)
- **Claude Code and Codex run on the CLI's login**, not on `ANTHROPIC_API_KEY` or `OPENAI_BASE_URL` in the environment. Set the org to `api` to run on a key. With no provider set, `anthropic` and `openai` take `cli` when the CLI is logged in, `api` when only a key is set, and `cli` when neither is. (#689)
- **Rust: message and part deltas fail with `DeltaError`** in place of `anyhow::Error`. `?` into an `anyhow::Result` still compiles. (#624)
:::

### New features

- **String prompts in Rust.** `Agent::run` and `Agent::run_stream` take a string as well as a `Message`. (#642)
- **Fallible Rust tools.** `tool_func!` takes callbacks that return `Result<Value, E>`. (#643)
- **Custom Rust models can implement `infer` alone**; `infer_stream` has a default that streams the whole reply as one delta. (#644)

### Behaviour changes

- **A failed tool returns `error: <reason>`** with the call's ID, in Rust, Python and Node. (#643)
- **Node argument errors are `INVALID_ARG`**, as the [errors page](/docs/sdk/errors/) says. (#631, #657)

### Fixes

- A stream chunk with `"error": null` is read in the Kimi, DeepSeek, GLM, OpenRouter, Qwen and OpenAI-compatible backends. (#667, #682, #683, #684, #685, #686)
- Mixed LF and CRLF line endings no longer merge two stream events. (#663, #668)
- Kimi reports cache reads and writes. (#662)
- A relative `CODEX_HOME` or `GEMINI_CLI_HOME` resolves from your program's working directory. (#696)

### Docs

- Installation names CMake and libclang for the Rust crate, with troubleshooting for BoringSSL builds and mismatched virtx sandbox types. (#727)
- Where the Codex and Gemini CLI backends look for `CODEX_HOME` and `GEMINI_CLI_HOME`. (#693)

## v0.3.3

*November 26, 2026*

:::caution[Breaking changes]
- **The agent runs in a sandbox you hand it.** `ConsoleClient`, its mounts and `.console(...)` are gone. Make a virtx sandbox, mount what it needs where you make it, and pass it with `AgentBuilder.sandbox(...)`. The agent never starts, stops or removes it. (#572)
- **`.system_tools()` is gone**: `.sandbox(sandbox)` gives the agent the shell and file tools for its model family. (#572)
- **`vllm` is now `self-hosted`**, read from `SELF_HOSTED_BASE_URL` (and `SELF_HOSTED_API_KEY` if the server wants one) in place of `VLLM_BASE_URL`. (#556)
- **The old memory tools are removed**: `AgentBuilder.memory` as it was, `mem_search` and `mem_insert`. The new memory below replaces them. (#581)
- **Python 3.11 or later and Node.js 22 or later**, as virtx 0.2 needs. (#600)
- **Sandboxes have no snapshots.** A sandbox's files last until it is removed; keep what a later run needs on a volume. (#600)
:::

### New features

- **Sandboxes you own.** An agent runs its tools in a virtx sandbox you pass it. The virtx server stops the machine when nothing uses it and boots it again when something does, and the tools of one batch now run side by side. See [Giving an agent a sandbox](/docs/guides/sandbox/). (#572)
- **Memory between sessions.** `memory(dir)` gives the agent a folder whose `MEMORY.md` holds short notes on the user. The notes are in the system message from the first turn, and the agent edits them with a `memory` tool. No sandbox is needed. (#592)
- **Your own model server.** The `self-hosted` backend runs a model on any server that speaks the OpenAI-compatible Chat Completions API: vLLM, llama-server, Ollama, LM Studio, SGLang, or a gateway such as LiteLLM. Each org can point at a server of its own, and a `models` map translates names like `Llama-3.3-70B-Instruct` to the server's `llama3.3:70b`. See [Model providers](/docs/guides/model-providers/). (#556)
- **EXAONE.** `LGAI-EXAONE/k-exaone_v2.5` runs on its own API with `EXAONE_API_KEY` alone. (#556)
- **A sandbox's programs as skills.** Each program virtx puts in a sandbox at `/abin` comes with a skill, and the agent lists those skills beside the ones you give it. (#581)

### Behaviour changes

- **The shell tool says why the server killed a command.** A killed command's result has `reason` (`"timeout"`, `"oom"`, ...) as the server names it, and `timed_out` is true only for a timeout, no longer for any exit code 137. (#616)

### Improvements

- Ailoy takes virtx 0.2.1 from PyPI, npm and crates.io. (#600, #616)
- The larger examples moved to [brekkylab/ailoy-examples](https://github.com/brekkylab/ailoy-examples). (#609)
- Ailoy no longer depends on `jsonschema`. (#591)

### Docs

- An [SDK reference](/docs/sdk/) with Python, Node.js and Rust tabs on every entry. (#614)
- The docs have a Welcome page, section tabs, a grouped sidebar, a copy-as-Markdown action on each page, and shorter, rechecked guides. (#589, #599)

## v0.3.2

*November 6, 2026*

### New features

- **Large images are shrunk.** An image past 2576 pixels on its longer edge is shrunk to that edge before it enters the history, so a screenshot agent stays within what a model accepts. (#545)
- **An image cap.** Past `max_images` (30) images in tool results, the oldest are replaced with a short note until `preserve_recent_images` (10) remain. Images a person attached are never replaced, and `max_images=0` turns the cap off. (#545)

  ```python
  AgentBuilder(model).context_manager(max_images=20, preserve_recent_images=5)
  ```

### Behaviour changes

- Every agent caps its images, with or without a context manager. The token limit stays opt-in. (#545)
- The history is truncated only as a turn begins: a turn runs to its end on the history it started with. (#561)

### Fixes

- A `claude_cli` reply reports its last request's usage, not the sum of every request in its run. (#561)
- A `gemini_cli` reply reports only its own request's usage, and counts thinking as output, as `gemini_api` does. (#563)
- The package tests pass on macOS and Windows again. (#540)

### Docs

- The docs moved to [ailoy.co/docs](https://ailoy.co/docs/). (#559)
- New guides: [Tools](/docs/guides/tools/), [Skills](/docs/guides/skills/) and [Context manager](/docs/guides/context-manager/), each with Python, Node.js and Rust examples. (#522)
- The new Ailoy logo in the README, the docs and the favicon. (#558)

## v0.3.1

*October 23, 2026*

:::caution
v0.3.1 is not compatible with v0.3.0, and there is no migration path.
:::

### New features

- **Models by their maker's name.** A model is `<org>/<name>`: `anthropic/claude-haiku-5-5`, `openai/gpt-5.6-luna`, `deepseek-ai/DeepSeek-V3.2`. The name stays the same whichever backend runs it.
- **No API key for Claude, GPT or Gemini.** By default they run through the CLI already on the machine (Claude Code, Codex or Gemini CLI) on your existing login. `set_lang_model_provider(org, backend)` switches an org to `api`, `bedrock`, `openrouter` or `vllm`. (#486)
- **Browser use.** `.browser()` gives the agent your own browser in a window of its own; `.browser(isolated=True)` gives it a separate one. It can navigate, read pages, click, type, scroll, take screenshots, and handle dialogs and tabs. (#510)
- **Tools registered like models.** `set_tool_provider(name, provider)` maps a tool name to how it is built, and every built-in tool is registered from the start. (#498)
- **Thinking and structured output everywhere.** `.thinking_effort(...)` and `.output_schema({...})` work on every backend.
- **Context manager.** `.context_manager(max_input_tokens, preserve_recent_turns)` blanks old tool results once the input passes the limit, counting cached input. (#534)
- **A skill for your coding agent.** `claude plugin marketplace add brekkylab/ailoy && claude plugin install ailoy@brekkylab` teaches it to build agents with Ailoy. (#500)

### Improvements

- `web_fetch` and `shell` size their results to fit in one tool result. (#531)
- A tool result the model's API refuses, an oversized image say, goes back to the model as an error and the conversation goes on. (#529)
- A reply cut off at the model's output limit is delivered, then reported as an error. (#523)
- `usage.input_tokens` counts everything a call read, cached or not.

### Removed

- The subagent and A2A APIs. (#496)
- Claude 4.5 models (Opus, Sonnet, Haiku) are not supported.

## v0.3.0

*October 2, 2026*

Ailoy was rebuilt as an agent builder that gives every agent a computer of its own: a microVM powered by [virtx](https://github.com/brekkylab/virtx).

- **Not compatible with v0.2.x**, and there is no migration path.
- **Rust.** Ailoy is now also a Rust crate, beside Python and Node.js.
- **New npm package:** `@brekkylab/ailoy`. `ailoy-node` will be deprecated, and `ailoy-web` is discontinued.
- **Removed:** local model inference, the knowledge and vector store (RAG), and the WebAssembly build.

## Earlier releases

v0.2.x and earlier were a different library, with local model inference, RAG and a WebAssembly build. Their notes are on GitHub:

| Version | Date | Highlights |
| --- | --- | --- |
| [v0.2.5](https://github.com/brekkylab/ailoy/releases/tag/v0.2.5) | January 9, 2026 | Example fixes, Korean docs |
| [v0.2.4](https://github.com/brekkylab/ailoy/releases/tag/v0.2.4) | January 6, 2026 | TVM moved to Rust; `InferenceConfig` renamed `LangModelInferConfig` |
| [v0.2.3](https://github.com/brekkylab/ailoy/releases/tag/v0.2.3) | December 18, 2025 | Model management APIs, `proxy_url` for `web_fetch` |
| [v0.2.2](https://github.com/brekkylab/ailoy/releases/tag/v0.2.2) | December 2, 2025 | Built-in `web_search_duckduckgo` and `web_fetch` tools |
| [v0.2.1](https://github.com/brekkylab/ailoy/releases/tag/v0.2.1) | November 20, 2025 | TVM update; `MessageDelta.to_message()` renamed `finish()` |
| [v0.2.0](https://github.com/brekkylab/ailoy/releases/tag/v0.2.0) | November 10, 2025 | Core rewritten in Rust |
| [v0.1.0](https://github.com/brekkylab/ailoy/releases/tag/v0.1.0) | August 14, 2025 | WebAssembly support |
| [v0.0.1 – v0.0.6](https://github.com/brekkylab/ailoy/releases?q=v0.0) | May – August 2025 | First releases |
