# Architecture

The code is the source of truth. This document explains what the code cannot express, such as design intent.

## Code Structure

Ailoy consists of the following packages.

- ailoy-core: shared data types and client implementation
- ailoy-runner: server library shared by in-memory Ailoy, ailoy-server and the Ailoy cloud service
- ailoy-server: standalone remote server binary
- Clients, each with the in-memory server built in:
  - ailoy-rs: Rust
  - ailoy-py: Python
  - ailoy-node: Node.js

The Ailoy cloud service is not listed here. It runs differently, and its details are out of scope for this document.

To avoid duplication, all common code belongs in ailoy-core, except code common only to servers, which belongs in ailoy-runner.

The client itself also lives in ailoy-core, which is built as a shared library. Each language binding loads this library and is a thin wrapper around it.

A feature goes into the shared crates first, and the same change connects it to the Python and Node.js bindings. When a public API changes, the Quickstart in `README.md` and the examples change with it.

ailoy-runner provides the request handlers, so every server behaves the same. What has to differ between the in-memory, TCP and cloud servers is a trait that each server implements.

## Transport

Ailoy adopts a client-server architecture: a client sends requests to manage and run agents, and a server carries them out. The two communicate over HTTP.

Every transport carries the same HTTP messages to the same handlers. HTTP is the shared layer, and the transport beneath it can be swapped without changing the handlers.

- In-memory: a server in the same process
- TCP: a server running elsewhere

## Clients

There are two kinds of clients: an admin client operates projects, and an app client acts on behalf of an app's end user.

The app client exists so that agents built with Ailoy can be offered to other users.

```mermaid
flowchart LR
  DEV["Developer"] -- "Ailoy auth" --> ADM
  APP["App user"] -- "Bring your own auth" --> PUB
  subgraph ADM["Admin API"]
    PUB["App API"]
  end
```

An admin client can do anything its role allows, while an app client can only start, continue and end its user's own sessions.

## Messages

Ailoy uses a canonical message format that accommodates every model. It follows the Chat Completions format, with a few extensions.
```jsonl
{"role": "user", "contents": [{"type": "text", "text": "..."}, {"type": "image", "image": {"type": "url", "url": "https://..."}}]}
{"role": "assistant", "contents": [{"type": "text", "text": "..."}], "thinking": "...", "signature": "...", "tool_calls": [{"type": "function", "id": "call_1", "function": {"name": "shell", "arguments": {"cmd": "ls"}}}]}
{"role": "tool", "id": "call_1", "contents": [{"type": "value", "value": {"stdout": "...", "exit_code": 0}}]}
{"role": "agent", "id": "researcher", "contents": [{"type": "value", "value": {"status": "completed", "result": "..."}}]}
{"role": "assistant", "contents": [{"type": "text", "text": "..."}]}
```

An `agent` message is from a subagent, whose name is its `id`. See [Subagents](#subagents).

The format is built from the following types.

- Part: a piece of data. It says only what type the data is, such as text or an image.
- Message: data with its role and intent. The role says who it is from, and the field it is in says what it is for: thinking, contents or tool_calls.
- MessageDelta: a piece of a message, for streaming. Deltas add up to a message, and a single delta can also hold a whole one.
- MessageOutput: a complete message produced in a turn, with why it ended and, for a model's message, the tokens it used.
- MessageDeltaOutput: the streaming counterpart of MessageOutput, which adds up to one in the same way.

## Models

Model providers are managed through the following endpoints of the admin API.

| Method | Path | Description |
|--------|------|-------------|
| GET | `/models` | List model providers available on this server |
| PUT | `/models/{org}/key` | Set the API key for a model provider |
| DELETE | `/models/{org}/key` | Delete the API key for a model provider |

A model is named `<org>/<name>`, after whoever makes it. The name does not say how the model is run.
That is the backend's job. The two are separate because the same model can be run in several ways: an open-weight model, for example, can be served directly or called through an API. Each org is set to one backend.

- `cli`: the org's CLI, such as Claude Code
- `api`: the org's own API
- `bedrock`: Amazon Bedrock
- `openrouter`: OpenRouter
- `self-hosted`: a server you run yourself, such as vLLM

## Tools

An agent gets the tools listed in `tools` of its spec. Sandbox tools are added when it has a sandbox, and subagent tools when its spec has `subagents` or it is a subagent itself.

### Toolsets

A toolset is a collection of tools and skills. Toolsets are divided by the resource they work with.

#### Sandbox

The sandbox tools an agent gets depend on the org of its model.

| Model org | Tools |
|---|---|
| `openai` | `shell`, `apply_patch` |
| `google` | `shell`, `read_file`, `write`, `edit` |
| Others | `shell`, `read`, `write`, `edit` |

`imgread` is added only for orgs whose models can receive images in tool results. It is not added for `deepseek-ai`, `moonshotai`, `zai-org`, `Qwen` or `LGAI-EXAONE`.

| Tool | Arguments | Description |
|---|---|---|
| `shell` | `cmd`, `timeout_secs?` | Runs a command in the sandbox with `sh -c`. Returns `{stdout, stderr, exit_code, timed_out, truncated}`. There is no time limit if `timeout_secs` is 0 or omitted |
| `read` | `path`, `offset?`, `limit?` | Returns text with line numbers, 2,000 lines by default and up to 10,000 characters per line. Files over 10 MB, images and other non-text files are errors |
| `read_file` | `file_path`, `start_line?`, `end_line?` | Returns text as is, 2,000 lines by default and up to 2,000 characters per line |
| `write` | `path`, `content` | Overwrites a file, creating any missing parent directories |
| `edit` | `path`, `old_string`, `new_string`, `replace_all?` | Replaces a string. No match is an error, and so is more than one unless `replace_all` is set |
| `apply_patch` | `input` | Applies a patch that adds, deletes, updates or moves files |
| `imgread` | `path` | Returns a PNG, JPEG, GIF or WEBP file of up to 5 MB as an image |

#### Browser

Turning on this toolset adds `browser` to the sandbox's abins.

| Skill | Description |
|---|---|
| `browser` | Describes the commands of `/abin/browser`, which opens pages, reads them, clicks, types and takes screenshots. |

#### Computer-use

Turning on this toolset adds `display` to the sandbox's abins.

| Skill | Description |
|---|---|
| `display` | Describes the commands of `/abin/display`, which runs GUI programs on a screen in memory and takes screenshots. |

#### Web

| Tool | Arguments | Description |
|---|---|---|
| `web_search` | `query`, `max_results?` | Returns `{results: [{title, url, description, source}], total}`. `max_results` is between 1 and 20, and 10 by default |
| `web_fetch` | `url`, `format?`, `offset?`, `length?` | Returns a page as text, markdown or html, in `{url, status, title, content_type, body, body_length_total, next_offset, complete, retrieved_at}` |

#### Subagent

The parent and its subagents get different tools.

An agent whose spec has `subagents` gets the parent's:

| Tool | Arguments | Description |
|---|---|---|
| `spawn_agent` | `agent`, `name`, `message` | Starts a subagent on `message` and returns without waiting for it. `agent` is one of the spec's `subagents`, and `name` is what the caller will call it by |
| `send_message` | `to`, `message` | Puts a message in a subagent's mailbox, which wakes it if it is idle |
| `interrupt_agent` | `name` | Stops a subagent's current turn. It keeps its conversation and can be sent another message |

There is no tool for waiting. A result arrives on its own, and the description of `spawn_agent` tells the model so.

A subagent gets one:

| Tool | Arguments | Description |
|---|---|---|
| `send_message` | `message` | Puts a message in the parent's mailbox while the subagent goes on working. It is for what the parent has to know before the subagent is done, since the final answer is sent without it |

How subagents run is described in [Subagents](#subagents).

#### User input

(TODO)

## Agents

### State Machine

An agent runs as a simple state machine with four states: idle, model inference, tool calling and waiting for subagents.
```mermaid
flowchart LR
  subgraph mb[Mailbox]
    queued[/"user and agent messages"/]
  end
  subgraph loop[Agent loop]
    idle([Idle])
    fetch[Fetch mailbox]
    infer[Model inference]
    called{Tool calls?}
    tool[Tool calling]
    running{Subagents running?}
    wait[Waiting for subagents]
    idle -- mailbox has messages --> fetch
    fetch --> infer
    infer --> called
    called -- yes --> tool
    called -- no --> running
    running -- no --> idle
    running -- yes --> wait
    wait -- mailbox has messages --> fetch
    tool --> fetch
  end
  subgraph conv[Conversation]
    um[/"user or agent message"/]
    am[/"assistant message"/]
    tm[/"tool message"/]
  end
  queued -.-> fetch
  fetch -.-> um
  infer -.-> am
  tool -.-> tm
```

When a message arrives in the mailbox of an idle agent, the agent moves to model inference. If the model calls tools, the agent moves to tool calling and stays there until every result is in, then returns to model inference. Otherwise, it outputs the message and goes back to idle, unless it has subagents running.

With subagents running, the agent waits for its mailbox instead, and returns to model inference when a message arrives. The turn stays open, because a client reads a turn as one stream and a result that came after its end would have no way to reach the client. A turn can therefore hold several messages that call no tools, and it ends where the stream ends.

A tool may also run outside the server. The agent is still in tool calling, and the result arrives in its mailbox as a tool message.

### Subagents

A subagent is an ordinary session of another agent in the same project, with the session that spawned it as its parent. The two talk only through messages.

```mermaid
sequenceDiagram
  participant P as Parent
  participant S as Subagent
  P->>S: spawn_agent(agent, name, message)
  Note over P: Goes on, or waits for its mailbox
  S->>P: agent message with its final answer
  P->>S: send_message(to, message)
  S->>P: send_message(message)
  S->>P: agent message with its final answer
```

A spec lists the names of the agents it may spawn in `subagents`. Each agent's own spec has a `description`, which `spawn_agent` shows to the model so that it can choose among them.

A subagent runs exactly as its own spec says, so an agent behaves the same whoever starts it.

- Context: it starts with its own instruction and the message it is given, not the parent's conversation.
- Sandbox: it gets a sandbox of its own if its spec has one, and none otherwise. It never works in the parent's.
- Model: it is made through the project's provider, like any other agent's. If its key comes from the client, it is the key sent with the parent's turn.

The parent gets the final answer and what the subagent chooses to send before it, and nothing else, which keeps the subagent's work out of its context. Subagents cannot message each other, so that the parent knows of everything they agree on.

Models are trained on the subagents of their own CLI, so each is given a subagent's message in the format it knows: GPT as in Codex, and the others as in Claude Code. The conversation itself keeps one canonical `agent` message, so it does not depend on the model.

A subagent cannot spawn its own, even if its spec has `subagents`, so that agents listing each other cannot spawn without end.
