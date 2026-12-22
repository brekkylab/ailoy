# AGENTS.md

## Guidelines

- When changing the structure of the code, follow the design intent in [ARCHITECTURE.md](ARCHITECTURE.md).
- Keep comments to a minimum. They are not a place for notes from the conversation.

## Tests and lint

Run these before pushing. A pull request runs them too, on Linux and without provider keys (`ci`); `docs/` has its own build (`docs`).

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p ailoy -p ailoy-core -p ailoy-runner -p ailoy-server
(cd ailoy-py && uv run maturin develop && uv run pytest)             # Python
(cd ailoy-node && npm install && npm run build:debug && npm test)    # Node
```

- Tests that need a provider key skip without it. Say which keys were set when you report a run; `CONTRIBUTING.md` lists them.
- An unreleased virtx needs a local build: run `cargo xtask build client server-stdio` in its checkout, then set `VIRTX_STDIO` to its `target/release/virtx-stdio` and, for the Python and Node tests, `VIRTX_CORE_LIB` to its `target/release/libvirtx_core.dylib` (`.so` on Linux). Both are absolute paths.
- A bug fix or behaviour change brings a test that fails without it, in the surface it lives in.
- An example runs with the command in `README.md` and a provider key, and no other setup.

## Commits and PRs

- Commit titles are `type(scope): summary`, as in `fix(examples): give agents room for long replies` or `docs: add CONTRIBUTING.md`: a lower-case imperative summary of the new state, with no issue number (that goes in the PR).
- A PR's title and description follow Pull requests in `CONTRIBUTING.md`: one sentence saying what Ailoy does once it is merged, and a description started from `.github/pull_request_template.md`, which `gh pr create --body` bypasses.
- PR and issue bodies are written one paragraph per line, never wrapped at a column: GitHub renders every newline as a line break, so a wrapped paragraph shows as ragged lines.
