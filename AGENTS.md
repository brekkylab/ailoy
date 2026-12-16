# AGENTS.md

Ailoy is a library for building AI agents that each own a virtual machine (a [virtx](https://github.com/brekkylab/virtx) sandbox) to work in; a language model drives the agent through tool-augmented turns. The Rust crates carry the behaviour; the Python and Node packages are bindings over them and expose the same API in their own idiom. Read this before changing anything.

## Guidelines

- When changing the structure of the code, follow the design intent in [ARCHITECTURE.md](ARCHITECTURE.md).
- Keep comments to a minimum. They are not a place for notes from the conversation.

## Tests and lint

Run these before pushing. Only `docs/` has pull-request CI (its build), so for the code what you run locally is the gate.

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p ailoy -p ailoy-core -p ailoy-runner -p ailoy-server
(cd ailoy-py && uv run maturin develop && uv run pytest)             # Python
(cd ailoy-node && npm install && npm run build:debug && npm test)    # Node
```

- `git config core.hooksPath .githooks` installs the hooks in `.githooks/`: the format check on every commit, and clippy plus the library's tests on every push. `SKIP_HOOKS=1 git push` skips the hook for that one command.
- Tests that need a provider read its key from the environment or a `.env` file (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `AWS_BEARER_TOKEN_BEDROCK`) and skip without it. A run without keys is quietly narrower than the suite; say which keys were set when you report a run.
- Tests that need a sandbox make one on virtx's default server (`test_sandbox` in `ailoy-runner/src/lib.rs`) and fail loudly when it is missing.
- Against a virtx checkout that is not released (path dependencies on `../virtx`: `virtx-rs` in `[workspace.dependencies]`, `virtx-py` in `[tool.uv.sources]`, `virtx-node` as a `file:` dependency), build it with `cargo xtask build client server-stdio` there, which also signs the server with the hypervisor entitlement on macOS, and point the tests at it: `VIRTX_STDIO=../virtx/target/release/virtx-stdio` for the server and `VIRTX_CORE_LIB=../virtx/target/release/libvirtx_core.dylib` for the library the Python and Node packages load (the library's own tests link it in, and need only the server), each as an absolute path, since a test runs in its own crate's or package's directory. Without `VIRTX_STDIO`, the server of the client's version is fetched from virtx's GitHub release, which an unreleased version does not have.
- A bug fix brings a test that fails without it. A behaviour change brings the test that pins the new behaviour, in the same surface the behaviour lives in: the library's tests are in-module under `#[cfg(test)]`, the bindings' are `ailoy-py/tests/` and `ailoy-node/__test__/`.
- Examples are self-contained: a reader runs one with the command in `README.md` and nothing else set up beyond the provider key.

## Docs

- Run the site with `cd docs && npm ci && npm run dev` and open the address it prints, which ends in `/docs/`. `npm run build` is the pull-request check, and a page can render wrong while the build passes, so look at the pages you touched.
- A guide is one `.mdx` file in `docs/content/guides/`, served at `/docs/guides/<file name>/`. Its frontmatter has a `title` and a one-sentence `description`; the body starts at `##`, since the title is the page's `#`.
- A new page is listed by hand in two places: `docs/sidebar.json` and a card in the overview, `docs/content/index.mdx`. A page missing from the sidebar still builds, but nothing leads to it.
- ailoy.co reads `docs/content/` and `docs/sidebar.json` as they are. The header and styles in `docs/preview/` mirror ailoy.co's, so a change to those needs the same change in ailoy.co. The same goes for the `astro` and `@astrojs/starlight` versions in `docs/package.json`: raise them with ailoy.co's, by hand (Dependabot opens only security updates for `docs/`).
- Code that differs by language goes in `<Tabs syncKey="lang">` with one `<TabItem label="...">` per language, labelled exactly `Python`, `Node.js` and `Rust` so a reader's choice carries across pages; import both from `@astrojs/starlight/components` at the top. A file name goes on the fence as `title="Cargo.toml"`.
- Notes are Starlight asides, `:::note`, `:::tip`, `:::caution` or `:::danger`, closed by `:::`. VitePress syntax does not work here and the build does not catch it: `::: code-group` and `::: warning` are printed as text, `:::warning` renders as a plain paragraph, and a `[label]` after a fence is dropped.
- MDX reads `{`, `}` and `<` in prose as code: put them in backticks or escape them (`\{`, `&lt;`).
- Link to another page by its full path with a trailing slash (`/docs/guides/tools/`, `/docs/guides/tools/#a-heading`). A path without `/docs/` breaks on ailoy.co; `npm run build` checks every such link and anchor.

## Comments and docs

- A comment states what the code beside it does now and why, in as few words as that takes. Not what it replaced, not the issue it fixed, not the conversation that produced it.
- A comment longer than the code it explains is a comment to cut.
- Every relative link in every markdown file resolves on disk.

## Commits and PRs

- Commit titles are `type(scope): summary`, as in `fix(examples): give agents room for long replies` or `docs: add CONTRIBUTING.md`: a lower-case imperative summary of the new state, with no issue number (that goes in the PR).
- A PR's title and description follow Pull requests in `CONTRIBUTING.md`: one sentence saying what Ailoy does once it is merged, and a description started from `.github/pull_request_template.md`, which `gh pr create --body` bypasses.
- PR and issue bodies are written one paragraph per line, never wrapped at a column: GitHub renders every newline as a line break, so a wrapped paragraph shows as ragged lines.
