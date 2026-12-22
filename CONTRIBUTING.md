# Contributing

Thanks for your interest in improving **Ailoy**. One Rust crate carries the behaviour; the Python and Node packages are bindings over it, so a change usually touches the crate and then each binding. [`ARCHITECTURE.md`](ARCHITECTURE.md) says which package each kind of code belongs in.

## Development setup

The toolchain is pinned in `rust-toolchain.toml`; `rustup` installs it on the first `cargo` call.

```bash
git clone https://github.com/brekkylab/ailoy
cd ailoy
cargo build
(cd ailoy-py && uv run maturin develop)               # Python
(cd ailoy-node && npm install && npm run build:debug)  # Node
```

An agent's sandbox runs on [virtx](https://github.com/brekkylab/virtx)'s server, which `Client.spawn()` (and the tests) fetch into virtx's cache on first use. Tests that drive a provider read its key from the environment or a `.env` file at the repository root (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `AWS_BEARER_TOKEN_BEDROCK`), and skip without it.

## Running tests and lint

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p ailoy -p ailoy-core -p ailoy-runner -p ailoy-server
(cd ailoy-py && uv run pytest)  # after `maturin develop`
(cd ailoy-node && npm test)     # after `npm run build:debug`
```

A pull request runs the same checks on Linux, without provider keys, so run them locally first. `git config core.hooksPath .githooks` installs the hooks in `.githooks/`: the format check on every commit, and clippy plus the library's tests on every push. `SKIP_HOOKS=1 git push` skips the hook for that one command. A run without provider keys covers less than the suite: say which keys were set when you report one.

Browser tests (`src/browser/mod.rs`) are marked `#[ignore]` and need Chrome; `cargo test --lib browser::tests -- --ignored` runs them (a bare `cargo test -- --ignored` runs the network tests too). The ones that call `TestChrome::start` launch headless Chrome from `AILOY_TEST_CHROME`, which defaults to `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome` on every platform, and panic on spawn with `NotFound` when nothing is at that path: set it to your Chrome or Chromium binary on Linux and Windows. `an_isolated_browser_starts_and_stops_with_the_agent` does not read `AILOY_TEST_CHROME`; it looks for an installed Chrome, Chromium, Edge or Brave the way `Browser::isolated` does, which on Linux means by command name on the `PATH` (`google-chrome`, `chromium` and the like).

## Pull requests

1. Create a topic branch off `main`.
2. Keep changes focused; one logical change per PR.
3. Bring a test that fails without the change. A bug fix comes with the test that caught it; a behaviour change comes with the test that pins the new behaviour, in the surface it lives in.
4. The shape to aim for is the crate first, with each binding connecting to it, but do not hold a PR back for it: a crate change that reaches only one binding, or a change made in one binding without the crate, is welcome as it is. A maintainer may suggest moving it into the crate, and that can be a follow-up PR.
5. Run the checks above before opening the PR.
6. Title the PR with one sentence saying what Ailoy does once it is merged, with no issue number. The issue goes in the description as `Closes #N` or `Resolves #N`.
7. Fill in the pull request template, describing the finished state rather than the rounds of work behind it. Problem, cause, fix and result are for a change that fixes something: drop the ones that do not apply, and a change with no problem behind it has a Changes section in place of Fix. The verification lines and the three checkboxes always stay. `gh pr create --body` does not load the template, so start the description from [`.github/pull_request_template.md`](.github/pull_request_template.md).

## Reporting bugs and requesting features

Open an issue at https://github.com/brekkylab/ailoy/issues with what you ran, what you expected, and what happened, including the language you used Ailoy from. A suspected vulnerability goes through [SECURITY.md](SECURITY.md) instead, never a public issue.

## Code of Conduct

Taking part in this project means following our [Code of Conduct](CODE_OF_CONDUCT.md).

## License

By contributing, you agree that your contributions are licensed under the [Apache-2.0 License](LICENSE.md).
