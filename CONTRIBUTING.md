# Contributing

Bug reports, benchmarks from real devices and code are welcome.

## Build and test

```sh
git submodule update --init --depth 1
cargo test --workspace --release
```

Tests that need models are skipped unless you fetch them (1.2 GB):

```sh
scripts/fetch_test_models.sh ~/lithium-test-models
LITHIUM_TEST_MODELS=~/lithium-test-models cargo test --workspace --release --features lithium-cli/native
```

Before a pull request: `cargo fmt --all` and `cargo clippy --workspace --all-targets -- -D warnings`.
Windows without Visual Studio: see `scripts/env.sh`.

## Expectations

- One topic per pull request, with [Conventional Commits](https://www.conventionalcommits.org).
- A bug fix comes with a test that failed before.
- A claim about speed or memory comes with numbers from `scripts/compare_llama.py` or `lithium bench`,
  including the JSON, and says what the machine was. Report experiments that failed, too.
- Every `unsafe` block says why it is sound. New dependencies need a reason.
- After a change to threads, `unsafe` code or the C++ shim, run the `sanitizers` experiment on your branch:
  `gh workflow run experiments.yml --ref BRANCH -f experiment=sanitizers`.
- Expensive decisions get a record in `docs/adr`.
- Do not patch `third_party/llama.cpp`. Send improvements upstream.

Contributions are licensed under Apache-2.0. Security problems: see [SECURITY.md](SECURITY.md).
