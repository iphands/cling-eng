# cling-eng: notes for agents

A speech-to-text engine in pure Rust for Cohere's two Transcribe 2.0 models, tuned for one processor (Intel Xeon E5-2690 v2). **The design is written; how far the code is, the boxes in `context/plan.md` say.**

**Start here:** `context/README.md`, then `context/goals.md`, `context/architecture.md` and `context/plan.md`. Work through the plan in order. If `context/priv/README.md` exists, read it before touching any test data or other machine.

## Rules

- **This repository is public.** Never write the names of private machines, people, folders, networks or other projects, nor any words from private recordings, in code, comments, tests, notes, file names, commit messages or program output. Never add recordings, weights or
  golden data. `context/priv/`, `private.toml` and `vendor/` stay out of git. Never use `git add -f`, and look at `git diff --cached` before each commit.
- **Many small commits**, one idea each, as you go. Plain messages that say what changed. No co-author lines and no lines about tools or sessions. **Never push**: the owner does, after reading.
- **No C or C++** anywhere in the dependency tree. A new crate needs a reason in `context/architecture.md`.
- Assembly only in `kernel::x86`. **Everything has to build and pass without it** (`--no-default-features`), and every kernel has to give the same bits as the plain Rust. No `mul_add`, no "fast maths", no changes to MXCSR.
- `unsafe` only in the modules that `context/architecture.md` names, each block with a `SAFETY:` comment.
- Rust 1.99 has to be enough. Don't set `target-cpu` in the project: it was slower.
- The same words and word times as the C engine. If a change alters any, stop and find out why; don't adjust the expected result.
- `vendor/` is to read, build and compare with. Don't copy its comments: some name private things.
- Claims about speed need a measurement on the target, in turns with the C engine (`context/performance.md`). Write down what didn't help, too.
- Downloads over 100 MB: say what, how big and where to, and wait for a yes.
- When the code and `context/` disagree, fix one of them in the same commit.

## Before each commit

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test && cargo test --no-default-features
tools/check-leaks.sh          # tools/install-hooks.sh once per clone, and git runs it on every commit
```

With models and private settings at hand, before finishing a step: `cargo test --release -- --ignored`
