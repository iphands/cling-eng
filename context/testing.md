# Testing

## Four layers

| | Needs | Runs |
|---|---|---|
| 1. Parts, and a tiny made-up model | nothing | always: `cargo test`, and in CI |
| 2. Published models | a published model's folder | `CLING_MODELS=… cargo test --release -- --ignored published` |
| 3. Private recordings | `private.toml` | `cargo test --release -- --ignored private` |
| 4. Speed | the target processor, quiet | by hand, see [performance.md](performance.md) |

A test that can't run **says so and why** (`skipped: no private.toml`). Passing in silence is how things rot.

### 1. Parts

Each document has a list of checks for its part. Beyond those:

- **A tiny made-up model**: width 64, 3 layers, 2 decoder layers and so on, with weights from a fixed random generator, written as a real safetensors file into a temporary folder. The text is nonsense, but everything runs: loading, batches,
  decoder, word times. Compare: every kernel, 1 to 10 threads, alone and among others, feature `asm` on and off. Equal bits where the batches are the same; equal tokens otherwise. *Made-up scores can be close to each other; if tokens flip between batches, take larger weights.*
- **Hostile files**: header length 0, beyond the file, larger than memory; offsets that overlap, run backwards or overflow; missing tensors; wrong shapes; cut short. An error each time, never a panic. The same for WAV files and HTTP requests. A few minutes of `cargo fuzz` on
  all three would be good.
- **Odd sound**: nothing, 1 sample, 319, 320, 1,281; silence; noise; clipped; exactly 35 s and one sample more; 5 minutes; NaN.

`[profile.dev]` has `opt-level = 2`: all checks are still in, and the tests take 15 s in place of minutes.

### 2. Published models

Both models come with `tests/samples.json` and `tests/audio/`: two FLEURS recordings for each language, with the transcript and the word times that `transformers` gives. The two English ones
(`en_us-1671__row_000110.wav`, 10 s, 21 words, and `en_us-1852__row_000300.wav`, 26 s, 41 words), under `outputs.verbatim.transcript` and `.words`, are **the public test of this project**.
The C engine gives **exactly** those transcripts and times with both models (checked, once it took the published names). So must this one.

`engine::tests::published_samples` tests the library with them, and `crates/cling/tests/published.rs` the finished program, command and server, against the lines in `published-small.jsonl` and `published-large.jsonl` beside it.

Download them, don't copy them into the repository: users can get them from the same place. FLEURS has a licence of its own (CC BY 4.0, as far as known; check before ever including any).

### 3. Private recordings

Settings are in **`private.toml`**, at the top of the repository and not in git. `private.example.toml` *is* in git and shows the form, with made-up paths:

```toml
[models]
published_small = "/path/to/cohere-transcribe-2.0-nano"
published_large = "/path/to/cohere-transcribe-2.0"
tuned_small = "/path/to/a/fine-tuned/one"          # optional
tuned_large = "/path/to/a/fine-tuned/one"

[golden]                    # what the C engine gave, stage by stage; see below
tuned_small = "/path/to/golden/small"
tuned_large = "/path/to/golden/large"

[speed]
sounds = "/path/to/a/folder/of/wav/files"

[leaks]
words = "context/priv/words.txt"
```

Every entry may be missing; then its tests are skipped, and say so. `CLING_PRIVATE=/other/file.toml` points elsewhere.

**Golden data**, one folder per recording, named `case-01`, `case-02` and so on, never after the recording:

| File | What |
|---|---|
| `sound.f32` | samples, little-endian |
| `result.json` | text, certainty, complete, words with times in hundredths, chunks as `[from, to]`, tokens and their probabilities per chunk |
| `<stage>.<chunk>.f32` | each chunk alone in its batch: mel, sub, ff1, att, conv, layer0, layer8, last, enc, bridge, mid, marks as `[frame][number]`, and kv as it lies in memory |
| `whole/` | the same with all chunks of the recording in one batch |
| `stages.json` | how many numbers a row of each has |

and `together/`, all recordings handed over at once: `results.json`, and the stages with the chunks counted through. `src/private.rs` in the library reads all of it.

It is made with the C engine, by a script in `priv/`, and stays wherever `private.toml` says, outside the repository.

**What to compare it with.** The C engine in `vendor/` has two options that make it follow this project's rules for tiny numbers. Built that way (`oracle.so`, see `vendor/c-engine/COPIED-FROM.txt`) it does the same operations in the same order as the Rust should. So on the same processor, with the same system library for
`ln`, `sin`, `cos`, and with the same batches: **equal bits, stage by stage**. When a stage differs, it is a bug or a different order of additions, and you know in which stage. If it turns out that the C compiler reordered something somewhere, write down where, and allow 1e-6 relative just there.

**What these tests may print**: numbers of cases, stages, sizes of differences, times. **Never text, words or file names.** With `CLING_SHOW_PRIVATE=1` they may, for looking into a difference by yourself; that output goes nowhere.

## Keeping private things private

`tools/check-leaks.sh`, run before every commit (as a git hook that `tools/install-hooks.sh` sets up) and over the whole history before the owner publishes:

- no sound, weights, numpy files or archives, by ending; **nothing that isn't plain UTF-8 text**, whatever it is called, but for the logo's PNGs in `assets/png/`; nothing over 500 KB;
- none of the words in the private word list, upper or lower case, in files, file names or commit messages. The list is itself private: without it the script does the rest and says that it had no list. The script says where it found a word, never which. The one exception is this repository's own address, in exactly that form;
- `context/priv`, `private.toml` and `vendor` aren't tracked.

`tools/test-check-leaks.sh` puts bad files and bad words in a temporary repository and expects the script to refuse each of them.

Things that slip through easily: snapshots of test output; a panic message with a path; `debug` paths inside a program that is given to others (use `--remap-path-prefix`); a transcript in an issue or a commit message; the example settings.

## In CI

Format, clippy with warnings as errors, tests with and without `asm` in debug and release, `cargo check --target aarch64-unknown-linux-gnu --no-default-features`, Rust 1.99 and the newest, Miri on `team`, `memory`, `maths` and `product` with small sizes (with `RUSTFLAGS="-D warnings"`, and it compiles the crate only when it runs the tests, so `--no-run` shows nothing), no C in the tree, the leak check without its list.
CI machines have AVX2, so the assembly runs there too.
