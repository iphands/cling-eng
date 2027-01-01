<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" alt="cling-eng" width="480">
  </picture>
</h1>

Speech to text on an ordinary processor, in pure Rust. It runs Cohere's open [Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B) and
[Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M) models, and nothing else, as fast as it can.

- Recordings in; out come the text, how certain the model was, and when each word was said, to a hundredth of a second.
- Many recordings at once, short or long. It fills batches with them without padding.
- A Rust library, a command (`cling`), and a small server for programs on the same machine.
- One program without Python, PyTorch or a C compiler. No graphics card.
- English, verbatim. The models know more languages; that is for later.

For Cohere's own English samples, both models give exactly the transcripts and word times that Cohere publishes with them.

## Quick start

You need Rust 1.99 or newer, [Hugging Face's `hf`](https://huggingface.co/docs/huggingface_hub/guides/cli) for the download (or anything else that fetches the files), and for Nano about 1 GB of disk and 2 GB of memory (the large one: 5 and 6).

```sh
git clone https://github.com/iphands/cling-eng && cd cling-eng
cargo build --release
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir nano
target/release/cling transcribe --model nano nano/tests/audio/en_us-1671__row_000110.wav
```

```json
{"file":"nano/tests/audio/en_us-1671__row_000110.wav","seconds":10.02,"text":"Congress began funding …","certainty":0.866,"complete":true,"words":[["Congress",0.47,0.89],["began",0.89,1.23]]}
```

Your own recordings have to be WAV, one channel, 16 kHz. This makes them so: `ffmpeg -i in.m4a -ar 16000 -ac 1 -c:a pcm_s16le out.wav`

## The command

```sh
cling transcribe --model nano *.wav                  # a line of JSON for each, in order
cling transcribe --model nano --format text a.wav    # only the text
cling serve      --model nano                        # on 127.0.0.1:8765
cling info       --model nano                        # processor, kernel, threads
cling bench      --model nano *.wav                  # how fast it is, and where the time goes
```

Give it all your files at once: it works on them side by side, which is much faster than one by one. `cling --help` has the rest, raw samples too.

- `certainty` is that of the least certain token, 0 to 1. `complete` is false if the text was cut off because the model went round in circles.
- Times are in seconds. Something without a sound, like a lone dash, is in the text but not among the words.

## The server

```sh
curl --data-binary @a.wav -H 'Content-Type: audio/wav' http://127.0.0.1:8765/v1/transcribe
curl http://127.0.0.1:8765/v1/health
```

Whatever is waiting is worked on together, so send as much as you have at the same time. Ctrl-C or SIGTERM finishes what it is doing and stops.

**It has no passwords and no encryption**, and so only listens to programs on the same machine. Before you open it to a network with `--listen`, put something in front of it that has. What was said is never written to its log.

## The library

It isn't on crates.io. In your `Cargo.toml`:

```toml
cling-eng = { git = "https://github.com/iphands/cling-eng" }
```

```rust
use cling_eng::{wav, Engine, Options};

let mut engine = Engine::open("nano", Options::default())?;
let sound = wav::read(&std::fs::read("a.wav")?)?;
for heard in engine.hear(&[&sound])? {
    println!("{}", heard.text);
}
```

`cargo doc --open` has the rest.

## Speed

Times real time on an **Intel Xeon E5-2690 v2** (10 cores, from 2013, AVX but no AVX2 or FMA), the only processor that this is tuned for so far:

| | this | the same in C | PyTorch |
|---|---|---|---|
| Transcribe 2.0, 5 minutes of sound | **7.7** | 7.4 | 3.1 |
| Transcribe 2.0 Nano, 5 minutes | **32** | 31 | 8.0 |
| Transcribe 2.0 Nano, 21 minutes | **37** | 36 | |

The C engine came first, by the same author. This is a rewrite that gives the same words at the same times, and the encoder's numbers are the same to the last bit.

How: 32-bit floating-point maths on the original weights, a hand-tuned kernel, two levels of Strassen's algorithm, and a memory layout in which nothing is ever rearranged. More in [context/](context/README.md).

Other x86-64 processors give the same results; a Ryzen has been tried. It also compiles for 64-bit ARM, where nobody has run it yet. Nothing is tuned for either.

## Building it

```sh
cargo build --release                          # assembly kernel where the processor has AVX, chosen at startup
cargo build --release --no-default-features    # plain Rust only
```

The plain Rust kernel is always included, compiled for AVX as well, and on the Xeon it is as fast as the assembly. All kernels give the same result to the last bit, and the same tests run on each.

Don't set `target-cpu=native` without measuring: on the Xeon it made the plain kernel slower.

`cargo test` needs no model and no recordings. [AGENTS.md](AGENTS.md) has the rules for changes, [context/testing.md](context/testing.md) the tests that do need models.

## Licence

[MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), whichever you prefer. The models are Cohere's, under Apache 2.0, and aren't part of this. This project isn't connected with Cohere.
