# cling-eng

Speech to text on an ordinary processor, in pure Rust. It runs Cohere's open [Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B) and
[Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M) models, and nothing else, as fast as it can.

> **Nothing to run yet.** The design is finished and the code is being written. This page says what it will be. The plan and its progress: [context/plan.md](context/plan.md).

## What it will do

- Recordings in; out come the text, how certain the model was, and when each word was said, to a hundredth of a second.
- Many recordings at once, short or long. It fills batches with them without padding.
- A Rust library, a command (`cling`), and a small server for programs on the same machine.
- One program without Python, PyTorch or a C compiler. No graphics card.
- English, verbatim. The models know more languages; that is for later.

## Speed

It is a rewrite of an engine in C by the same author, which on an **Intel Xeon E5-2690 v2** (10 cores, from 2013, AVX but no AVX2 or FMA) does this:

| | C engine | PyTorch, same processor |
|---|---|---|
| Transcribe 2.0 | 7.4 times real time | 3.1 |
| Transcribe 2.0 Nano | 28 to 35 times | 8.0 |

The aim for the Rust version is to be within 3% of that, with exactly the same words. That processor is the only one it is tuned for at first. It will build and give the same results on others.

How: 32-bit floating-point maths on the original weights, a hand-tuned kernel, two levels of Strassen's algorithm, and a memory layout in which nothing is ever rearranged. More in [context/](context/README.md).

## Building it (planned)

```sh
cargo build --release                          # assembly kernel where the processor has AVX, chosen at startup
cargo build --release --no-default-features    # plain Rust only, on any processor

# plain Rust, using all your processor has. Time it against the one above: it isn't always faster
RUSTFLAGS="-C target-cpu=native" cargo build --release --no-default-features
```

The plain Rust kernel is always included. The same tests run on both and expect the same result to the last bit.

## Using it (planned)

```sh
cling transcribe --model path/to/cohere-transcribe-2.0-nano recording.wav
cling serve --model path/to/cohere-transcribe-2.0-nano
```

```json
{"file":"recording.wav","seconds":10.02,"text":"Congress began funding …","certainty":0.866,"complete":true,"words":[["Congress",0.47,0.89]]}
```

Sound has to be WAV, one channel, 16 kHz: `ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav`

## Licence

MIT or Apache 2.0, whichever you prefer. The models are Cohere's, under Apache 2.0, and aren't part of this. This project isn't connected with Cohere.
