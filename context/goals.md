# Goals

## What it is

- A Rust library that takes recordings and gives back, for each: the text, how certain the model was, and when each word was said.
- A command, `cling`, that does the same for files, and a small server built into it.
- Built for **one processor first: the Intel Xeon E5-2690 v2** (Ivy Bridge, 10 cores, AVX, no AVX2, no FMA; see [target-cpu.md](target-cpu.md)).
- For **two models**: Cohere Transcribe 2.0 (2B) and Transcribe 2.0 Nano (450M), as published and fine-tuned. Nothing else.
- For batch work: many recordings at once, short ones too, such as radio calls on GMRS. A single short recording works, but isn't what it is tuned for.

## What it isn't

- Not a general tensor library, not a loader for other models, not for graphics cards.
- Not live captioning. It needs the whole recording.
- **Not faster because it is Rust.** Nearly 80% of the time in the matrix products goes to a loop that is the same in both languages. What Rust brings: one program to
  copy somewhere, no Python, no C compiler, a proper library, and memory safety everywhere outside a few small files.

## Decided by the owner

| Question | Answer |
|---|---|
| Inline assembly? | Yes, for the kernel. **And** a version in plain Rust, always there to fall back on, tested by the same tests |
| Other processors | Everything must build and give the same results elsewhere, with the plain kernel. Tuning is only for the Xeon now. Notes for later ones in [later.md](later.md) |
| Public? | Yes, all code. The recordings used for testing are private and stay out |
| Licence | `MIT OR Apache-2.0`, both texts in the repository |
| Dependencies | A few crates, all of them Rust only. The list is in [architecture.md](architecture.md); adding to it needs a reason written there |
| What it does | English, verbatim. Other languages and the "clean" mode are for later |
| How it is used | Rust library, command, and a small server |
| History | A fresh one. The C engine isn't in this repository |

## Done when

1. `cargo test` passes without any model or recording, with and without the assembly, on x86-64 and on one other architecture (`cargo check` is enough for that one).
2. Both published models give exactly the transcript and word times that Cohere publishes with them for its two English samples ([testing.md](testing.md)).
3. On the private recordings: the same text and word times as the C engine for every one, and certainty within 0.001.
4. On the Xeon: **no more than 3% slower than the C engine**, both models, measured as in [performance.md](performance.md).
5. No C or C++ in `cargo tree`, no `unsafe` outside the files listed in [architecture.md](architecture.md).
6. The check for leaks passes over the whole history.
7. A README that lets a stranger download a published model and transcribe a WAV file in five minutes.
