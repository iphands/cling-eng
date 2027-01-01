# How it is put together

## Crates

```
Cargo.toml              workspace, edition 2021, rust-version 1.99
crates/cling-eng/       the library
crates/cling/           the command and the server
tools/                  check-leaks.sh, install-hooks.sh, check-no-c.sh, bench scripts
assets/                 the logo, as SVG
tests-data/             made-up test data only
context/                these notes
```

### The library's modules

| Module | What | `unsafe`? |
|---|---|---|
| `lib` | the public interface | no |
| `error` | `Error` | no |
| `config` | sizes, from `config.json`, and what has to be as it is built in | no |
| `weights` | safetensors: header, checks, names, reading parts of it | no |
| `model` | all weights, checked and packed, by what they are for | through `Shared` |
| `memory` | big aligned buffers, `Shared` | **yes** |
| `team` | threads and `take` | **yes** |
| `kernel::plain` | the kernel in plain Rust | no |
| `kernel::x86` | assembly, and the AVX wrappers | **yes** |
| `kernel` | choosing one; the table of functions | calling them |
| `maths` | exp, SiLU, GELU, norms, on fixed-size arrays | no |
| `product` | packing, Strassen, `many`, `few` | through `Shared` |
| `frontend` | cutting up, noise, spectrogram | no |
| `encoder`, `decoder` | the model | through `Shared` |
| `batch` | sharing chunks out into batches and pools | no |
| `boundary` | the network that marks where words start and end | no |
| `times` | word times: `spread`, `place` | no |
| `text` | tokenizers, words, labels | no |
| `engine` | recordings in, text and words out | no |
| `wav` | samples out of a WAV file | no |

`#![deny(unsafe_op_in_unsafe_fn)]` everywhere, `#![forbid(unsafe_code)]` in every module marked "no" that allows it, and a `SAFETY:` comment on every block. If a step can be written with `chunks_mut` or `split_at_mut` without loss of
speed, do that instead of `Shared`.

### Dependencies

| Crate | For | Notes |
|---|---|---|
| `memmap2` | big zeroed buffers with advice about huge pages | 0.9, Rust only |
| `serde_json` | the header, `config.json`, output | |
| `fancy-regex` | the regular expressions in the tokenizer files, which look behind | |
| `unicode-segmentation`, `unicode-normalization`, `caseless` | words to letters: graphemes, NFKC, case folding | [tokenizers.md](tokenizers.md) |
| `signal-hook` | stopping the server cleanly; only in `crates/cling` | without its feature `cc` |
| `lexopt` | arguments; only in `crates/cling` | |
| for tests: `toml` | private settings | |

Not wanted: `rayon`, `ndarray`, `tokio`, BLAS of any kind, `*-sys` crates. `libc` and the like come in through `memmap2`: declarations only, no C is compiled. **CI checks it**: `tools/check-no-c.sh` finds no `cc`, `cmake`, `bindgen`, `pkg-config` or `*-sys` in the tree, for x86-64 and ARM.
`tokenizers` is out: 103 crates in the tree where ours takes 17 ([tokenizers.md](tokenizers.md)).
`safetensors` would work too, but reading the header with `serde_json` is some 80 lines and lets us check what we want to check.

## The interface

```rust
pub struct Options { pub threads: Option<usize>, pub kernel: KernelChoice }

pub struct Engine { /* … */ }
impl Engine {
    pub fn open(folder: impl AsRef<Path>, options: Options) -> Result<Engine, Error>;
    /// Mono, 16 kHz, -1 to 1. Any lengths, any number. Results in the same order.
    pub fn hear(&mut self, recordings: &[&[f32]]) -> Result<Vec<Heard>, Error>;
    pub fn info(&self) -> Info;                 // model, kernel, threads, bytes of weights
    pub fn spent(&self) -> Spent;               // seconds in each part so far
}

pub struct Heard {
    pub text: String,
    pub certainty: f32,        // the least certain token, 0 to 1
    pub complete: bool,        // false: stopped at the most tokens, probably repeating itself
    pub words: Vec<Word>,
}
pub struct Word { pub text: String, pub start: u32, pub end: u32 }   // hundredths of a second

pub mod wav { pub fn read(file: &[u8]) -> Result<Vec<f32>, Error>; }   // one channel, 16 kHz, 16 bits or floats

pub enum Error { Model(String), Audio(String), Memory, Io(std::io::Error), Internal(String) }
```

- `hear` takes `&mut self`: one job at a time, which uses all threads. That is a fact about the engine, so let the type say it. `Engine` is `Send`.
- One bad recording (NaN, infinity, anything beyond a million) gives an `Audio` error that says which one, before any work is done. It has to: Strassen adds panels of different recordings, so a NaN in one would reach the others.
- After an error the engine can be used again. **No panics** on any input: a panic inside becomes `Error::Internal`.
- The encoder takes a function that is called with each stage's name and numbers, for the golden tests. It is `None` otherwise, and not in the public interface.

## What happens in `hear`

1. Hand over at most an hour of sound at a time (the layer-8 frames are kept until a recording is done: 2.2 MB per chunk for large).
2. Cut into chunks. Chunks under 2 mel frames get an empty result.
3. Sort, longest first. Fill a batch ([encoder.md](encoder.md)).
4. Spectrograms, one chunk per thread. Encoder. Keys and values for the decoder go to a *store* of that batch.
   The spectrograms are kept until the end of the pool.
5. After 8 batches, or at the end: the boundary heads, one chunk per thread, then the decoder for all of them. Up to 24 stragglers are carried over.
6. When all is written: text and word times per recording. One recording per thread; in C one thread does all.

## Memory

For the largest batch of 1,920 frames:

| | large | small |
|---|---|---|
| packed weights | 4.3 GB | 0.9 GB |
| `h`, in-between results | 59 MB | 35 MB |
| `x`, `z` | 10 MB each | 6 and 8 MB |
| attention's keys and values | 36 MB | 22 MB |
| stores for the decoder, 12 | 64 MB each | 32 MB each |
| the decoder's slots | 1.6 GB reserved, little of it used | 0.8 GB, the same |
| slabs | 8 MB each | the same |

- Big buffers begin on 2 MB and ask for huge pages; the slots don't.
- Everything is allocated in `open`, apart from the stores, which come when they are first needed, and what belongs to a chunk.
- Buffers that may stay untouched must come from a fresh mapping (zeroed by the system). `vec![0.0; n]` with a big alignment would write to every page.

## Settings for the build

```toml
[profile.release]
lto = "fat"
codegen-units = 1
debug = "line-tables-only"
```

`panic` stays `unwind`: the team needs it. No `target-cpu` in `.cargo/config.toml`; see [kernels.md](kernels.md).
Feature `asm` is on by default. `cargo build --no-default-features` has none.
