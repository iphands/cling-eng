# The plan

One step after the other, unless it says otherwise. **A step is finished when its test passes**, not when its code is written. Commit many times within a step. Tick the box and add a line on anything that turned out differently.

Port first, improve later: until step 11 is done, do what the C engine does, in the same order. Its sources are the last word where these notes are unclear.

- [x] **0. Skeleton.** Workspace, both licence texts (holder: "the cling-eng authors"), `rust-toolchain`-free, CI, `tools/check-leaks.sh` with its hook and its test.
  *Also settle the biggest unknown*: a throwaway program with `tokenizers` 1.x, built with our oldest Rust, that loads both tokenizer files and gives the same labels as Python for 20 words. If it can't, decide now ([tokenizers.md](tokenizers.md)).
  **Done when** CI's commands pass here, the hook refuses a bad file, and there is no C in the tree.
  *Turned out*: `tokenizers` 1.0.1 didn't build with Rust 1.85, the oldest version at the time. Ours is written by hand and gives what Python's gives ([tokenizers.md](tokenizers.md)). After that the oldest version became **1.99**, which the target now has; the crate would build with that,
  but ours stays: it is done, tested, and 16 crates instead of 103. Miri joins CI in step 3, when there is something for it to look at.

- [x] **1. Golden data and private settings.** `private.example.toml`, the reader for it (tests only), and the export script in `context/priv/`, which runs the C engine's `oracle.so`. The C has a function to look at some stages (`hear_peek`); add more in `vendor/` as you need them.
  First make sure that `oracle.so` still gives the texts and times that the normal build does, for all recordings and both models.
  **Done when** a test reads all cases and prints how many, and no name.
  *Turned out*: `oracle.so` and the normal build agree on everything. The C copy now writes all stages of all chunks, also inside layer 0 (`ff1`, `att`, `conv`), `bridge`, `mid`, `marks` and `kv`. No recording had three chunks, so there is an eleventh case: all of them end to end.

- [x] **2. Kernels** ([kernels.md](kernels.md)). `plain`, `plain_avx`, `asm`; the choice at startup; the one test for all.
  **Done when** all give equal bits, `--no-default-features` builds, and on the target the assembly is within 2% of 22.8 GMAC/s in the near caches.
  *Turned out*: 22.8 to 22.9, and plain Rust for AVX 21.0 to 22.7. The assembly needed its own `vzeroupper`. `cargo test --release -- --ignored speed_kernels` measures.

- [x] **3. Maths, memory, team** ([threads.md](threads.md)). `exp`, SiLU, GELU, norms; big buffers; `Shared`; `take`.
  **Done when** `exp` is within 3e-7 from -60 to 88, a million random steps with 1 to 20 threads lose and double nothing, a panic in a worker comes out as an error, and Miri is content.
  *Turned out*: `exp` is within 1.3e-7 from -60 to 88. Miri is content, for the team with 32 different orders of events (`-Zmiri-many-seeds`); it needs a nightly Rust, installed beside the usual one. No `loom` ([threads.md](threads.md)).

- [x] **4. Products** ([products.md](products.md)). Tables proven, packing, `few`, then `many`.
  **Done when** every shape is right, with equal bits for all kernels, all numbers of threads, and the C. **Speed: at least 97% of the C's `test_mul` for every shape, on the target.** Don't go on until it is: 72% of the time is here.
  *Turned out*: at least 98.1%, and just as fast with the kernel in plain Rust ([products.md](products.md)). Sums written with `F8` were slow; flat loops aren't ([kernels.md](kernels.md)).

- [x] **5. Reading a model** ([model.md](model.md)). Config, header, both sets of names, bf16, batch norm folded in, packing with all threads.
  **Done when** all four models (published and tuned, large and small) load in under 1.5 s from memory, and hostile files give errors.
  *Turned out*: 1.0 to 1.4 s and 0.2 s, by reading the file instead of mapping it ([model.md](model.md)). `made_up` writes the tiny model for tests.

- [x] **6. Spectrogram** ([frontend.md](frontend.md)). *Can be done alongside 2 to 5.*
  **Done when** cuts and spectrograms equal the golden ones bit for bit.
  *Turned out*: they do, on the target too.

- [x] **7. Encoder** ([encoder.md](encoder.md)). One chunk, then batches. Stage by stage: first convolutions, layer 0 (FF, attention, convolution, FF), all layers, bridge, keys and values.
  **Done when** every stage equals the golden one, with chunks alone and in batches.
  *Turned out*: all 836 stages, bit for bit, on two machines, each with golden data of its own.

- [x] **8. Decoder** ([decoder.md](decoder.md)). First one chunk at a time, then side by side with refills, then stragglers.
  **Done when** tokens are the same and probabilities within 1e-3 of golden (equal bits when the batches are the same).
  *Turned out*: equal bits, both models, each recording alone and all of them together.

- [x] **9. Text** ([tokenizers.md](tokenizers.md)). *Can be done alongside 2 to 8.*
  **Done when** the public word list, all tokens, and all private texts and labels are right.
  *Turned out*: they are.

- [x] **10. Word times** ([word-times.md](word-times.md)). `spread` and `place` first, on made-up cases (*any time*); then the boundary head; then recordings of several chunks.
  **Done when** all word times are the same to the hundredth.
  *Turned out*: they are, and so is the hash of 20,000 made-up calls.

- [x] **11. `Engine::hear`.** Batches, pools, stores, lots of up to an hour; errors; odd sound; the tiny made-up model in CI.
  **Done when** the published models give the published results (goal 2) and the private recordings the C's (goal 3), alone and all together.
  *Turned out*: both do. A sound with huge numbers in it changed the text of others in the same batch, so those are refused now.

- [x] **12. Speed on the target** ([performance.md](performance.md)). Measure per part, against the C, in turns. Work on the part with the largest gap in *seconds*.
  **Done when** both models are within 3% (goal 4). If assembly and `plain_avx` are within 2% of each other in the engine, tell the owner.
  *Turned out*: both are faster than the C ([performance.md](performance.md)), and the two kernels are equally fast.

- [x] **13. Command** ([command-and-server.md](command-and-server.md)). WAV, raw samples, JSON, `info`, `bench` (a simple one will exist since step 4).
  **Done when** its output for the published samples equals a file kept with the tests (made from public recordings, so it may be in git).
  *Turned out*: it does, for both models: `crates/cling/tests/published.rs`.

- [x] **14. Server.**
  **Done when** 50 requests at once give the same as the command, limits and shutdown work, and nothing it logs has text in it.
  *Turned out*: all of that, with HTTP by hand ([command-and-server.md](command-and-server.md)).

- [x] **15. Ready to publish.** README with real numbers and a tested quick start, documentation of the public interface with an example that compiles, `cargo doc` without warnings, the leak check over the whole history, all of [goals.md](goals.md)'s list.
  **Then stop and tell the owner.** The owner reads, and pushes.
  *Turned out*: all of it, but for two things: ARM is only checked by the compiler, and the README says OWNER where the address of this repository belongs, since the leak check doesn't let the name through.

## Where it is likely to go wrong

| Risk | What to do |
|---|---|
| The plain vector code isn't turned into AVX (closures, bounds checks, features not crossing a function) | look at the machine code for every slow part; fixed-size arrays; whole steps inside one AVX function |
| Data races that show once a month | `Shared` with overlap checks in debug builds, Miri, loom, tests with 20 threads on 10 cores |
| Equal bits can't be had somewhere | find the first stage that differs; compare the order of additions; write down what is allowed to differ, and why |
| Word times off by 0.01 in a few cases | ties: see the rules in [word-times.md](word-times.md) |
| Something private gets into the history | the hook; and if it does, the history is rewritten **before** anything is pushed. Tell the owner |
| Endless tuning | the goal is within 3% of the C. After that: stop, write down ideas |
