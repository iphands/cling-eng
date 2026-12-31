# The processor it is built for

**Intel Xeon E5-2690 v2** (Ivy Bridge, 2013).

| | |
|---|---|
| Cores | 10, two threads each. Use **10**: with 20 the C engine was 17% slower |
| Clock | 3.3 GHz with all cores at work on AVX, steadily |
| Has | AVX, F16C, SSE4.2, POPCNT |
| **Hasn't** | **AVX2, FMA**, BMI, AVX-512, anything for 8-bit products |
| Caches | 32 KB + 256 KB for each core, 25 MB shared |
| Memory | DDR3. Large reads its 4.3 GB of weights once per batch |

## What follows from that

- One multiplication and one addition of 8 floats each per cycle, on ports 0 and 1: **26.4 GMAC/s per core, 264 for ten**. That is the ceiling.
- A multiply-add is two instructions. A kernel for FMA is the wrong shape here.
- Whole numbers only 128 bits at a time. So 8-bit weights gain nothing, and `exp` puts `2^n` together in two halves.
- Loads: two of 16 bytes per cycle, so one of 32 bytes. An aligned 32-byte load takes both ports.
- Numbers below 1.2e-38 cost about 150 cycles each. See [threads.md](threads.md).
- Mixing old SSE instructions with 256-bit AVX without `vzeroupper` in between costs about 70 cycles each time. The compiler takes care of it in functions with `#[target_feature(enable = "avx")]`;
  **look at the machine code once** to see that it also does around the assembly.
- F16C turns half floats into floats. We don't need it: bf16 is the upper half of an `f32`, so widening is a shuffle with zeros.

## The compiler there

Rust **1.99.1**, installed with rustup: the oldest version to support (`rust-version = "1.99"`), and the version to measure with. (The plan began with 1.85.1, which the target's operating system brings, and which is still there: a shell
that hasn't loaded rustup's settings finds that one.) So functions with `#[target_feature]` can be safe, and most AVX intrinsics are safe inside of them; calling one from ordinary code still takes `unsafe`, after asking the processor.

A program built on a newer system may not start there (a newer C library, or a compiler that demands a newer processor). Build on the target, or build with target `x86_64-unknown-linux-musl`; with the latter
`ln`, `cos` and `sin` come from another library, so the last digits of the spectrogram change.
