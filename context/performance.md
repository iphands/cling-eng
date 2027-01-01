# Speed

## What has to be reached

The C engine on the Xeon E5-2690 v2, 10 threads, with some other work going on. "x" is times real time. Fine-tuned weights (which doesn't matter for speed) and real radio calls, 40 s and more on average.

| | PyTorch | **C engine** | the Rust has to reach |
|---|---|---|---|
| large, 5 minutes of sound | 3.1x | **7.4x** | 7.2x |
| small, the same | 8.0x | **28.3x** to 31.5x, depending on what else was running | within 3% of the C, measured in turns |
| small, 21.5 minutes | | **35.5x** | the same |
| loading large, small (file in memory already) | 7 s, 6 s | 0.8 s, 0.25 s | about that |

Where the time goes (seconds):

| | small, 21.5 min | large, 5 min |
|---|---|---|
| all | 36.3 | 40.8 |
| encoder | 30.4 | 37.4 |
| … gate and up | 12.4 | 16.6 |
| … down | 6.0 | 8.3 |
| … q, k, v; attention; its output | 3.1; 1.3; 1.1 | 4.2; 1.0; 1.4 |
| … pointwise 1 and 2 | 2.0; 1.1 | 2.8; 1.4 |
| … first convolutions | 1.3 | 0.3 |
| decoder | 4.0 | 2.8 |
| word times | 1.3 | 0.3 |
| spectrogram | 0.2 | 0.1 |

Products by themselves reach about 235 GMAC/s on average in a loop and 215 to 225 in the engine, of 264 possible. (OpenBLAS on the same machine: 153 to 182.)

**The ceiling.** Large needs 24.6 GMAC for a second of sound, so at 235 GMAC/s it is 9.5x with everything else free. On this processor and with these calculations, large ends near 8x and small near 40x. More has to come from a smaller model or fewer calculations.

## How to measure

- On the target, when nothing else big is running. Look at the load before **and after**; throw away runs during which something started.
- Rust and C **in turns** (C, Rust, C, Rust), same recordings, same order, a process each. Compare the best and the middle one of at least 3. Runs differ by up to 5%, so one of each says nothing about 3%.
- 5 minutes of sound for large (40 s), 20 for small (36 s).
- `cling bench` prints: times real time, seconds per part as above, number of steps, lanes and panels in the decoder, words. The numbers of steps and panels have to be the same as in C, or the batches differ.
- For the products alone: every shape, 80 panels, 10 threads, GMAC/s best and average, and what part went to weights, sums of `x`, kernels, adding to `y`, waiting. In C these were 2–4%, 3–10%, 76–81%, 2–13%, 4–8%.
- Counters if something is off: `perf stat` for cycles, instructions, cache misses, `other_assists.any_wb_assist` (tiny numbers) and `other_assists.avx_to_sse` (missing `vzeroupper`); check the names with `perf list`.

## What was tried in C

| | |
|---|---|
| 3 × 24 kernel instead of 6 × 16 | 95.5% of the ceiling, not 89% |
| two levels of Strassen | 284 GMAC/s at best, not 230; one level 250; three 199 to 264 |
| weights copied in order of use, instead of from the file | small 31.1x to 32.0x, large 6.7x to 7.1x |
| gate and up as two products | +1 to 3% |
| 1.8 tasks per thread, not 3 | +3 to 5% on the narrow products |
| batches of 960, **1,920**, 3,840 frames | 28.3x, **32.9x**, 31.5x |
| keys and values for the decoder in 16 bits | that part 40% faster |
| tiny numbers kept away | word times twice as fast, once everything else there was tuned |
| fetching weights 640 bytes ahead | +10% in a loop, hardly anything in the engine. 320 a little less, 1,280 nothing |
| stragglers carried to the next pool, narrow kernels for the decoder | fewer, cheaper steps at the end |
| **no use**: several panels for each slice of weights; blocks of 80 to 200 inputs; pinning threads; 20 threads (17% slower); leaving out small attention weights (hardly any are small enough); 8-bit weights | |

## In Rust so far

| | |
|---|---|
| kernels on one core, near caches | assembly 22.8 GMAC/s, plain Rust compiled for AVX 22.6, plain for any x86-64 9.3; see [kernels.md](kernels.md) |
| `target-cpu=native` | plain Rust 18.8 instead of 22.6 |

The whole engine, on 31 December 2026, in turns with the C engine on the same recordings, a process each, 10 threads. Steps, lanes, panels and words were the same in both every time.

| times real time | Rust | C |
|---|---|---|
| large, 5 minutes of sound | 7.75, 7.73, 7.70 | 7.3, 7.4, 7.5 |
| small, 5 minutes | 32.2, 32.1 | 31.2, 31.4 |
| small, 21.5 minutes | 36.7, 36.8 | 35.6, 35.5 |
| loading large, small | 0.97 s, 0.26 s | 0.82 s, 0.24 s |

| | |
|---|---|
| the boundary heads for a whole pool at once | word times 0.92 s to 0.40 s for 5 minutes, small 30.7x to 32.1x. After each batch there were five long chunks for ten threads. C still needs only 0.33 s |
| assembly against plain Rust compiled for AVX, in the engine | no difference: small 31.95, 32.35, 32.67 against 32.44, 32.42, 32.28; large 7.58 against 7.75, once each |
| the encoder | 3% faster than C's for small, 5% for large, with products that are as fast as C's by themselves. Why isn't known; nobody has looked |

Add to this list, with date and numbers, also what didn't help.
