# Sound to spectrogram

In: mono `f32` samples at 16 kHz, from -1 to 1 (16-bit samples divided by 32,768). Out: per chunk, `mels` rows of 128 numbers.

## 1. Cutting up

```
LONG = 560,000 samples (35 s)   BACK = 80,000 (5 s)   QUIET = 1,600 (0.1 s)
at = 0
while at + LONG < len:                        # so exactly 35 s stays whole
    look at the 49 windows of QUIET samples that start at at + LONG - BACK    # 49, not 50: (BACK - 1) / QUIET
    k = the first window with the lowest RMS
    chunk (at, at + LONG - BACK + k * QUIET);  at = its end
last chunk (at, len)
```

The cut is at the *start* of the quietest window. Chunks don't overlap, and nothing is lost.

The C engine's Python part works out the RMS with numpy in `f32`, which adds up in pairs. Two windows would have to be equal to about 1e-7 for another way of adding to
choose differently. Use `f64` sums, and compare the cuts on all long test recordings.

`most tokens = min(512, 30 + floor(8 * samples / 16000))`, with the samples of the **whole recording**, for each of its chunks. That is what the reference does.

`mels = samples / 160` (whole division). `frames = mels` halved three times, rounding up each time. **Fewer than 2 mel frames (320 samples): no text, certainty 1, no words**, and the
model isn't run. 35 s gives 3,500 mel frames and 438 frames.

## 2. A trace of noise

The reference adds `1e-5 * randn(n)`, seeded with the number of samples `n` in the chunk. In dead silence that noise is all there is, and every band is then scaled to deviation 1, so it
has to be PyTorch's own numbers, exactly:

- Mersenne Twister (MT19937), seeded with `n` as a `u32` the usual way (`1812433253 * (s ^ s >> 30) + i`).
- Each uniform number: `(draw & 0xffffff) * 2^-24`, as `f32`. First all `n` of them, in order.
- Then in blocks of 16: for `j` in 0..8, `r = sqrt(-2 ln(1 - x[j]))`, `t = 2 pi x[j + 8]`, `x[j] = r cos t`, `x[j + 8] = r sin t`, all in `f32`.
- If `n` isn't a multiple of 16: the last block is the last 16 numbers, **drawn anew** first, so it partly overwrites the block before.
- PyTorch has another way for `n < 16`. It doesn't matter: such chunks are never run.

Then `x = sound + 1e-5 * noise`, and pre-emphasis `x[i] -= 0.97 * x[i - 1]` from the end backwards; `x[0]` stays.

## 3. Transform and mel bands

- Symmetric Hann window of 400: `0.5 - 0.5 cos(2 pi i / 399)`.
- Mel frame `t` covers samples `160 t - 200` up to `160 t + 200`, zeros outside the chunk. The 400 windowed samples sit at 56..456 of the 512.
- Power: re² + im², for 257 bins.
- 128 triangular bands, Slaney's scale: mel `m` is at `m * 200 / 3` Hz below 15 and `1000 exp((m - 15) ln(6.4) / 27)` above; 130 points evenly from 0 to 8,000 Hz
  (which is mel `15 + 27 ln 8 / ln 6.4`); each triangle multiplied by `2 / (right - left)`. Work these out in `f64`, store as `f32`.
- `ln(power + 2^-24)`.
- Each band over the whole chunk: subtract the mean, divide by `(deviation + 1e-5)`. The variance is divided by **`mels - 1`**. Sums in `f64`.

The published model has the window and the bands in its file (`preprocessor.featurizer.*`). A good test: ours are the same as those, to the 8 bits that bf16 keeps.

The C engine does 8 mel frames at once with a plain radix-2 transform. The whole spectrogram is 0.6% of the time: write it simply.

## Checks

- MT19937 with seed 5489 begins 3499211612, 581869302, 3890346734.
- The transform against a slow one in `f64`.
- Against the C engine, bit for bit, on the target with glibc: `ln`, `cos` and `sin` come from the system's maths library in both. Elsewhere allow 1e-5 relative.
