# Later

Not in the first version. Don't prepare for these in the code beyond what is said here.

## Newer processors

The choice at startup leaves room for more kernels. Expected, not measured:

- **AVX2 and FMA** (Intel since 2013, AMD since 2015): one instruction for a multiply-add, two per cycle, so four times this processor's work per cycle of a core. The shape should change: 12 sums in registers, for example 4 rows × 24 frames (which keeps the panels of 24). Rounds differently, so it needs a plain
  twin with `mul_add`, and golden data of its own; texts still have to be the same.
- **AVX-512**: 24 frames are one and a half registers, so panels of 32 or 48. `FR` would have to become a parameter. **AVX512-BF16 and AMX** take bf16 weights as they are.
- **ARM (NEON)**: 4 numbers per register, 32 registers. 24 frames fit well. The plain kernel should already be decent.
- With faster cores, memory becomes the limit: large reads 4.3 GB of weights per batch. Then smaller weights (8 or 4 bits) begin to pay, and larger batches.
- Strassen pays when additions are cheap compared with products. Measure again how many levels, per processor.
- More than one processor socket: weights once per socket.

## What the models can do beyond this

- The other 13 languages, and finding out the language: the sixth token. Chinese and Japanese are timed token by token, not word by word. Case folding and the alignment tokenizer matter more there.
- The "clean" mode, without "uh" and repeated words: the fifth token.
- Timing a text that somebody already has: the encoder and the word times, without the decoder.
- Beams, or a list of words that are likely (names, callsigns).

## Speed

- Multiply `encoder_bridge` into the decoder's cross-attention `k` and `v` beforehand: 1% for small. The weights would no longer be the file's, so the last digits change.
- Let the letter head suggest several tokens at once and have the decoder check them: at most half of the decoder's 7% to 11%.
- Leave out silence before the encoder. Changes what the model hears: only with tests of the text.

## Around it

- Reading compressed sound (`symphonia` is Rust only and reads AAC in `.m4a`; version 0.6.1 states Rust 1.85). **Compare with the usual decoder first**: other samples can give other words.
- Public recordings in the tests, so that everyone can run layer 3 of [testing.md](testing.md): a few from FLEURS or LibriSpeech, cut together to several minutes, with noise, with the C engine's results. Needs a look at their licences, and a place to download them from.
- A C interface and a Python package. OpenAI's address in the server. Windows and macOS (huge pages, mapping files).
- crates.io: check that the name is free.
