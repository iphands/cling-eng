# Tokens to text, and words to letters

Two tokenizer files come with a model: `tokenizer.json` (the text, 16,384 pieces, BPE with byte fallback) and `alignment_tokenizer/tokenizer.json` (the letter head's alphabet, 14,964
pieces, BPE). Both models have the same first one.

## What has to happen

The existing engine does this in Python with Hugging Face's `tokenizers` 0.23.3. The Rust has to give the same for everything it is tested on.

**Text of a chunk**: decode the tokens without the special ones, then trim. The decoder of `tokenizer.json`: `▁` becomes a space; pieces like `<0xE2>` are raw bytes, put back together as UTF-8; all joined; one leading
space off.

**Text of a recording**: the chunks' texts that aren't empty, joined with a space.

**Words**, from that text with every run of white space made one space:

1. Through the *normalizer* of `tokenizer.json`: a table of replacements (`Precompiled`), then `▁` in front, then every space becomes `▁`.
2. Split in front of every `▁` (Metaspace, no prefix added).
3. Each piece through the decoder, which gives the word back without its `▁`.
4. The word's labels: NFKC, case folding, then encoded with the *alignment* tokenizer, without special tokens; labels equal to its piece `▁` are dropped.
5. No labels left: the word gets no time and isn't in the list.

The alignment tokenizer's normalizer has regular expressions with look-behind and with sets cut from sets (`[[\p{C}\p{P}\p{S}]&&[^.]]`), a strip, and another `Precompiled` table.

## How

Use the crate `tokenizers`, for both. As of writing, version **1.0.1** is out and was split up into `tk-encode`, `tk-serialize` and `tk-convert`. Looked up in the crates index:

- 0.23.x compiles C and C++ by default (`onig`, `esaxx_fast`), and without them needs a feature meant for the web.
- **1.0.x lists no C dependency.** Regular expressions are the feature `regex` (by way of `fancy-regex`), and it is **not** on by default. The alignment tokenizer needs it.
- Neither states which Rust version it needs. Ours is 1.85 ([target-cpu.md](target-cpu.md)), so **try this first, before anything is built on it**.

```toml
tokenizers = { version = "1", default-features = false, features = ["serialize", "convert", "normalizers", "bpe", "regex"] }
```

These features are read off the index, not tried. Leave `parallelism` out: it brings `rayon`, and threads that compete with ours.

**If that doesn't work out**: decoding is 40 lines by hand. Encoding for the letters is BPE over the pieces of single, short words, about 100 lines. The normalizers for *English* could be written out, but the
`Precompiled` table has to be read properly (crate `spm_precompiled`, Rust only). Then say in the README that other languages aren't timed correctly.

NFKC: `unicode-normalization`. Case folding: `caseless` (`str::to_lowercase` isn't the same: `ß`). Both Rust only.

## Checks

- **Made-up words** (safe to publish), with what the Python gives for each, as a test file: contractions, numbers with points and commas, `U.S.`, money signs, dashes, accents, ligatures, `ß`, full-width letters, emoji, a lone comma, quotes
  in odd places, an apostrophe at either end, 200 letters in a row.
- Every one of the 16,384 tokens decoded by itself, and 10,000 random runs of tokens, against the Python's answers. Store a hash, not the list.
- On the private recordings: all words and labels, compared where they are and never copied here.
