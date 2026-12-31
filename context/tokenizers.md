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

**By hand**, about 300 lines (decided in step 0 of the plan, after trying). The crate `tokenizers` is out:

- 1.0.1 has no C in it, but **doesn't build with Rust 1.85**: `bitcannon`, which it always needs, asks for 1.89 (there is no older version of it), the `icu` crates for 1.88, and on 1.85.1 the build does fail.
- 0.23.x compiles C and C++ by default (`onig`, `esaxx_fast`), and without them needs a feature meant for the web.

What the two files need is little, and `Tokenizer` reads it from them, so nothing in it is only for English:

- The normalizers `Sequence`, `Replace` (with a text or a regular expression), `Strip`, `Prepend` and `Precompiled`. Any other kind is an error when the model is opened.
- Regular expressions: the crate `fancy-regex` takes the files' own as they are, look-behind and sets cut from sets too.
- `Precompiled`: base64, a trie as a double array, and the replacements. 50 lines. The crate `spm_precompiled` can panic when the table is damaged. **It has a quirk that has to stay**: the text is taken by grapheme (`unicode-segmentation`);
  one of under 6 bytes is looked up whole, and then the *shortest* entry it begins with replaces all of it. Longer ones, and those that aren't found, go character by character.
- BPE: the characters (or their bytes, `<0xE2>`, when a character isn't a piece), then always the earliest merge, and of equal ones the leftmost. `<unk>` in a text is found before anything else is done.

Tried on 1.85.1 and compared with Python's `tokenizers` 0.23.3 on 281,000 cases: every character in two surroundings, 60,000 random texts, every token by itself, 10,000 runs of tokens. All the same, but for the labels of words with a character
that Python's own Unicode tables don't have yet (theirs are 15.0, used for NFKC and case folding; those of the crates are newer).

NFKC: `unicode-normalization`. Case folding: `caseless` (`str::to_lowercase` isn't the same: `ß`). Both Rust only.

## Checks

- **Made-up words** (safe to publish), with what the Python gives for each, as a test file: contractions, numbers with points and commas, `U.S.`, money signs, dashes, accents, ligatures, `ß`, full-width letters, emoji, a lone comma, quotes
  in odd places, an apostrophe at either end, 200 letters in a row.
- Every one of the 16,384 tokens decoded by itself, and 10,000 random runs of tokens, against the Python's answers. Store a hash, not the list.
- On the private recordings: all words and labels, compared where they are and never copied here.
