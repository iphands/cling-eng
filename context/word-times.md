# When each word was said

Two small heads and two searches. Ported from Cohere's own processing code and `torchaudio`'s `forced_align`; the results have to be the same to the hundredth of a second.
4% of the time. **The part with the most cases: port it last, slowly, and against the C code (`times.c`) line by line.**

## 1. The boundary head (one chunk per thread, right after the encoder)

Two numbers for every mel frame: is a word starting here, is one ending here.

```
x[t] = mel_proj(mel[t-2..t+2]) + b + enc_proj(frame[t / 8]) + b + sub[t % 8]
four blocks, step = 1, 2, 4, 8:
    z = (x - mean) / sqrt(variance + 1e-5) * norm.weight + norm.bias
    x += pw(gelu(conv(z[t - 2 step .. t + 2 step in steps of step]) + b)) + b
marks[t] = out(x[t]) + b                       # [mels][2]
```

- The mean and variance go over **all** channels and mel frames of the chunk together; the variance divides by `n`, not `n - 1`. Lanes after the chunk's end mustn't count.
- GELU is the exact one, `x * (1 + erf(x / sqrt 2)) / 2`; an approximation of `erfc` good to 1.2e-7 does.
- Frames outside the chunk are zero.

Keep `marks` and the encoder's layer-8 frames with the chunk until its recording is done.

## 2. Letters

Each word of the text becomes a few labels from the letter head's own alphabet of 14,964 ([tokenizers.md](tokenizers.md)); the blank is number 14,964, the last. Words without any label (a lone comma) are left out.

Score of label `c` in frame `t`: `head.weight[c] · x8[t] + bias[c]`. **Only for the labels that this recording uses**, and the blank: the search depends only on differences within a
frame, so the softmax over the whole alphabet would add the same to every way through. This saves nearly all of the work.

## 3. Spreading the labels over the frames (`spread`)

The best way through a chain of `2 L + 1` states (blank, label, blank, label, … blank), as `torchaudio.functional.forced_align` does it:

- From one frame to the next: stay, go one on, or go two on if that skips a blank between two *different* labels.
- It needs at least `L + repeats` frames (`repeats`: equal labels in a row).
- **Ties go the way torchaudio's code has them**: two on only if strictly better than both others; else one on only if strictly better than both others; else stay (also when one on and two on are equal and better, so with ties the way found isn't always the best). At the end the last blank wins only if strictly better than the last label.
- Scores add up in `f64`.
- The window of states that can still matter in each frame (`start`, `end`) is part of the algorithm. Copy it exactly.

A label's span runs from its first frame to one past its last.

**One chunk**: if there are too few frames for the labels, each frame is used twice (40 ms each). If even that is too few, the recording gets no word times. Frames times 8 (or 4) gives mel frames.

**Several chunks**: the text of all chunks as one, spread over three chunks at a time:

- Take chunks `at` to `stop` (three, or what is left) and as many labels as could fit.
- Unless it is the last lot and fits, `L + repeats` **free frames** are added at the end where every label costs nothing. Labels that aren't in these chunks go there.
- Keep what falls before a cut between chunks, but only if the path is blank on both sides of that cut. If it isn't, try again with the next cut.
- Spans count in mel frames from the start of the recording; a chunk's last frame may stand for fewer than 8.

At the end, a word that didn't get all of its labels is dropped, and so are all after it.

## 4. Placing the boundaries (`place`)

For `n` words there are `2 n` boundaries in order: start, end, start, end… Each may move up to 48 mel frames from where step 3 put it. The value of a place:
`log(sigmoid(mark)) - 0.05 * distance`, start marks for starts and end marks for ends.

- Boundaries can't go backwards, and a word lasts at least 6 mel frames. The next word may start exactly where the last one ended.
- One place past the last mel frame is allowed; it takes the last frame's mark.
- A search from left to right with the running best; with equal values **the later place** wins in the running best, and the earliest for the very last boundary.
- If there is no way at all, the times from step 3 stand.

The result is in hundredths of a second. **Keep them as whole numbers** and only write them as seconds at the very end: 131 becomes `1.31`.

## Checks

- `spread` and `place` against trying every possibility, on thousands of small made-up cases with few labels, with ties on purpose (small whole numbers as scores).
- Against the C engine through its own functions on the same input, before connecting them to the model.
- Fast talkers (too few frames), one word, a word at the very end, repeated letters, three and more chunks, a cut in the middle of a word, a chunk with no text.
