# The encoder

A Conformer: mel frames in, one vector of `D` numbers per 80 ms out. About 90% of the engine's time for large, 84% for small.

## Memory layout

Everything is `x[panel][channel][24 frames]`. What one product writes is what the next one reads, nothing is ever rearranged, and norms, activations and softmax work on 8
frames at a time with no shuffling.

**Chunks lie end to end** in one long row of frames, without padding, and may begin and end in the middle of a panel. Only four steps care where a chunk begins: the first
convolutions, the rotary places, attention, and the convolution over 9 frames. The products don't. A list of *pairs* (chunk, panel) says which panels each chunk has frames in; a panel with
two chunks in it is in two pairs, and each pair writes only its own lanes (masked stores in C; in Rust a slice from `a` to `b` of each row, and the whole panel at once if all of it is the pair's).

Lanes of the last panel that belong to nobody must hold numbers that do no harm (zeros at the start; no NaN, no infinity).

## First convolutions (`subsample`)

`[mels, 128]` to `[frames, D]`. Three times a 3×3 convolution with stride 2 and padding 1, 256 channels:

1. `conv.0`: from 1 channel to 256; SiLU.
2. `conv.2`, each channel by itself (no activation after it), then `conv.3`, pointwise; SiLU.
3. `conv.5`, each channel by itself, then `conv.6`, pointwise; SiLU.

What is left is `[frames, 16 bands, 256 channels]`. It is flattened as `channel * 16 + band` to 4,096 numbers, and `out` takes those to `D` (with bias).

A worker does 12 frames at a time, and works out just the rows of the stages before that it needs. The rows at the seams are done twice; that is cheap. Rows outside the chunk count as zero,
**also right after its end**, not the next chunk's.

## A layer

```
x += 0.5 * FF1(norm(x))
x += attention(norm(x))
x += convolution(norm(x))
x += 0.5 * FF2(norm(x))
```

`norm(x) = x * w / sqrt(mean(x²) + 2.44140625e-10)`, over the channels. No mean is taken off, no bias. After the last layer comes `final_norm`.

**FF**: `down(silu(gate(x) + b) * (up(x) + b)) + b`. Gate and up are two products: as one it was slower.

**Attention**, 8 heads. `q`, `k` and `v` are one product with `3 D` outputs.

1. `q` and `k` each get an RMS norm per head, with weights of the head's size that all heads share.
2. Rotary places, on `q` and `k`: channel `i` pairs with `i + size / 2` (halves, not neighbours); angle `t / 10000^(2 i / size)`, where `t` counts from the start of the *chunk*:
   `a' = a cos - b sin`, `b' = b cos + a sin`.
3. `softmax(q k' / sqrt(size))`, times `v`. No mask: every frame sees its whole chunk and nothing else.
4. `linear_out`, with bias.

How the C engine does it: `1 / sqrt(size)` goes into `q` along with the rotation. Keys are turned into `[frame / 3][channel][3]` and values into `[channel / 3][frame][3]`, so both can
play the part of the weights for the same 3×24 kernel. The softmax goes down the columns of a panel, 24 askers at once: the highest score is taken off first, then `exp`, and the division by the sum comes
after the product with the values. Frames are rounded up to 8, the extra ones zero.

**Convolution**: `pointwise_conv1` (to `2 D`), GLU (first half times the sigmoid of the second), each channel by itself over 9 frames (4 back, 4 ahead, zeros beyond the chunk), batch norm, SiLU, `pointwise_conv2`.

The batch norm is folded into the weights at load, which is exact: with `s = weight / sqrt(running_var + 1e-5)`, the 9 weights become `w * s` and the bias `(b - running_mean) * s + bias`.

## What is handed on

| | From | For |
|---|---|---|
| letters | `x` after layer 8 (counted from 0), without a norm | word times: kept as `[frame][D]` until the recording's words are timed |
| boundaries | `x` after layer 24 (large) or 18 (small), through `boundary_head.enc_proj` to 256 | word times |
| `bridge` | `final_norm(x)`, through `encoder_bridge` to 1,024 | the decoder |

For every decoder layer, `k` and `v` of its cross-attention are then worked out once (one product with 2,048 outputs, then the norm per head for `k`; no rotation) and stored per chunk as
**`i16` with a scale per frame and head**: `scale = max |x| / 32767`, rounded to the nearest even. The decoder waits for memory, and this halves what it reads. It changed no text.
Where the largest value is 0, use 1e-30 in its place.

## Batches

Up to 80 panels. Longest chunk first, then every chunk that still fits, so a batch is full to the brim; at most 96 chunks. With several batches to go, they are made about equally full, rounded up to whole groups
of 4 panels: panels left over from a group go through the slower plain product.

```
all = frames still to do;  most = 1920;  parts = ceil(all / most)
fit = (all / parts + 96) / 96 * 96            # whole divisions
if fit > most or parts == 1: fit = most
if fit < 438: fit = 438
```

**A chunk's place in its batch may change the last digits** (whether Strassen or the plain product did it), never the text. To compare bit for bit with the C engine, make batches the same way,
with the same order for chunks of equal length: the one that came first goes first.

## Where to be careful

- The sigmoid and `exp` limits against tiny numbers: [threads.md](threads.md).
- `x += 0.5 * (y + bias)`: the order of additions matters for equal bits. Follow the C code.
- The division in the norm is `1 / sqrt(...)`, then two multiplications: `(x * a) * w`.
