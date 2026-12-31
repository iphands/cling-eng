# The decoder

Writes tokens, one per step, for up to 96 chunks side by side. 8% of the time for large, 11% for small.

## A layer

```
x += self_attention(norm(x))
x += cross_attention(norm(x))
x += down(silu(gate(norm(x))) * up(norm(x)))
```

No biases. The norms are the encoder's kind. Width 1,024, heads of 128.

- **Self-attention**: 8 heads that ask, 4 heads of keys and values, each used by two neighbours (`h / 2`). `q` and `k` get a norm per head, then rotary places as in the encoder, with
  the token's place counted from 0 at the first of the six fixed tokens.
- **Cross-attention**: 8 heads for all. `q` gets a norm per head, no rotation. `k` and `v` come from the encoder, see [encoder.md](encoder.md).
- After the last layer: `final_norm`, then the product with the table of tokens (16,384 outputs).

The scale `1 / sqrt(128)` applies to both.

## Choosing

Always the likeliest token; with equal scores the lowest number. Its probability is the softmax over the whole vocabulary: `1 / sum(exp(y - highest))`.
Stop at token 3, or at the chunk's most tokens ([frontend.md](frontend.md)). Token 3 is not kept, and its probability isn't counted.

**Certainty** of a recording: the lowest probability of any token written, in all of its chunks, special tokens left out; 1 if there is none.
**Complete**: false if any chunk was stopped at its most tokens. It was probably going round in circles.

## Side by side

- 96 *slots*. A slot holds a chunk and its stored keys and values: `[layer][k, v][4 heads][518 places][128]`, `f32`.
- A step takes *lanes*: one for each slot that is writing. A slot that has just been filled takes **six lanes in one step**, one for each fixed token; only the last gives an output.
  All six lanes store their keys and values before any of them looks, and each looks at places up to its own.
- When a chunk ends, its slot gets the next one, longest first.
- Lanes are packed in panels, as frames are in the encoder. With 8 or 16 lanes or fewer in the last panel, narrower kernels do.
- **Stragglers**: when a pool has nothing left to hand out and 24 or fewer are still writing, and another pool is coming, those carry on together with it. A step for 3 lanes takes nearly as long as one for 24.
  What the encoder made for them has to stay in memory: there is room for 8 + 4 batches, and if 4 get full with stragglers, they are finished first.

The products here are the plain kind, not Strassen: too few lanes at a time.

## Memory

Slots: 96 × 17 MB for large, 96 × 8.5 MB for small, of address space. Few recordings use many tokens, so most is never touched: **reserve it, don't write zeros to it, and ask for no huge pages here**.

## Where the time goes (small, 5 minutes of sound)

Products 0.9 s of 1.6 s; the look-ups in self- and cross-attention most of the rest. The cross-attention reads up to 438 frames × 128 × 2 for each head, layer and token: it waits for memory, which is why
those numbers are 16-bit.
