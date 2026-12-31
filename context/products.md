# Matrix products

`y = x W'` for many frames at once, `W` fixed and stored as bf16. 72% of all the time for small, more for large.

## Two ways

- **`many`**: whole groups of 4 panels go through two levels of Strassen, written out as 49 products of quarter-size blocks in place of 64.
- **`few`**: the panels that are left over, and everything in the decoder: the plain way. The sums of weights that Strassen needs wouldn't pay for so few frames.

## Weights

Copied once, at load, into the order they are used in; still bf16, so as big as the file (4.3 GB and 0.9 GB). In the C engine, using them straight from the mapped file cost 3% to 6%: they came in bits of 200 bytes, each
from another page.

```
pack[quarter of the outputs (4)][quarter of the inputs (4)][block of about 104 inputs][3 outputs][input][3]
```

The blocks of inputs keep a panel of `x` in the first cache. For `kq = inputs / 4`: `blocks = max(1, (kq + 52) / 104)`, and block `b` begins at `(kq / 8 * b / blocks) * 8` (whole divisions). When a quarter of the outputs doesn't
divide by 3, its last group has 1 or 2.

After packing the file isn't needed any more. What a token goes in as is a row of the token table: `Weights::row` gathers it from the packed weights. The letter head isn't a product and is kept in plain rows. (The C engine keeps the file mapped, which makes it look twice as big in memory.)

Which products there are (outputs ← inputs; `D` 1280 or 768, `F = 3 D`):
`D ← 4096` · `F ← D` ×4 per layer · `D ← F` ×2 · `3 D ← D` · `D ← D` ×2 · `2 D ← D` · `256 ← D` · `1024 ← D` · in the decoder `2048 ← 1024` ×2 · `1024 ← 1024` ×3 · `6144 ← 1024` · `1024 ← 3072` · `16384 ← 1024`

## Strassen

Blocks are numbered 11, 12, 21, 22. Product `r` is (sum of blocks of `x`) times (sum of blocks of weights), added to blocks of `y` with these signs:

```
        x                 weights            y
r   11 12 21 22       11 12 21 22       11 12 21 22
0    1  0  0  1        1  0  0  1        1  0  0  1
1    0  0  1  1        1  0  0  0        0  0  1 -1
2    1  0  0  0        0  1  0 -1        0  1  0  1
3    0  0  0  1       -1  0  1  0        1  0  1  0
4    1  1  0  0        0  0  0  1       -1  1  0  0
5   -1  0  1  0        1  1  0  0        0  0  0  1
6    0  1  0 -1        0  0  1  1        1  0  0  0
```

- `x` blocks: (quarter of the panels, quarter of the inputs). Weights: (quarter of the inputs, quarter of the outputs). `y`: (quarter of the panels, quarter of the outputs).
- Two levels: product `r` of 49 is `r / 7` outside and `r % 7` inside. The signs multiply; block `(i, j)` of 4 × 4 is `(2 i_out + i_in, 2 j_out + j_in)`. No sum has more than 4 blocks.
- **Prove the tables in a test, with whole numbers**: for all `f, k, k', o, f', o'`: `sum over r of X[r][f,k] * W[r][k',o] * Y[r][f',o']` is 1 if `k = k'`, `f = f'` and `o = o'`, else 0. (Checked for these, one level and two.)
- With `p` panels, `p / 4` groups: panel `i` of group `g` is panel `i * groups + g`. Any fixed order would do, but this one gives the C engine's bits.

What it costs: the error goes from 6.5e-7 to about 2e-6 of the result, a thousand times less than rounding the weights to 16 bits did.

## How `many` goes

The sums of weights for all 49 would take 6 times the model in memory. So each is made **just before it is needed**, by whoever has nothing left to do in the product before; two buffers (*slabs*) take turns.

```
step: clear y; make the weights of product 0 in slab 0
for r in 0..49, one step each, with (tasks + preparations) pieces:
    piece < tasks:   sum the x blocks of one group            (skipped if it is one block with +)
                     clear a small m; for each block of inputs: kernels for a slice of outputs
                     add m to the y blocks, with signs         (straight into y if it is one block with +)
    else:            a part of the weights of product r + 1, in the other slab
```

- A task is one group times one slice of a quarter of the outputs. Slices: `ceil(nq / 480)`, then more of them until there are 1.8 tasks per thread, but none under 96 outputs. More slices even out better, but each has to sum up `x` for itself.
- Preparations: 16 parts, or fewer for small ones, each a multiple of 3 outputs.
- The biggest slab: 1,920 × 1,024 floats.
- Each worker needs room for one sum of `x` (`kq ≤ 1024` × 24) and one `m` (480 + 3 outputs × 24).

The order in which things are added to `y` doesn't depend on who does it, so neither do the bits.

## How `few` goes

36 rows of weights at a time are widened to `f32` (with a panel of `x` they fill the first cache), then used for all panels. With at most 8 or 16 lanes in the last panel, the narrow kernels.

## Speed

Measured on the target, 10 threads, 80 panels, in turns with the C's `test_mul`, best of two rounds: 98.1 to 100.7% of the C for all 18 shapes (mean speeds: 96.3 to 103.0%), from 109 GMAC/s for 64 x 256 to 260 for 1024 x 1280. With the kernel in plain Rust for AVX: 97.3 to 101.2%, so in whole products the assembly gains nothing that can be measured.

By hand: `cargo test --release -- --ignored speed_products`, with `CLING_KERNEL=plain-avx` for another kernel and `CLING_SHAPE=256x1280` for one shape.

## Checks

- Against plain sums in `f64`, for every shape above and some odd ones: error under 1e-5.
- The same bits with every kernel, with any number of threads, and as the C engine (`vendor/`, `src/mul.c`) on the same numbers.
- `x` and `y` with room between the panels (`xs`, `ys`): what lies in between stays as it was.
- Weights not aligned; one panel; exactly 4; 5 to 7; 80.
- Miri, with small shapes.
