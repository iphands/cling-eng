# The kernel

The innermost loop, and three quarters of all the time: up to 3 rows of weights times one panel of 24 frames.

```
m[row][24] += w[k][row] * x[k][24]      for k in 0..kc, row in 0..rows
```

- `w`: `kc` steps of `rows` numbers. `x`: `kc` steps of 24. `m`: `rows` times 24. `kc` divides by 8. `x` and `m` lie on 32 bytes, `w` may lie anywhere.
- Wanted: 3, 2 and 1 rows by 24; and the same by just the first 8 or 16 of the 24, for the decoder's last panel. `Kernel::rows` takes any number of rows, so that it checks and chooses once for many.

**Why 3 × 24.** With one multiplication and one addition per cycle, 9 of each per step are the limit; 3 broadcasts and 3 loads leave the other ports time enough. The usual 6 × 16 gets to 89% of the ceiling, this to 95.5%.
9 registers for sums, 3 for `x`, 1 for the weight, 1 for products: 14 of 16.

## Two versions, always

| Name | What | When |
|---|---|---|
| `plain` | safe Rust, no `unsafe`, no assembly, no processor-specific functions | always there; the *definition* of what is right |
| `asm` | inline assembly for x86-64 with AVX | with feature `asm` (on by default), on x86-64, if the processor has AVX |

`plain` exists **once** in the source, and is compiled several times: as it is, and inside functions that may use AVX.

```rust
#[inline(always)]
fn body(kc: usize, w: &[f32], x: &[f32], m: &mut [f32]) {
    let m: &mut [f32; 72] = (&mut m[..72]).try_into().unwrap();
    let mut a = [[0f32; 24]; 3];
    for r in 0..3 { a[r].copy_from_slice(&m[r * 24..r * 24 + 24]); }
    for (w, x) in w[..kc * 3].chunks_exact(3).zip(x[..kc * 24].chunks_exact(24)) {
        let x: &[f32; 24] = x.try_into().unwrap();
        for r in 0..3 { let b = w[r]; for l in 0..24 { a[r][l] += b * x[l]; } }
    }
    for r in 0..3 { m[r * 24..r * 24 + 24].copy_from_slice(&a[r]); }
}
pub fn plain(kc: usize, w: &[f32], x: &[f32], m: &mut [f32]) { body(kc, w, x, m) }

#[target_feature(enable = "avx")]
fn plain_avx(kc: usize, w: &[f32], x: &[f32], m: &mut [f32]) { body(kc, w, x, m) }
```

**This was tried**, on one core of the target, with everything in the near caches (`kc` 104, 96 rows):

| GMAC/s | Rust 1.85.1, no options | with `-C target-cpu=native` | Rust 1.99.1, no options | with `-C target-cpu=native` |
|---|---|---|---|---|
| assembly | **22.8** | 22.9 | **22.2 to 22.9** | 22.0 to 22.1 |
| the same with AVX intrinsics | 22.3 | 21.8 to 22.3 | 21.8 to 22.3 | 21.8 to 22.4 |
| `plain_avx` | **22.6** | 18.8 | **22.3 to 22.6** | 17.9 to 18.6 |
| `plain`, for any x86-64 | 9.3 | 18.7 | 7.7 | 17.9 to 18.3 |

**All of them gave the same bits.** Two things to learn from it:

- Plain Rust, compiled for AVX, is 1% behind the assembly here, with both versions of Rust. Whether that lasts inside the engine, where weights come from the shared cache, has to be measured: the assembly also fetches weights ahead, which plain Rust can't. If the
  difference in the engine is under 2%, tell the owner: then the assembly could go.
- **`target-cpu=native` made it slower** on this processor. Don't set it in the project. Let the program pick at startup, with `is_x86_feature_detected!("avx")`.

Order at startup: `asm`, else `plain_avx`, else `plain`. It can be forced, for tests and for anyone in doubt: `CLING_KERNEL=plain|plain-avx|asm`, and the same as a setting in the library. `cling info` shows which one is used.

**For other processors**: `cargo build --release --no-default-features` leaves all assembly out. On processors we don't detect anything for, users can let the compiler use all it has:
`RUSTFLAGS="-C target-cpu=native" cargo build --release`. Put both in the README, with the advice to time them: see above.

## Why they give the same bits

Every version does the same thing for every number in `m`: for `k` in order, one multiplication, rounded, then one addition, rounded. Which frames go side by side doesn't matter. Rust never joins the two into one FMA on its own.
So the tests ask for **equal bits, not close numbers**:

- **never write `mul_add`**, and use no "fast maths";
- a kernel with FMA, if one comes some day, rounds differently. It gets a plain twin that uses `mul_add`, and tests of its own.

## One test for all

A list of kernels, and a function that puts any of them through everything, against a reference of three plain loops:

- all row counts and widths; `kc` 8 to 512; `w` at odd places;
- numbers from 1e-30 to 1e30, zeros of both signs, tiny numbers;
- the numbers around `m` and beyond the lanes in use stay as they were;
- the reference is itself compared with sums in `f64`, to know that it is right and not merely the same.

On a processor without AVX the assembly is skipped, **and the test says so**, rather than passing in silence. The same again one level up: whole products, and the whole engine with a tiny model, once with each kernel, expecting equal bits.

## The assembly

In `kernel.h` of the C engine; 8 steps unrolled, aligned to 32. As Rust's `asm!` this works (shortened to one step here):

```rust
#[target_feature(enable = "avx")]
unsafe fn k3(kc: usize, w: *const f32, x: *const f32, m: *mut f32) {
    asm!(
        "vmovaps ymm0, [{m}]", /* … to ymm8 */
        ".p2align 5", "2:",
        "prefetcht0 [{w} + 640]", "prefetcht0 [{w} + 704]",
        "vmovaps ymm9, [{x}]", "vmovaps ymm10, [{x} + 32]", "vmovaps ymm11, [{x} + 64]",
        "vbroadcastss ymm12, [{w}]",
        "vmulps ymm13, ymm12, ymm9",  "vaddps ymm0, ymm0, ymm13",
        "vmulps ymm13, ymm12, ymm10", "vaddps ymm1, ymm1, ymm13",
        "vmulps ymm12, ymm12, ymm11", "vaddps ymm2, ymm2, ymm12",   /* the third product goes in the weight's own register */
        /* … the other two rows, the other seven steps */
        "add {w}, 96", "add {x}, 768", "dec {n}", "jnz 2b",
        "vmovaps [{m}], ymm0", /* … */
        w = inout(reg) w => _, x = inout(reg) x => _, n = inout(reg) kc / 8 => _, m = in(reg) m,
        out("ymm0") _, /* … to ymm13 */ options(nostack));
}
```

- Labels: a number, and not one made of only 0s and 1s (`2:` is fine).
- Weights are asked for 640 bytes ahead: +10% in a loop by itself, hardly anything in the engine. The C also asks for the next results (`prefetcht0` at 288 to 544 from `m`).
- **The compiler puts no `vzeroupper` after assembly**, so `asm_rows` ends with one of its own (seen in the machine code; a test asks the processor, where that can tell, which the target can't).
- It takes pointers, so the function around it checks all lengths and the alignment, in release builds too: once per call is nothing.

## The rest of the vector code

`exp`, SiLU, GELU, norms, softmax, sums for Strassen: the same recipe. Write them once in plain Rust over `[f32; 8]`, marked `#[inline(always)]`, and hand each *whole step* (not each little function) to `Kernel::run`, which compiles it a second time inside a
`#[target_feature(enable = "avx")]` function. That needs no `unsafe` outside of `kernel`:

```rust
kernel.run(#[inline(always)] || for (y, x) in y.iter_mut().zip(x) { *y = (F8(*x) * scale).exp().0 })
```

**Tried**, by looking at the machine code: RMS norm and `exp` come out as if written with intrinsics, all 256 bits wide. What it takes:

- `#[inline(always)]` **on the closure too**. Without it the closure is compiled apart, for any x86-64, and the AVX function just jumps there;
- take 8 numbers out *by value*, work on those, put them back. `a[i] += b[i] * b[i]` on two slices came out one number at a time, since inside a closure the compiler can't tell that they don't overlap;
- no `if` around single lanes: `exp`'s limit is a mask of bits, and `2^n` is made by adding 1.5 * 2^23 to `n` and shifting the bits, which needs no conversion to whole numbers.

- **for sums that just go number by number, no `F8`**: a flat loop, `for (to, a) in to.iter_mut().zip(x) { *to = a * s }`. From sums of 2 or 4 blocks written with `F8`, the compiler put four groups of eight side by side, took them apart and shuffled them back. Right, but the sums of `x` took twice as long, and small products got only 80 to 88% of the C's speed. `F8` is for work with many steps per number, like `exp`.

More things to watch:

- a function marked with a feature can't be inlined into one without it: the border has to be around big pieces of work;
- `max` as the processor does it is `if a > b { a } else { b }`; `f32::max` treats NaN otherwise and may be slower;
- rounding to whole numbers is `round_ties_even`;
- sums across (`dot`) depend on how many partial sums there are. The C engine uses 4 × 8, added as `(s0 + s1) + (s2 + s3)`, and then halves. Do the same.

Use intrinsics only where measuring shows that this doesn't get there, in the same file as the assembly, with the same tests.

`exp` (Cephes, within 1.2e-7): in `vmath.h`. Bounds -87.3 and 88.3, `n = round(x * 1.44269504)`, `x -= n * 0.693359375`, `x += n * 2.12194440e-4`, six coefficients, times `2^n`. In that order, for equal bits; then the rule for -60 from [threads.md](threads.md).
