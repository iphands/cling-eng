//! Matrix products with the model's weights: `y = x W'`, for many frames at once. Three quarters of all the time goes here.
//!
//! Frames lie in panels of 24: `x[panel][input][24]` and `y[panel][output][24]`. What one product writes is what the next one reads, and
//! nothing is ever rearranged. Whole groups of 4 panels go through two levels of Strassen, 49 products of quarter-size blocks in place of
//! 64 (`many`); what is left over goes the plain way (`few`). See `context/products.md`.
#![allow(dead_code)] // until the encoder is there

use crate::kernel::{Kernel, FR};
use crate::maths::F8;
use crate::memory::Shared;
use crate::team::Worker;
use crate::weights::Bf16;

/// Panels that go through Strassen together.
pub const GROUP: usize = 4;

/// A sum of up to four blocks, each with its sign.
#[derive(Clone, Copy)]
struct Terms {
    n: usize,
    /// Which quarter, down and across.
    i: [usize; 4],
    j: [usize; 4],
    sign: [f32; 4],
}

type Table = [[i8; 4]; 7];
/// Strassen's 7 products, for the blocks 11, 12, 21 and 22 of `x`, of the weights, and of `y`.
const X1: Table = [[1, 0, 0, 1], [0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 0, 1], [1, 1, 0, 0], [-1, 0, 1, 0], [0, 1, 0, -1]];
const W1: Table = [[1, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, -1], [-1, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]];
const Y1: Table = [[1, 0, 0, 1], [0, 0, 1, -1], [0, 1, 0, 1], [1, 0, 1, 0], [-1, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]];

static X: [Terms; 49] = twice(&X1);
static W: [Terms; 49] = twice(&W1);
static Y: [Terms; 49] = twice(&Y1);

/// Both levels in one: product `r` is `r / 7` outside and `r % 7` inside.
const fn twice(t: &Table) -> [Terms; 49] {
    let mut all = [Terms { n: 0, i: [0; 4], j: [0; 4], sign: [0.0; 4] }; 49];
    let mut r = 0;
    while r < 49 {
        let mut ab = 0;
        while ab < 16 {
            let (a, b) = (ab / 4, ab % 4);
            let sign = t[r / 7][a] * t[r % 7][b];
            if sign != 0 {
                let o = &mut all[r];
                o.i[o.n] = a / 2 * 2 + b / 2;
                o.j[o.n] = a % 2 * 2 + b % 2;
                o.sign[o.n] = sign as f32;
                o.n += 1;
            }
            ab += 1;
        }
        r += 1;
    }
    all
}

/// The most inputs in a quarter, and the most outputs that a worker does at a time (a multiple of 3).
const MOST_K: usize = 1024;
const PIECE: usize = 480;
/// Rows of weights that `few` does at a time: with a panel of `x` they fill the first cache.
const FEW: usize = 36;

/// Numbers that each worker needs of its own.
pub const SCRATCH: usize = (MOST_K + PIECE + 3) * FR;
/// Numbers in the biggest quarter by quarter block of any weights.
pub const SLAB: usize = 1920 * MOST_K;

/// A quarter of the inputs is cut into blocks of about 104, which keep a panel of `x` in the first cache beside the rest.
fn blocks(kq: usize) -> usize {
    ((kq + 52) / 104).max(1)
}
/// Where block `b` begins, and how many inputs it has.
fn block(kq: usize, blocks: usize, b: usize) -> (usize, usize) {
    let at = |b| kq / 8 * b / blocks * 8;
    (at(b), at(b + 1) - at(b))
}

/// The weights of a product, still bf16, in the order in which they are used:
/// `[quarter of the outputs][quarter of the inputs][block of inputs][3 outputs][input][3]`.
#[derive(Clone, Copy)]
pub struct Weights<'a> {
    outputs: usize,
    inputs: usize,
    pack: &'a [u16],
}

/// Whether this can multiply by a matrix of that size.
pub fn fits(outputs: usize, inputs: usize) -> bool {
    outputs > 0
        && inputs > 0
        && outputs.is_multiple_of(4)
        && inputs.is_multiple_of(32)
        && inputs / 4 <= MOST_K
        && (outputs / 4).checked_mul(inputs / 4).is_some_and(|n| n <= SLAB)
}

impl<'a> Weights<'a> {
    pub fn new(outputs: usize, inputs: usize, pack: &'a [u16]) -> Weights<'a> {
        assert!(fits(outputs, inputs) && pack.len() == outputs * inputs);
        Weights { outputs, inputs, pack }
    }

    /// All weights of one output, in the order of the inputs.
    pub fn row(&self, output: usize, to: &mut [f32]) {
        assert!(output < self.outputs && to.len() == self.inputs);
        let (nq, kq) = (self.outputs / 4, self.inputs / 4);
        let (q, j) = (output / nq, output % nq);
        let (j0, r) = (j / 3 * 3, j % 3);
        let rows = (nq - j0).min(3);
        let n = blocks(kq);
        for i in 0..4 {
            for b in 0..n {
                let (k0, kc) = block(kq, n, b);
                let from = self.part((q, i), (k0, kc), j0, j0 + rows);
                for (to, w) in to[i * kq + k0..][..kc].iter_mut().zip(from[r..].iter().step_by(rows)) {
                    *to = wide(w);
                }
            }
        }
    }

    /// The weights for outputs `j0` up to `j1` of a quarter, for one block of inputs of another.
    fn part(&self, (to, from): (usize, usize), (k0, kc): (usize, usize), j0: usize, j1: usize) -> &'a [u16] {
        let (nq, kq) = (self.outputs / 4, self.inputs / 4);
        let at = (to * 4 + from) * nq * kq + k0 * nq;
        &self.pack[at + j0 * kc..at + j1 * kc]
    }
}

/// Puts outputs `j0` up to `j1` of quarter `q` where they belong in `pack`. `row(output)` gives all weights of one; `j0` divides by 3, and
/// so does `j1` unless it is the end of the quarter.
///
/// # Safety
/// `pack` has `outputs * inputs` numbers, beginning at `from`, and nobody else uses those of these outputs meanwhile.
pub unsafe fn pack<'a>(
    pack: Shared<u16>,
    from: usize,
    (outputs, inputs): (usize, usize),
    q: usize,
    (j0, j1): (usize, usize),
    row: impl Fn(usize) -> &'a [Bf16],
) {
    let (nq, kq) = (outputs / 4, inputs / 4);
    assert!(fits(outputs, inputs) && q < 4 && j0 <= j1 && j1 <= nq && j0.is_multiple_of(3) && (j1 == nq || j1.is_multiple_of(3)));
    let n = blocks(kq);
    for j in (j0..j1).step_by(3) {
        let rows = (j1 - j).min(3);
        let from_rows: [&[Bf16]; 3] = std::array::from_fn(|r| if r < rows { row(q * nq + j + r) } else { &[] });
        for i in 0..4 {
            for b in 0..n {
                let (k0, kc) = block(kq, n, b);
                let at = from + (q * 4 + i) * nq * kq + k0 * nq + j * kc;
                // SAFETY: the place of just these outputs, for this block of inputs; the caller promises that nobody else uses it.
                let to = unsafe { pack.slice_mut(at..at + rows * kc) };
                let part = |r: usize| &from_rows[r][i * kq + k0..][..kc];
                if rows == 3 {
                    for (((to, a), b), c) in to.as_chunks_mut::<3>().0.iter_mut().zip(part(0)).zip(part(1)).zip(part(2)) {
                        *to = [*a, *b, *c].map(u16::from_le_bytes);
                    }
                } else {
                    for r in 0..rows {
                        for (to, a) in to[r..].iter_mut().step_by(rows).zip(part(r)) {
                            *to = u16::from_le_bytes(*a);
                        }
                    }
                }
            }
        }
    }
}

/// Panels in a shared buffer: panel `p` begins at `from + p * step`.
#[derive(Clone, Copy)]
pub struct Panels<'a> {
    pub buffer: Shared<'a, f32>,
    pub from: usize,
    pub step: usize,
}

impl<'a> Panels<'a> {
    /// # Safety
    /// As long as the slice is in use, nobody writes to any of these rows of the panel.
    #[inline]
    unsafe fn rows(&self, panel: usize, row: usize, rows: usize) -> &'a [f32] {
        let at = self.from + panel * self.step + row * FR;
        // SAFETY: the caller promises the same.
        unsafe { self.buffer.slice(at..at + rows * FR) }
    }
    /// # Safety
    /// As long as the slice is in use, nobody else uses any of these rows of the panel.
    #[inline]
    #[allow(clippy::mut_from_ref)] // as in `Shared`
    unsafe fn rows_mut(&self, panel: usize, row: usize, rows: usize) -> &'a mut [f32] {
        let at = self.from + panel * self.step + row * FR;
        // SAFETY: the caller promises the same.
        unsafe { self.buffer.slice_mut(at..at + rows * FR) }
    }
    /// The panels from `p` on.
    fn skip(self, p: usize) -> Self {
        Panels { from: self.from + p * self.step, ..self }
    }
}

/// `to` = the sum of blocks of `x`. Number by number: from sums of `F8` the compiler made shuffles that took twice as long.
#[inline(always)]
fn sum(to: &mut [f32], x: &[&[f32]; 4], t: &Terms) {
    let s = t.sign;
    match t.n {
        1 => {
            for (to, a) in to.iter_mut().zip(x[0]) {
                *to = a * s[0];
            }
        }
        2 => {
            for ((to, a), b) in to.iter_mut().zip(x[0]).zip(x[1]) {
                *to = a * s[0] + b * s[1];
            }
        }
        _ => {
            for ((((to, a), b), c), d) in to.iter_mut().zip(x[0]).zip(x[1]).zip(x[2]).zip(x[3]) {
                *to = (a * s[0] + b * s[1]) + (c * s[2] + d * s[3]);
            }
        }
    }
}

/// `y += m` or `y -= m`.
#[inline(always)]
fn add(y: &mut [f32], m: &[f32], sign: f32) {
    let (y, m) = (y.as_chunks_mut::<8>().0, m.as_chunks::<8>().0);
    if sign > 0.0 {
        for (y, m) in y.iter_mut().zip(m) {
            *y = (F8(*y) + F8(*m)).0;
        }
    } else {
        for (y, m) in y.iter_mut().zip(m) {
            *y = (F8(*y) - F8(*m)).0;
        }
    }
}

/// A weight as it is in the file, bf16: the upper half of an `f32`.
#[inline(always)]
fn wide(w: &u16) -> f32 {
    f32::from_bits((*w as u32) << 16)
}

/// `to` = the sum of `n` blocks of weights, number by number as in `sum`.
#[inline(always)]
fn sum_weights(to: &mut [f32], w: &[&[u16]; 4], n: usize, s: &[f32; 4]) {
    match n {
        1 => {
            for (to, a) in to.iter_mut().zip(w[0]) {
                *to = wide(a) * s[0];
            }
        }
        2 => {
            for ((to, a), b) in to.iter_mut().zip(w[0]).zip(w[1]) {
                *to = wide(a) * s[0] + wide(b) * s[1];
            }
        }
        _ => {
            for ((((to, a), b), c), d) in to.iter_mut().zip(w[0]).zip(w[1]).zip(w[2]).zip(w[3]) {
                *to = wide(a) * s[0] + wide(b) * s[1] + wide(c) * s[2] + wide(d) * s[3];
            }
        }
    }
}

/// How `many` shares out the work, which follows from the sizes and the number of threads.
struct Shares {
    groups: usize,
    /// Slices of a quarter of the outputs. A task is one of these for one group.
    slices: usize,
    /// Parts in which the weights of a product are made, and the outputs in each.
    parts: usize,
    each: usize,
}

impl Shares {
    fn new(nq: usize, groups: usize, threads: usize) -> Shares {
        let mut slices = nq.div_ceil(PIECE);
        // Two tasks for each thread, or nearly. More would even out better, but each has to sum up the frames for itself.
        while groups * slices * 10 < 18 * threads && nq / (slices + 1) >= 96 {
            slices += 1;
        }
        let parts = nq.div_ceil(48).min(16);
        Shares { groups, slices, parts, each: (nq / parts + 3) / 3 * 3 }
    }
    fn slice(&self, nq: usize, e: usize) -> (usize, usize) {
        let at = |e| nq / 3 * e / self.slices * 3;
        (at(e), if e + 1 == self.slices { nq } else { at(e + 1) })
    }
}

/// Part `i` of the weights of product `r`, into `slab`.
///
/// # Safety
/// Nobody else uses the place of these outputs in the slab.
unsafe fn prepare(kernel: Kernel, a: &Weights, r: usize, s: &Shares, i: usize, slab: Shared<f32>) {
    let (nq, kq, t) = (a.outputs / 4, a.inputs / 4, &W[r]);
    let (j0, j1) = (i * s.each, ((i + 1) * s.each).min(nq));
    if j0 >= nq {
        return;
    }
    let n = blocks(kq);
    for b in 0..n {
        let (k0, kc) = block(kq, n, b);
        let mut from: [&[u16]; 4] = [&[]; 4];
        for e in 0..t.n {
            from[e] = a.part((t.j[e], t.i[e]), (k0, kc), j0, j1);
        }
        // SAFETY: the place of outputs `j0` up to `j1`, which the caller promises that nobody else uses.
        let to = unsafe { slab.slice_mut(k0 * nq + j0 * kc..k0 * nq + j1 * kc) };
        kernel.run(
            #[inline(always)]
            || sum_weights(to, &from, t.n, &t.sign),
        );
    }
}

/// Whole groups, by Strassen. The sums of weights for all 49 products would take six times the model in memory, so each is made just
/// before it is needed, by whoever has nothing left to do in the product before. Two slabs take turns.
///
/// # Safety
/// As for `multiply`.
unsafe fn many(w: &mut Worker, kernel: Kernel, slabs: &[Shared<f32>; 2], a: &Weights, x: Panels, y: Panels, groups: usize) {
    let (nq, kq) = (a.outputs / 4, a.inputs / 4);
    let n = blocks(kq);
    let s = Shares::new(nq, groups, w.threads());
    while let Some(i) = w.take(s.parts + groups) {
        if i < s.parts {
            // SAFETY: each piece makes other outputs.
            unsafe { prepare(kernel, a, 0, &s, i, slabs[0]) };
        } else {
            for f in 0..GROUP {
                // SAFETY: each piece clears the panels of another group.
                unsafe { y.rows_mut(i - s.parts + f * groups, 0, a.outputs) }.fill(0.0);
            }
        }
    }
    let tasks = groups * s.slices;
    for r in 0..49 {
        let (tx, ty) = (&X[r], &Y[r]);
        let more = if r + 1 < 49 { s.parts } else { 0 };
        while let Some(i) = w.take(tasks + more) {
            if i >= tasks {
                // SAFETY: each piece makes other outputs, and this step reads from the other slab.
                unsafe { prepare(kernel, a, r + 1, &s, i - tasks, slabs[(r + 1) % 2]) };
                continue;
            }
            let (g, (j0, j1)) = (i / s.slices, s.slice(nq, i % s.slices));
            let mut from: [&[f32]; 4] = [&[]; 4];
            for t in 0..tx.n {
                // SAFETY: nobody writes to `x` during the product, as the caller promises.
                from[t] = unsafe { x.rows(tx.i[t] * groups + g, tx.j[t] * kq, kq) };
            }
            // SAFETY: tasks differ in the group, so in the panels, or in the slice of outputs. The blocks of one task differ in the
            // panel or in the quarter of the outputs.
            let to = |t: usize| unsafe { y.rows_mut(ty.i[t] * groups + g, ty.j[t] * nq + j0, j1 - j0) };
            let (sums, rest) = w.scratch().split_at_mut(MOST_K * FR);
            let sums = &mut sums[..kq * FR];
            let m = &mut rest[..(j1 - j0) * FR];
            // one block as it is needs no sum, and one block to add to needs no `m`
            let straight_x = tx.n == 1 && tx.sign[0] > 0.0;
            let straight_y = ty.n == 1 && ty.sign[0] > 0.0;
            if !straight_x {
                kernel.run(
                    #[inline(always)]
                    || sum(sums, &from, tx),
                );
            }
            let sums: &[f32] = if straight_x { from[0] } else { sums };
            let m = if straight_y {
                to(0)
            } else {
                m.fill(0.0);
                m
            };
            for b in 0..n {
                let (k0, kc) = block(kq, n, b);
                // SAFETY: this slab was written in the step before, and isn't in this one.
                let weights = unsafe { slabs[r % 2].slice(k0 * nq + j0 * kc..k0 * nq + j1 * kc) };
                kernel.rows(kc, j1 - j0, FR, weights, &sums[k0 * FR..], m);
            }
            if !straight_y {
                for t in 0..ty.n {
                    let to = to(t);
                    kernel.run(
                        #[inline(always)]
                        || add(to, m, ty.sign[t]),
                    );
                }
            }
        }
    }
}

/// `y = x W'` the usual way, for a few panels: for those, the sums of weights in `many` wouldn't pay. `lanes`: frames in use, from the
/// first panel on. What `y` has in the lanes after those is 0 or of no meaning.
///
/// # Safety
/// As for `multiply`.
pub unsafe fn few(w: &mut Worker, kernel: Kernel, a: &Weights, x: Panels, y: Panels, lanes: usize) {
    let (nq, kq) = (a.outputs / 4, a.inputs / 4);
    let (n, each) = (blocks(kq), nq.div_ceil(FEW));
    let panels = lanes.div_ceil(FR);
    while let Some(i) = w.take(4 * each) {
        let (q, j0) = (i / each, i % each * FEW);
        let rows = FEW.min(nq - j0);
        // SAFETY: each piece has outputs of its own.
        let to = |p: usize| unsafe { y.rows_mut(p, q * nq + j0, rows) };
        for p in 0..panels {
            to(p).fill(0.0);
        }
        for c in 0..4 * n {
            let (k0, kc) = block(kq, n, c % n);
            let wide = &mut w.scratch()[..rows * kc];
            let from = a.part((q, c / n), (k0, kc), j0, j0 + rows);
            kernel.run(
                #[inline(always)]
                || sum_weights(wide, &[from, &[], &[], &[]], 1, &[1.0; 4]),
            );
            for p in 0..panels {
                // SAFETY: nobody writes to `x` during the product, as the caller promises.
                let x = unsafe { x.rows(p, c / n * kq + k0, kc) };
                kernel.rows(kc, rows, (lanes - p * FR).min(FR), wide, x, to(p));
            }
        }
    }
}

/// `y = x W'`, as a part of a program: every worker calls it.
///
/// # Safety
/// All workers come here with the same arguments. Until the step is over nobody writes to the panels of `x`, nobody uses those of `y`,
/// and nobody uses the slabs. `x` and `y` don't overlap.
pub unsafe fn multiply(w: &mut Worker, kernel: Kernel, slabs: &[Shared<f32>; 2], a: &Weights, x: Panels, y: Panels, panels: usize) {
    let whole = panels / GROUP * GROUP;
    // SAFETY: the caller promises all of it.
    unsafe {
        if whole > 0 {
            many(w, kernel, slabs, a, x, y, whole / GROUP);
        }
        if panels > whole {
            few(w, kernel, a, x.skip(whole), y.skip(whole), (panels - whole) * FR);
        }
    }
}

#[cfg(test)]
mod tests;
