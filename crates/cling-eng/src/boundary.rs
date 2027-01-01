//! A small network that marks where words start and end, to 10 ms. One chunk per thread. See `context/word-times.md`.
#![forbid(unsafe_code)]

use crate::config::{BANDS, BOUNDARY};
use crate::frontend::MOST_FRAMES;
use crate::kernel::{Kernel, FR};
use crate::maths::F8;
use crate::model::{Boundary, Small, SMALL};

/// Panels that share a block of weights while it is in the second cache, and outputs that they go through at a time.
const SIDE: usize = 8;
const SLICE: usize = 24;
/// Panels of the longest chunk, with an empty one on both sides: the widest step is 16 frames.
const PANELS: usize = (MOST_FRAMES * 8).div_ceil(FR) + 2;
/// Numbers in a panel.
const X: usize = BOUNDARY * FR;

/// Numbers that each worker needs of its own.
pub const SCRATCH: usize = (2 * PANELS + 6 * SIDE) * X;

/// `y += w x` for some panels, `[panel][inputs][24]` to `[panel][outputs][24]`.
fn product(kernel: Kernel, w: &Small, inputs: usize, x: &[f32], y: &mut [f32]) {
    let n = w.bias.len();
    let mut weights = &w.weights[..];
    for k0 in (0..inputs).step_by(SMALL) {
        let kc = SMALL.min(inputs - k0);
        let (block, rest) = weights.split_at(n * kc);
        weights = rest;
        for j in (0..n).step_by(SLICE) {
            let rows = SLICE.min(n - j);
            for (x, y) in x.chunks_exact(inputs * FR).zip(y.chunks_exact_mut(n * FR)) {
                kernel.rows(kc, rows, FR, &block[j * kc..], &x[k0 * FR..], &mut y[j * FR..]);
            }
        }
    }
}

/// 5 frames around each of panel `p`, `apart` from one another: `[channel][5][24]`.
fn around(to: &mut [f32], x: &[f32], p: usize, channels: usize, apart: usize) {
    for (i, to) in to.as_chunks_mut::<FR>().0.iter_mut().enumerate() {
        let (c, j) = (i / 5, i % 5);
        let row = |p: usize| &x[(p * channels + c) * FR..][..FR];
        let (here, back) = (row(p), 2 * apart);
        // the first of these frames lies so many before, in this panel or the one before
        let from = FR + j * apart - back;
        let (first, at) = if from < FR { (row(p - 1), from) } else { (here, from - FR) };
        to[..FR - at].copy_from_slice(&first[at..]);
        if at > 0 {
            to[FR - at..].copy_from_slice(&(if from < FR { here } else { row(p + 1) })[..at]);
        }
    }
}

/// Zeros for the lanes of the last panel that are past the end.
fn clear(x: &mut [f32], mels: usize) {
    let rest = mels % FR;
    if rest > 0 {
        let last = mels / FR * X;
        x[last..last + X].as_chunks_mut::<FR>().0.iter_mut().for_each(|x| x[rest..].fill(0.0));
    }
}

/// Mean, and 1 / deviation, over all channels and frames. What is past the end must be zero, and doesn't count.
#[inline(always)]
fn spread_of(x: &[f32], mels: usize) -> (f32, f32) {
    let count = mels as f64 * BOUNDARY as f64;
    let (mut total, mut square) = (0f64, 0f64);
    for x in x.as_chunks::<X>().0 {
        let mut q = F8::ZERO;
        for x in x.as_chunks::<8>().0 {
            q = q + F8(*x);
        }
        total += q.sum() as f64;
    }
    let mean = total / count;
    for x in x.as_chunks::<X>().0 {
        let mut q = F8::ZERO;
        for x in x.as_chunks::<8>().0 {
            let v = F8(*x) - F8::all(mean as f32);
            q = q + v * v;
        }
        square += q.sum() as f64;
    }
    let rest = mels % FR;
    if rest > 0 {
        square -= mean * mean * BOUNDARY as f64 * (FR - rest) as f64; // the empty lanes were counted as -mean
    }
    (mean as f32, (1.0 / (square / count + 1e-5).sqrt()) as f32)
}

/// Marks for the start and the end of a word at each row of a spectrogram, `[mel][2]`. `heard`: what the encoder has for this, `[frame][256]`.
pub fn marks(kernel: Kernel, b: &Boundary, mel: &[f32], heard: &[f32], out: &mut [f32], scratch: &mut [f32]) {
    let mels = mel.len() / BANDS;
    let panels = mels.div_ceil(FR);
    let (x, rest) = scratch.split_at_mut(PANELS * X);
    let (z, rest) = rest.split_at_mut(PANELS * X);
    let (wide, y) = rest.split_at_mut(5 * SIDE * X);
    let (x, z) = (&mut x[..panels * X], &mut z[..(panels + 2) * X]); // z: with an empty panel on both sides
    x.fill(0.0);
    z.fill(0.0);
    for (t, mel) in mel.as_chunks::<BANDS>().0.iter().enumerate() {
        let (p, lane) = (t / FR + 1, t % FR);
        for (z, mel) in z[p * BANDS * FR..][..BANDS * FR].as_chunks_mut::<FR>().0.iter_mut().zip(mel) {
            z[lane] = *mel;
        }
    }
    let groups = |p: usize| (p, SIDE.min(panels - p));
    for (p, some) in (0..panels).step_by(SIDE).map(groups) {
        let wide = &mut wide[..some * BANDS * 5 * FR];
        for (i, wide) in wide.as_chunks_mut::<{ BANDS * 5 * FR }>().0.iter_mut().enumerate() {
            around(wide, z, p + i + 1, BANDS, 1);
        }
        product(kernel, &b.mel, BANDS * 5, wide, &mut x[p * X..][..some * X]);
    }
    let bias = b.encoder.bias.as_ref().expect("the loader gives it one");
    for t in 0..mels {
        let (heard, sub) = (&heard[t / 8 * BOUNDARY..][..BOUNDARY], &b.sub[t % 8 * BOUNDARY..][..BOUNDARY]);
        for (c, x) in x[t / FR * X..][..X].as_chunks_mut::<FR>().0.iter_mut().enumerate() {
            x[t % FR] += b.mel.bias[c] + heard[c] + bias[c] + sub[c];
        }
    }
    z.fill(0.0);
    for (n, block) in b.blocks.iter().enumerate() {
        clear(x, mels);
        let z_inside = &mut z[X..][..panels * X];
        kernel.run(
            #[inline(always)]
            || {
                let (mean, f) = spread_of(x, mels);
                for (i, (z, x)) in z_inside.as_chunks_mut::<FR>().0.iter_mut().zip(x.as_chunks::<FR>().0).enumerate() {
                    let (weight, shift) = (block.norm.weights[i % BOUNDARY], block.norm.bias[i % BOUNDARY]);
                    for v in 0..FR {
                        z[v] = (x[v] - mean) * f * weight + shift;
                    }
                }
            },
        );
        clear(z_inside, mels);
        for (p, some) in (0..panels).step_by(SIDE).map(groups) {
            let (wide, y) = (&mut wide[..some * 5 * X], &mut y[..some * X]);
            for (i, wide) in wide.as_chunks_mut::<{ 5 * X }>().0.iter_mut().enumerate() {
                around(wide, z, p + i + 1, BOUNDARY, 1 << n);
            }
            y.fill(0.0);
            product(kernel, &block.conv, 5 * BOUNDARY, wide, y);
            kernel.run(
                #[inline(always)]
                || {
                    for (i, y) in y.as_chunks_mut::<FR>().0.iter_mut().enumerate() {
                        for y in y.as_chunks_mut::<8>().0 {
                            *y = (F8(*y) + F8::all(block.conv.bias[i % BOUNDARY])).gelu().0;
                        }
                    }
                },
            );
            let x = &mut x[p * X..][..some * X];
            product(kernel, &block.point, BOUNDARY, y, x); // straight on top of what was there
            kernel.run(
                #[inline(always)]
                || {
                    for (i, x) in x.as_chunks_mut::<FR>().0.iter_mut().enumerate() {
                        x.iter_mut().for_each(|x| *x += block.point.bias[i % BOUNDARY]);
                    }
                },
            );
        }
    }
    for (x, out) in x.as_chunks::<X>().0.iter().zip(out.chunks_mut(2 * FR)) {
        let y = &mut y[..2 * FR];
        y.fill(0.0);
        product(kernel, &b.out, BOUNDARY, x, y);
        for (t, out) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            *out = [y[t] + b.out.bias[0], y[FR + t] + b.out.bias[1]];
        }
    }
}

#[cfg(test)]
mod tests;
