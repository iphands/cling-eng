//! Maths on 8 numbers at once, and on panels: `n` rows of 24 frames.
//!
//! Plain Rust that the compiler turns into AVX when it is called inside `Kernel::run`; see `context/kernels.md` for what that takes.
//! The order of all operations is that of the C engine, so the bits are too.
//!
//! No tiny numbers come out of here, which the processor would need 150 cycles for each: `exp` gives 0 below -60.
#![forbid(unsafe_code)]
#![allow(dead_code)] // until the encoder is there

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::kernel::FR;

#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct F8(pub [f32; 8]);

macro_rules! operator {
    ($trait:ident, $name:ident, $op:tt) => {
        impl $trait for F8 {
            type Output = F8;
            #[inline(always)]
            fn $name(self, b: F8) -> F8 {
                self.with(b, #[inline(always)] |a, b| a $op b)
            }
        }
    };
}
operator!(Add, add, +);
operator!(Sub, sub, -);
operator!(Mul, mul, *);
operator!(Div, div, /);

impl Neg for F8 {
    type Output = F8;
    #[inline(always)]
    fn neg(self) -> F8 {
        self.map(
            #[inline(always)]
            |a| -a,
        )
    }
}

impl F8 {
    pub const ZERO: F8 = F8([0.0; 8]);
    pub const ONE: F8 = F8([1.0; 8]);

    #[inline(always)]
    pub fn all(x: f32) -> F8 {
        F8([x; 8])
    }

    #[inline(always)]
    pub fn map(self, f: impl Fn(f32) -> f32) -> F8 {
        let mut r = [0.0; 8];
        for i in 0..8 {
            r[i] = f(self.0[i]);
        }
        F8(r)
    }

    #[inline(always)]
    fn with(self, b: F8, f: impl Fn(f32, f32) -> f32) -> F8 {
        let mut r = [0.0; 8];
        for i in 0..8 {
            r[i] = f(self.0[i], b.0[i]);
        }
        F8(r)
    }

    /// As the processor does it: the second one if either isn't a number.
    #[inline(always)]
    #[rustfmt::skip]
    pub fn max(self, b: F8) -> F8 {
        self.with(b, #[inline(always)] |a, b| if a > b { a } else { b })
    }

    /// As the processor does it: the second one if either isn't a number.
    #[inline(always)]
    #[rustfmt::skip]
    pub fn min(self, b: F8) -> F8 {
        self.with(b, #[inline(always)] |a, b| if a < b { a } else { b })
    }

    #[inline(always)]
    pub fn sqrt(self) -> F8 {
        self.map(f32::sqrt)
    }

    /// `self` where `mask` has all bits set, 0 where it has none.
    #[inline(always)]
    fn only(self, mask: [u32; 8]) -> F8 {
        let mut r = [0.0; 8];
        for i in 0..8 {
            r[i] = f32::from_bits(self.0[i].to_bits() & mask[i]);
        }
        F8(r)
    }

    /// Within 1.2e-7 of the right value from -60 to 88. Flat above, and 0 below: that can't change a sum with a 1 in it.
    #[inline(always)]
    #[rustfmt::skip]
    pub fn exp(self) -> F8 {
        // 1.5 * 2^23: a number of up to 2^22 added to it is rounded to a whole one, to the nearest even, which sits in the lowest bits
        const WHOLE: f32 = 12_582_912.0;
        let mut on = [0u32; 8];
        for i in 0..8 {
            on[i] = if self.0[i] >= -60.0 { u32::MAX } else { 0 };
        }
        let x = self.max(F8::all(-87.3)).min(F8::all(88.3));
        let n = x * F8::all(std::f32::consts::LOG2_E) + F8::all(WHOLE) - F8::all(WHOLE);
        let x = x - n * F8::all(0.693_359_4);
        let x = x + n * F8::all(2.121_944_4e-4);
        let mut y = F8::all(1.987_569_1e-4);
        for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.0e-1] {
            y = y * x + F8::all(c);
        }
        let y = y * x * x + (x + F8::ONE);
        let two_to_n = (n + F8::all(WHOLE + 127.0)).map(#[inline(always)] |n| f32::from_bits(n.to_bits() << 23));
        (y * two_to_n).only(on)
    }

    #[inline(always)]
    pub fn sigmoid(self) -> F8 {
        F8::ONE / (F8::ONE + (-self).min(F8::all(60.0)).exp())
    }

    #[inline(always)]
    pub fn silu(self) -> F8 {
        self * self.sigmoid()
    }

    /// The exact one, `x * (1 + erf(x / sqrt 2)) / 2`, with `erfc` after Numerical Recipes: good to 1.2e-7 everywhere.
    #[inline(always)]
    #[rustfmt::skip]
    pub fn gelu(self) -> F8 {
        let z = self.map(f32::abs) * F8::all(std::f32::consts::FRAC_1_SQRT_2);
        let t = F8::ONE / (F8::ONE + F8::all(0.5) * z);
        let mut p = F8::all(0.170_872_77);
        for c in [-0.822_152_26, 1.488_515_9, -1.135_204, 0.278_868_07, -0.186_288_06, 0.096_784_18, 0.374_091_96, 1.000_023_7, -1.265_512_2] {
            p = p * t + F8::all(c);
        }
        let half = t * (p - z * z).exp() * F8::all(0.5); // erfc(|x|) / 2
        let rest = F8::ONE - half;
        let mut r = [0.0; 8];
        for i in 0..8 {
            let below = if self.0[i].is_sign_negative() { u32::MAX } else { 0 };
            r[i] = f32::from_bits(half.0[i].to_bits() & below | rest.0[i].to_bits() & !below);
        }
        self * F8(r)
    }

    /// The sum of all eight, in this order.
    #[inline(always)]
    pub fn sum(self) -> f32 {
        let a = self.0;
        ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]))
    }
}

/// Numbers as they are, or as whole ones of 16 bits.
pub trait Stored: Copy {
    fn eight(x: &[Self; 8]) -> F8;
}
impl Stored for f32 {
    #[inline(always)]
    fn eight(x: &[f32; 8]) -> F8 {
        F8(*x)
    }
}
impl Stored for i16 {
    #[inline(always)]
    fn eight(x: &[i16; 8]) -> F8 {
        let mut r = [0.0; 8];
        for i in 0..8 {
            r[i] = x[i] as f32;
        }
        F8(r)
    }
}

/// The sum of products. With four partial sums, which are needed to keep the processor busy, and to have the bits of the C engine.
#[inline(always)]
pub fn dot<T: Stored>(a: &[[f32; 8]], b: &[[T; 8]]) -> f32 {
    let mut s = [F8::ZERO; 4];
    let ((a, a1), (b, b1)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    for (a, b) in a.iter().zip(b) {
        for j in 0..4 {
            s[j] = s[j] + F8(a[j]) * T::eight(&b[j]);
        }
    }
    for (s, (a, b)) in s.iter_mut().zip(a1.iter().zip(b1)) {
        *s = *s + F8(*a) * T::eight(b);
    }
    ((s[0] + s[1]) + (s[2] + s[3])).sum()
}

/// bf16, which the models are stored in, is the upper half of an `f32`.
#[inline(always)]
pub fn widen(x: [u16; 8]) -> F8 {
    let mut r = [0.0; 8];
    for i in 0..8 {
        r[i] = f32::from_bits((x[i] as u32) << 16);
    }
    F8(r)
}

/// A row of a panel, as three times eight.
pub type Row = [[f32; 8]; FR / 8];

/// A panel's rows. What doesn't fill one is left out.
#[inline(always)]
pub fn panel(x: &[f32]) -> &[Row] {
    x.as_chunks::<8>().0.as_chunks().0
}
#[inline(always)]
pub fn panel_mut(x: &mut [f32]) -> &mut [Row] {
    x.as_chunks_mut::<8>().0.as_chunks_mut().0
}

/// What each frame is multiplied with to have a root mean square of 1.
#[inline(always)]
fn to_one(x: &[Row]) -> [F8; 3] {
    let mut a = [F8::ZERO; 3];
    for x in x {
        for v in 0..3 {
            a[v] = a[v] + F8(x[v]) * F8(x[v]);
        }
    }
    let part = F8::all(1.0 / x.len() as f32);
    for a in &mut a {
        *a = F8::ONE / (*a * part + F8::all(2.441_406_3e-10)).sqrt();
    }
    a
}

/// RMS norm over the rows, one weight for each: `to = x * weight / sqrt(mean(x²) + 2.4e-10)`.
#[inline(always)]
pub fn norm(to: &mut [f32], x: &[f32], weight: &[f32]) {
    let (to, x) = (panel_mut(to), panel(x));
    assert!(to.len() == weight.len() && x.len() == weight.len());
    let a = to_one(x);
    for ((to, x), w) in to.iter_mut().zip(x).zip(weight) {
        for v in 0..3 {
            to[v] = (F8(x[v]) * a[v] * F8::all(*w)).0;
        }
    }
}

/// The same in place.
#[inline(always)]
pub fn norm_here(x: &mut [f32], weight: &[f32]) {
    let x = panel_mut(x);
    assert!(x.len() == weight.len());
    let a = to_one(x);
    for (x, w) in x.iter_mut().zip(weight) {
        for v in 0..3 {
            x[v] = (F8(x[v]) * a[v] * F8::all(*w)).0;
        }
    }
}

/// `x += (y + bias) * scale`, one bias for each row.
#[inline(always)]
pub fn add(x: &mut [f32], y: &[f32], bias: Option<&[f32]>, scale: f32) {
    let (x, y) = (panel_mut(x), panel(y));
    assert!(x.len() == y.len() && bias.is_none_or(|b| b.len() == x.len()));
    for (i, (x, y)) in x.iter_mut().zip(y).enumerate() {
        let b = F8::all(bias.map_or(0.0, |b| b[i]));
        for v in 0..3 {
            x[v] = (F8(x[v]) + (F8(y[v]) + b) * F8::all(scale)).0;
        }
    }
}

/// `h` is two halves, gate and up: `gate = silu(gate + bias) * (up + bias)`.
#[inline(always)]
pub fn gate(h: &mut [f32], biases: Option<(&[f32], &[f32])>) {
    let h = panel_mut(h);
    let n = h.len() / 2;
    let (gate, up) = h.split_at_mut(n);
    assert!(up.len() == n && biases.is_none_or(|(a, b)| a.len() == n && b.len() == n));
    for (i, (gate, up)) in gate.iter_mut().zip(up).enumerate() {
        let (a, b) = biases.map_or((0.0, 0.0), |(a, b)| (a[i], b[i]));
        for v in 0..3 {
            gate[v] = ((F8(gate[v]) + F8::all(a)).silu() * (F8(up[v]) + F8::all(b))).0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Kernel, KernelChoice};

    fn kernels() -> impl Iterator<Item = Kernel> {
        // the assembly has nothing of its own here
        [KernelChoice::Plain, KernelChoice::PlainAvx].into_iter().filter_map(|c| Kernel::choose(c).ok())
    }

    /// The largest relative error of `f` against `right`, in steps of about `step`, with every kernel.
    fn off(from: f32, to: f32, step: f32, f: impl Fn(F8) -> F8, right: impl Fn(f64) -> f64) -> f64 {
        let n = ((to - from) / step) as usize / 8;
        let xs: Vec<[f32; 8]> = (0..=n).map(|i| std::array::from_fn(|j| (from + (i * 8 + j) as f32 * step).min(to))).collect();
        let mut worst = 0f64;
        let mut first: Option<Vec<u32>> = None;
        for k in kernels() {
            let ys: Vec<[f32; 8]> = k.run(
                #[inline(always)]
                || xs.iter().map(|x| f(F8(*x)).0).collect(),
            );
            for (x, y) in xs.as_flattened().iter().zip(ys.as_flattened()) {
                let r = right(*x as f64);
                worst = worst.max(((*y as f64 - r) / r).abs());
            }
            let bits: Vec<u32> = ys.as_flattened().iter().map(|y| y.to_bits()).collect();
            assert!(first.get_or_insert_with(|| bits.clone()) == &bits, "{}: other bits", k.name());
        }
        worst
    }

    #[test]
    fn exp_is_right() {
        let step = if cfg!(miri) { 0.37 } else { 1.37e-4 };
        let worst = off(-60.0, 88.0, step, F8::exp, f64::exp);
        assert!(worst < 1.3e-7, "off by {worst:e}");
        let at = |x: f32| F8::all(x).exp().0[3];
        assert_eq!(at(0.0), 1.0);
        assert_eq!(at(-0.0), 1.0);
        assert_eq!((at(-60.001), at(-1e30), at(f32::NEG_INFINITY)), (0.0, 0.0, 0.0));
        assert_eq!(at(1e30), at(88.3));
        assert!(at(-60.0) > 0.0 && at(f32::INFINITY).is_finite());
        assert_eq!(at(f32::NAN), 0.0, "what isn't a number counts as very small");
    }

    #[test]
    fn sigmoid_silu_and_gelu_are_right() {
        let step = if cfg!(miri) { 0.31 } else { 1.1e-3 };
        let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
        assert!(off(-59.0, 100.0, step, F8::sigmoid, sigmoid) < 3e-7);
        assert!(off(0.001, 100.0, step, F8::silu, |x| x * sigmoid(x)) < 4e-7);
        // no tiny numbers however low it goes
        assert_eq!(F8::all(-1e3).sigmoid().0[0], F8::all(-60.0).sigmoid().0[0]);

        // from a table of the normal distribution
        for (x, y) in [(1.0, 0.841_344_746), (-1.0, -0.158_655_254), (2.0, 1.954_499_736), (-2.0, -0.045_500_264), (0.5, 0.345_731_231)] {
            let g = F8::all(x).gelu().0[5] as f64;
            assert!((g - y).abs() < 4e-7, "{x}: {g} instead of {y}");
        }
        assert_eq!(F8::ZERO.gelu().0[0], 0.0);
        assert_eq!(F8::all(-20.0).gelu().0[0], 0.0);
        assert_eq!(F8::all(20.0).gelu().0[0], 20.0);
    }

    #[test]
    fn small_things() {
        let a = F8([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(a.sum(), 36.0);
        assert_eq!((-a).max(F8::all(-3.5)).0, [-1.0, -2.0, -3.0, -3.5, -3.5, -3.5, -3.5, -3.5]);
        assert_eq!(F8::all(f32::NAN).min(a).0, a.0);
        let halves = [0x3f80, 0xc000, 0x0000, 0x8000, 0x3eaa, 0x7f80, 0x0001, 0x4049];
        assert_eq!(widen(halves).0.map(f32::to_bits), halves.map(|h| (h as u32) << 16));
    }

    /// Whole panels against the same in `f64`, and the same bits from all kernels.
    #[test]
    fn panels_are_right() {
        const N: usize = 40;
        let number = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 300.0;
        let x: Vec<f32> = (0..N * FR).map(number).collect();
        let y: Vec<f32> = (0..N * FR).map(|i| number(i + 77)).collect();
        let w: Vec<f32> = (0..N).map(|i| number(i + 5)).collect();
        let v: Vec<f32> = (0..N).map(|i| number(i + 500)).collect();
        let mut bits: Vec<Vec<u32>> = vec![];
        for k in kernels() {
            let (mut n, mut here, mut sum, mut gated) = (vec![0.0; N * FR], x.clone(), x.clone(), [x.clone(), y.clone()].concat());
            k.run(
                #[inline(always)]
                || {
                    norm(&mut n, &x, &w);
                    norm_here(&mut here, &w);
                    add(&mut sum, &y, Some(&v), 0.5);
                    gate(&mut gated, Some((&w, &v)));
                },
            );
            assert_eq!(n, here);
            for f in 0..FR {
                let mean = (0..N).map(|i| (x[i * FR + f] as f64).powi(2)).sum::<f64>() / N as f64;
                for i in 0..N {
                    let (at, a, b) = (i * FR + f, x[i * FR + f] as f64, y[i * FR + f] as f64);
                    let (w, v) = (w[i] as f64, v[i] as f64);
                    let near = |got: f32, right: f64| assert!((got as f64 - right).abs() < 1e-6, "{got} instead of {right}");
                    near(n[at], a * w / (mean + 2.44140625e-10).sqrt());
                    near(sum[at], a + (b + v) * 0.5);
                    near(gated[at], (a + w) / (1.0 + (-(a + w)).exp()) * (b + v));
                }
            }
            bits.push([n, sum, gated].concat().iter().map(|x| x.to_bits()).collect());
        }
        assert!(bits.iter().all(|b| *b == bits[0]));
    }
}
