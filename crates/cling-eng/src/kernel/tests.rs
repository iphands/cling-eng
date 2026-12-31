//! One test for all kernels: the same bits as three plain loops, and those are right.

use std::time::Instant;

use super::*;

/// A buffer whose numbers begin on 32 bytes, with some to spare on both sides.
struct Buffer {
    all: Vec<f32>,
    from: usize,
    len: usize,
}
const SPARE: usize = 16;
const UNTOUCHED: f32 = 12345.678;

impl Buffer {
    /// `off`: how many numbers after a boundary of 32 bytes.
    fn new(len: usize, off: usize) -> Buffer {
        let all = vec![UNTOUCHED; len + 2 * SPARE + 16];
        let from = SPARE + (0..8).find(|i| all[SPARE + i..].as_ptr().addr().is_multiple_of(32)).unwrap();
        Buffer { all, from: from + off, len }
    }
    fn get(&mut self) -> &mut [f32] {
        &mut self.all[self.from..self.from + self.len]
    }
    fn around_is_untouched(&self) -> bool {
        let (before, after) = (&self.all[..self.from], &self.all[self.from + self.len..]);
        before.iter().chain(after).all(|&x| x == UNTOUCHED)
    }
}

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }
    /// From -1 to 1.
    fn small(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 30) as f32 - 1.0
    }
    /// Now and then something awkward: zeros of both signs, tiny numbers, from 1e-30 to 1e30.
    fn wild(&mut self) -> f32 {
        match self.below(12) {
            0 => 0.0,
            1 => -0.0,
            2 => self.small() * 1e-40,
            3..=6 => self.small() * 10f32.powi(self.below(61) as i32 - 30),
            _ => self.small(),
        }
    }
}

/// All that can be had here. Says which can't, and why.
fn kernels() -> Vec<Kernel> {
    let all = [KernelChoice::Plain, KernelChoice::PlainAvx, KernelChoice::Asm];
    let mut some = vec![];
    for choice in all {
        match Kernel::choose(choice) {
            Ok(k) => some.push(k),
            Err(why) => crate::private::say(format!("{choice:?} skipped: {why}")),
        }
    }
    some
}

/// Where the weight of `row` for input `k` lies.
fn place(kc: usize, rows: usize, row: usize, k: usize) -> usize {
    let first = row / 3 * 3;
    let together = (rows - first).min(3);
    first * kc + k * together + row - first
}

fn check(kernel: Kernel, r: &mut Random, kc: usize, rows: usize, lanes: usize, wild: bool) {
    let what = format!("{} kc {kc} rows {rows} lanes {lanes}", kernel.name());
    let number = |r: &mut Random| if wild { r.wild() } else { r.small() };
    let off = r.below(8);
    let mut w = Buffer::new(kc * rows, off);
    let (mut x, mut m) = (Buffer::new(kc * FR, 0), Buffer::new(rows * FR, 0));
    for b in [&mut w, &mut x, &mut m] {
        b.get().fill_with(|| number(r));
    }
    let before = m.get().to_vec();
    kernel.rows(kc, rows, lanes, w.get(), x.get(), m.get());
    assert!(w.around_is_untouched() && x.around_is_untouched() && m.around_is_untouched(), "{what}");
    let (w, x, m) = (w.get(), x.get(), m.get());
    for row in 0..rows {
        for lane in 0..FR {
            let at = row * FR + lane;
            let (mut sum, mut exact, mut size) = (before[at], before[at] as f64, before[at].abs() as f64);
            for k in 0..kc {
                let (a, b) = (w[place(kc, rows, row, k)], x[k * FR + lane]);
                sum += a * b;
                exact += a as f64 * b as f64;
                size += (a as f64 * b as f64).abs();
            }
            if lane < lanes {
                assert_eq!(m[at].to_bits(), sum.to_bits(), "{what}: row {row} lane {lane}");
                // the reference is right, and not merely the same
                if sum.is_finite() {
                    let most = size * (kc as f64 + 2.0) * f32::EPSILON as f64 + kc as f64 * 1e-44;
                    assert!((sum as f64 - exact).abs() <= most, "{what}: {sum} and {exact}");
                }
            } else if lane >= lanes.next_multiple_of(8) {
                assert_eq!(m[at].to_bits(), before[at].to_bits(), "{what}: lane {lane} isn't in use");
            }
        }
    }
}

#[test]
fn all_kernels_give_the_same_bits() {
    let mut r = Random(1);
    for kernel in kernels() {
        for rows in 0..=10 {
            for lanes in [1, 7, 8, 9, 16, 17, 23, 24] {
                for kc in [8, 16, 24, 104, 128] {
                    for wild in [false, true] {
                        check(kernel, &mut r, kc, rows, lanes, wild);
                    }
                }
            }
        }
        for kc in (8..=512).step_by(8) {
            check(kernel, &mut r, kc, 6, 24, kc % 16 == 0);
        }
        check(kernel, &mut r, 104, 480, 24, false);
    }
}

#[test]
fn work_gives_the_same_bits() {
    let mut r = Random(2);
    let x: Vec<f32> = (0..999).map(|_| r.wild()).collect();
    let run = |k: Kernel| -> Vec<u32> {
        k.run(
            #[inline(always)]
            || x.iter().map(|x| (x * 1.7 + 0.3).to_bits()).collect(),
        )
    };
    let all: Vec<_> = kernels().into_iter().map(run).collect();
    assert!(all.iter().all(|a| *a == all[0]));
}

#[cfg(all(target_arch = "x86_64", feature = "asm"))]
#[test]
fn registers_are_left_tidy() {
    let Some(in_use) = x86::upper_halves_in_use() else {
        return crate::private::say("tidy registers skipped: this processor doesn't tell");
    };
    if in_use {
        return crate::private::say("tidy registers skipped: something else keeps them in use");
    }
    for kernel in kernels() {
        let (w, mut x, mut m) = (vec![1.0; 48], Buffer::new(16 * FR, 0), Buffer::new(3 * FR, 0));
        kernel.rows(16, 3, 24, &w, x.get(), m.get());
        assert_eq!(x86::upper_halves_in_use(), Some(false), "{}", kernel.name());
    }
}

#[test]
fn wrong_sizes_are_refused() {
    type Change = fn(&mut (usize, usize, usize, usize, usize, usize, usize));
    let changes: [Change; 9] = [
        |a| a.0 = 0,
        |a| a.0 = 12,
        |a| a.0 = 1 << 61,
        |a| a.1 = 1 << 61,
        |a| a.2 = 0,
        |a| a.2 = 25,
        |a| a.3 -= 1,
        |a| a.4 -= 1,
        |a| a.5 -= 1,
    ];
    let mut both: Vec<(Change, &str)> = changes.iter().map(|&c| (c, "sizes")).collect();
    both.push((|a| a.6 = 1, "place"));
    for kernel in kernels() {
        for (n, (change, what)) in both.iter().enumerate() {
            let refused = std::panic::catch_unwind(|| {
                let mut a = (16, 5, 24, 16 * 5, 16 * FR, 5 * FR, 0);
                change(&mut a);
                let (w, mut x, mut m) = (vec![0.0; a.3], Buffer::new(a.4, 0), Buffer::new(a.5, a.6));
                kernel.rows(a.0, a.1, a.2, &w, x.get(), m.get());
            });
            assert!(refused.is_err(), "{}: {what} {n}", kernel.name());
        }
    }
}

#[test]
fn choosing() {
    let auto = Kernel::choose(KernelChoice::Auto).unwrap();
    assert_eq!(auto, *kernels().last().unwrap(), "the last of the list is the fastest");
    for k in kernels() {
        assert_eq!(Kernel::choose(k.name().parse().unwrap()), Ok(k));
    }
    assert!("fast".parse::<KernelChoice>().is_err());
    assert_eq!("auto".parse(), Ok(KernelChoice::Auto));
}

/// GMAC/s on one core with everything in the near caches. By hand, on the target:
/// `cargo test --release -- --ignored speed_kernels`
#[test]
#[ignore = "measures speed"]
fn speed_kernels() {
    const KC: usize = 104;
    const ROWS: usize = 96;
    let mut r = Random(3);
    for lanes in [24, 16, 8] {
        for kernel in kernels() {
            let (mut w, mut x, mut m) = (Buffer::new(KC * ROWS, 0), Buffer::new(KC * FR, 0), Buffer::new(ROWS * FR, 0));
            w.get().fill_with(|| r.small());
            x.get().fill_with(|| r.small());
            m.get().fill(0.0);
            let (mut best, start) = (f64::MAX, Instant::now());
            while start.elapsed().as_secs_f64() < 0.8 {
                let t = Instant::now();
                for _ in 0..20 {
                    kernel.rows(KC, ROWS, lanes, w.get(), x.get(), m.get());
                }
                best = best.min(t.elapsed().as_secs_f64());
            }
            let speed = (20 * KC * ROWS * lanes) as f64 / best / 1e9;
            crate::private::say(format!("{lanes:2} lanes, {:9} {speed:5.1} GMAC/s", kernel.name()));
        }
    }
}
