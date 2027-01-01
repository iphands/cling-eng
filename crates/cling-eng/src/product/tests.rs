use std::time::Instant;

use super::*;
use crate::kernel::KernelChoice;
use crate::memory::{Buffer, Pages};
use crate::private::say;
use crate::team::Team;

/// With whole numbers: the sum over all products of signs in x, in the weights and in y is 1 where frame, input and output fit together,
/// and 0 everywhere else.
#[test]
fn the_tables_are_right() {
    fn check(
        products: usize,
        blocks: usize,
        x: &dyn Fn(usize, usize, usize) -> i32,
        w: &dyn Fn(usize, usize, usize) -> i32,
        y: &dyn Fn(usize, usize, usize) -> i32,
    ) {
        let all = blocks.pow(6);
        for c in 0..all {
            let d = |n: u32| c / blocks.pow(n) % blocks;
            let (f, k, k2, o, f2, o2) = (d(0), d(1), d(2), d(3), d(4), d(5));
            let sum: i32 = (0..products).map(|r| x(r, f, k) * w(r, k2, o) * y(r, f2, o2)).sum();
            assert_eq!(sum, (k == k2 && f == f2 && o == o2) as i32, "{f} {k} {k2} {o} {f2} {o2}");
        }
    }
    let one = |t: &'static Table| move |r: usize, i: usize, j: usize| t[r][i * 2 + j] as i32;
    check(7, 2, &one(&X1), &one(&W1), &one(&Y1));
    let two = |t: &'static [Terms; 49]| {
        move |r: usize, i: usize, j: usize| (0..t[r].n).filter(|&e| (t[r].i[e], t[r].j[e]) == (i, j)).map(|e| t[r].sign[e] as i32).sum()
    };
    check(49, 4, &two(&X), &two(&W), &two(&Y));
    for t in [&X, &W, &Y] {
        assert!(t.iter().all(|t| matches!(t.n, 1 | 2 | 4)));
    }
}

/// Every output exactly once, in any split.
#[test]
fn shares_cover_everything() {
    for nq in (1..=1920).step_by(if cfg!(miri) { 97 } else { 1 }) {
        for (groups, threads) in [(1, 1), (1, 10), (1, 64), (20, 10), (3, 7)] {
            let s = Shares::new(nq, groups, threads);
            let mut at = 0;
            for e in 0..s.slices {
                let (j0, j1) = s.slice(nq, e);
                assert!(j0 == at && j1 > j0 && j0.is_multiple_of(3) && j1 - j0 < PIECE + 3, "{nq} {groups} {threads}: {j0} {j1}");
                at = j1;
            }
            assert_eq!(at, nq);
            assert!(s.parts * s.each >= nq && s.each.is_multiple_of(3) && s.parts <= 16);
        }
    }
    for kq in (8..=1024).step_by(8) {
        let n = blocks(kq);
        let ends: Vec<_> = (0..n).map(|b| block(kq, n, b)).collect();
        assert_eq!(ends.iter().map(|b| b.1).sum::<usize>(), kq);
        assert!(ends.iter().all(|b| b.1 > 0 && b.1.is_multiple_of(8) && b.1 * FEW <= SCRATCH));
    }
}

/// The C engine's test numbers.
struct Numbers(u32);
impl Numbers {
    fn next(&mut self, size: f32) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.0 >> 8) as i32 - (1 << 23)) as f32 * size
    }
}

/// Weights as in a file, `[output][input]`, the same packed, and frames.
struct Case {
    n: usize,
    k: usize,
    p: usize,
    w: Vec<Bf16>,
    /// Begins with one number too many, so that the weights lie at an odd place.
    pack: Buffer<u16>,
    x: Buffer<f32>,
    gap: usize,
}

const NOTHING: f32 = 1e9;

impl Case {
    /// `gap`: numbers between the panels of x.
    fn new(n: usize, k: usize, p: usize, gap: usize, team: &mut Team) -> Case {
        let mut r = Numbers(1);
        let w: Vec<Bf16> = (0..n * k).map(|_| ((r.next(1e-8).to_bits() >> 16) as u16).to_le_bytes()).collect();
        let mut x = Buffer::new(p * (k * FR + gap), Pages::Huge).unwrap();
        for panel in x.chunks_exact_mut(k * FR + gap) {
            panel[..k * FR].fill_with(|| r.next(1e-7));
            panel[k * FR..].fill(NOTHING);
        }
        let mut packed = Buffer::new(n * k + 1, Pages::Huge).unwrap();
        let to = packed.share();
        let ranges: Vec<_> = (0..4).flat_map(|q| (0..n / 4).step_by(48).map(move |j| (q, (j, (j + 48).min(n / 4))))).collect();
        team.run(&|t| {
            while let Some(i) = t.take(ranges.len()) {
                let (q, j) = ranges[i];
                // SAFETY: every piece has other outputs.
                unsafe { pack(to, 1, (n, k), q, j, |o| &w[o * k..(o + 1) * k]) };
            }
        })
        .unwrap();
        Case { n, k, p, w, pack: packed, x, gap }
    }

    fn multiply(&mut self, team: &mut Team, slabs: &mut [Buffer<f32>; 2], kernel: Kernel, y: &mut Buffer<f32>, y_gap: usize) {
        let a = Weights::new(self.n, self.k, &self.pack[1..]);
        let (x, y) = (self.x.share(), y.share());
        let [s0, s1] = slabs;
        let slabs = [s0.share(), s1.share()];
        let x = Panels { buffer: x, from: 0, step: self.k * FR + self.gap };
        let y = Panels { buffer: y, from: 0, step: self.n * FR + y_gap };
        // SAFETY: nothing else is in this program.
        team.run(&|w| unsafe { multiply(w, kernel, &slabs, &a, x, y, self.p) }).unwrap();
    }
}

fn slabs() -> [Buffer<f32>; 2] {
    [(); 2].map(|_| Buffer::new(if cfg!(debug_assertions) { 1 << 16 } else { SLAB }, Pages::Huge).unwrap())
}

fn kernels() -> Vec<Kernel> {
    [KernelChoice::Plain, KernelChoice::PlainAvx, KernelChoice::Asm].into_iter().filter_map(|c| Kernel::choose(c).ok()).collect()
}

fn hash(y: &[f32]) -> u64 {
    y.iter().fold(0xcbf29ce484222325, |h, y| (h ^ y.to_bits() as u64).wrapping_mul(0x100000001b3))
}

/// Relative to the size of the result, for some of the numbers.
fn error(c: &Case, y: &[f32]) -> f64 {
    let (mut off, mut all) = (0.0, 0.0);
    for i in 0..600 {
        let o = if i < 8 { c.n - 1 - i % c.n } else { i * 7919 % c.n };
        let f = i * 104729 % (c.p * FR);
        let weight = |k: usize| crate::weights::float(c.w[o * c.k + k]) as f64;
        let x = |k: usize| c.x[f / FR * (c.k * FR + c.gap) + k * FR + f % FR] as f64;
        let right: f64 = (0..c.k).map(|k| weight(k) * x(k)).sum();
        off += (y[(f / FR * c.n + o) * FR + f % FR] as f64 - right).powi(2);
        all += right * right;
    }
    (off / all).sqrt()
}

/// Outputs, inputs, panels, and the hash of what the C engine gives.
const C_ENGINE: [(usize, usize, usize, u64); 25] = [
    (768, 4096, 6, 0x5bbcf2f85bc2fa5f),
    (1280, 4096, 5, 0xe462883d0cde7b6a),
    (2304, 768, 80, 0x4ab85aa8d2aefca6),
    (3840, 1280, 6, 0xc64a0d2de8d8f1f8),
    (768, 2304, 7, 0xdff57943f1cff11a),
    (1280, 3840, 4, 0xcf9e5e58994a13a3),
    (3840, 1280, 5, 0x9766b872a7315e70),
    (768, 768, 80, 0x171d9137edd60f4a),
    (1280, 1280, 6, 0x8c4d534286075be0),
    (1536, 768, 9, 0xcba886e340c93ebe),
    (2560, 1280, 4, 0xb5b28e2abaa55f6f),
    (256, 768, 6, 0x2a71c939680b5c54),
    (256, 1280, 7, 0x533bfdde0868547d),
    (1024, 768, 6, 0xcaea34a4da4a825e),
    (1024, 1280, 4, 0x2b08384b9c36a3bd),
    (2048, 1024, 3, 0x90335b969a075bc3),
    (1024, 1024, 4, 0xb5b58bb10c81323c),
    (6144, 1024, 1, 0x1dd0a0e5e52cd7dc),
    (1024, 3072, 2, 0x15dd60dd0288e118),
    (16384, 1024, 1, 0xb055a6b7e0593484),
    (64, 256, 7, 0xa5696a168fc624b2),
    (64, 32, 13, 0x055c4f15c7ea0736),
    (4, 32, 4, 0x0bc4bc7ab921c560),
    (20, 96, 6, 0xf7632dfdaa9d8e0f),
    (256, 640, 5, 0xdcd41ad7a3a00a30),
];

/// Small enough for builds that aren't optimised.
fn quick(n: usize, k: usize) -> bool {
    n * k <= if cfg!(miri) { 2000 } else { 170_000 }
}

/// Every shape there is in the models, and some odd ones: right, and with the bits of the C engine.
#[test]
fn products_are_those_of_the_c_engine() {
    let mut team = Team::new(if cfg!(miri) { 3 } else { 8 }, SCRATCH, 60).unwrap();
    let mut slabs = slabs();
    for (n, k, p, right) in C_ENGINE {
        if cfg!(debug_assertions) && !quick(n, k) {
            continue;
        }
        let mut c = Case::new(n, k, p, 0, &mut team);
        for kernel in kernels() {
            let mut y = Buffer::new(p * n * FR, Pages::Huge).unwrap();
            y.fill(NOTHING);
            c.multiply(&mut team, &mut slabs, kernel, &mut y, 0);
            let e = error(&c, &y);
            assert!(e < 1e-5, "{n} from {k}, {p} panels, {}: off by {e:e}", kernel.name());
            assert_eq!(hash(&y), right, "{n} from {k}, {p} panels, {}: other bits than C", kernel.name());
        }
    }
}

/// The same bits whoever does the work, and nothing written between the panels.
#[test]
fn threads_and_gaps_change_nothing() {
    let kernel = Kernel::choose(KernelChoice::Auto).unwrap();
    let mut slabs = slabs();
    for (n, k, p, right) in C_ENGINE {
        if cfg!(debug_assertions) && !quick(n, k) || n * k * p > 40_000_000 {
            continue;
        }
        for threads in if cfg!(miri) { vec![2] } else { vec![1, 2, 3, 7, 10, 20] } {
            let mut team = Team::new(threads, SCRATCH, 60).unwrap();
            let mut c = Case::new(n, k, p, 48, &mut team);
            let step = n * FR + 72;
            let mut y = Buffer::new(p * step, Pages::Huge).unwrap();
            y.fill(NOTHING);
            c.multiply(&mut team, &mut slabs, kernel, &mut y, 72);
            let mut close = vec![];
            for panel in y.chunks_exact(step) {
                close.extend_from_slice(&panel[..n * FR]);
                assert!(panel[n * FR..].iter().all(|&y| y == NOTHING), "{n} from {k}: written between the panels");
            }
            assert_eq!(hash(&close), right, "{n} from {k}, {threads} threads");
        }
    }
}

/// With fewer lanes in the last panel: the same in those that are in use.
#[test]
fn few_lanes() {
    let (n, k) = if cfg!(miri) { (8, 32) } else { (64, 256) };
    let mut team = Team::new(3, SCRATCH, 10).unwrap();
    let mut c = Case::new(n, k, 3, 0, &mut team);
    let mut go = |lanes: usize, kernel: Kernel| {
        let mut y = Buffer::<f32>::new(3 * n * FR, Pages::Small).unwrap();
        let (x, to) = (c.x.share(), y.share());
        let a = Weights::new(n, k, &c.pack[1..]);
        let x = Panels { buffer: x, from: 0, step: k * FR };
        let to = Panels { buffer: to, from: 0, step: n * FR };
        // SAFETY: nothing else is in this program.
        team.run(&|w| unsafe { few(w, kernel, &a, x, to, lanes) }).unwrap();
        y.to_vec()
    };
    let all = go(72, Kernel::choose(KernelChoice::Plain).unwrap());
    for kernel in kernels() {
        for lanes in if cfg!(miri) { vec![1, 33] } else { (1..=72).collect() } {
            let some = go(lanes, kernel);
            for f in 0..lanes {
                for o in 0..n {
                    let at = (f / FR * n + o) * FR + f % FR;
                    assert_eq!(some[at].to_bits(), all[at].to_bits(), "{lanes} lanes, {}", kernel.name());
                }
            }
        }
    }
}

/// What was packed comes out again, row by row.
#[test]
fn rows_come_back() {
    let mut team = Team::new(2, SCRATCH, 10).unwrap();
    for (n, k) in [(4, 32), (20, 96), (64, 256), (256, 640)] {
        if cfg!(miri) && n > 20 {
            continue; // minutes
        }
        let c = Case::new(n, k, 1, 0, &mut team);
        let mut row = vec![0.0; k];
        for o in 0..n {
            Weights::new(n, k, &c.pack[1..]).row(o, &mut row);
            assert!(row.iter().zip(&c.w[o * k..]).all(|(a, &b)| a.to_bits() == crate::weights::float(b).to_bits()), "row {o} of {n} x {k}");
        }
    }
}

#[test]
fn sizes_that_do_not_fit() {
    assert!(fits(16384, 1024) && fits(4, 32) && fits(7680, 1280) && fits(768, 4096));
    for (n, k) in [(0, 32), (4, 0), (6, 32), (4, 48), (4, 8192), (usize::MAX - 3, 32), (32768, 4096)] {
        assert!(!fits(n, k), "{n} from {k}");
    }
    assert!(std::panic::catch_unwind(|| Weights::new(4, 32, &[0; 127]).outputs).is_err());
}

/// GMAC/s for every shape, 80 panels, one thread per core. By hand, on the target: `cargo test --release -- --ignored speed_products`,
/// with `CLING_KERNEL` for another kernel and `CLING_SHAPE=256x1280` for just one shape, longer.
#[test]
#[ignore = "measures speed"]
fn speed_products() {
    let choice = std::env::var("CLING_KERNEL").map_or(KernelChoice::Auto, |k| k.parse().unwrap());
    let kernel = Kernel::choose(choice).unwrap();
    let mut team = Team::new(crate::team::cores(), SCRATCH, 60).unwrap();
    let mut slabs = slabs();
    let only = std::env::var("CLING_SHAPE").ok();
    say(format!("{} threads, {}", team.threads(), kernel.name()));
    for (n, k) in [
        (7680, 1280),
        (1280, 3840),
        (3840, 1280),
        (1280, 1280),
        (2560, 1280),
        (4608, 768),
        (768, 2304),
        (2304, 768),
        (768, 768),
        (1536, 768),
        (1280, 4096),
        (768, 4096),
        (1024, 1280),
        (2048, 1024),
        (6144, 1024),
        (256, 1280),
        (256, 640),
        (64, 256),
    ] {
        let p = 80;
        if only.as_ref().is_some_and(|o| *o != format!("{n}x{k}")) {
            continue;
        }
        let mut c = Case::new(n, k, p, 0, &mut team);
        let mut y = Buffer::new(p * n * FR, Pages::Huge).unwrap();
        let (mut best, mut sum, mut times) = (f64::MAX, 0.0, 0);
        while sum < if only.is_some() { 4.0 } else { 0.4 } || times < 3 {
            let t = Instant::now();
            c.multiply(&mut team, &mut slabs, kernel, &mut y, 0);
            let t = t.elapsed().as_secs_f64();
            (best, sum, times) = (best.min(t), sum + t, times + 1);
        }
        let work = (n * k * p * FR) as f64 / 1e9;
        say(format!("{n:4} <- {k:4}  {:6.1} GMAC/s best, {:6.1} mean", work / best, work * times as f64 / sum));
    }
}
