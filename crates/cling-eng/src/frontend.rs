//! From sound to what the encoder sees: cutting up, a trace of noise, and a spectrogram of 128 bands. See `context/frontend.md`.
#![forbid(unsafe_code)]
#![allow(dead_code)] // until the engine is there

use std::f64::consts::PI;
use std::ops::Range;

use crate::config::BANDS;
use crate::kernel::Kernel;
use crate::maths::F8;

/// Samples per second.
pub const RATE: usize = 16_000;
/// Samples from one row of the spectrogram to the next.
const HOP: usize = 160;
/// Sound is cut into chunks of at most this many samples, somewhere in the last `BACK` of them, where it is quietest for `QUIET`.
const LONG: usize = 35 * RATE;
const BACK: usize = 5 * RATE;
const QUIET: usize = 1_600;
/// The most rows and frames that a chunk can have.
pub const MOST_MELS: usize = LONG / HOP;
pub const MOST_FRAMES: usize = frames(MOST_MELS);

/// Where to cut. The chunks follow each other without a gap.
pub fn cut(sound: &[f32]) -> Vec<Range<usize>> {
    let mut chunks = vec![];
    let mut at = 0;
    while at + LONG < sound.len() {
        let from = at + LONG - BACK;
        let loud = |k: usize| sound[from + k * QUIET..][..QUIET].iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
        let mut best = (0, loud(0));
        for k in 1..(BACK - 1) / QUIET {
            let l = loud(k);
            if l < best.1 {
                best = (k, l);
            }
        }
        let to = from + best.0 * QUIET;
        chunks.push(at..to);
        at = to;
    }
    chunks.push(at..sound.len());
    chunks
}

/// Rows of the spectrogram for so many samples. With fewer than 2 there is nothing to hear.
pub const fn mels(samples: usize) -> usize {
    samples / HOP
}
/// The encoder's frames for so many rows: halved three times.
pub const fn frames(mels: usize) -> usize {
    mels.div_ceil(2).div_ceil(2).div_ceil(2)
}
/// The most tokens for any chunk.
pub const MOST_TOKENS: usize = 512;
/// The most tokens that the decoder may write for each chunk of a recording of so many samples.
pub fn most_tokens(samples: usize) -> usize {
    (30 + samples / (RATE / 8)).min(MOST_TOKENS)
}

/// PyTorch's random numbers: the Mersenne Twister, MT19937.
struct Twister {
    state: [u32; 624],
    at: usize,
}

impl Twister {
    fn new(seed: u32) -> Twister {
        let mut state = [seed; 624];
        for i in 1..624 {
            state[i] = 1812433253u32.wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Twister { state, at: 624 }
    }
    fn draw(&mut self) -> u32 {
        let s = &mut self.state;
        if self.at == 624 {
            for i in 0..624 {
                let y = (s[i] & 0x8000_0000) | (s[(i + 1) % 624] & 0x7fff_ffff);
                s[i] = s[(i + 397) % 624] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.at = 0;
        }
        let mut y = s[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }
    /// From 0 up to 1.
    fn uniform(&mut self) -> f32 {
        (self.draw() & 0xff_ffff) as f32 * (1.0 / (1 << 24) as f32)
    }
}

/// `torch.randn(n)` with `n` as the seed too, for `n` of at least 16.
fn noise(n: usize) -> Vec<f32> {
    let mut g = Twister::new(n as u32);
    let mut x: Vec<f32> = (0..n).map(|_| g.uniform()).collect();
    for i in (0..n).step_by(16) {
        let mut at = i;
        if i + 16 > n {
            // the last 16, drawn anew, over a part of the block before
            at = n - 16;
            x[at..].fill_with(|| g.uniform());
        }
        let (a, b) = x[at..at + 16].split_at_mut(8);
        for (a, b) in a.iter_mut().zip(b) {
            let r = (-2.0 * (1.0 - *a).ln()).sqrt();
            let t = (2.0 * PI) as f32 * *b;
            (*a, *b) = (r * t.cos(), r * t.sin());
        }
    }
    x
}

const N: usize = 512;
const WINDOW: usize = 400;

/// The tables for spectrograms.
pub struct Frontend {
    window: [f32; WINDOW],
    cos: [f32; N / 2],
    sin: [f32; N / 2],
    /// Where each sample goes before the transform: its number with the bits in reverse.
    reverse: [usize; N],
    /// For each band, its first bin and its weights.
    bands: Vec<(usize, Vec<f32>)>,
}

/// Slaney's scale: even steps up to 1,000 Hz, then even factors.
fn hertz(mel: f64) -> f64 {
    if mel < 15.0 {
        mel * 200.0 / 3.0
    } else {
        1000.0 * ((mel - 15.0) * 6.4f64.ln() / 27.0).exp()
    }
}

impl Frontend {
    pub fn new() -> Frontend {
        let top = 15.0 + 27.0 * 8.0f64.ln() / 6.4f64.ln();
        let point = |i: usize| hertz(top * i as f64 / (BANDS + 1) as f64);
        let band = |b: usize| {
            let (l, m, r) = (point(b), point(b + 1), point(b + 2));
            let weight = |k: usize| {
                let f = k as f64 * RATE as f64 / N as f64;
                ((f - l) / (m - l)).min((r - f) / (r - m))
            };
            let first = (0..=N / 2).find(|&k| weight(k) > 0.0).unwrap_or(0);
            let weights = (first..=N / 2).map(weight).take_while(|&w| w > 0.0).map(|w| (w * 2.0 / (r - l)) as f32).collect();
            (first, weights)
        };
        let angle = |i: usize| 2.0 * PI * i as f64 / N as f64;
        Frontend {
            window: std::array::from_fn(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / 399.0).cos()) as f32),
            cos: std::array::from_fn(|i| angle(i).cos() as f32),
            sin: std::array::from_fn(|i| -angle(i).sin() as f32),
            reverse: std::array::from_fn(|i| i.reverse_bits() >> (usize::BITS - N.ilog2())),
            bands: (0..BANDS).map(band).collect(),
        }
    }

    /// The transform of 8 signals side by side, which are in the order of `reverse`.
    #[inline(always)]
    fn transform(&self, re: &mut [F8; N], im: &mut [F8; N]) {
        let mut h = 1;
        while h < N {
            for j in 0..h {
                let (co, si) = (F8::all(self.cos[j * (N / 2 / h)]), F8::all(self.sin[j * (N / 2 / h)]));
                for a in (j..N).step_by(2 * h) {
                    let b = a + h;
                    let (r, i) = (re[b] * co - im[b] * si, re[b] * si + im[b] * co);
                    (re[b], im[b]) = (re[a] - r, im[a] - i);
                    (re[a], im[a]) = (re[a] + r, im[a] + i);
                }
            }
            h *= 2;
        }
    }

    /// Into `to`, `[row][band]` with `mels(sound.len())` rows, of which there are at least 2.
    pub fn spectrogram(&self, kernel: Kernel, sound: &[f32], to: &mut [f32]) {
        let (n, rows) = (sound.len(), mels(sound.len()));
        assert!(rows >= 2 && to.len() == rows * BANDS);
        let mut x = noise(n);
        for (x, s) in x.iter_mut().zip(sound) {
            *x = s + 1e-5 * *x;
        }
        for i in (1..n).rev() {
            x[i] -= 0.97 * x[i - 1];
        }
        let mut sum = [0f64; BANDS];
        let mut bands = [F8::all(0.0); BANDS];
        for (part, to) in to.chunks_mut(8 * BANDS).enumerate() {
            kernel.run(
                #[inline(always)]
                || self.eight(&x, part * 8, &mut bands),
            );
            for (t, row) in to.as_chunks_mut::<BANDS>().0.iter_mut().enumerate() {
                for b in 0..BANDS {
                    row[b] = bands[b].0[t].ln();
                    sum[b] += row[b] as f64;
                }
            }
        }
        for b in 0..BANDS {
            let mean = (sum[b] / rows as f64) as f32;
            let of_band = || (0..rows).map(|t| t * BANDS + b);
            let squares: f64 = of_band().map(|i| ((to[i] - mean) as f64).powi(2)).sum();
            let f = 1.0 / ((squares / (rows - 1) as f64).sqrt() as f32 + 1e-5);
            for i in of_band() {
                to[i] = (to[i] - mean) * f;
            }
        }
    }

    /// The power in each band for 8 rows, from row `t` on.
    #[inline(always)]
    fn eight(&self, x: &[f32], t: usize, to: &mut [F8; BANDS]) {
        let (mut re, mut im) = ([F8::all(0.0); N], [F8::all(0.0); N]);
        for j in 0..WINDOW {
            // row t is around sample t * HOP
            let v = F8(std::array::from_fn(
                #[inline(always)]
                |l| ((t + l) * HOP + j).checked_sub(WINDOW / 2).and_then(|i| x.get(i)).copied().unwrap_or(0.0),
            ));
            re[self.reverse[j + (N - WINDOW) / 2]] = v * F8::all(self.window[j]);
        }
        self.transform(&mut re, &mut im);
        for k in 0..=N / 2 {
            re[k] = re[k] * re[k] + im[k] * im[k];
        }
        for (to, (first, weights)) in to.iter_mut().zip(&self.bands) {
            let mut p = F8::all(0.0);
            for (w, r) in weights.iter().zip(&re[*first..]) {
                p = p + *r * F8::all(*w);
            }
            *to = p + F8::all(1.0 / (1 << 24) as f32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::KernelChoice;
    use crate::private::{cases, say, setting};
    use crate::weights::WeightFile;

    /// Something like sound, never the same twice.
    fn sound(n: usize) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * 0.05).sin() * 0.3 + (i as f32 * 0.31).sin() * (i as f32 * 1e-4).sin() * 0.2).collect()
    }

    #[test]
    fn the_twister_draws_the_known_numbers() {
        let mut g = Twister::new(5489);
        assert_eq!([g.draw(), g.draw(), g.draw()], [3499211612, 581869302, 3890346734]);
        let last = (3..10_000).map(|_| g.draw()).last();
        assert_eq!(last, Some(4123659995), "the ten thousandth, as the C++ standard gives it");
    }

    #[test]
    fn cuts() {
        for n in [0, 1, 319, LONG - 1, LONG] {
            assert!(cut(&vec![0.5; n]).iter().eq([&(0..n)]));
        }
        // the first of equally quiet windows
        assert_eq!(cut(&vec![0.5; LONG + 1]), [0..LONG - BACK, LONG - BACK..LONG + 1]);
        let mut x = vec![0.5; 3 * LONG];
        x[LONG - BACK + 7 * QUIET..][..QUIET].fill(0.1);
        x[LONG - BACK + 9 * QUIET..][..QUIET].fill(0.1);
        // the window that would end with the 35 seconds isn't looked at
        x[LONG - QUIET..][..QUIET].fill(0.0);
        let c = cut(&x);
        assert_eq!(c[0], 0..LONG - BACK + 7 * QUIET);
        assert!(c.windows(2).all(|c| c[0].end == c[1].start) && c.last().unwrap().end == x.len());
        assert!(c.iter().all(|c| c.len() <= LONG && !c.is_empty()));
    }

    #[test]
    fn lengths() {
        assert_eq!([319, 320, 479, 480].map(mels), [1, 2, 2, 3]);
        assert_eq!([1, 2, 8, 9, 3500].map(frames), [1, 1, 1, 2, 438]);
        assert_eq!((MOST_MELS, MOST_FRAMES), (3500, 438));
        assert_eq!([0, 1999, 2000, RATE, 10_000_000].map(most_tokens), [30, 30, 31, 38, 512]);
    }

    #[test]
    fn the_transform_against_a_slow_one() {
        let f = Frontend::new();
        let x = sound(8 * N);
        let (mut re, mut im) = ([F8::all(0.0); N], [F8::all(0.0); N]);
        for i in 0..N {
            re[f.reverse[i]] = F8(std::array::from_fn(|l| x[l * N + i]));
        }
        f.transform(&mut re, &mut im);
        for l in [0, 3, 7] {
            for k in (0..N).step_by(5) {
                let angle = |i: usize| -2.0 * PI * (i * k % N) as f64 / N as f64;
                let part = |g: fn(f64) -> f64| (0..N).map(|i| x[l * N + i] as f64 * g(angle(i))).sum::<f64>();
                let off = (re[k].0[l] as f64 - part(f64::cos)).abs().max((im[k].0[l] as f64 - part(f64::sin)).abs());
                assert!(off < 1e-4, "signal {l}, bin {k}: off by {off:e}");
            }
        }
    }

    /// Whatever goes in, there are only finite numbers, each band with mean 0 and deviation 1; and every kernel gives the same.
    #[test]
    fn odd_sounds() {
        let f = Frontend::new();
        let silence = |n| vec![0.0; n];
        let square = |n| (0..n).map(|i| if i / 40 % 2 == 0 { 1.0 } else { -1.0 }).collect();
        for x in [silence(320), silence(5000), sound(320), sound(321), sound(335), sound(1281), sound(20_000), square(9999)] {
            let rows = mels(x.len());
            // In silence a band varies by some 3e-5 around -16.6, where an f32 has steps of 2e-6. So the mean is rounded visibly, and the
            // 1e-5 that is added to the deviation counts; and of two rows both can be the same.
            let (off, least) = if x.iter().all(|&x| x == 0.0) { (0.2, -1.0) } else { (1e-3, 0.99) };
            let mut first: Option<Vec<f32>> = None;
            for k in [KernelChoice::Plain, KernelChoice::PlainAvx, KernelChoice::Asm] {
                let Ok(kernel) = Kernel::choose(k) else { continue };
                let mut y = vec![f32::NAN; rows * BANDS];
                f.spectrogram(kernel, &x, &mut y);
                assert!(y.iter().all(|y| y.is_finite()));
                for b in 0..BANDS {
                    let band = || y[b..].iter().step_by(BANDS).map(|&y| y as f64);
                    let mean = band().sum::<f64>() / rows as f64;
                    let deviation = (band().map(|y| (y - mean).powi(2)).sum::<f64>() / (rows - 1) as f64).sqrt();
                    assert!(mean.abs() < off && deviation > least && deviation < 1.01, "{} samples, band {b}: {mean} {deviation}", x.len());
                }
                let first = first.get_or_insert_with(|| y.clone());
                assert!(first.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()), "{} differs", kernel.name());
            }
        }
    }

    /// The published model has the window and the bands in its file.
    #[test]
    #[ignore = "needs models"]
    fn private_tables_are_the_published_ones() {
        for name in ["published_small", "published_large"] {
            let folder = match setting("models", name) {
                Ok(f) => f,
                Err(why) => {
                    say(format!("{name} skipped: {why}"));
                    continue;
                }
            };
            let file = WeightFile::open(&folder.join("model.safetensors")).unwrap();
            let get = |n: &str| file.get(n, &file.entry_shape(n)).unwrap().floats().unwrap();
            let (window, bands) = (get("preprocessor.featurizer.window"), get("preprocessor.featurizer.fb"));
            let f = Frontend::new();
            assert_eq!((window.len(), bands.len()), (WINDOW, BANDS * (N / 2 + 1)));
            // in the file they are bf16: 8 bits, so a half of 1 / 128 off at most
            let close = |a: f32, b: f32| (a - b).abs() <= b.abs() / 250.0 + 1e-6;
            assert!(window.iter().zip(&f.window).all(|(&a, &b)| close(a, b)), "the window");
            for (b, row) in bands.as_chunks::<{ N / 2 + 1 }>().0.iter().enumerate() {
                let (first, weights) = &f.bands[b];
                let ours = |k: usize| k.checked_sub(*first).and_then(|k| weights.get(k)).copied().unwrap_or(0.0);
                assert!(row.iter().enumerate().all(|(k, &a)| close(a, ours(k))), "band {b}");
            }
            say(format!("{name}: window and bands are the same"));
        }
    }

    #[test]
    #[ignore = "needs private.toml"]
    fn private_spectrograms_equal_the_c_engine() {
        let f = Frontend::new();
        let kernel = Kernel::choose(KernelChoice::Auto).unwrap();
        for model in ["tuned_small", "tuned_large"] {
            let cases = match cases(model) {
                Ok(cases) => cases,
                Err(why) => {
                    say(format!("{model} skipped: {why}"));
                    continue;
                }
            };
            let (mut chunks, mut other, mut worst) = (0, 0, 0f32);
            for case in &cases {
                let sound = case.sound();
                let ours = cut(&sound);
                assert!(ours.iter().map(|c| (c.start, c.end)).eq(case.chunks()), "case {}: other cuts", case.number);
                for (i, c) in ours.into_iter().enumerate() {
                    let right = case.stage("mel", i);
                    let mut y = vec![0.0; mels(c.len()) * BANDS];
                    f.spectrogram(kernel, &sound[c], &mut y);
                    assert_eq!(y.len(), right.len());
                    chunks += 1;
                    for (a, b) in y.iter().zip(&right) {
                        other += (a.to_bits() != b.to_bits()) as usize;
                        worst = worst.max((a - b).abs());
                    }
                }
            }
            say(format!("{model}: {} cases, {chunks} chunks, {other} numbers differ, by {worst:e} at most", cases.len()));
            assert_eq!(other, 0);
        }
    }
}
