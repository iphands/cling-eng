use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

use super::*;
use crate::batch::Queue;
use crate::frontend::{mels, Frontend};
use crate::kernel::KernelChoice;
use crate::made_up::{Folder, MadeUp};
use crate::private::{cases, say, setting};

type Stages = BTreeMap<(String, usize), Vec<f32>>;

struct Setup {
    model: Model,
    team: Team,
    encoder: Encoder,
    heard: Heard,
}

fn team(c: &Config, threads: usize) -> Team {
    Team::new(threads, scratch(c), steps(c)).unwrap()
}

impl Setup {
    fn new(folder: &std::path::Path, threads: usize, panels: usize) -> Setup {
        let mut first = Team::new(threads, 1, 10).unwrap();
        let model = Model::open(folder, &mut first).unwrap_or_else(|e| panic!("{e}"));
        let c = &model.config;
        Setup { team: team(c, threads), encoder: Encoder::new(c, panels).unwrap(), heard: Heard::new(c, panels).unwrap(), model }
    }

    /// All stages, and what is kept, under the names in the golden data.
    fn run(&mut self, kernel: Kernel, mels: &[&[f32]]) -> Stages {
        let all = Mutex::new(Stages::new());
        let peek = |name: &str, i: usize, x: &[f32]| {
            all.lock().unwrap().insert((name.to_string(), i), x.to_vec());
        };
        self.encoder.run((&self.model, kernel), &mut self.team, mels, &mut self.heard, Some(&peek)).unwrap();
        let mut all = all.into_inner().unwrap();
        for i in 0..mels.len() {
            all.insert(("letters".into(), i), self.heard.letters(i).to_vec());
            all.insert(("mid".into(), i), self.heard.boundary(i).to_vec());
            all.insert(("kv".into(), i), self.kv(i));
        }
        all
    }

    /// As in the C engine: all numbers of 16 bits, two in the place of each `f32`, and then all scales.
    fn kv(&self, chunk: usize) -> Vec<f32> {
        let d = &self.model.config.decoder;
        let (mut keys, mut scales) = (vec![], vec![]);
        for part in 0..d.layers * 2 * d.heads {
            let (k, s) = self.heard.keys(chunk, part / (2 * d.heads), part / d.heads % 2 == 1, part % d.heads);
            keys.extend(k.as_chunks::<2>().0.iter().map(|k| f32::from_bits(k[0] as u16 as u32 | (k[1] as u16 as u32) << 16)));
            scales.extend_from_slice(s);
        }
        keys.extend(scales);
        keys
    }
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

/// Something like a spectrogram: `rows` of numbers around 0.
fn made_up(rows: usize, seed: u32) -> Vec<f32> {
    let mut r = seed;
    let mut next = || {
        r = r.wrapping_mul(1664525).wrapping_add(1013904223);
        (r >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    (0..rows * BANDS).map(|_| next() + next()).collect()
}

/// The same bits with every kernel and any number of threads. In debug builds this also shows that no two pieces of a step touch the same
/// numbers.
#[test]
fn kernels_and_threads_change_nothing() {
    let folder = Folder::new();
    MadeUp::new(256, 8).write(&folder, "");
    // 4 + 1 panels or more, so that Strassen and the plain product are both used; borders at 25, 26, 36 and 74 frames
    let sizes = [200, 8, 80, 300, 2, 9, 100, 190];
    let mels: Vec<_> = sizes.iter().map(|&n| made_up(n, n as u32)).collect();
    let mels: Vec<&[f32]> = mels.iter().map(|m| &m[..]).collect();
    let mut first: Option<Stages> = None;
    for (threads, choice) in [
        (1, KernelChoice::Plain),
        (3, KernelChoice::PlainAvx),
        (3, KernelChoice::Asm),
        (2, KernelChoice::Auto),
        (7, KernelChoice::Auto),
        (10, KernelChoice::Auto),
    ] {
        let Ok(kernel) = Kernel::choose(choice) else { continue };
        let mut s = Setup::new(folder.path(), threads, 8);
        // twice, since the second time everything has something left in it from the first
        for time in [1, 2] {
            let got = s.run(kernel, &mels);
            assert_eq!(got.len(), mels.len() * 11);
            assert!(got.iter().all(|((name, _), x)| name == "kv" || x.iter().all(|x| x.is_finite())));
            let first = first.get_or_insert_with(|| got.clone());
            for (name, x) in &got {
                assert!(same(x, &first[name]), "{name:?} differs with {threads} threads, {}, time {time}", kernel.name());
            }
        }
    }
}

/// What a chunk gives doesn't depend on what else is in the batch, but for the last digits.
#[test]
fn neighbours_do_not_matter() {
    let folder = Folder::new();
    MadeUp::new(256, 8).write(&folder, "");
    let mut s = Setup::new(folder.path(), 4, 8);
    let kernel = Kernel::choose(KernelChoice::Auto).unwrap();
    let mels: Vec<_> = [150, 2, 77, 200, 40].iter().map(|&n| made_up(n, n as u32)).collect();
    let mels: Vec<&[f32]> = mels.iter().map(|m| &m[..]).collect();
    let together = s.run(kernel, &mels);
    for (i, mel) in mels.iter().enumerate() {
        for ((name, _), x) in s.run(kernel, &[mel]) {
            if name == "kv" {
                continue;
            }
            let y = &together[&(name.clone(), i)];
            let size = (x.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
            let off = x.iter().zip(y).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0.0, f64::max);
            assert!(x.len() == y.len() && off < 2e-4 * size, "{name} of chunk {i}: off by {off:e}, numbers of {size:e}");
        }
    }
}

#[test]
fn shortened_keys() {
    let x: Vec<f32> = (0..64).map(|i| ((i * 37 % 64) as f32 - 32.0) * 0.77).collect();
    let mut y = [0; 64];
    let scale = shorten(&x, &mut y);
    assert_eq!(y.iter().map(|y| y.unsigned_abs()).max(), Some(32767));
    assert!(x.iter().zip(y).all(|(x, y)| (x - y as f32 * scale).abs() <= scale * 0.51));
    let scale = shorten(&[0.0; 64], &mut y);
    assert!(y == [0; 64] && scale > 0.0);
}

/// Every stage of every chunk, alone and with the others of its recording, against the C engine.
#[test]
#[ignore = "needs private.toml and models"]
fn private_stages_equal_the_c_engine() {
    if cfg!(debug_assertions) {
        return say("skipped: only with --release, the checks on `Shared` take too much memory for this");
    }
    let kernel = Kernel::choose(KernelChoice::Auto).unwrap();
    let f = Frontend::new();
    for name in ["tuned_small", "tuned_large"] {
        let (cases, folder) = match cases(name).and_then(|c| Ok((c, setting("models", name)?))) {
            Ok(found) => found,
            Err(why) => {
                say(format!("{name} skipped: {why}"));
                continue;
            }
        };
        let mut s = Setup::new(&folder, crate::team::cores(), MOST_PANELS);
        let (mut stages, mut worst, mut wrong) = (0, 0f64, BTreeMap::<String, (usize, f64)>::new());
        let mut check = |stage: &str, ours: &[f32], right: &[f32], how: &str| {
            assert_eq!(ours.len(), right.len(), "{stage}");
            stages += 1;
            if !same(ours, right) {
                let off = ours.iter().zip(right).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0.0, f64::max);
                let size = right.iter().map(|x| x.abs() as f64).fold(1e-30, f64::max);
                let w = wrong.entry(format!("{stage}, {how}")).or_default();
                *w = (w.0 + 1, w.1.max(off / size));
                worst = worst.max(off / size);
            }
        };
        let start = Instant::now();
        for case in &cases {
            let sound = case.sound();
            let mels: Vec<Vec<f32>> = case
                .chunks()
                .iter()
                .map(|&(a, b)| {
                    let mut y = vec![0.0; mels(b - a) * BANDS];
                    f.spectrogram(kernel, &sound[a..b], &mut y);
                    y
                })
                .collect();
            let names = ["sub", "ff1", "att", "conv", "layer0", "layer8", "last", "enc", "bridge", "mid", "kv"];
            for (i, mel) in mels.iter().enumerate() {
                let got = s.run(kernel, &[mel]);
                names.iter().for_each(|&n| check(n, &got[&(n.to_string(), 0)], &case.stage(n, i), "alone"));
                assert!(same(&got[&("letters".into(), 0)], &got[&("layer8".into(), 0)]));
            }
            let mut queue = Queue::new(mels.iter().map(|m| frames(m.len() / BANDS)));
            while !queue.is_empty() {
                let batch = queue.next(MOST_PANELS);
                let got = s.run(kernel, &batch.iter().map(|&i| &mels[i][..]).collect::<Vec<_>>());
                for (at, &i) in batch.iter().enumerate() {
                    names.iter().for_each(|&n| check(n, &got[&(n.to_string(), at)], &case.stage_whole(n, i), "together"));
                }
            }
        }
        say(format!(
            "{name}: {} cases, {stages} stages in {:.1} s, {} differ, by {worst:.1e} at most",
            cases.len(),
            start.elapsed().as_secs_f32(),
            { wrong.values().map(|w| w.0).sum::<usize>() }
        ));
        for (stage, (n, off)) in &wrong {
            say(format!("    {stage}: {n} differ, by {off:.1e} of the largest"));
        }
        assert!(wrong.is_empty());
    }
}
