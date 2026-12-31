use std::path::Path;

use super::*;
use crate::batch::Queue;
use crate::config::BANDS;
use crate::encoder::{self, Encoder, MOST_PANELS};
use crate::frontend::{frames, mels, Frontend};
use crate::kernel::KernelChoice;
use crate::made_up::{Folder, MadeUp};
use crate::private::{cases, say, setting};

struct Setup {
    model: Model,
    team: Team,
    encoder: Encoder,
    decoder: Decoder,
    kernel: Kernel,
}

impl Setup {
    fn new(folder: &Path, threads: usize, panels: usize, kernel: KernelChoice) -> Setup {
        let mut first = Team::new(threads, 1, 10).unwrap();
        let model = Model::open(folder, &mut first).unwrap_or_else(|e| panic!("{e}"));
        let c = &model.config;
        let team = Team::new(threads, encoder::scratch(c).max(scratch(c)), encoder::steps(c).max(steps(c))).unwrap();
        Setup {
            team,
            encoder: Encoder::new(c, panels).unwrap(),
            decoder: Decoder::new(c).unwrap(),
            kernel: Kernel::choose(kernel).unwrap(),
            model,
        }
    }

    /// Batches of the spectrograms, and all chunks, the longest first.
    fn hear(&mut self, mels: &[Vec<f32>], most: usize, panels: usize) -> (Vec<Heard>, VecDeque<Job>) {
        let frames: Vec<usize> = mels.iter().map(|m| frames(m.len() / BANDS)).collect();
        let mut queue = Queue::new(frames.iter().copied());
        let (mut heard, mut jobs) = (vec![], vec![]);
        while !queue.is_empty() {
            let batch = queue.next(panels);
            let mut h = Heard::new(&self.model.config, panels).unwrap();
            let mels: Vec<&[f32]> = batch.iter().map(|&i| &mels[i][..]).collect();
            self.encoder.run((&self.model, self.kernel), &mut self.team, &mels, &mut h, None).unwrap();
            jobs.extend(batch.iter().enumerate().map(|(chunk, &id)| Job { id, store: heard.len(), chunk, most }));
            heard.push(h);
        }
        jobs.sort_by_key(|j| (std::cmp::Reverse(frames[j.id]), j.id));
        (heard, jobs.into())
    }

    fn write(&mut self, heard: &[Heard], jobs: VecDeque<Job>, more: bool, to: &mut [Written]) {
        self.decoder.run((&self.model, self.kernel), &mut self.team, heard, jobs, more, |j, w| to[j.id] = w).unwrap();
    }
}

fn made_up(rows: usize, seed: u32) -> Vec<f32> {
    let mut r = seed;
    let mut next = || {
        r = r.wrapping_mul(1664525).wrapping_add(1013904223);
        (r >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    (0..rows * BANDS).map(|_| next() + next()).collect()
}

/// 120 chunks, so that slots are filled again: the same text for each, whoever it shares the steps with, with every kernel, any number of
/// threads, and in several calls that leave stragglers for each other.
#[test]
fn company_changes_nothing() {
    let folder = Folder::new();
    MadeUp::new(256, 8).write(&folder, "");
    let mels: Vec<_> = (0..120).map(|i| made_up(8 + i * 7 % 60, i as u32)).collect();
    let mut alone = vec![Written::default(); mels.len()];
    let mut s = Setup::new(folder.path(), 3, 40, KernelChoice::Auto);
    let (heard, jobs) = s.hear(&mels, 40, 40);
    for j in jobs {
        s.write(&heard, [j].into(), false, &mut alone);
    }
    assert!(alone.iter().all(|w| !w.tokens.is_empty() || w.ended));
    assert!(alone
        .iter()
        .all(|w| w.tokens.len() == w.chances.len() && w.tokens.len() <= 40 && w.chances.iter().all(|c| *c > 0.0 && *c <= 1.0)));
    let check = |got: &[Written], how: &str| {
        for (i, (a, b)) in alone.iter().zip(got).enumerate() {
            assert_eq!((&a.tokens, a.ended), (&b.tokens, b.ended), "chunk {i}, {how}");
            assert!(a.chances.iter().zip(&b.chances).all(|(a, b)| (a - b).abs() < 1e-4), "chunk {i}, {how}");
        }
    };
    for (threads, choice) in [(1, KernelChoice::Plain), (3, KernelChoice::PlainAvx), (7, KernelChoice::Asm)] {
        if Kernel::choose(choice).is_err() {
            continue;
        }
        let mut s = Setup::new(folder.path(), threads, 40, choice);
        let (heard, jobs) = s.hear(&mels, 40, 40);
        let mut got = vec![Written::default(); mels.len()];
        s.write(&heard, jobs.clone(), false, &mut got);
        check(&got, "all at once");
        let mut got = vec![Written::default(); mels.len()];
        let jobs = Vec::from(jobs);
        for (n, part) in jobs.chunks(50).enumerate() {
            s.write(&heard, part.to_vec().into(), n < 2, &mut got);
        }
        check(&got, "in three calls");
    }
}

#[test]
fn it_stops_at_the_most_tokens() {
    let folder = Folder::new();
    MadeUp::new(256, 8).write(&folder, "");
    let mut s = Setup::new(folder.path(), 2, 20, KernelChoice::Auto);
    let mels: Vec<_> = (0..5).map(|i| made_up(30, i)).collect();
    let (heard, jobs) = s.hear(&mels, 1, 20);
    let mut got = vec![Written::default(); 5];
    s.write(&heard, jobs.clone(), false, &mut got);
    assert!(got.iter().all(|w| w.tokens.len() == !w.ended as usize));
    // far too many are cut down to what there is room for
    let jobs = jobs.into_iter().map(|j| Job { most: usize::MAX, ..j }).collect();
    s.write(&heard, jobs, false, &mut got);
    assert!(got.iter().all(|w| w.ended || w.tokens.len() == MOST_TOKENS));
}

/// Plain sums, one number at a time.
#[test]
fn attention_is_right() {
    let mut r = 1u32;
    let mut next = || {
        r = r.wrapping_mul(1664525).wrapping_add(1013904223);
        (r >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    for size in [8, 16, 72, 128] {
        for n in [1, 7, 8, 30] {
            let q: Vec<f32> = (0..size).map(|_| next()).collect();
            let [k, v]: [Vec<i16>; 2] = [(); 2].map(|_| (0..n * size).map(|_| (next() * 32000.0) as i16).collect());
            let [ks, vs]: [Vec<f32>; 2] = [(); 2].map(|_| (0..n).map(|_| (next() + 1.5) * 1e-4).collect());
            let float = |x: &[i16], s: &[f32]| -> Vec<f32> { x.iter().enumerate().map(|(i, x)| *x as f32 * s[i / size]).collect() };
            let (kf, vf) = (float(&k, &ks), float(&v, &vs));
            let score: Vec<f64> =
                (0..n).map(|i| (0..size).map(|c| q[c] as f64 * kf[i * size + c] as f64).sum::<f64>() / (size as f64).sqrt()).collect();
            let all: f64 = score.iter().map(|s| s.exp()).sum();
            let (mut a, mut b, mut room) = (vec![0.0; size], vec![0.0; size], vec![0.0; 64]);
            attend(&q, (&k, Some(&ks)), (&v, Some(&vs)), &mut a, &mut room);
            attend(&q, (&kf, None), (&vf, None), &mut b, &mut room);
            for c in 0..size {
                let right: f64 = (0..n).map(|i| score[i].exp() / all * vf[i * size + c] as f64).sum();
                assert!((a[c] as f64 - right).abs() < 1e-4 && (b[c] as f64 - right).abs() < 1e-4, "{size}, {n}: {} {} {right}", a[c], b[c]);
            }
        }
    }
}

/// The tokens of every recording by itself, and how likely each was, against the C engine.
#[test]
#[ignore = "needs private.toml and models"]
fn private_tokens_equal_the_c_engine() {
    if cfg!(debug_assertions) {
        return say("skipped: only with --release, the checks on `Shared` take too much memory for this");
    }
    let f = Frontend::new();
    for name in ["tuned_small", "tuned_large"] {
        let (cases, folder) = match cases(name).and_then(|c| Ok((c, setting("models", name)?))) {
            Ok(found) => found,
            Err(why) => {
                say(format!("{name} skipped: {why}"));
                continue;
            }
        };
        let mut s = Setup::new(&folder, crate::team::cores(), MOST_PANELS, KernelChoice::Auto);
        let (mut chunks, mut tokens, mut other, mut worst) = (0, 0, 0, 0f32);
        for case in &cases {
            let sound = case.sound();
            let spectrograms: Vec<Vec<f32>> = case
                .chunks()
                .iter()
                .map(|&(a, b)| {
                    let mut y = vec![0.0; mels(b - a) * BANDS];
                    f.spectrogram(s.kernel, &sound[a..b], &mut y);
                    y
                })
                .collect();
            let (heard, jobs) = s.hear(&spectrograms, crate::frontend::most_tokens(sound.len()), MOST_PANELS);
            let mut got = vec![Written::default(); spectrograms.len()];
            s.write(&heard, jobs, false, &mut got);
            for (i, w) in got.iter().enumerate() {
                let list = |name: &str| case.result[name][i].as_array().unwrap();
                // nothing of the contents may be printed
                assert!(
                    w.tokens.iter().map(|&t| t as u64).eq(list("tokens").iter().map(|t| t.as_u64().unwrap())),
                    "case {}, chunk {i}: other tokens",
                    case.number
                );
                assert_eq!(Some(w.ended), case.result["ended"][i].as_bool());
                for (a, b) in w.chances.iter().zip(list("chance")) {
                    let b = b.as_f64().unwrap() as f32;
                    other += (a.to_bits() != b.to_bits()) as usize;
                    worst = worst.max((a - b).abs());
                }
                tokens += w.tokens.len();
                chunks += 1;
            }
        }
        say(format!("{name}: {chunks} chunks, {tokens} tokens, all the same; {other} probabilities differ, by {worst:.1e} at most"));
        assert_eq!(other, 0);
    }
}
