use std::time::Instant;

use super::*;
use crate::encoder::MOST_PANELS;
use crate::frontend::{cut, most_tokens, MOST_FRAMES};
use crate::made_up::{Folder, MadeUp};
use crate::private::{cases, say, setting, together};

fn sound(n: usize, seed: usize) -> Vec<f32> {
    let f = 0.02 + (seed * 13 % 17) as f32 * 0.01;
    (0..n).map(|i| (i as f32 * f).sin() * 0.3 + (i as f32 * f * 3.3).sin() * (i as f32 * 3e-4).sin() * 0.2).collect()
}

/// So many batches that several pools come about, with stragglers from one to the next: every chunk gets what it gets alone.
#[test]
fn many_pools() {
    let folder = Folder::new();
    MadeUp::new(256, 8).write(&folder, "");
    // the smallest batches there are
    let panels = MOST_FRAMES.div_ceil(24);
    let mut core = Core::open(folder.path(), Some(4), KernelChoice::Auto, panels).unwrap();
    let sounds: Vec<Vec<f32>> = (0..150).map(|i| sound([100, 319, 320, 5000, 20_000, 60_000, 200_000][i % 7] + i, i)).collect();
    // different ends, so that some are still writing when the others are done
    let chunks: Vec<Chunk> =
        sounds.iter().enumerate().map(|(i, s)| Chunk { sound: s, most: if i % 29 == 0 { 300 } else { i % 12 } }).collect();
    let all = core.hear(&chunks).unwrap();
    assert!(core.users.iter().all(|&n| n == 0));
    assert!(core.stores.len() > 2, "{} stores", core.stores.len());
    for (i, (c, a)) in chunks.iter().zip(&all).enumerate() {
        let n = c.sound.len();
        if n < 320 || c.most == 0 {
            assert_eq!(a.written, Written { ended: true, ..Written::default() }, "{n} samples");
            assert!(a.letters.is_empty() && a.frames == 0);
            continue;
        }
        assert_eq!((a.mels, a.frames, a.letters.len()), (n / 160, frames(n / 160), frames(n / 160) * 64));
        assert!(a.written.ended || a.written.tokens.len() == c.most);
        if i % 5 == 0 {
            let alone = &core.hear(&[*c]).unwrap()[0];
            assert_eq!((&alone.written.tokens, alone.written.ended), (&a.written.tokens, a.written.ended), "chunk {i}");
        }
    }
    assert!(core.hear(&[]).unwrap().is_empty());
}

/// All recordings in one go, as the C engine had them: where other batches come about, and the lanes of the decoder are shared.
#[test]
#[ignore = "needs private.toml and models"]
fn private_all_together() {
    if cfg!(debug_assertions) {
        return say("skipped: only with --release, the checks on `Shared` take too much memory for this");
    }
    for name in ["tuned_small", "tuned_large"] {
        let found = cases(name).and_then(|c| Ok((c, together(name)?, setting("models", name)?)));
        let (cases, right, folder) = match found {
            Ok(found) => found,
            Err(why) => {
                say(format!("{name} skipped: {why}"));
                continue;
            }
        };
        let sounds: Vec<Vec<f32>> = cases.iter().map(|c| c.sound()).collect();
        let mut chunks = vec![];
        for s in &sounds {
            chunks.extend(cut(s).into_iter().map(|c| Chunk { sound: &s[c], most: most_tokens(s.len()) }));
        }
        let mut core = Core::open(&folder, None, KernelChoice::Auto, MOST_PANELS).unwrap();
        let start = Instant::now();
        let got = core.hear(&chunks).unwrap();
        let took = start.elapsed().as_secs_f64();
        let mut got = got.iter();
        let (mut tokens, mut other) = (0, 0);
        for (n, case) in right.as_array().unwrap().iter().enumerate() {
            for (i, list) in case["tokens"].as_array().unwrap().iter().enumerate() {
                let w = &got.next().unwrap().written;
                // nothing of the contents may be printed
                assert!(
                    w.tokens.iter().map(|&t| t as u64).eq(list.as_array().unwrap().iter().map(|t| t.as_u64().unwrap())),
                    "case {}: other tokens",
                    n + 1
                );
                assert_eq!(Some(w.ended), case["ended"][i].as_bool());
                let chances = case["chance"][i].as_array().unwrap();
                other += w.chances.iter().zip(chances).filter(|(a, b)| a.to_bits() != (b.as_f64().unwrap() as f32).to_bits()).count();
                tokens += w.tokens.len();
            }
        }
        assert!(got.next().is_none());
        let seconds = sounds.iter().map(|s| s.len()).sum::<usize>() as f64 / 16000.0;
        say(format!(
            "{name}: {tokens} tokens, all the same; {other} probabilities differ; {:.1} times real time; {:.1?}",
            seconds / took,
            core.spent
        ));
        assert_eq!(other, 0);
    }
}
