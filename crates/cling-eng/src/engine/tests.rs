use std::time::Instant;

use super::*;
use crate::encoder::MOST_PANELS;
use crate::frontend::MOST_FRAMES;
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

/// The whole engine on sounds of all kinds, with every kernel and any number of threads: each recording gets what it gets alone.
#[test]
fn odd_sounds() {
    const S: usize = 16000;
    let folder = Folder::new();
    MadeUp::new(256, 8).write(&folder, "");
    let noise = |n: usize, size: f32| -> Vec<f32> {
        let mut r = 5u32;
        (0..n)
            .map(|_| {
                r = r.wrapping_mul(1664525).wrapping_add(1013904223);
                ((r >> 8) as f32 / (1 << 23) as f32 - 1.0) * size
            })
            .collect()
    };
    let mut all: Vec<Vec<f32>> = [0, 1, 319, 320, 1281, 35 * S, 35 * S + 1, 70 * S].iter().enumerate().map(|(i, &n)| sound(n, i)).collect();
    all.extend([
        vec![0.0; 3 * S],
        noise(4 * S, 1.0),
        noise(S, 1e-30),
        noise(2 * S, 1e9).iter().map(|x| x.clamp(-1.0, 1.0)).collect(),
        noise(S, 1e6),
    ]);
    let all: Vec<&[f32]> = all.iter().map(|x| &x[..]).collect();
    let open = |threads, kernel| Engine::open(folder.path(), Options { threads: Some(threads), kernel });
    let mut engine = open(4, KernelChoice::Auto).unwrap();
    let alone: Vec<Heard> = all.iter().map(|r| engine.hear(&[r]).unwrap().remove(0)).collect();
    for (i, h) in alone.iter().enumerate() {
        if all[i].len() < 320 {
            assert_eq!(*h, Heard { certainty: 1.0, complete: true, ..Heard::default() });
        }
        assert!(h.certainty > 0.0 && h.certainty <= 1.0);
        let end = (all[i].len() / 160) as u32;
        assert!(h.words.iter().all(|w| w.start <= w.end && w.end <= end), "words of sound {i} are past its end");
        assert!(h.words.windows(2).all(|w| w[0].end <= w[1].start));
        assert!(h.words.len() <= h.text.split_whitespace().count());
    }
    assert!(alone.iter().any(|h| h.words.len() > 1));
    for (threads, kernel) in [(4, KernelChoice::Auto), (1, KernelChoice::Plain), (3, KernelChoice::PlainAvx)] {
        let Ok(mut engine) = open(threads, kernel) else { continue };
        let info = engine.info();
        assert_eq!((info.threads, &info.model[..]), (threads, "3 layers of 64"));
        let mut together = engine.hear(&all).unwrap();
        for (i, (a, b)) in alone.iter().zip(&mut together).enumerate() {
            assert!((a.certainty - b.certainty).abs() < 1e-4, "sound {i}, {threads} threads: {} {}", a.certainty, b.certainty);
            b.certainty = a.certainty;
            assert!(a == b, "sound {i}, {threads} threads");
        }
    }
    // an error says where it is, and leaves the engine as it was
    for bad in [f32::NAN, f32::INFINITY, -f32::MAX, 1.1e6] {
        let why = engine.hear(&[&[0.0; 500], &[0.0, bad]]).unwrap_err().to_string();
        assert!(why.starts_with("recording 2: sample 2 "), "{why}");
    }
    assert_eq!(engine.hear(&all[3..5]).unwrap()[1].text, alone[4].text);
    assert!(engine.hear(&[]).unwrap().is_empty());
}

/// A panic inside is an error, and the next job is none the worse for it.
#[test]
fn after_a_panic() {
    let folder = Folder::new();
    MadeUp::new(256, 8).write(&folder, "");
    let mut engine = Engine::open(folder.path(), Options { threads: Some(3), ..Options::default() }).unwrap();
    let x = sound(50_000, 3);
    let right = engine.hear(&[&x]).unwrap();
    for _ in 0..3 {
        let weights = std::mem::take(&mut engine.core.model.boundary.sub);
        assert!(matches!(engine.hear(&[&x]), Err(Error::Internal(_))));
        engine.core.model.boundary.sub = weights;
        assert_eq!(engine.hear(&[&x]).unwrap(), right);
    }
    for file in ["config.json", "tokenizer.json", "model.safetensors"] {
        let (path, away) = (folder.path().join(file), folder.path().join("away"));
        std::fs::rename(&path, &away).unwrap();
        assert!(Engine::open(folder.path(), Options::default()).is_err());
        std::fs::rename(&away, &path).unwrap();
    }
}

/// The two English samples that come with the published models, with the transcripts and times that Cohere gives.
#[test]
#[ignore = "needs private.toml and models"]
fn published_samples() {
    for name in ["published_small", "published_large"] {
        let folder = match setting("models", name) {
            Ok(folder) => folder.join("tests"),
            Err(why) => {
                say(format!("{name} skipped: {why}"));
                continue;
            }
        };
        let mut engine = Engine::open(folder.parent().unwrap(), Options::default()).unwrap();
        let list: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("samples.json")).unwrap()).unwrap();
        let english: Vec<_> = list["samples"].as_array().unwrap().iter().filter(|s| s["language"] == "en").collect();
        let sounds: Vec<Vec<f32>> =
            english.iter().map(|s| crate::wav::read(&std::fs::read(folder.join(s["audio"].as_str().unwrap())).unwrap()).unwrap()).collect();
        let sounds: Vec<&[f32]> = sounds.iter().map(|s| &s[..]).collect();
        let mut got = engine.hear(&sounds).unwrap();
        got.extend(engine.hear(&sounds[1..]).unwrap());
        for (got, right) in got.iter().zip([0, 1, 1]) {
            let right = &english[right]["outputs"]["verbatim"];
            assert_eq!(got.text, right["transcript"].as_str().unwrap());
            let words: Vec<serde_json::Value> =
                got.words.iter().map(|w| serde_json::json!([w.text, w.start as f64 / 100.0, w.end as f64 / 100.0])).collect();
            assert_eq!(serde_json::json!(words), right["words"]);
            assert!(got.complete);
        }
        say(format!("{name}: {} samples as published", english.len()));
    }
}

/// Text, certainty and word times of every recording, each alone and then all in one go.
#[test]
#[ignore = "needs private.toml and models"]
fn private_recordings() {
    if cfg!(debug_assertions) {
        return say("skipped: only with --release, the checks on `Shared` take too much memory for this");
    }
    for name in ["tuned_small", "tuned_large"] {
        let found = cases(name).and_then(|c| Ok((c, together(name)?, setting("models", name)?)));
        let (cases, all, folder) = match found {
            Ok(found) => found,
            Err(why) => {
                say(format!("{name} skipped: {why}"));
                continue;
            }
        };
        let mut engine = Engine::open(&folder, Options::default()).unwrap();
        let sounds: Vec<Vec<f32>> = cases.iter().map(|c| c.sound()).collect();
        let sounds: Vec<&[f32]> = sounds.iter().map(|s| &s[..]).collect();
        let mut got: Vec<Heard> = sounds.iter().map(|s| engine.hear(&[s]).unwrap().remove(0)).collect();
        got.extend(engine.hear(&sounds).unwrap());
        let (mut words, mut worst) = (0, 0f64);
        for (i, (got, right)) in got.iter().zip(cases.iter().map(|c| &c.result).chain(all.as_array().unwrap())).enumerate() {
            let case = i % cases.len() + 1;
            // nothing of the contents may be printed
            assert!(right["text"] == got.text[..], "case {case}: another text");
            assert!(right["complete"] == got.complete, "case {case}: complete or not");
            let list: Vec<serde_json::Value> = got.words.iter().map(|w| serde_json::json!([w.text, w.start, w.end])).collect();
            assert!(right["words"] == serde_json::json!(list), "case {case}: other words or times");
            worst = worst.max((right["certainty"].as_f64().unwrap() - got.certainty as f64).abs());
            words += list.len();
        }
        say(format!(
            "{name}: {} recordings twice, {words} words, all at the same times; certainty differs by {worst:.1e} at most",
            cases.len()
        ));
        assert!(worst < 1e-3);
    }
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
