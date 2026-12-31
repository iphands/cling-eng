use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use serde_json::{json, Value};

use super::*;
use crate::kernel::{Kernel, KernelChoice, FR};
use crate::made_up::{Folder, MadeUp};
use crate::private::{say, setting};
use crate::product::{multiply, Panels, SCRATCH, SLAB};
use crate::weights::float;

fn why(folder: &Folder, team: &mut Team) -> String {
    match Model::open(folder.path(), team) {
        Ok(_) => "nothing wrong".into(),
        Err(Error::Model(why)) => why,
        Err(e) => panic!("another kind of error: {e:?}"),
    }
}

/// Products with what was loaded are those with the matrices in the file, one after the other.
#[test]
fn the_made_up_model_loads() {
    let mut team = Team::new(3, SCRATCH, 60).unwrap();
    let folder = Folder::new();
    let made = MadeUp::new(512, 101);
    let mut hashes = vec![];
    for before in ["", "model."] {
        made.write(&folder, before);
        let m = Model::open(folder.path(), &mut team).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((m.config.head, m.layers.len(), m.decoder.len()), (16, 3, 2));
        let file = WeightFile::open(&folder.path().join("model.safetensors")).unwrap();
        let e = "encoder.layers.1";
        let d = "transf_decoder._decoder.layers.1";
        for (l, names) in [
            (&m.stem.out, vec!["encoder.pre_encode.out".to_string()]),
            (&m.layers[1].ask, ["q", "k", "v"].map(|s| format!("{e}.self_attn.linear_{s}")).to_vec()),
            (&m.layers[1].feed[1].down, vec![format!("{e}.feed_forward2.down_proj")]),
            (&m.decoder[1].ask, ["q", "k", "v"].map(|s| format!("{d}.self_attention.{s}_proj")).to_vec()),
            (&m.decoder[1].feed_up, ["gate", "up"].map(|s| format!("{d}.ffn.{s}_proj")).to_vec()),
            (&m.tokens, vec!["transf_decoder._decoder.embedding.token_embedding".into()]),
        ] {
            check(&m, l, &names, &file, &mut team);
        }
        let head = file.get("aux_ctc.heads.word_timestamp_1.net.1.weight", &[101, 64]).unwrap();
        let head = head.read().unwrap();
        assert!(m.labels.row(100).iter().zip(&head[100 * 64..]).all(|(a, b)| a.to_le_bytes() == *b));
        hashes.push(m.pack.iter().fold(0u64, |h, &w| (h ^ w as u64).wrapping_mul(0x100000001b3)));
    }
    assert_eq!(hashes[0], hashes[1], "both sets of names give the same");
}

/// `multiply` with it, against plain sums over the rows of `names`.
fn check(m: &Model, l: &Linear, names: &[String], file: &WeightFile, team: &mut Team) {
    let kernel = Kernel::choose(KernelChoice::Auto).unwrap();
    let mut x = Buffer::<f32>::new(l.inputs * FR, Pages::Small).unwrap();
    for (i, x) in x.iter_mut().enumerate() {
        *x = (i * 7919 % 1000) as f32 / 500.0 - 1.0;
    }
    let mut y = Buffer::<f32>::new(l.outputs * FR, Pages::Small).unwrap();
    let mut slabs = [(); 2].map(|_| Buffer::<f32>::new(SLAB.min(1 << 17), Pages::Small).unwrap());
    let [s0, s1] = &mut slabs;
    let slabs = [s0.share(), s1.share()];
    let (from, to) = (Panels { buffer: x.share(), from: 0, step: 0 }, Panels { buffer: y.share(), from: 0, step: 0 });
    let w = m.weights(l);
    // SAFETY: nothing else is in this program.
    team.run(&|t| unsafe { multiply(t, kernel, &slabs, &w, from, to, 1) }).unwrap();
    let mut j = 0;
    for name in names {
        let shape = file.names(name).find(|n| n.ends_with(".weight")).map(|n| file.entry_shape(n)).unwrap();
        let t = file.get(&format!("{name}.weight"), &shape).unwrap();
        let t = t.read().unwrap();
        for row in t.chunks_exact(l.inputs) {
            let right: f64 = row.iter().enumerate().map(|(k, &b)| float(b) as f64 * x[k * FR + 5] as f64).sum();
            assert!((y[j * FR + 5] as f64 - right).abs() < 1e-4, "{name}, output {j}: {} and not {right}", y[j * FR + 5]);
            j += 1;
        }
    }
    assert_eq!(j, l.outputs);
}

/// Without any one tensor, or with one of another shape, it is an error that names the tensor.
#[test]
fn missing_and_misshapen_tensors() {
    let all = MadeUp::new(256, 8);
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                let mut team = Team::new(1, 100, 10).unwrap();
                let folder = Folder::new();
                let mut made = MadeUp { config: all.config.clone(), tensors: all.tensors.clone() };
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= all.tensors.len() {
                        break;
                    }
                    let t = made.tensors.remove(i);
                    let part = if t.0.starts_with("aux_ctc.heads") && t.0.ends_with("weight") { "letter heads" } else { &t.0 };
                    made.write_zeros(&folder);
                    let e = why(&folder, &mut team);
                    assert!(e.contains(part) && !e.contains("nothing"), "without {}: {e}", t.0);
                    let mut other = t.clone();
                    other.1[0] += 4;
                    made.tensors.insert(i, other);
                    made.write_zeros(&folder);
                    let e = why(&folder, &mut team);
                    assert!(e.contains(&t.0) && e.contains("shape"), "{} misshapen: {e}", t.0);
                    made.tensors[i] = t;
                }
            });
        }
    });
}

#[test]
fn hostile_settings_are_errors() {
    let good = MadeUp::new(256, 8).config;
    assert!(Config::read(good.to_string().as_bytes()).is_ok());
    for (part, name, value) in [
        ("", "model_type", json!("whisper")),
        ("encoder_config", "hidden_size", json!(0)),
        ("encoder_config", "hidden_size", json!(-64)),
        ("encoder_config", "hidden_size", json!(48)),
        ("encoder_config", "hidden_size", json!(64.5)),
        ("encoder_config", "hidden_size", json!("64")),
        ("encoder_config", "hidden_size", json!(u64::MAX)),
        ("encoder_config", "hidden_size", Value::Null),
        ("encoder_config", "num_hidden_layers", json!(1u64 << 40)),
        ("encoder_config", "num_hidden_layers", json!(60_000)),
        ("encoder_config", "num_attention_heads", json!(5)),
        ("encoder_config", "num_attention_heads", json!(65)),
        ("encoder_config", "num_attention_heads", json!(0)),
        ("encoder_config", "conv_kernel_size", json!(31)),
        ("encoder_config", "rope_parameters", json!({"rope_theta": 500.0})),
        ("encoder_config", "rope_parameters", json!({"rope_type": "linear"})),
        ("encoder_config", "num_mel_bins", json!(80)),
        ("decoder_config", "head_dim", json!(12)),
        ("decoder_config", "num_key_value_heads", json!(4)),
        ("decoder_config", "num_key_value_heads", json!(12)),
        ("decoder_config", "eos_token_id", json!(256)),
        ("alignment_head_config", "word_boundary_layer", json!(3)),
        ("alignment_head_config", "word_boundary_dilations", json!([1, 2, 4])),
    ] {
        let mut c = good.clone();
        let at = if part.is_empty() { &mut c } else { &mut c[part] };
        at[name] = value.clone();
        assert!(matches!(Config::read(c.to_string().as_bytes()), Err(Error::Model(_))), "{part}.{name} = {value}");
    }
    for text in ["", "{", "[]", "1", "null", "{\"model_type\":\"cohere_asr_v2\",\"encoder_config\":[]}"] {
        assert!(matches!(Config::read(text.as_bytes()), Err(Error::Model(_))), "{text}");
    }
    // sizes that are fine by themselves, but not for the products
    let mut team = Team::new(1, 100, 10).unwrap();
    let folder = Folder::new();
    MadeUp::new(258, 8).write(&folder, "");
    assert!(why(&folder, &mut team).contains("can't multiply"));
    let nothing = Folder::new();
    assert!(why(&nothing, &mut team).contains("config.json can't be read"));
    std::fs::write(nothing.path().join("config.json"), good.to_string()).unwrap();
    assert!(why(&nothing, &mut team).contains("model.safetensors can't be opened"));
    std::fs::write(nothing.path().join("model.safetensors"), "").unwrap();
    assert!(!why(&nothing, &mut team).contains("nothing wrong"));
}

/// A file cut short anywhere is an error.
#[test]
fn files_cut_short() {
    let mut team = Team::new(1, 100, 10).unwrap();
    let folder = Folder::new();
    let made = MadeUp::new(256, 8);
    made.write(&folder, "");
    let all = made.file("");
    for n in [0, 7, 8, 9, 100, 5000, all.len() / 2, all.len() - 1] {
        std::fs::write(folder.path().join("model.safetensors"), &all[..n]).unwrap();
        assert_ne!(why(&folder, &mut team), "nothing wrong", "{n} bytes");
    }
}

/// All models that `private.toml` names. The goal, on the target: under 1.5 s when the file is in memory.
#[test]
#[ignore = "needs models"]
fn private_models_load() {
    if cfg!(debug_assertions) {
        return say("skipped: only with --release, the checks on `Shared` take too much memory for this");
    }
    let mut team = Team::new(crate::team::cores(), SCRATCH, 60).unwrap();
    for name in ["published_small", "tuned_small", "published_large", "tuned_large"] {
        let folder = match setting("models", name) {
            Ok(f) => f,
            Err(why) => {
                say(format!("{name} skipped: {why}"));
                continue;
            }
        };
        let mut times = vec![];
        let mut size = 0;
        for _ in 0..3 {
            let t = Instant::now();
            let m = Model::open(&folder, &mut team).unwrap_or_else(|e| panic!("{name}: {e}"));
            times.push(t.elapsed().as_secs_f32());
            size = m.size();
        }
        say(format!("{name}: {:.2} GB of weights, loaded in {times:.2?} s", size as f32 / 1e9));
    }
}
