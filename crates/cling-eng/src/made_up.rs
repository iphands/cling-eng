//! A tiny model with made-up weights, written as real files into a temporary folder. What it hears is nonsense, but everything runs.
#![forbid(unsafe_code)]

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{json, Map, Value};

/// A folder that goes away with this.
pub struct Folder(PathBuf);

impl Folder {
    pub fn new() -> Folder {
        static NUMBER: AtomicUsize = AtomicUsize::new(0);
        let name = format!("cling-eng-test-{}-{}", std::process::id(), NUMBER.fetch_add(1, Ordering::Relaxed));
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir(&path).unwrap();
        Folder(path)
    }
    pub fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub struct MadeUp {
    pub config: Value,
    /// Name, shape, and the size of the numbers in it.
    pub tensors: Vec<(String, Vec<usize>, f32)>,
}

pub const WIDTH: usize = 64;
pub const INNER: usize = 192;
pub const LAYERS: usize = 3;
pub const HEAD: usize = 16;
pub const DECODER: usize = 96;
pub const DECODER_INNER: usize = 128;

impl MadeUp {
    /// `tokens` and `labels`: the sizes of the vocabularies.
    pub fn new(tokens: usize, labels: usize) -> MadeUp {
        let config = json!({
            "model_type": "cohere_asr_v2",
            "decoder_start_token_id": if tokens > 13764 { 13764 } else { 7 },
            "tie_word_embeddings": true,
            "encoder_config": {"hidden_size": WIDTH, "num_hidden_layers": LAYERS, "num_attention_heads": WIDTH / HEAD, "intermediate_size": INNER,
                "hidden_act": "silu", "conv_kernel_size": 9, "num_mel_bins": 128, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}},
            "decoder_config": {"hidden_size": DECODER, "num_hidden_layers": 2, "num_attention_heads": 6, "num_key_value_heads": 2, "head_dim": 16,
                "intermediate_size": DECODER_INNER, "vocab_size": tokens, "eos_token_id": 3},
            "alignment_head_config": {"vocab_size": labels, "word_timestamp_layer": 1, "word_boundary_layer": 2},
        });
        let mut t: Vec<(String, Vec<usize>, f32)> = vec![];
        let mut add = |name: String, shape: &[usize], size: f32| t.push((name, shape.to_vec(), size));
        // weights of about 1 / sqrt(inputs) keep the size of what goes through
        let mix = |k: usize| 1.7 / (k as f32).sqrt();
        for (i, k) in [(0, 1), (2, 1), (3, 256), (5, 1), (6, 256)] {
            let shape = if k == 1 { [256, 1, 3, 3] } else { [256, 256, 1, 1] };
            add(format!("encoder.pre_encode.conv.{i}.weight"), &shape, mix(if k == 1 { 9 } else { k }));
            add(format!("encoder.pre_encode.conv.{i}.bias"), &[256], 0.1);
        }
        let mut linear = |name: String, n: usize, k: usize, bias: bool| {
            add(format!("{name}.weight"), &[n, k], mix(k));
            if bias {
                add(format!("{name}.bias"), &[n], 0.1);
            }
        };
        linear("encoder.pre_encode.out".into(), WIDTH, 4096, true);
        for i in 0..LAYERS {
            let l = format!("encoder.layers.{i}");
            for j in [1, 2] {
                linear(format!("{l}.feed_forward{j}.gate_proj"), INNER, WIDTH, true);
                linear(format!("{l}.feed_forward{j}.up_proj"), INNER, WIDTH, true);
                linear(format!("{l}.feed_forward{j}.down_proj"), WIDTH, INNER, true);
            }
            for s in ["q", "k", "v"] {
                linear(format!("{l}.self_attn.linear_{s}"), WIDTH, WIDTH, false);
            }
            linear(format!("{l}.self_attn.linear_out"), WIDTH, WIDTH, true);
        }
        linear("transf_decoder._decoder.encoder_bridge".into(), DECODER, WIDTH, false);
        linear("transf_decoder._decoder.embedding.token_embedding".into(), tokens, DECODER, false);
        for i in 0..2 {
            let l = format!("transf_decoder._decoder.layers.{i}");
            for (s, n) in [("q", DECODER), ("k", 32), ("v", 32), ("o", DECODER)] {
                linear(format!("{l}.self_attention.{s}_proj"), n, DECODER, false);
                linear(format!("{l}.cross_attention.{s}_proj"), DECODER, DECODER, false);
            }
            linear(format!("{l}.ffn.gate_proj"), DECODER_INNER, DECODER, false);
            linear(format!("{l}.ffn.up_proj"), DECODER_INNER, DECODER, false);
            linear(format!("{l}.ffn.down_proj"), DECODER, DECODER_INNER, false);
        }
        linear("aux_ctc.boundary_head.enc_proj".into(), 256, WIDTH, true);
        let mut point = |name: String, shape: &[usize]| {
            add(format!("{name}.weight"), shape, mix(shape[1..].iter().product()));
            add(format!("{name}.bias"), &shape[..1], 0.1);
        };
        for i in 0..LAYERS {
            point(format!("encoder.layers.{i}.conv.pointwise_conv1"), &[2 * WIDTH, WIDTH, 1]);
            point(format!("encoder.layers.{i}.conv.depthwise_conv"), &[WIDTH, 1, 9]);
            point(format!("encoder.layers.{i}.conv.pointwise_conv2"), &[WIDTH, WIDTH, 1]);
        }
        point("aux_ctc.heads.word_timestamp_1.net.1".into(), &[labels, WIDTH, 1]);
        point("aux_ctc.boundary_head.mel_proj".into(), &[256, 128, 5]);
        for i in 0..4 {
            point(format!("aux_ctc.boundary_head.blocks.{i}.conv"), &[256, 256, 5]);
            point(format!("aux_ctc.boundary_head.blocks.{i}.pw"), &[256, 256, 1]);
        }
        point("aux_ctc.boundary_head.out".into(), &[2, 256, 1]);
        add("aux_ctc.boundary_head.sub".into(), &[8, 256], 0.1);
        // the rest are factors, around 1: a size below 0 means that
        for i in 0..LAYERS {
            let l = format!("encoder.layers.{i}");
            for (s, n) in [
                ("norm_feed_forward1", WIDTH),
                ("norm_feed_forward2", WIDTH),
                ("norm_self_att", WIDTH),
                ("norm_conv", WIDTH),
                ("self_attn.q_norm", HEAD),
                ("self_attn.k_norm", HEAD),
                ("conv.batch_norm", WIDTH),
            ] {
                add(format!("{l}.{s}.weight"), &[n], -0.2);
            }
            add(format!("{l}.conv.batch_norm.running_var"), &[WIDTH], -0.2);
            add(format!("{l}.conv.batch_norm.running_mean"), &[WIDTH], 0.1);
            add(format!("{l}.conv.batch_norm.bias"), &[WIDTH], 0.1);
        }
        for i in 0..2 {
            let l = format!("transf_decoder._decoder.layers.{i}");
            for (s, n) in [
                ("self_norm", DECODER),
                ("cross_norm", DECODER),
                ("ffn_norm", DECODER),
                ("self_attention.q_norm", 16),
                ("self_attention.k_norm", 16),
                ("cross_attention.q_norm", 16),
                ("cross_attention.k_norm", 16),
            ] {
                add(format!("{l}.{s}.weight"), &[n], -0.2);
            }
        }
        add("encoder.final_norm.weight".into(), &[WIDTH], -0.2);
        add("transf_decoder._decoder.final_norm.weight".into(), &[DECODER], -0.2);
        for i in 0..4 {
            add(format!("aux_ctc.boundary_head.blocks.{i}.norm.weight"), &[256], -0.2);
            add(format!("aux_ctc.boundary_head.blocks.{i}.norm.bias"), &[256], 0.1);
        }
        MadeUp { config, tensors: t }
    }

    /// The beginning of the file, and how many bytes of numbers follow. `before`: put in front of the names of the model itself, but not
    /// of the timing heads, as `transformers` does.
    fn header(&self, before: &str) -> (Vec<u8>, usize) {
        let mut header = Map::new();
        let mut at = 0;
        for (name, shape, _) in &self.tensors {
            let from = at;
            at += shape.iter().product::<usize>() * 2;
            let full = if name.starts_with("aux_ctc") { name.clone() } else { format!("{before}{name}") };
            header.insert(full, json!({"dtype": "BF16", "shape": shape, "data_offsets": [from, at]}));
        }
        let header = serde_json::to_vec(&header).unwrap();
        ([&(header.len() as u64).to_le_bytes()[..], &header].concat(), at)
    }

    pub fn file(&self, before: &str) -> Vec<u8> {
        let mut file = self.header(before).0;
        let mut r = 1u32;
        for (_, shape, size) in &self.tensors {
            for _ in 0..shape.iter().product() {
                r = r.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = ((r >> 8) as f32 / (1 << 23) as f32 - 1.0) * size.abs() + if *size < 0.0 { 1.0 } else { 0.0 };
                file.extend_from_slice(&v.to_bits().to_le_bytes()[2..]);
            }
        }
        file
    }

    pub fn write(&self, folder: &Folder, before: &str) {
        self.write_settings(folder);
        std::fs::write(folder.path().join("model.safetensors"), self.file(before)).unwrap();
    }

    /// The settings, and two tokenizers: the text consists of the letters a to h, and words are timed by a, b, c, d, e and `ab`.
    fn write_settings(&self, folder: &Folder) {
        let write = |name: &str, what: &Value| std::fs::write(folder.path().join(name), what.to_string()).unwrap();
        write("config.json", &self.config);
        std::fs::create_dir_all(folder.path().join("alignment_tokenizer")).unwrap();
        let size = |what: &str| self.config[what]["vocab_size"].as_u64().unwrap();
        let special = [0, 3, 4, 5, 7, 62, 221];
        let piece = |i: u64| match i {
            _ if special.contains(&i) => format!("<|{i}|>"),
            16..32 => format!("<0x{:02X}>", 0xb3 + i),
            _ => {
                let letters = format!("{i:o}").bytes().map(|b| (b - b'0' + b'a') as char).collect::<String>();
                format!("{}{letters}", if i.is_multiple_of(3) { "\u{2581}" } else { "" })
            }
        };
        let pieces: Map<String, Value> = (0..size("decoder_config")).map(|i| (piece(i), json!(i))).collect();
        let added: Vec<Value> = special.iter().map(|&i| json!({"id": i, "content": piece(i), "special": true})).collect();
        write(
            "tokenizer.json",
            &json!({
                "added_tokens": added,
                "normalizer": {"type": "Sequence", "normalizers": [
                    {"type": "Prepend", "prepend": "\u{2581}"}, {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}]},
                "model": {"type": "BPE", "vocab": pieces, "merges": []},
            }),
        );
        let first = ["<unk>", "\u{2581}", "a", "b", "c", "d", "e", "ab"];
        let letter = |i: u64| first.get(i as usize).map_or(format!("<{i}>"), |s| s.to_string());
        let letters: Map<String, Value> = (0..size("alignment_head_config")).map(|i| (letter(i), json!(i))).collect();
        write(
            "alignment_tokenizer/tokenizer.json",
            &json!({
                "added_tokens": [{"id": 0, "content": "<unk>", "special": true}],
                "normalizer": {"type": "Sequence", "normalizers": [
                    {"type": "Replace", "pattern": {"Regex": "(?<!a)[[a-h]&&[^a-e]]"}, "content": ""},
                    {"type": "Strip", "strip_left": true, "strip_right": true},
                    {"type": "Prepend", "prepend": "\u{2581}"}]},
                "model": {"type": "BPE", "unk_token": "<unk>", "vocab": letters, "merges": ["a b"]},
            }),
        );
    }

    /// With zeros for all weights, which takes no time and no space.
    pub fn write_zeros(&self, folder: &Folder) {
        self.write_settings(folder);
        let (header, size) = self.header("");
        let mut file = File::create(folder.path().join("model.safetensors")).unwrap();
        file.write_all(&header).unwrap();
        file.set_len((header.len() + size) as u64).unwrap();
    }
}
