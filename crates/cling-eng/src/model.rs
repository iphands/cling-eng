//! A model, ready to use: every weight checked, and those of the big products in the order in which they are used.
#![allow(dead_code)] // until the encoder is there

use std::path::Path;
use std::sync::Mutex;

use crate::config::{Config, BANDS, BOUNDARY, CHANNELS, STEM};
use crate::error::Error;
use crate::memory::{Buffer, Pages};
use crate::product::{fits, pack, Weights};
use crate::team::Team;
use crate::weights::{Bf16, Tensor, WeightFile};

/// A product with weights of the model, maybe of several matrices that all read the same `x`: their outputs follow each other.
pub struct Linear {
    pub outputs: usize,
    pub inputs: usize,
    /// Where its weights begin in `Model::pack`.
    at: usize,
    pub bias: Option<Vec<f32>>,
}

/// Weights for calling the kernel directly: blocks of inputs, and in those `[outputs / 3][input][3]`.
pub struct Small {
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct Feed {
    pub norm: Vec<f32>,
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}

pub struct EncoderLayer {
    pub feed: [Feed; 2],
    pub attention_norm: Vec<f32>,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    /// Queries, keys and values.
    pub ask: Linear,
    pub attention_out: Linear,
    pub conv_norm: Vec<f32>,
    pub widen: Linear,
    /// `[channel][9]`, and what is added; with the batch norm, which by now is only a scale and a shift.
    pub depth: Vec<f32>,
    pub depth_bias: Vec<f32>,
    pub conv_out: Linear,
}

pub struct DecoderLayer {
    pub self_norm: Vec<f32>,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    /// Queries, keys and values.
    pub ask: Linear,
    pub self_out: Linear,
    pub cross_norm: Vec<f32>,
    pub cross_query_norm: Vec<f32>,
    pub cross_key_norm: Vec<f32>,
    pub cross_ask: Linear,
    /// Keys and values from what the encoder heard.
    pub cross_keys: Linear,
    pub cross_out: Linear,
    pub feed_norm: Vec<f32>,
    /// Gate and up.
    pub feed_up: Linear,
    pub feed_down: Linear,
}

/// The letter head: weights for each label, read only for the few that a recording uses.
pub struct Labels {
    width: usize,
    weights: Vec<u16>,
    pub bias: Vec<f32>,
}

impl Labels {
    #[cfg(test)]
    pub fn new(width: usize, weights: Vec<u16>, bias: Vec<f32>) -> Labels {
        assert_eq!(weights.len(), width * bias.len());
        Labels { width, weights, bias }
    }
    pub fn width(&self) -> usize {
        self.width
    }
    /// The one for nothing, the last.
    pub fn blank(&self) -> usize {
        self.bias.len() - 1
    }
    /// Weights of one label, bf16.
    pub fn row(&self, label: usize) -> &[u16] {
        &self.weights[label * self.width..][..self.width]
    }
}

/// A block of the head that finds word boundaries.
pub struct BoundaryBlock {
    pub norm: Small,
    pub conv: Small,
    pub point: Small,
}

pub struct Boundary {
    pub encoder: Linear,
    pub mel: Small,
    /// `[8][channel]`: which of the eight mel frames of one encoder frame it is.
    pub sub: Vec<f32>,
    pub blocks: [BoundaryBlock; 4],
    pub out: Small,
}

/// The first convolutions. Those 3 by 3 are `[place][channel]`, each channel by itself; those 1 by 1 mix the channels.
pub struct Stem {
    pub depth: [Small; 3],
    pub point: [Small; 2],
    pub out: Linear,
}

pub struct Model {
    pub config: Config,
    pub stem: Stem,
    pub layers: Vec<EncoderLayer>,
    pub norm: Vec<f32>,
    pub bridge: Linear,
    /// The scores of all tokens; and what a token goes in as is its row, `Weights::row`.
    pub tokens: Linear,
    pub decoder: Vec<DecoderLayer>,
    pub decoder_norm: Vec<f32>,
    pub labels: Labels,
    pub boundary: Boundary,
    /// The weights of all products.
    pack: Buffer<u16>,
}

impl Model {
    /// Reads `config.json` and `model.safetensors`.
    pub fn open(folder: &Path, team: &mut Team) -> Result<Model, Error> {
        let text = std::fs::read(folder.join("config.json")).map_err(|e| Error::Model(format!("config.json can't be read: {e}")))?;
        let config = Config::read(&text)?;
        let file = WeightFile::open(&folder.join("model.safetensors"))?;
        Loader { file: &file, jobs: vec![], size: 0 }.load(config, team)
    }

    pub fn weights(&self, l: &Linear) -> Weights<'_> {
        Weights::new(l.outputs, l.inputs, &self.pack[l.at..l.at + l.outputs * l.inputs])
    }

    /// Bytes of the packed weights.
    pub fn size(&self) -> usize {
        self.pack.len() * 2
    }
}

/// The matrices of one `Linear`.
struct Job<'a> {
    parts: Vec<Tensor<'a>>,
    size: (usize, usize),
    at: usize,
}

impl Job<'_> {
    /// Rows `r` up to `r + n` of all parts, one after the other.
    fn read(&self, mut r: usize, mut n: usize, to: &mut Vec<Bf16>) -> std::io::Result<()> {
        for t in &self.parts {
            let here = n.min(t.shape[0].saturating_sub(r));
            t.read_rows(r.min(t.shape[0]), here, to)?;
            n -= here;
            r = r.saturating_sub(t.shape[0]);
        }
        Ok(())
    }
}

struct Loader<'a> {
    file: &'a WeightFile,
    jobs: Vec<Job<'a>>,
    size: usize,
}

/// Outputs of a quarter that are packed in one piece; it divides by 3.
const PACK: usize = 48;
/// Inputs in a block of `Small`.
pub const SMALL: usize = 128;

impl<'a> Loader<'a> {
    fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Error> {
        self.file.get(name, shape)?.floats()
    }

    /// One product out of matrices with the same inputs, given by name and outputs. The names lack `.weight` and `.bias`.
    fn join(&mut self, inputs: usize, bias: bool, parts: &[(String, usize)]) -> Result<Linear, Error> {
        let outputs = parts.iter().map(|p| p.1).sum();
        if !fits(outputs, inputs) {
            return Err(Error::Model(format!("{}: can't multiply by {outputs} x {inputs}", parts[0].0)));
        }
        let mut tensors = vec![];
        let mut biases = vec![];
        for (name, n) in parts {
            tensors.push(self.file.get(&format!("{name}.weight"), &[*n, inputs])?);
            if bias {
                biases.extend(self.floats(&format!("{name}.bias"), &[*n])?);
            }
        }
        let at = self.size;
        self.size += (outputs * inputs).next_multiple_of(32);
        self.jobs.push(Job { parts: tensors, size: (outputs, inputs), at });
        Ok(Linear { outputs, inputs, at, bias: bias.then_some(biases) })
    }
    fn linear(&mut self, name: String, outputs: usize, inputs: usize, bias: bool) -> Result<Linear, Error> {
        self.join(inputs, bias, &[(name, outputs)])
    }

    /// `block`: how many inputs go together.
    fn small(&self, name: &str, shape: &[usize], block: usize) -> Result<Small, Error> {
        let t = self.floats(&format!("{name}.weight"), shape)?;
        let (n, k) = (shape[0], shape[1..].iter().product());
        let mut weights = Vec::with_capacity(n * k);
        for k0 in (0..k).step_by(block) {
            for j in (0..n).step_by(3) {
                for i in k0..(k0 + block).min(k) {
                    weights.extend((j..(j + 3).min(n)).map(|r| t[r * k + i]));
                }
            }
        }
        Ok(Small { weights, bias: self.floats(&format!("{name}.bias"), &[n])? })
    }

    fn stem(&mut self, c: &Config) -> Result<Stem, Error> {
        let name = |i: usize| format!("encoder.pre_encode.conv.{i}");
        let depth = |i: usize| -> Result<Small, Error> {
            let t = self.floats(&(name(i) + ".weight"), &[CHANNELS, 1, 3, 3])?;
            let weights = (0..9 * CHANNELS).map(|n| t[n % CHANNELS * 9 + n / CHANNELS]).collect();
            Ok(Small { weights, bias: self.floats(&(name(i) + ".bias"), &[CHANNELS])? })
        };
        let point = |i: usize| self.small(&name(i), &[CHANNELS, CHANNELS, 1, 1], CHANNELS);
        Ok(Stem {
            depth: [depth(0)?, depth(2)?, depth(5)?],
            point: [point(3)?, point(6)?],
            out: self.linear("encoder.pre_encode.out".into(), c.width, STEM, true)?,
        })
    }

    fn encoder_layer(&mut self, c: &Config, i: usize) -> Result<EncoderLayer, Error> {
        let d = c.width;
        let name = |s: &str| format!("encoder.layers.{i}.{s}");
        let mut feed = |j: usize| -> Result<Feed, Error> {
            let part = |s: &str| name(&format!("feed_forward{j}.{s}"));
            Ok(Feed {
                norm: self.floats(&name(&format!("norm_feed_forward{j}.weight")), &[d])?,
                gate: self.linear(part("gate_proj"), c.inner, d, true)?,
                up: self.linear(part("up_proj"), c.inner, d, true)?,
                down: self.linear(part("down_proj"), d, c.inner, true)?,
            })
        };
        let feed = [feed(1)?, feed(2)?];
        let mut depth = self.floats(&name("conv.depthwise_conv.weight"), &[d, 1, 9])?;
        let mut depth_bias = self.floats(&name("conv.depthwise_conv.bias"), &[d])?;
        let norm = |s: &str| self.floats(&name(&format!("conv.batch_norm.{s}")), &[d]);
        let (scale, shift, mean, var) = (norm("weight")?, norm("bias")?, norm("running_mean")?, norm("running_var")?);
        for (n, w) in depth.as_chunks_mut::<9>().0.iter_mut().enumerate() {
            let s = scale[n] / (var[n] + 1e-5).sqrt();
            for w in w {
                *w *= s;
            }
            depth_bias[n] = (depth_bias[n] - mean[n]) * s + shift[n];
        }
        Ok(EncoderLayer {
            feed,
            attention_norm: self.floats(&name("norm_self_att.weight"), &[d])?,
            query_norm: self.floats(&name("self_attn.q_norm.weight"), &[c.head])?,
            key_norm: self.floats(&name("self_attn.k_norm.weight"), &[c.head])?,
            ask: self.join(d, false, &["q", "k", "v"].map(|s| (name(&format!("self_attn.linear_{s}")), d)))?,
            attention_out: self.linear(name("self_attn.linear_out"), d, d, true)?,
            conv_norm: self.floats(&name("norm_conv.weight"), &[d])?,
            widen: self.linear(name("conv.pointwise_conv1"), 2 * d, d, true)?,
            depth,
            depth_bias,
            conv_out: self.linear(name("conv.pointwise_conv2"), d, d, true)?,
        })
    }

    fn decoder_layer(&mut self, c: &Config, i: usize) -> Result<DecoderLayer, Error> {
        let c = &c.decoder;
        let (d, keys) = (c.width, c.key_heads * c.head);
        let name = |s: &str| format!("transf_decoder._decoder.layers.{i}.{s}");
        let norm = |s: &str, n: usize| self.floats(&name(&format!("{s}_norm.weight")), &[n]);
        let (self_norm, cross_norm, feed_norm) = (norm("self", d)?, norm("cross", d)?, norm("ffn", d)?);
        let (query_norm, key_norm) = (norm("self_attention.q", c.head)?, norm("self_attention.k", c.head)?);
        let (cross_query_norm, cross_key_norm) = (norm("cross_attention.q", c.head)?, norm("cross_attention.k", c.head)?);
        let of = |s: &str, n: usize| (name(&format!("{s}_proj")), n);
        Ok(DecoderLayer {
            self_norm,
            query_norm,
            key_norm,
            ask: self.join(d, false, &[of("self_attention.q", d), of("self_attention.k", keys), of("self_attention.v", keys)])?,
            self_out: self.join(d, false, &[of("self_attention.o", d)])?,
            cross_norm,
            cross_query_norm,
            cross_key_norm,
            cross_ask: self.join(d, false, &[of("cross_attention.q", d)])?,
            cross_keys: self.join(d, false, &[of("cross_attention.k", d), of("cross_attention.v", d)])?,
            cross_out: self.join(d, false, &[of("cross_attention.o", d)])?,
            feed_norm,
            feed_up: self.join(d, false, &[of("ffn.gate", c.inner), of("ffn.up", c.inner)])?,
            feed_down: self.join(c.inner, false, &[of("ffn.down", d)])?,
        })
    }

    fn boundary(&mut self, c: &Config) -> Result<Boundary, Error> {
        let name = |s: &str| format!("aux_ctc.boundary_head.{s}");
        let block = |i: usize| -> Result<BoundaryBlock, Error> {
            let part = |s: &str| name(&format!("blocks.{i}.{s}"));
            Ok(BoundaryBlock {
                norm: Small {
                    weights: self.floats(&part("norm.weight"), &[BOUNDARY])?,
                    bias: self.floats(&part("norm.bias"), &[BOUNDARY])?,
                },
                conv: self.small(&part("conv"), &[BOUNDARY, BOUNDARY, 5], SMALL)?,
                point: self.small(&part("pw"), &[BOUNDARY, BOUNDARY, 1], SMALL)?,
            })
        };
        Ok(Boundary {
            mel: self.small(&name("mel_proj"), &[BOUNDARY, BANDS, 5], SMALL)?,
            sub: self.floats(&name("sub"), &[8, BOUNDARY])?,
            blocks: [block(0)?, block(1)?, block(2)?, block(3)?],
            out: self.small(&name("out"), &[2, BOUNDARY, 1], SMALL)?,
            encoder: self.linear(name("enc_proj"), BOUNDARY, c.width, true)?,
        })
    }

    /// The letter head is named after the layer that it listens to, so it is found by the start of its name. There is one.
    fn labels(&self, c: &Config) -> Result<Labels, Error> {
        let names: Vec<_> = self.file.names("aux_ctc.heads.").filter_map(|n| n.strip_suffix(".weight")).collect();
        let &[name] = &names[..] else { return Err(Error::Model(format!("model.safetensors has {} letter heads, not one", names.len()))) };
        let t = self.file.get(&format!("{name}.weight"), &[c.labels, c.width, 1])?;
        let weights = t.read()?.into_iter().map(u16::from_le_bytes).collect();
        Ok(Labels { width: c.width, weights, bias: self.floats(&format!("{name}.bias"), &[c.labels])? })
    }

    fn load(mut self, config: Config, team: &mut Team) -> Result<Model, Error> {
        let c = &config;
        let d = &c.decoder;
        let stem = self.stem(c)?;
        let layers = (0..c.layers).map(|i| self.encoder_layer(c, i)).collect::<Result<_, _>>()?;
        let norm = self.floats("encoder.final_norm.weight", &[c.width])?;
        let bridge = self.linear("transf_decoder._decoder.encoder_bridge".into(), d.width, c.width, false)?;
        let tokens = self.linear("transf_decoder._decoder.embedding.token_embedding".into(), d.tokens, d.width, false)?;
        let decoder = (0..d.layers).map(|i| self.decoder_layer(c, i)).collect::<Result<_, _>>()?;
        let decoder_norm = self.floats("transf_decoder._decoder.final_norm.weight", &[d.width])?;
        let labels = self.labels(c)?;
        let boundary = self.boundary(c)?;
        let pack = self.pack(team)?;
        Ok(Model { stem, layers, norm, bridge, tokens, decoder, decoder_norm, labels, boundary, pack, config })
    }

    /// Copies all weights of products into the order in which they are used. Straight from the file they would come in bits of 200 bytes,
    /// each from another page.
    fn pack(&self, team: &mut Team) -> Result<Buffer<u16>, Error> {
        let mut buffer = Buffer::new(self.size, Pages::Huge).ok_or(Error::Memory)?;
        let to = buffer.share();
        let mut pieces = vec![];
        for (i, job) in self.jobs.iter().enumerate() {
            let nq = job.size.0 / 4;
            for q in 0..4 {
                pieces.extend((0..nq).step_by(PACK).map(|j| (i, q, (j, (j + PACK).min(nq)))));
            }
        }
        let failed = Mutex::new(None);
        team.run(&|w| {
            let mut rows = vec![];
            while let Some(i) = w.take(pieces.len()) {
                let (job, q, (j0, j1)) = pieces[i];
                let job = &self.jobs[job];
                let first = q * (job.size.0 / 4);
                rows.clear();
                if let Err(e) = job.read(first + j0, j1 - j0, &mut rows) {
                    *failed.lock().unwrap() = Some(e);
                    continue;
                }
                let k = job.size.1;
                // SAFETY: every piece has other outputs, or another place in the buffer.
                unsafe { pack(to, job.at, job.size, q, (j0, j1), |r| &rows[(r - first - j0) * k..][..k]) };
            }
        })
        .map_err(Error::Internal)?;
        if let Some(e) = failed.into_inner().unwrap() {
            return Err(Error::Io(e));
        }
        Ok(buffer)
    }
}

#[cfg(test)]
mod tests;
