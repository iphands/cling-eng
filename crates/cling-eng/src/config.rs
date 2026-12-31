//! The sizes of a model, from its `config.json`.
#![forbid(unsafe_code)]

use serde_json::Value;

use crate::error::Error;

/// Bands of the spectrogram.
pub const BANDS: usize = 128;
/// Channels of the first convolutions.
pub const CHANNELS: usize = 256;
/// Channels of the head that finds word boundaries.
pub const BOUNDARY: usize = 256;
/// Bands times channels that are left after the first convolutions: what goes into the encoder's width.
pub const STEM: usize = BANDS / 8 * CHANNELS;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The encoder: its width, layers, heads, the size of a head, and the width inside the feed-forward steps.
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    pub head: usize,
    pub inner: usize,
    pub decoder: DecoderConfig,
    /// Letter pieces that the timing head tells apart.
    pub labels: usize,
    /// The layers, counted from 0, after which the letter head and the word boundary head listen.
    pub label_layer: usize,
    pub boundary_layer: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecoderConfig {
    pub width: usize,
    pub layers: usize,
    /// Heads that ask, and heads of keys and values in self-attention.
    pub heads: usize,
    pub key_heads: usize,
    pub head: usize,
    pub inner: usize,
    pub tokens: usize,
    /// The first token of all, and the one that ends a text.
    pub start: usize,
    pub end: usize,
}

impl Config {
    /// Tokens before any text.
    pub const PROMPT: usize = 6;
}

impl DecoderConfig {
    /// The start, and then: context, transcript, punctuation and capitals, verbatim, English. See `context/model.md`.
    pub fn prompt(&self) -> [u32; Config::PROMPT] {
        [self.start as u32, 7, 4, 5, 221, 62]
    }
}

/// A place in the settings, for messages that say where something is wrong.
struct At<'a> {
    all: &'a Value,
    part: &'a str,
}

impl At<'_> {
    fn get(&self, name: &str) -> Option<&Value> {
        let part = if self.part.is_empty() { Some(self.all) } else { self.all.get(self.part) };
        part?.get(name).filter(|v| !v.is_null())
    }
    fn wrong(&self, name: &str, why: &str) -> Error {
        let dot = if self.part.is_empty() { "" } else { "." };
        Error::Model(format!("config.json: {}{dot}{name} {why}", self.part))
    }
    /// A size: from 1 to 65,536, so that a few of them multiplied can't overflow.
    fn size(&self, name: &str) -> Result<usize, Error> {
        let v = self.get(name).ok_or_else(|| self.wrong(name, "is missing"))?;
        v.as_u64().filter(|v| (1..=1 << 16).contains(v)).map(|v| v as usize).ok_or_else(|| self.wrong(name, "is not a size that can be"))
    }
    /// Something that is built in. If it isn't mentioned, that is fine.
    fn fixed(&self, name: &str, value: Value) -> Result<(), Error> {
        match self.get(name) {
            Some(v) if *v != value => Err(self.wrong(name, &format!("has to be {value}"))),
            _ => Ok(()),
        }
    }
}

impl Config {
    pub fn read(text: &[u8]) -> Result<Config, Error> {
        let all: Value = serde_json::from_slice(text).map_err(|e| Error::Model(format!("config.json can't be read: {e}")))?;
        let at = |part| At { all: &all, part };
        let (top, e, d, a) = (at(""), at("encoder_config"), at("decoder_config"), at("alignment_head_config"));
        top.fixed("model_type", "cohere_asr_v2".into()).map_err(|_| Error::Model("this is not a Cohere Transcribe 2.0 model".into()))?;
        for (part, name, value) in [
            (&e, "hidden_act", Value::from("silu")),
            (&e, "subsampling_act", "silu".into()),
            (&e, "conv_kernel_size", 9.into()),
            (&e, "subsampling_factor", 8.into()),
            (&e, "subsampling_conv_channels", CHANNELS.into()),
            (&e, "subsampling_conv_kernel_size", 3.into()),
            (&e, "subsampling_conv_stride", 2.into()),
            (&e, "num_mel_bins", BANDS.into()),
            (&e, "feed_forward_residual_scale", 0.5.into()),
            (&e, "rms_norm_eps", 2.44140625e-10.into()),
            (&e, "qk_norm", true.into()),
            (&d, "hidden_act", "silu".into()),
            (&d, "rms_norm_eps", 2.44140625e-10.into()),
            (&a, "hidden_size", BOUNDARY.into()),
            (&a, "kernel_size", 5.into()),
            (&a, "word_boundary_dilations", vec![1, 2, 4, 8].into()),
            (&a, "hidden_act", "gelu".into()),
            (&top, "tie_word_embeddings", true.into()),
        ] {
            part.fixed(name, value)?;
        }
        for part in ["encoder_config", "decoder_config"] {
            let rope = all.get(part).and_then(|p| p.get("rope_parameters")).cloned().unwrap_or(Value::Null);
            let rope = At { all: &rope, part: "" };
            if rope.fixed("rope_theta", 10000.0.into()).is_err() || rope.fixed("rope_type", "default".into()).is_err() {
                return Err(at(part).wrong("rope_parameters", "has to be the default with 10000"));
            }
        }
        let c = Config {
            width: e.size("hidden_size")?,
            layers: e.size("num_hidden_layers")?,
            heads: e.size("num_attention_heads")?,
            head: e.size("hidden_size")? / e.size("num_attention_heads")?,
            inner: e.size("intermediate_size")?,
            decoder: DecoderConfig {
                width: d.size("hidden_size")?,
                layers: d.size("num_hidden_layers")?,
                heads: d.size("num_attention_heads")?,
                key_heads: d.size("num_key_value_heads")?,
                head: d.size("head_dim")?,
                inner: d.size("intermediate_size")?,
                tokens: d.size("vocab_size")?,
                start: top.size("decoder_start_token_id")?,
                end: d.size("eos_token_id")?,
            },
            labels: a.size("vocab_size")?,
            label_layer: a.size("word_timestamp_layer")?,
            boundary_layer: a.size("word_boundary_layer")?,
        };
        c.check()?;
        Ok(c)
    }

    /// What the code relies on, apart from the sizes of products, which are checked when those are made.
    fn check(&self) -> Result<(), Error> {
        let d = &self.decoder;
        for (right, what) in [
            (self.width.is_multiple_of(32), "the encoder's width has to divide by 32"),
            (
                self.heads * self.head == self.width && self.head.is_multiple_of(8),
                "the encoder's heads have to share its width evenly, in steps of 8",
            ),
            (d.head.is_multiple_of(8), "the size of a head in the decoder has to divide by 8"),
            (d.heads * d.head == d.width, "the decoder's heads have to share its width evenly"),
            (d.heads.is_multiple_of(d.key_heads), "the decoder's heads have to share the keys evenly"),
            (self.layers <= 1000 && d.layers <= 1000, "there are too many layers"),
            (self.label_layer < self.layers && self.boundary_layer < self.layers, "the timing heads listen to a layer that isn't there"),
            (
                d.prompt().iter().all(|&t| (t as usize) < d.tokens) && d.end < d.tokens,
                "the first tokens or the last aren't in the vocabulary",
            ),
        ] {
            if !right {
                return Err(Error::Model(format!("config.json: {what}")));
            }
        }
        Ok(())
    }
}
