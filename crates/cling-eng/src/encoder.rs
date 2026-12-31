//! The encoder, a Conformer: spectrograms in, one vector for every 80 ms out, for a batch of chunks at once. Nearly all the work of the
//! engine is in here. See `context/encoder.md`.
//!
//! Everything lies in panels, `[panel][channel][24 frames]`, and the chunks end to end in one long row of frames. A chunk may begin and
//! end in the middle of a panel. Where that matters, the work goes by *pairs*, a chunk and a panel, and each writes only its own lanes.
//!
//! The order of all operations is that of the C engine, so the bits are too.
#![allow(dead_code)] // until the engine is there

use std::ops::Range;

use crate::config::{Config, BANDS, BOUNDARY, CHANNELS, STEM};
use crate::error::Error;
use crate::frontend::{frames, MOST_FRAMES};
use crate::kernel::{Kernel, FR};
use crate::maths::{self, panel, panel_mut, F8};
use crate::memory::{Buffer, Pages, Shared};
use crate::model::{EncoderLayer, Feed, Linear, Model, Small};
use crate::product::{self, multiply, Panels};
use crate::team::{Team, Worker};

/// Frames of the first convolutions that a worker does at a time, and the rows of the two stages before that this takes.
const BLOCK: usize = 12;
const ROWS1: usize = 4 * BLOCK + 4;
const ROWS2: usize = 2 * BLOCK + 1;

/// The most panels in a batch, and the most chunks.
pub const MOST_PANELS: usize = 80;
pub const MOST_CHUNKS: usize = 96;

/// Called with a stage's name, the chunk's number in the batch, and `[frame][number]`. For tests.
pub type Peek<'a> = &'a (dyn Fn(&str, usize, &[f32]) + Sync);

/// Where a chunk is in its batch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    /// Its first frame, and how many it has.
    pub at: usize,
    pub frames: usize,
}

/// What is kept of a batch: for the decoder, and for the word times.
pub struct Heard {
    pub places: Vec<Place>,
    width: usize,
    layers: usize,
    heads: usize,
    head: usize,
    /// After the layer that the letter head listens to, `[frame][width]`.
    letters: Buffer<f32>,
    /// For the word boundary head, `[frame][BOUNDARY]`.
    boundary: Buffer<f32>,
    /// What the decoder looks at: `[layer][keys, values][head][frame][head size]` for each chunk, in 16 bits, with a scale for each frame and
    /// head. A token has to read all of it, from memory: this is half as much as `f32`, and as good.
    keys: Buffer<i16>,
    scales: Buffer<f32>,
}

impl Heard {
    pub fn new(c: &Config, panels: usize) -> Option<Heard> {
        let (d, n) = (&c.decoder, panels * FR);
        let parts = d.layers * 2 * d.heads;
        Some(Heard {
            places: vec![],
            width: c.width,
            layers: d.layers,
            heads: d.heads,
            head: d.head,
            letters: Buffer::new(n * c.width, Pages::Huge)?,
            boundary: Buffer::new(n * BOUNDARY, Pages::Huge)?,
            keys: Buffer::new(n * parts * d.head, Pages::Huge)?,
            scales: Buffer::new(n * parts, Pages::Huge)?,
        })
    }
    pub fn letters(&self, chunk: usize) -> &[f32] {
        let p = self.places[chunk];
        &self.letters[p.at * self.width..][..p.frames * self.width]
    }
    pub fn boundary(&self, chunk: usize) -> &[f32] {
        let p = self.places[chunk];
        &self.boundary[p.at * BOUNDARY..][..p.frames * BOUNDARY]
    }
    fn part(&self, layer: usize, values: bool, head: usize) -> usize {
        (layer * 2 + values as usize) * self.heads + head
    }
    /// Where `part` of a chunk begins, counted in frames.
    fn frame_of(p: Place, parts: usize, part: usize) -> usize {
        p.at * parts + part * p.frames
    }
    /// The keys or the values of a layer and head: `[frame][head size]`, and the scale of each frame.
    pub fn keys(&self, chunk: usize, layer: usize, values: bool, head: usize) -> (&[i16], &[f32]) {
        let p = self.places[chunk];
        let at = Heard::frame_of(p, self.layers * 2 * self.heads, self.part(layer, values, head));
        (&self.keys[at * self.head..][..p.frames * self.head], &self.scales[at..][..p.frames])
    }
}

/// The memory for a batch on its way through.
pub struct Encoder {
    panels: usize,
    slabs: [Buffer<f32>; 2],
    /// The frames, and room for the in-between results of each step.
    x: Buffer<f32>,
    z: Buffer<f32>,
    h: Buffer<f32>,
    kv: Buffer<f32>,
    /// For the place of each frame in its chunk, `[panel][head size / 2][24]`.
    cos: Buffer<f32>,
    sin: Buffer<f32>,
    /// What comes out, in the decoder's width.
    out: Buffer<f32>,
}

/// Numbers in a row of `h`.
fn wide(c: &Config) -> usize {
    STEM.max(2 * c.inner).max(3 * c.width).max(2 * c.decoder.width)
}

/// Numbers that each worker needs of its own.
pub fn scratch(c: &Config) -> usize {
    let stem = (ROWS1 * BANDS / 2 + 2 * ROWS2 * BANDS / 4 + BLOCK * BANDS / 8 + 2 * FR) * CHANNELS;
    let attention = (MOST_FRAMES + 11 + c.head + 2) * FR;
    product::SCRATCH.max(stem).max(attention).max(MOST_FRAMES * c.decoder.head)
}

/// More steps than the program can have.
pub fn steps(c: &Config) -> usize {
    let product = 51;
    c.layers * (10 * product + 20) + (3 + c.decoder.layers) * product + 4 * c.decoder.layers + 40
}

impl Encoder {
    /// `None` if there isn't enough memory.
    pub fn new(c: &Config, panels: usize) -> Option<Encoder> {
        let n = panels * FR;
        let new = |len| Buffer::new(len, Pages::Huge);
        Some(Encoder {
            panels,
            slabs: [new(product::SLAB)?, new(product::SLAB)?],
            x: new(n * c.width)?,
            z: new(n * c.width)?,
            h: new(n * wide(c))?,
            kv: new((n + 8 * MOST_CHUNKS) * 2 * c.heads * (c.head + 2))?,
            cos: new(n * c.head / 2)?,
            sin: new(n * c.head / 2)?,
            out: new(n * c.decoder.width)?,
        })
    }

    /// Runs a batch: a spectrogram for each chunk, `[row][band]`. All frames together have to fit into the panels.
    pub fn run(
        &mut self,
        (model, kernel): (&Model, Kernel),
        team: &mut Team,
        mels: &[&[f32]],
        heard: &mut Heard,
        peek: Option<Peek>,
    ) -> Result<(), Error> {
        let mut at = 0;
        heard.places.clear();
        for mel in mels {
            let frames = frames(mel.len() / BANDS);
            assert!(mel.len().is_multiple_of(BANDS) && frames > 0 && frames <= MOST_FRAMES);
            heard.places.push(Place { at, frames });
            at += frames;
        }
        let panels = at.div_ceil(FR);
        assert!(panels > 0 && panels <= self.panels && mels.len() <= MOST_CHUNKS);
        assert!(heard.letters.len() >= panels * FR * model.config.width);
        let mut pairs = vec![];
        for (i, p) in heard.places.iter().enumerate() {
            pairs.extend((p.at / FR..(p.at + p.frames).div_ceil(FR)).map(|panel| Pair::new(i, *p, panel)));
        }
        let [s0, s1] = &mut self.slabs;
        let run = Run {
            c: &model.config,
            m: model,
            kernel,
            mels,
            places: &heard.places,
            pairs: &pairs,
            panels,
            slabs: [s0.share(), s1.share()],
            x: self.x.share(),
            z: self.z.share(),
            h: self.h.share(),
            kv: self.kv.share(),
            cos: self.cos.share(),
            sin: self.sin.share(),
            out: self.out.share(),
            letters: heard.letters.share(),
            boundary: heard.boundary.share(),
            keys: heard.keys.share(),
            scales: heard.scales.share(),
            peek,
        };
        team.run(&|w| run.program(w)).map_err(Error::Internal)
    }
}

/// A chunk and a panel that it has frames in: lanes `a` up to `b`.
struct Pair {
    chunk: usize,
    panel: usize,
    a: usize,
    b: usize,
}

impl Pair {
    fn new(chunk: usize, p: Place, panel: usize) -> Pair {
        let first = panel * FR;
        Pair { chunk, panel, a: p.at.saturating_sub(first), b: (p.at + p.frames - first).min(FR) }
    }
}

/// All that the program works with.
struct Run<'a> {
    c: &'a Config,
    m: &'a Model,
    kernel: Kernel,
    mels: &'a [&'a [f32]],
    places: &'a [Place],
    pairs: &'a [Pair],
    panels: usize,
    slabs: [Shared<'a, f32>; 2],
    x: Shared<'a, f32>,
    z: Shared<'a, f32>,
    h: Shared<'a, f32>,
    kv: Shared<'a, f32>,
    cos: Shared<'a, f32>,
    sin: Shared<'a, f32>,
    out: Shared<'a, f32>,
    letters: Shared<'a, f32>,
    boundary: Shared<'a, f32>,
    keys: Shared<'a, i16>,
    scales: Shared<'a, f32>,
    peek: Option<Peek<'a>>,
}

/// Numbers `n` of panel `p`, where each panel has `width` rows.
fn whole(p: usize, width: usize) -> Range<usize> {
    p * width * FR..(p + 1) * width * FR
}
/// Rows `at` up to `at + n` of panel `p`.
fn some(p: usize, width: usize, at: usize, n: usize) -> Range<usize> {
    (p * width + at) * FR..(p * width + at + n) * FR
}

impl Run<'_> {
    /// `y = x W'` for the whole batch. The outputs go to rows `at` and on of panels with `to.1` rows.
    ///
    /// # Safety
    /// Every worker comes here, and until the step is over nobody else writes to `from` or uses `to`.
    unsafe fn product(&self, w: &mut Worker, l: &Linear, from: (Shared<f32>, usize), to: (Shared<f32>, usize), at: usize) {
        let x = Panels { buffer: from.0, from: 0, step: from.1 * FR };
        let y = Panels { buffer: to.0, from: at * FR, step: to.1 * FR };
        // SAFETY: the caller promises it for x and y; the slabs are used for nothing but products.
        unsafe { multiply(w, self.kernel, &self.slabs, &self.m.weights(l), x, y, self.panels) }
    }

    /// `z = norm(x)`
    fn norm(&self, w: &mut Worker, weight: &[f32]) {
        let d = self.c.width;
        while let Some(p) = w.take(self.panels) {
            // SAFETY: each piece writes to another panel of `z`, and nobody writes to `x` in this step.
            let (to, x) = unsafe { (self.z.slice_mut(whole(p, d)), self.x.slice(whole(p, d))) };
            self.kernel.run(
                #[inline(always)]
                || maths::norm(to, x, weight),
            );
        }
    }

    /// `x += (y + bias) * scale`
    fn add(&self, w: &mut Worker, y: Shared<f32>, bias: Option<&[f32]>, scale: f32) {
        let d = self.c.width;
        while let Some(p) = w.take(self.panels) {
            // SAFETY: each piece writes to another panel of `x`, and nobody writes to `y`, which is `z` or `h`, in this step.
            let (x, y) = unsafe { (self.x.slice_mut(whole(p, d)), y.slice(whole(p, d))) };
            self.kernel.run(
                #[inline(always)]
                || maths::add(x, y, bias, scale),
            );
        }
    }

    fn program(&self, w: &mut Worker) {
        let (c, m) = (self.c, self.m);
        self.places_in_time(w);
        self.stem(w);
        self.look(w, "sub", self.x, c.width);
        for (n, l) in m.layers.iter().enumerate() {
            self.feed(w, &l.feed[0]);
            if n == 0 {
                self.look(w, "ff1", self.x, c.width);
            }
            self.attention(w, l);
            if n == 0 {
                self.look(w, "att", self.x, c.width);
            }
            self.convolution(w, l);
            if n == 0 {
                self.look(w, "conv", self.x, c.width);
            }
            self.feed(w, &l.feed[1]);
            if n == c.label_layer {
                self.keep(w, self.x, c.width, self.letters);
            }
            if n == c.boundary_layer {
                // SAFETY: nobody uses `h` for anything else until its rows are copied.
                unsafe { self.product(w, &m.boundary.encoder, (self.x, c.width), (self.h, BOUNDARY), 0) };
                self.keep(w, self.h, BOUNDARY, self.boundary);
            }
            for (at, name) in [(0, "layer0"), (8, "layer8"), (c.layers - 1, "last")] {
                if n == at {
                    self.look(w, name, self.x, c.width);
                }
            }
        }
        self.norm(w, &m.norm);
        self.look(w, "enc", self.z, c.width);
        // SAFETY: `out` is only used after this.
        unsafe { self.product(w, &m.bridge, (self.z, c.width), (self.out, c.decoder.width), 0) };
        self.look(w, "bridge", self.out, c.decoder.width);
        self.for_the_decoder(w);
    }

    fn look(&self, w: &mut Worker, name: &str, x: Shared<f32>, width: usize) {
        let Some(peek) = self.peek else { return };
        while let Some(i) = w.take(self.places.len()) {
            let mut y = vec![0.0; self.places[i].frames * width];
            // SAFETY: nobody writes to `x` in this step.
            unsafe { rows(self.places[i], x, width, 0, &mut y, width) };
            peek(name, i, &y);
        }
    }

    /// Copies each chunk's frames to where they are kept, one after another instead of side by side.
    fn keep(&self, w: &mut Worker, x: Shared<f32>, width: usize, to: Shared<f32>) {
        while let Some(i) = w.take(self.places.len()) {
            let p = self.places[i];
            // SAFETY: each piece writes another chunk's frames, and nobody writes to `x` in this step.
            unsafe { rows(p, x, width, 0, to.slice_mut(p.at * width..(p.at + p.frames) * width), width) };
        }
    }

    /// The angles for the place of each frame in its chunk.
    fn places_in_time(&self, w: &mut Worker) {
        let half = self.c.head / 2;
        while let Some(p) = w.take(self.panels) {
            for part in [self.cos, self.sin] {
                // SAFETY: each piece has another panel.
                unsafe { part.slice_mut(whole(p, half)) }.fill(0.0);
            }
        }
        while let Some(i) = w.take(self.pairs.len()) {
            let p = &self.pairs[i];
            let first = p.panel * FR + p.a - self.places[p.chunk].at;
            for k in 0..half {
                let turns = 1.0 / 10000f32.powf((2 * k) as f32 / self.c.head as f32);
                let row = (p.panel * half + k) * FR;
                // SAFETY: each pair has lanes of its own.
                let (co, si) = unsafe { (self.cos.slice_mut(row + p.a..row + p.b), self.sin.slice_mut(row + p.a..row + p.b)) };
                for (t, (co, si)) in co.iter_mut().zip(si).enumerate() {
                    let angle = (first + t) as f32 * turns;
                    (*co, *si) = (angle.cos(), angle.sin());
                }
            }
        }
    }

    fn feed(&self, w: &mut Worker, f: &Feed) {
        let (d, n) = (self.c.width, self.c.inner);
        self.norm(w, &f.norm);
        // SAFETY: nobody uses `h` for anything else until it is gone through again. Gate and up are two steps, on other rows.
        unsafe {
            self.product(w, &f.gate, (self.z, d), (self.h, 2 * n), 0);
            self.product(w, &f.up, (self.z, d), (self.h, 2 * n), n);
        }
        let biases = f.gate.bias.as_deref().zip(f.up.bias.as_deref());
        while let Some(p) = w.take(self.panels) {
            // SAFETY: each piece has another panel.
            let h = unsafe { self.h.slice_mut(whole(p, 2 * n)) };
            self.kernel.run(
                #[inline(always)]
                || maths::gate(h, biases),
            );
        }
        // SAFETY: `z` isn't needed any more, and nobody writes to `h` until the step is over.
        unsafe { self.product(w, &f.down, (self.h, 2 * n), (self.z, d), 0) };
        self.add(w, self.z, f.down.bias.as_deref(), 0.5);
    }

    // ---- attention ----

    /// Numbers for the keys, or the values, of one head of a chunk.
    fn part_size(&self, chunk: usize) -> usize {
        (self.places[chunk].frames + 8) * (self.c.head + 2)
    }
    /// Where those are in `kv`.
    fn part_of(&self, chunk: usize, head: usize, values: bool) -> Range<usize> {
        let n = self.part_size(chunk);
        let before = (self.places[chunk].at + 8 * chunk) * (self.c.head + 2) * 2 * self.c.heads;
        let at = before + (head * 2 + values as usize) * n;
        at..at + n
    }

    fn attention(&self, w: &mut Worker, l: &EncoderLayer) {
        let (d, heads, size) = (self.c.width, self.c.heads, self.c.head);
        self.norm(w, &l.attention_norm);
        // SAFETY: nobody uses `h` for anything else until attention is over.
        unsafe { self.product(w, &l.ask, (self.z, d), (self.h, 3 * d), 0) };
        while let Some(p) = w.take(self.panels) {
            // SAFETY: each piece has another panel, and nobody writes to the angles in this step.
            let (h, co, si) =
                unsafe { (self.h.slice_mut(whole(p, 3 * d)), self.cos.slice(whole(p, size / 2)), self.sin.slice(whole(p, size / 2))) };
            self.kernel.run(
                #[inline(always)]
                || {
                    for (i, q) in h[..2 * d * FR].chunks_exact_mut(size * FR).enumerate() {
                        let (norm, scale) = if i < heads { (&l.query_norm, 1.0 / (size as f32).sqrt()) } else { (&l.key_norm, 1.0) };
                        maths::norm_here(q, norm);
                        turn(q, co, si, scale);
                    }
                },
            );
        }
        while let Some(i) = w.take(self.places.len() * heads) {
            self.keys_and_values(i / heads, i % heads);
        }
        while let Some(i) = w.take(self.pairs.len() * heads) {
            self.attend(&self.pairs[i / heads], i % heads, w.scratch());
        }
        // SAFETY: `h` isn't needed any more, and nobody writes to `z` until the step is over.
        unsafe { self.product(w, &l.attention_out, (self.z, d), (self.h, d), 0) };
        self.add(w, self.h, l.attention_out.bias.as_deref(), 1.0);
    }

    /// Keys go to `[frame / 3][channel][3]` and values to `[channel / 3][frame][3]`: both are then the weights in a product.
    fn keys_and_values(&self, chunk: usize, head: usize) {
        let (d, size, place) = (self.c.width, self.c.head, self.places[chunk]);
        let t8 = place.frames.next_multiple_of(8);
        // SAFETY: each piece has another chunk or head.
        let (keys, values) =
            unsafe { (self.kv.slice_mut(self.part_of(chunk, head, false)), self.kv.slice_mut(self.part_of(chunk, head, true))) };
        // what is beyond the chunk or the head is 0
        keys[(place.frames / 3) * 3 * size..place.frames.next_multiple_of(3) * size].fill(0.0);
        values[..size.next_multiple_of(3) * t8].fill(0.0);
        for pair in self.pairs.iter().filter(|p| p.chunk == chunk) {
            // SAFETY: nobody writes to `h` in this step.
            let row = |at: usize| unsafe { self.h.slice(some(pair.panel, 3 * d, at, size)) };
            let (k, v) = (row(d + head * size), row(2 * d + head * size));
            let first = pair.panel * FR + pair.a - place.at;
            for c in 0..size {
                let (k, v) = (&k[c * FR..][pair.a..pair.b], &v[c * FR..][pair.a..pair.b]);
                let to = &mut values[c / 3 * 3 * t8 + first * 3 + c % 3..];
                for (to, v) in to.iter_mut().step_by(3).zip(v) {
                    *to = *v;
                }
                for (t, k) in (first..).zip(k) {
                    keys[t / 3 * 3 * size + c * 3 + t % 3] = *k;
                }
            }
        }
    }

    /// What the frames of a chunk in one panel find in all of the chunk, by one head.
    fn attend(&self, pair: &Pair, head: usize, scratch: &mut [f32]) {
        let (d, size) = (self.c.width, self.c.head);
        let t = self.places[pair.chunk].frames;
        let (t3, t8, size3) = (t.next_multiple_of(3), t.next_multiple_of(8), size.next_multiple_of(3));
        // SAFETY: nobody writes to `h` or `kv` in this step.
        let (q, keys, values) = unsafe {
            (
                self.h.slice(some(pair.panel, 3 * d, head * size, size)),
                self.kv.slice(self.part_of(pair.chunk, head, false)),
                self.kv.slice(self.part_of(pair.chunk, head, true)),
            )
        };
        let (scores, found) = scratch.split_at_mut((MOST_FRAMES + 11) * FR);
        let found = &mut found[..size3 * FR];
        let scores = &mut scores[..t3.max(t8) * FR];
        scores.fill(0.0);
        self.kernel.rows(size, t3, FR, keys, q, scores);
        let mut whole = [F8::ZERO; 3];
        self.kernel.run(
            #[inline(always)]
            || whole = softmax(&mut scores[..t * FR]),
        );
        scores[t * FR..].fill(0.0);
        found.fill(0.0);
        self.kernel.rows(t8, size3, FR, values, scores, found);
        self.kernel.run(
            #[inline(always)]
            || {
                let part = whole.map(
                    #[inline(always)]
                    |s| F8::ONE / s,
                );
                for x in &mut panel_mut(found)[..size] {
                    for v in 0..3 {
                        x[v] = (F8(x[v]) * part[v]).0;
                    }
                }
            },
        );
        // SAFETY: other pairs have other lanes, other pieces with the same pair other heads.
        unsafe { put(self.z, (pair.panel * d + head * size) * FR, pair, &found[..size * FR]) };
    }

    // ---- the convolution over 9 frames ----

    fn convolution(&self, w: &mut Worker, l: &EncoderLayer) {
        let d = self.c.width;
        self.norm(w, &l.conv_norm);
        // SAFETY: nobody uses `h` for anything else until it is gone through again.
        unsafe { self.product(w, &l.widen, (self.z, d), (self.h, 2 * d), 0) };
        let bias = l.widen.bias.as_deref().unwrap_or(&[]);
        while let Some(p) = w.take(self.panels) {
            // SAFETY: each piece writes to another panel of `z`, and nobody writes to `h` in this step.
            let (z, h) = unsafe { (self.z.slice_mut(whole(p, d)), self.h.slice(whole(p, 2 * d))) };
            self.kernel.run(
                #[inline(always)]
                || {
                    let (a, b) = panel(h).split_at(d);
                    let (bias_a, bias_b) = bias.split_at(d);
                    for ((((z, a), b), ba), bb) in panel_mut(z).iter_mut().zip(a).zip(b).zip(bias_a).zip(bias_b) {
                        for v in 0..3 {
                            z[v] = ((F8(a[v]) + F8::all(*ba)) * (F8(b[v]) + F8::all(*bb)).sigmoid()).0;
                        }
                    }
                },
            );
        }
        while let Some(i) = w.take(self.pairs.len()) {
            let to = &mut w.scratch()[..d * FR];
            self.along(&self.pairs[i], l, to);
            // SAFETY: other pairs have other lanes.
            unsafe { put(self.h, self.pairs[i].panel * d * FR, &self.pairs[i], to) };
        }
        // SAFETY: `z` isn't needed any more, and nobody writes to `h` until the step is over.
        unsafe { self.product(w, &l.conv_out, (self.h, d), (self.z, d), 0) };
        self.add(w, self.z, l.conv_out.bias.as_deref(), 1.0);
    }

    /// Each channel by itself, 4 frames back and 4 ahead, with zeros beyond the chunk; then SiLU.
    fn along(&self, pair: &Pair, l: &EncoderLayer, to: &mut [f32]) {
        let (d, place) = (self.c.width, self.places[pair.chunk]);
        let (p, end) = (pair.panel, place.at + place.frames);
        // lanes that the chunk has in the panels before and after, of the 4 next to this one
        let before = if pair.a == 0 { (p * FR - place.at).min(4) } else { 0 };
        let after = end.saturating_sub((p + 1) * FR).min(4);
        // SAFETY: nobody writes to `z` in this step.
        let x = |p: usize| unsafe { self.z.slice(whole(p, d)) };
        let here = x(p);
        let (last, next) = (if before > 0 { x(p - 1) } else { here }, if after > 0 { x(p + 1) } else { here });
        self.kernel.run(
            #[inline(always)]
            || {
                let rows =
                    panel_mut(to).iter_mut().zip(here.as_chunks::<FR>().0).zip(last.as_chunks::<FR>().0).zip(next.as_chunks::<FR>().0);
                for ((((to, here), last), next), (w, bias)) in rows.zip(l.depth.as_chunks::<9>().0.iter().zip(&l.depth_bias)) {
                    let mut r = [0f32; FR + 8];
                    r[4 + pair.a..4 + pair.b].copy_from_slice(&here[pair.a..pair.b]);
                    r[4 - before..4].copy_from_slice(&last[FR - before..]);
                    r[4 + FR..4 + FR + after].copy_from_slice(&next[..after]);
                    for v in 0..3 {
                        let mut s = F8::all(*bias);
                        for (j, w) in w.iter().enumerate() {
                            s = s + F8::all(*w) * F8(*r[v * 8 + j..].first_chunk().unwrap());
                        }
                        to[v] = s.silu().0;
                    }
                }
            },
        );
    }

    // ---- the first convolutions, 8 rows of the spectrogram into one frame ----

    fn stem(&self, w: &mut Worker) {
        let (d, m) = (self.c.width, &self.m.stem);
        while let Some(p) = w.take(self.panels) {
            // SAFETY: each piece has another panel.
            unsafe { self.h.slice_mut(whole(p, STEM)) }.fill(0.0);
        }
        let blocks: usize = self.places.iter().map(|p| p.frames.div_ceil(BLOCK)).sum();
        while let Some(mut b) = w.take(blocks) {
            let mut chunk = 0;
            while b >= self.places[chunk].frames.div_ceil(BLOCK) {
                b -= self.places[chunk].frames.div_ceil(BLOCK);
                chunk += 1;
            }
            let frames = b * BLOCK..((b + 1) * BLOCK).min(self.places[chunk].frames);
            self.shrink(chunk, frames, w.scratch());
        }
        // SAFETY: nobody writes to `h` until the step is over, and `x` is only used after it.
        unsafe { self.product(w, &m.out, (self.h, STEM), (self.x, d), 0) };
        let bias = m.out.bias.as_deref().unwrap_or(&[]);
        while let Some(p) = w.take(self.panels) {
            // SAFETY: each piece has another panel.
            let x = unsafe { self.x.slice_mut(whole(p, d)) };
            self.kernel.run(
                #[inline(always)]
                || {
                    for (x, b) in panel_mut(x).iter_mut().zip(bias) {
                        for x in x {
                            *x = (F8(*x) + F8::all(*b)).0;
                        }
                    }
                },
            );
        }
    }

    /// Some frames of a chunk, from its spectrogram to `h`. It works out just the rows of the stages before that these need; rows outside
    /// of the chunk count as zero.
    fn shrink(&self, chunk: usize, frames: Range<usize>, scratch: &mut [f32]) {
        const C: usize = CHANNELS;
        const WIDE: [usize; 4] = [BANDS, BANDS / 2, BANDS / 4, BANDS / 8];
        let (mel, m, kernel) = (self.mels[chunk], &self.m.stem, self.kernel);
        let rows = mel.len() / BANDS;
        let (t1, t2) = (rows.div_ceil(2), rows.div_ceil(2).div_ceil(2));
        let before = |r: &Range<usize>, most: usize| (2 * r.start).saturating_sub(1)..(2 * r.end).min(most);
        let seconds = before(&frames, t2);
        let firsts = before(&seconds, t1);
        let (one, rest) = scratch.split_at_mut(ROWS1 * WIDE[1] * C);
        let (two, rest) = rest.split_at_mut(ROWS2 * WIDE[2] * C);
        let (three, rest) = rest.split_at_mut(BLOCK * WIDE[3] * C);
        let mixing = &mut rest[..2 * FR * C];

        // from 1 channel to all
        for (to, r) in one.as_chunks_mut::<{ WIDE[1] * C }>().0.iter_mut().zip(firsts.clone()) {
            kernel.run(
                #[inline(always)]
                || {
                    for (f, to) in to.as_chunks_mut::<C>().0.iter_mut().enumerate() {
                        to.copy_from_slice(&m.depth[0].bias);
                        for (n, w) in m.depth[0].weights.as_chunks::<C>().0.iter().enumerate() {
                            let (row, band) = (2 * r + n / 3, 2 * f + n % 3); // each one too many, for what comes before the first
                            if !(1..=rows).contains(&row) || !(1..=BANDS).contains(&band) {
                                continue;
                            }
                            let x = mel[(row - 1) * BANDS + band - 1];
                            for (to, w) in to.iter_mut().zip(w) {
                                *to += x * w;
                            }
                        }
                        activate(to, None);
                    }
                },
            );
        }
        let stage = |all: &[f32], have: &Range<usize>, wide: usize, r: usize, to: &mut [f32], s: &Small| {
            // the row before, the one itself and the one after, if the chunk has them
            let row =
                |u: usize| (2 * r + u).checked_sub(1).filter(|r| have.contains(r)).map(|r| &all[(r - have.start) * wide * C..][..wide * C]);
            let from = [row(0), row(1), row(2)];
            kernel.run(
                #[inline(always)]
                || thin(to, &from, wide, s),
            );
        };
        for (to, r) in two.as_chunks_mut::<{ WIDE[2] * C }>().0.iter_mut().zip(seconds.clone()) {
            stage(one, &firsts, WIDE[1], r, to, &m.depth[1]);
        }
        mix(kernel, &mut two[..seconds.len() * WIDE[2] * C], &m.point[0], mixing);
        for (to, r) in three.as_chunks_mut::<{ WIDE[3] * C }>().0.iter_mut().zip(frames.clone()) {
            stage(two, &seconds, WIDE[2], r, to, &m.depth[2]);
        }
        mix(kernel, &mut three[..frames.len() * WIDE[3] * C], &m.point[1], mixing);

        for (x, t) in three.as_chunks::<{ WIDE[3] * C }>().0.iter().zip(frames) {
            let f = self.places[chunk].at + t;
            for c in 0..C {
                for g in 0..WIDE[3] {
                    let at = (f / FR * STEM + c * WIDE[3] + g) * FR + f % FR;
                    // SAFETY: each piece has other frames.
                    let to = unsafe { self.h.slice_mut(at..at + 1) };
                    to[0] = x[g * C + c];
                }
            }
        }
    }

    /// What the decoder looks at, which stays the same for all that it writes: the keys and values of all its layers.
    fn for_the_decoder(&self, w: &mut Worker) {
        let d = &self.c.decoder;
        let parts = d.layers * 2 * d.heads;
        for (n, l) in self.m.decoder.iter().enumerate() {
            // SAFETY: nobody uses `h` for anything else until its rows are copied.
            unsafe { self.product(w, &l.cross_keys, (self.out, d.width), (self.h, 2 * d.width), 0) };
            while let Some(p) = w.take(self.panels) {
                // SAFETY: each piece has another panel.
                let keys = unsafe { self.h.slice_mut(some(p, 2 * d.width, 0, d.width)) };
                self.kernel.run(
                    #[inline(always)]
                    || {
                        keys.chunks_exact_mut(d.head * FR).for_each(
                            #[inline(always)]
                            |k| maths::norm_here(k, &l.cross_key_norm),
                        )
                    },
                );
            }
            // the values come after the keys
            while let Some(i) = w.take(self.places.len() * 2 * d.heads) {
                let (place, part) = (self.places[i / (2 * d.heads)], i % (2 * d.heads));
                let x = &mut w.scratch()[..place.frames * d.head];
                let at = Heard::frame_of(place, parts, n * 2 * d.heads + part);
                // SAFETY: nobody writes to `h` in this step, and each piece has another chunk or another part of its keys and values.
                let (to, scales) = unsafe {
                    rows(place, self.h, 2 * d.width, part * d.head, x, d.head);
                    (self.keys.slice_mut(at * d.head..(at + place.frames) * d.head), self.scales.slice_mut(at..at + place.frames))
                };
                self.kernel.run(
                    #[inline(always)]
                    || {
                        for ((x, to), scale) in x.chunks_exact(d.head).zip(to.chunks_exact_mut(d.head)).zip(scales) {
                            *scale = shorten(x, to);
                        }
                    },
                );
            }
        }
    }
}

/// `x`, 8 numbers at a time, as whole ones of 16 bits. Gives what to multiply them with to have `x` again.
#[inline(always)]
fn shorten(x: &[f32], to: &mut [i16]) -> f32 {
    /// 1.5 * 2^23: a small number added to it is rounded to the nearest whole one, which is then in the lowest bits.
    const WHOLE: f32 = 12_582_912.0;
    let x = x.as_chunks::<8>().0;
    let mut most = F8::all(1e-30);
    for x in x {
        most = F8(*x).map(f32::abs).max(most);
    }
    let most = most.0.iter().fold(1e-30f32, |a, &b| if b > a { b } else { a });
    let f = F8::all(32767.0 / most);
    for (to, x) in to.as_chunks_mut::<8>().0.iter_mut().zip(x) {
        let y = F8(*x) * f + F8::all(WHOLE);
        for i in 0..8 {
            to[i] = y.0[i].to_bits() as i16;
        }
    }
    most / 32767.0
}

/// A chunk's frames one after another instead of side by side, `[frame][n]`: of `x` with `width` rows in a panel, those from `first` on.
///
/// # Safety
/// Nobody writes to the chunk's panels of `x` meanwhile.
unsafe fn rows(p: Place, x: Shared<f32>, width: usize, first: usize, to: &mut [f32], n: usize) {
    assert!(first + n <= width && to.len() == p.frames * n);
    let mut t = 0;
    while t < p.frames {
        let (at, lane) = ((p.at + t) / FR, (p.at + t) % FR);
        let lanes = (FR - lane).min(p.frames - t);
        // SAFETY: the caller promises that nobody writes to it.
        let x = unsafe { x.slice(some(at, width, first, n)) };
        for (d, x) in x.as_chunks::<FR>().0.iter().enumerate() {
            for (l, x) in x[lane..lane + lanes].iter().enumerate() {
                to[(t + l) * n + d] = *x;
            }
        }
        t += lanes;
    }
}

/// Copies the lanes of a pair from rows of a panel to the same lanes of rows that begin at `at`.
///
/// # Safety
/// Nobody else uses those lanes of those rows meanwhile.
unsafe fn put(to: Shared<f32>, at: usize, pair: &Pair, from: &[f32]) {
    if (pair.a, pair.b) == (0, FR) {
        // SAFETY: all lanes are the pair's own, so the caller promises it for all.
        unsafe { to.slice_mut(at..at + from.len()) }.copy_from_slice(from);
        return;
    }
    for (i, from) in from.as_chunks::<FR>().0.iter().enumerate() {
        let row = at + i * FR;
        // SAFETY: just the lanes that the caller promises.
        unsafe { to.slice_mut(row + pair.a..row + pair.b) }.copy_from_slice(&from[pair.a..pair.b]);
    }
}

/// Rotary places: the first half of the channels and the second turn around each other, by the frame's place. Times `scale`.
#[inline(always)]
pub fn turn(q: &mut [f32], co: &[f32], si: &[f32], scale: f32) {
    let q = panel_mut(q);
    let half = q.len() / 2;
    let (a, b) = q.split_at_mut(half);
    let s = F8::all(scale);
    for (((a, b), co), si) in a.iter_mut().zip(b).zip(panel(co)).zip(panel(si)) {
        for v in 0..3 {
            let (x, y) = (F8(a[v]), F8(b[v]));
            let (c, n) = (F8(co[v]) * s, F8(si[v]) * s);
            a[v] = (x * c - y * n).0;
            b[v] = (y * c + x * n).0;
        }
    }
}

/// Down the columns, but without dividing: gives the sums.
#[inline(always)]
fn softmax(scores: &mut [f32]) -> [F8; 3] {
    let scores = panel_mut(scores);
    let mut most = scores[0].map(F8);
    for s in &scores[1..] {
        for v in 0..3 {
            most[v] = most[v].max(F8(s[v]));
        }
    }
    let mut sum = [F8::ZERO; 3];
    for s in scores {
        for v in 0..3 {
            let y = (F8(s[v]) - most[v]).exp();
            sum[v] = sum[v] + y;
            s[v] = y.0;
        }
    }
    sum
}

/// `silu(x + bias)`
#[inline(always)]
fn activate(x: &mut [f32; CHANNELS], bias: Option<&[f32]>) {
    match bias {
        Some(bias) => {
            for (x, b) in x.as_chunks_mut::<8>().0.iter_mut().zip(bias.as_chunks::<8>().0) {
                *x = (F8(*x) + F8(*b)).silu().0;
            }
        }
        None => {
            for x in x.as_chunks_mut::<8>().0 {
                *x = (F8(*x) + F8::ZERO).silu().0;
            }
        }
    }
}

/// Each channel by itself, over 3 by 3 points, every second row and point: one row, from three of `wide` points.
#[inline(always)]
fn thin(to: &mut [f32], from: &[Option<&[f32]>; 3], wide: usize, s: &Small) {
    const C: usize = CHANNELS;
    let weights = s.weights.as_chunks::<C>().0;
    for (f, to) in to.as_chunks_mut::<C>().0.iter_mut().enumerate() {
        to.copy_from_slice(&s.bias);
        for (n, w) in weights.iter().enumerate() {
            let point = 2 * f + n % 3; // one too many
            let Some(row) = from[n / 3] else { continue };
            if point < 1 || point > wide {
                continue;
            }
            for ((to, x), w) in to.iter_mut().zip(&row[(point - 1) * C..point * C]).zip(w) {
                *to += x * w;
            }
        }
    }
}

/// The channels of every point times a matrix, plus the bias, and SiLU.
fn mix(kernel: Kernel, x: &mut [f32], s: &Small, scratch: &mut [f32]) {
    const C: usize = CHANNELS;
    let (p, q) = scratch.split_at_mut(FR * C);
    for x in x.as_chunks_mut::<C>().0.chunks_mut(FR) {
        p.fill(0.0);
        q.fill(0.0);
        for (c, p) in p.as_chunks_mut::<FR>().0.iter_mut().enumerate() {
            for (p, x) in p.iter_mut().zip(x.iter()) {
                *p = x[c];
            }
        }
        kernel.rows(C, C, FR, &s.weights, p, q);
        for (c, q) in q.as_chunks::<FR>().0.iter().enumerate() {
            for (q, x) in q.iter().zip(x.iter_mut()) {
                x[c] = *q;
            }
        }
        kernel.run(
            #[inline(always)]
            || {
                x.iter_mut().for_each(
                    #[inline(always)]
                    |x| activate(x, Some(&s.bias)),
                )
            },
        );
    }
}

#[cfg(test)]
mod tests;
