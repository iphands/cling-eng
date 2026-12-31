//! The decoder: writes the text, a token at a time for each chunk, for up to 96 chunks at once. When one is done, the next takes its
//! place. See `context/decoder.md`.
//!
//! A step works on *lanes*, which lie in panels as the frames do in the encoder: one for each chunk that is writing, and six for one that
//! begins, for the fixed tokens before any text. The order of all operations is that of the C engine, so the bits are too.
#![allow(dead_code)] // until the engine is there

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use crate::config::Config;
use crate::encoder::{turn, Heard};
use crate::error::Error;
use crate::frontend::{MOST_FRAMES, MOST_TOKENS};
use crate::kernel::{Kernel, FR};
use crate::maths::{self, panel, F8};
use crate::memory::{Buffer, Pages, Shared};
use crate::model::{DecoderLayer, Linear, Model};
use crate::product::{self, few, Panels};
use crate::team::{Team, Worker};

/// The most lanes in a step, and so the most chunks at once.
pub const LANES: usize = 4 * FR;
/// Tokens before the text, and the places that a chunk can use up.
const BEFORE: usize = Config::PROMPT;
const PLACES: usize = MOST_TOKENS + BEFORE;
/// With no more chunks than this still writing, they wait for the next lot, if there is one: a step for 3 takes as long as one for 24.
const STRAGGLERS: usize = FR;

/// A chunk to be written down.
#[derive(Clone, Copy, Debug)]
pub struct Job {
    /// Whatever the caller knows it by.
    pub id: usize,
    /// Which `Heard`, and which chunk in that.
    pub store: usize,
    pub chunk: usize,
    /// It is stopped at so many tokens.
    pub most: usize,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Written {
    pub tokens: Vec<u32>,
    /// How likely each was.
    pub chances: Vec<f32>,
    /// It came to its end, and wasn't stopped at the most tokens.
    pub ended: bool,
}

struct Slot {
    job: Job,
    written: Written,
    /// The token that it reads next, and its place.
    token: u32,
    next: usize,
}

struct Lane {
    slot: usize,
    at: usize,
    token: u32,
    /// Which of the results it is, if what comes after it matters.
    out: Option<usize>,
}

pub struct Decoder {
    slots: Vec<Option<Slot>>,
    /// `[slot][layer][keys, values][head][place][head size]`. Most of it is never used.
    kv: Buffer<f32>,
    x: Buffer<f32>,
    z: Buffer<f32>,
    h: Buffer<f32>,
    y: Buffer<f32>,
    /// Angles for the places of tokens, `[place][head size / 2]`, and for each lane, `[panel][head size / 2][24]`.
    angles: [Vec<f32>; 2],
    cos: Buffer<f32>,
    sin: Buffer<f32>,
    best: Vec<AtomicU32>,
    chance: Vec<AtomicU32>,
}

/// Rows in a panel of `h`.
fn wide(c: &Config) -> usize {
    let d = &c.decoder;
    (d.width + 2 * d.key_heads * d.head).max(2 * d.inner)
}
/// Numbers that a slot stores.
fn slot_size(c: &Config) -> usize {
    c.decoder.layers * 2 * c.decoder.key_heads * PLACES * c.decoder.head
}

/// Numbers that each worker needs of its own.
pub fn scratch(c: &Config) -> usize {
    product::SCRATCH.max(PLACES + MOST_FRAMES + 16 + 2 * c.decoder.width)
}
/// More steps than the program can have.
pub fn steps(c: &Config) -> usize {
    c.decoder.layers * 20 + 10
}

impl Decoder {
    /// `None` if there isn't enough memory.
    pub fn new(c: &Config) -> Option<Decoder> {
        let d = &c.decoder;
        let new = |rows: usize| Buffer::new(LANES * rows, Pages::Huge);
        let angle = |f: fn(f32) -> f32| {
            let turns = |k: usize| 1.0 / 10000f32.powf((2 * k) as f32 / d.head as f32);
            (0..PLACES).flat_map(|p| (0..d.head / 2).map(move |k| f(p as f32 * turns(k)))).collect()
        };
        Some(Decoder {
            slots: (0..LANES).map(|_| None).collect(),
            kv: Buffer::new(LANES * slot_size(c), Pages::Small)?,
            x: new(d.width)?,
            z: new(d.width)?,
            h: new(wide(c))?,
            y: new(d.tokens)?,
            angles: [angle(f32::cos), angle(f32::sin)],
            cos: new(d.head / 2)?,
            sin: new(d.head / 2)?,
            best: (0..LANES).map(|_| AtomicU32::new(0)).collect(),
            chance: (0..LANES).map(|_| AtomicU32::new(0)).collect(),
        })
    }

    /// Writes down all of `jobs`, in this order, and gives each to `done` when it is. If there is `more` to come, the last few stay for the
    /// next call, and so does what the encoder made for them.
    pub fn run(
        &mut self,
        (model, kernel): (&Model, Kernel),
        team: &mut Team,
        heard: &[Heard],
        mut jobs: VecDeque<Job>,
        more: bool,
        mut done: impl FnMut(Job, Written),
    ) -> Result<(), Error> {
        let c = &model.config.decoder;
        let prompt = c.prompt();
        loop {
            let mut lanes: Vec<Lane> = Vec::with_capacity(LANES);
            let mut outs = 0;
            let mut out = || {
                outs += 1;
                Some(outs - 1)
            };
            for (i, s) in self.slots.iter().enumerate() {
                lanes.extend(s.iter().map(|s| Lane { slot: i, at: s.next, token: s.token, out: out() }));
            }
            for (i, s) in self.slots.iter_mut().enumerate() {
                if s.is_some() || lanes.len() + BEFORE > LANES {
                    continue;
                }
                let Some(mut job) = jobs.pop_front() else { break };
                job.most = job.most.clamp(1, MOST_TOKENS);
                lanes.extend(prompt.iter().enumerate().map(|(at, &token)| Lane {
                    slot: i,
                    at,
                    token,
                    out: if at + 1 == BEFORE { out() } else { None },
                }));
                *s = Some(Slot { job, written: Written::default(), token: 0, next: BEFORE });
            }
            let active = self.slots.iter().flatten().count();
            if active == 0 || more && jobs.is_empty() && active <= STRAGGLERS {
                return Ok(());
            }
            self.step((model, kernel), team, heard, &lanes, outs)?;
            for l in &lanes {
                let Some(o) = l.out else { continue };
                let s = self.slots[l.slot].as_mut().expect("a lane has a slot");
                s.next = l.at + 1;
                s.token = self.best[o].load(Relaxed);
                let end = s.token as usize == c.end;
                if !end {
                    s.written.tokens.push(s.token);
                    s.written.chances.push(f32::from_bits(self.chance[o].load(Relaxed)));
                }
                if end || s.written.tokens.len() == s.job.most {
                    let mut s = self.slots[l.slot].take().expect("the same");
                    s.written.ended = end;
                    done(s.job, s.written);
                }
            }
        }
    }

    /// Forgets the chunks that are still being written, after an error.
    pub fn stop(&mut self) {
        self.slots.iter_mut().for_each(|s| *s = None);
    }

    fn step(&mut self, (m, kernel): (&Model, Kernel), team: &mut Team, heard: &[Heard], lanes: &[Lane], outs: usize) -> Result<(), Error> {
        let looks_at = |l: &Lane| {
            let job = &self.slots[l.slot].as_ref().expect("a lane has a slot").job;
            (&heard[job.store], job.chunk)
        };
        let run = Run {
            c: &m.config,
            m,
            kernel,
            lanes,
            outs,
            panels: lanes.len().div_ceil(FR),
            heard: lanes.iter().map(looks_at).collect(),
            kv: self.kv.share(),
            x: self.x.share(),
            z: self.z.share(),
            h: self.h.share(),
            y: self.y.share(),
            angles: &self.angles,
            cos: self.cos.share(),
            sin: self.sin.share(),
            best: &self.best,
            chance: &self.chance,
        };
        team.run(&|w| run.program(w)).map_err(Error::Internal)
    }
}

/// All that the program works with.
struct Run<'a> {
    c: &'a Config,
    m: &'a Model,
    kernel: Kernel,
    lanes: &'a [Lane],
    outs: usize,
    panels: usize,
    /// What the encoder heard, for each lane.
    heard: Vec<(&'a Heard, usize)>,
    kv: Shared<'a, f32>,
    x: Shared<'a, f32>,
    z: Shared<'a, f32>,
    h: Shared<'a, f32>,
    y: Shared<'a, f32>,
    angles: &'a [Vec<f32>; 2],
    cos: Shared<'a, f32>,
    sin: Shared<'a, f32>,
    best: &'a [AtomicU32],
    chance: &'a [AtomicU32],
}

/// Rows `at` up to `at + n` of panel `p`, where each panel has `width` rows.
fn some(p: usize, width: usize, at: usize, n: usize) -> Range<usize> {
    (p * width + at) * FR..(p * width + at + n) * FR
}

/// One lane out of rows of a panel.
fn lane_of(x: &[f32], lane: usize, to: &mut [f32]) {
    for (to, x) in to.iter_mut().zip(x.as_chunks::<FR>().0) {
        *to = x[lane % FR];
    }
}
fn lane_to(x: &mut [f32], lane: usize, from: &[f32]) {
    for (x, from) in x.as_chunks_mut::<FR>().0.iter_mut().zip(from) {
        x[lane % FR] = *from;
    }
}

impl Run<'_> {
    /// `y = x W'` for the first `lanes` lanes. Panels have `from.1` and `to.1` rows.
    ///
    /// # Safety
    /// Every worker comes here, and until the step is over nobody else writes to `from` or uses `to`.
    unsafe fn product(&self, w: &mut Worker, l: &Linear, from: (Shared<f32>, usize), to: (Shared<f32>, usize), lanes: usize) {
        let x = Panels { buffer: from.0, from: 0, step: from.1 * FR };
        let y = Panels { buffer: to.0, from: 0, step: to.1 * FR };
        // SAFETY: the caller promises it.
        unsafe { few(w, self.kernel, &self.m.weights(l), x, y, lanes) }
    }

    /// The lanes of panel `p`, with their numbers.
    fn lanes_of(&self, p: usize) -> impl Iterator<Item = (usize, &Lane)> {
        self.lanes.iter().enumerate().skip(p * FR).take(FR)
    }

    /// Where a slot's keys or values are, of one layer and head, for `places` places.
    fn stored(&self, slot: usize, layer: usize, values: bool, head: usize, places: Range<usize>) -> Range<usize> {
        let d = &self.c.decoder;
        let at = slot * slot_size(self.c) + ((layer * 2 + values as usize) * d.key_heads + head) * PLACES * d.head;
        at + places.start * d.head..at + places.end * d.head
    }

    fn program(&self, w: &mut Worker) {
        let (d, m) = (&self.c.decoder, self.m);
        let n = self.lanes.len();
        self.tokens(w);
        for (y, l) in m.decoder.iter().enumerate() {
            self.to_itself(w, l, y);
            self.to_the_sound(w, l, y);
            let (wide, inner) = (2 * d.inner, d.width);
            // SAFETY: nobody uses `h` for anything else until the next product is over.
            unsafe { self.product(w, &l.feed_up, (self.z, inner), (self.h, wide), n) };
            while let Some(p) = w.take(self.panels) {
                // SAFETY: each piece has another panel.
                let h = unsafe { self.h.slice_mut(some(p, wide, 0, wide)) };
                self.kernel.run(
                    #[inline(always)]
                    || maths::gate(h, None),
                );
            }
            // SAFETY: `z` isn't needed any more, and nobody writes to `h` until the step is over.
            unsafe { self.product(w, &l.feed_down, (self.h, wide), (self.z, inner), n) };
            self.add(w, self.z, None);
        }
        self.choose(w);
    }

    /// Each lane's token, and the angles for its place.
    fn tokens(&self, w: &mut Worker) {
        let (d, half) = (self.c.decoder.width, self.c.decoder.head / 2);
        while let Some(p) = w.take(self.panels) {
            let [x, _, co, si] = [(self.x, d), (self.z, d), (self.cos, half), (self.sin, half)].map(|(b, n)| {
                // SAFETY: each piece has another panel of each.
                let part = unsafe { b.slice_mut(some(p, n, 0, n)) };
                part.fill(0.0); // the lanes that nobody has must not hold anything that does harm
                part
            });
            let row = &mut w.scratch()[..d];
            let table = self.m.weights(&self.m.tokens);
            for (i, l) in self.lanes_of(p) {
                table.row(l.token as usize, row);
                lane_to(x, i, row);
                lane_to(co, i, &self.angles[0][l.at * half..][..half]);
                lane_to(si, i, &self.angles[1][l.at * half..][..half]);
            }
        }
    }

    /// `x += y`, and then, if there is a weight, `z = norm(x)`.
    fn add(&self, w: &mut Worker, y: Shared<f32>, norm: Option<&[f32]>) {
        let d = self.c.decoder.width;
        while let Some(p) = w.take(self.panels) {
            let at = some(p, d, 0, d);
            // SAFETY: each piece has another panel. `y` is `h` or `z`, but `z` only without a norm; nobody writes to it otherwise.
            let (x, y) = unsafe { (self.x.slice_mut(at.clone()), y.slice(at.clone())) };
            self.kernel.run(
                #[inline(always)]
                || maths::add(x, y, None, 1.0),
            );
            if let Some(weight) = norm {
                // SAFETY: the same.
                let z = unsafe { self.z.slice_mut(at) };
                self.kernel.run(
                    #[inline(always)]
                    || maths::norm(z, x, weight),
                );
            }
        }
    }

    /// Self-attention: every lane looks at what its chunk has written, up to itself. Ends with `z = norm(x)` for the next.
    fn to_itself(&self, w: &mut Worker, l: &DecoderLayer, layer: usize) {
        let d = &self.c.decoder;
        let (n, size, wide) = (self.lanes.len(), d.head, d.width + 2 * d.key_heads * d.head);
        while let Some(p) = w.take(self.panels) {
            let at = some(p, d.width, 0, d.width);
            // SAFETY: each piece has another panel.
            let (z, x) = unsafe { (self.z.slice_mut(at.clone()), self.x.slice(at)) };
            self.kernel.run(
                #[inline(always)]
                || maths::norm(z, x, &l.self_norm),
            );
        }
        // SAFETY: nobody uses `h` for anything else until the next product.
        unsafe { self.product(w, &l.ask, (self.z, d.width), (self.h, wide), n) };
        while let Some(p) = w.take(self.panels) {
            // SAFETY: each piece has another panel; nobody writes to the angles in this step.
            let (h, co, si) = unsafe {
                (
                    self.h.slice_mut(some(p, wide, 0, wide)),
                    self.cos.slice(some(p, size / 2, 0, size / 2)),
                    self.sin.slice(some(p, size / 2, 0, size / 2)),
                )
            };
            self.kernel.run(
                #[inline(always)]
                || {
                    for (i, x) in h.chunks_exact_mut(size * FR).take(d.heads + d.key_heads).enumerate() {
                        maths::norm_here(x, if i < d.heads { &l.query_norm } else { &l.key_norm });
                        turn(x, co, si, 1.0);
                    }
                },
            );
            for (i, lane) in self.lanes_of(p) {
                for part in 0..2 * d.key_heads {
                    let to = self.stored(lane.slot, layer, part >= d.key_heads, part % d.key_heads, lane.at..lane.at + 1);
                    // SAFETY: no two lanes have the same slot and place.
                    let to = unsafe { self.kv.slice_mut(to) };
                    lane_of(&h[(d.width + part * size) * FR..], i, to);
                }
            }
        }
        while let Some(i) = w.take(n * d.heads) {
            let (lane, head) = (&self.lanes[i / d.heads], i % d.heads);
            // two neighbours that ask share keys and values
            let from = |values| self.stored(lane.slot, layer, values, head * d.key_heads / d.heads, 0..lane.at + 1);
            // SAFETY: nobody writes to what is stored in this step.
            let (keys, values) = unsafe { (self.kv.slice(from(false)), self.kv.slice(from(true))) };
            self.look(i / d.heads, head, wide, (keys, None), (values, None), w.scratch());
        }
        // SAFETY: `h` isn't needed any more, and nobody writes to `z` until the step is over.
        unsafe { self.product(w, &l.self_out, (self.z, d.width), (self.h, d.width), n) };
        self.add(w, self.h, Some(&l.cross_norm));
    }

    /// Cross-attention: every lane looks at all that the encoder made of its chunk. Ends with `z = norm(x)` for the next.
    fn to_the_sound(&self, w: &mut Worker, l: &DecoderLayer, layer: usize) {
        let d = &self.c.decoder;
        let n = self.lanes.len();
        // SAFETY: nobody uses `h` for anything else until the next product.
        unsafe { self.product(w, &l.cross_ask, (self.z, d.width), (self.h, d.width), n) };
        while let Some(p) = w.take(self.panels) {
            // SAFETY: each piece has another panel.
            let h = unsafe { self.h.slice_mut(some(p, d.width, 0, d.width)) };
            self.kernel.run(
                #[inline(always)]
                || {
                    for q in h.chunks_exact_mut(d.head * FR) {
                        maths::norm_here(q, &l.cross_query_norm);
                    }
                },
            );
        }
        while let Some(i) = w.take(n * d.heads) {
            let (lane, head) = (i / d.heads, i % d.heads);
            let (heard, chunk) = self.heard[lane];
            let (keys, by) = heard.keys(chunk, layer, false, head);
            let (values, by2) = heard.keys(chunk, layer, true, head);
            self.look(lane, head, d.width, (keys, Some(by)), (values, Some(by2)), w.scratch());
        }
        // SAFETY: `h` isn't needed any more, and nobody writes to `z` until the step is over.
        unsafe { self.product(w, &l.cross_out, (self.z, d.width), (self.h, d.width), n) };
        self.add(w, self.h, Some(&l.feed_norm));
    }

    /// One head of one lane: its query, from `h` with `wide` rows in a panel, and what it finds goes to `z`.
    fn look<T: Stored>(
        &self,
        lane: usize,
        head: usize,
        wide: usize,
        keys: (&[T], Option<&[f32]>),
        values: (&[T], Option<&[f32]>),
        scratch: &mut [f32],
    ) {
        let d = &self.c.decoder;
        let size = d.head;
        let (scores, rest) = scratch.split_at_mut(PLACES + MOST_FRAMES + 16);
        let (q, found) = rest.split_at_mut(size);
        let found = &mut found[..size];
        // SAFETY: nobody writes to `h` in this step.
        lane_of(unsafe { self.h.slice(some(lane / FR, wide, head * size, size)) }, lane, q);
        self.kernel.run(
            #[inline(always)]
            || attend(q, keys, values, found, scores),
        );
        let at = (lane / FR * d.width + head * size) * FR + lane % FR;
        for (i, x) in found.iter().enumerate() {
            // SAFETY: each piece has another lane or other rows.
            let to = unsafe { self.z.slice_mut(at + i * FR..at + i * FR + 1) };
            to[0] = *x;
        }
    }

    /// What comes next, for the lanes that are at the end of what they have.
    fn choose(&self, w: &mut Worker) {
        let d = &self.c.decoder;
        let row = |p| some(p, d.width, 0, d.width);
        while let Some(p) = w.take(self.panels) {
            // SAFETY: each piece has another panel.
            let (h, x) = unsafe { (self.h.slice_mut(row(p)), self.x.slice(row(p))) };
            self.kernel.run(
                #[inline(always)]
                || maths::norm(h, x, &self.m.decoder_norm),
            );
        }
        let panels = self.outs.div_ceil(FR);
        while w.take(1).is_some() {
            // SAFETY: there is only this one piece.
            let z = unsafe { self.z.slice_mut(0..panels * d.width * FR) };
            z.fill(0.0);
            let one = &mut w.scratch()[..d.width];
            for (i, l) in self.lanes.iter().enumerate() {
                let Some(o) = l.out else { continue };
                // SAFETY: nobody writes to `h` in this step.
                lane_of(unsafe { self.h.slice(row(i / FR)) }, i, one);
                lane_to(&mut z[row(o / FR)], o, one);
            }
        }
        // SAFETY: `y` is used for nothing else.
        unsafe { self.product(w, &self.m.tokens, (self.z, d.width), (self.y, d.tokens), self.outs) };
        while let Some(p) = w.take(panels) {
            // SAFETY: nobody writes to `y` in this step.
            let y = unsafe { self.y.slice(some(p, d.tokens, 0, d.tokens)) };
            let (mut top, mut all) = ([F8::ZERO; 3], [F8::ZERO; 3]);
            self.kernel.run(
                #[inline(always)]
                || (top, all) = likeliest(y),
            );
            for o in p * FR..self.outs.min((p + 1) * FR) {
                let (v, l) = (o % FR / 8, o % 8);
                // the lowest number, if several are the likeliest
                let best = y.as_chunks::<FR>().0.iter().position(|y| y[o % FR] == top[v].0[l]).unwrap_or(d.end);
                self.best[o].store(best as u32, Relaxed);
                self.chance[o].store((1.0 / all[v].0[l]).to_bits(), Relaxed);
            }
        }
    }
}

/// For each lane, the highest score, and the sum of `exp(score - highest)`.
#[inline(always)]
fn likeliest(y: &[f32]) -> ([F8; 3], [F8; 3]) {
    let y = panel(y);
    let (mut top, mut all) = (y[0].map(F8), [F8::ZERO; 3]);
    for v in 0..3 {
        for y in &y[1..] {
            top[v] = top[v].max(F8(y[v]));
        }
        for y in y {
            all[v] = all[v] + (F8(y[v]) - top[v]).exp();
        }
    }
    (top, all)
}

/// Keys and values, as they are, or as whole numbers of 16 bits.
trait Stored: Copy {
    fn eight(x: &[Self; 8]) -> F8;
}
impl Stored for f32 {
    #[inline(always)]
    fn eight(x: &[f32; 8]) -> F8 {
        F8(*x)
    }
}
impl Stored for i16 {
    #[inline(always)]
    fn eight(x: &[i16; 8]) -> F8 {
        let mut r = [0.0; 8];
        for i in 0..8 {
            r[i] = x[i] as f32;
        }
        F8(r)
    }
}

/// With four partial sums, which are needed to keep the processor busy, and to have the bits of the C engine.
#[inline(always)]
fn dot<T: Stored>(a: &[[f32; 8]], b: &[[T; 8]]) -> f32 {
    let mut s = [F8::ZERO; 4];
    let ((a, a1), (b, b1)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    for (a, b) in a.iter().zip(b) {
        for j in 0..4 {
            s[j] = s[j] + F8(a[j]) * T::eight(&b[j]);
        }
    }
    for (s, (a, b)) in s.iter_mut().zip(a1.iter().zip(b1)) {
        *s = *s + F8(*a) * T::eight(b);
    }
    ((s[0] + s[1]) + (s[2] + s[3])).sum()
}

/// A query looks at keys, `[place][size]`, and mixes their values. Both may have a scale for each place.
#[inline(always)]
fn attend<T: Stored>(q: &[f32], keys: (&[T], Option<&[f32]>), values: (&[T], Option<&[f32]>), to: &mut [f32], scores: &mut [f32]) {
    let size = q.len();
    let (q, n) = (q.as_chunks::<8>().0, keys.0.len() / size);
    let scale = 1.0 / (size as f32).sqrt();
    let mut most = f32::NEG_INFINITY;
    let scores = &mut scores[..n.next_multiple_of(8)];
    for (i, k) in keys.0.chunks_exact(size).enumerate() {
        let s = dot(q, k.as_chunks::<8>().0) * keys.1.map_or(scale, |by| scale * by[i]);
        if s > most {
            most = s;
        }
        scores[i] = s;
    }
    scores[n..].fill(f32::NEG_INFINITY); // which becomes 0
    let mut sum = F8::ZERO;
    for s in scores.as_chunks_mut::<8>().0 {
        let x = (F8(*s) - F8::all(most)).exp();
        sum = sum + x;
        *s = x.0;
    }
    let part = 1.0 / sum.sum();
    if let Some(by) = values.1 {
        for (s, by) in scores.iter_mut().zip(by) {
            *s *= by;
        }
    }
    // 8 vectors at a time stay in registers
    let mut at = 0;
    while at + 64 <= size {
        mix::<T, 8>(&scores[..n], values.0, size, at, part, to);
        at += 64;
    }
    while at < size {
        mix::<T, 1>(&scores[..n], values.0, size, at, part, to);
        at += 8;
    }
}

#[inline(always)]
fn mix<T: Stored, const N: usize>(scores: &[f32], values: &[T], size: usize, at: usize, part: f32, to: &mut [f32]) {
    let mut o = [F8::ZERO; N];
    for (s, v) in scores.iter().zip(values.chunks_exact(size)) {
        let v: &[[T; 8]; N] = v[at..].as_chunks::<8>().0.first_chunk().unwrap();
        for j in 0..N {
            o[j] = o[j] + F8::all(*s) * T::eight(&v[j]);
        }
    }
    for (to, o) in to[at..].as_chunks_mut::<8>().0.iter_mut().zip(o) {
        *to = (o * F8::all(part)).0;
    }
}

#[cfg(test)]
mod tests;
