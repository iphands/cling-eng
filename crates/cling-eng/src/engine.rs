//! From chunks of sound to tokens: batches through the encoder, pools of them through the decoder. See `context/architecture.md`.
#![forbid(unsafe_code)]
#![allow(dead_code)] // until there is a public interface

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use crate::batch::Queue;
use crate::config::BANDS;
use crate::decoder::{self, Decoder, Job, Written};
use crate::encoder::{self, Encoder, Heard};
use crate::error::Error;
use crate::frontend::{frames, mels, Frontend};
use crate::kernel::{Kernel, KernelChoice};
use crate::model::Model;
use crate::team::{cores, Team};

/// Batches that are written down together, and how many can be kept: those that stragglers still need, too.
const POOL: usize = 8;
const STORES: usize = POOL + 4;

/// A piece of a recording, of 35 seconds at most.
#[derive(Clone, Copy)]
pub struct Chunk<'a> {
    pub sound: &'a [f32],
    /// The most tokens for it.
    pub most: usize,
}

/// What came of a chunk. With fewer than 2 rows of spectrogram there is nothing in it, and it is complete.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkHeard {
    pub written: Written,
    pub mels: usize,
    pub frames: usize,
    /// `[frame][width]`, for the letter head.
    pub letters: Vec<f32>,
}

/// Seconds in each part.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Spent {
    pub spectrograms: f64,
    pub encoder: f64,
    pub decoder: f64,
}

pub struct Core {
    pub model: Model,
    pub kernel: Kernel,
    pub team: Team,
    frontend: Frontend,
    encoder: Encoder,
    decoder: Decoder,
    /// What the encoder made of whole batches, and for how many chunks of each it is still needed.
    stores: Vec<Heard>,
    users: Vec<usize>,
    /// Panels in a batch.
    panels: usize,
    pub spent: Spent,
}

impl Core {
    pub fn open(folder: &Path, threads: Option<usize>, kernel: KernelChoice, panels: usize) -> Result<Core, Error> {
        let kernel = Kernel::choose(kernel).map_err(|e| Error::Internal(e.to_string()))?;
        let threads = threads.unwrap_or_else(cores);
        let model = Model::open(folder, &mut Team::new(threads, 0, 4).map_err(Error::Io)?)?;
        let c = &model.config;
        let scratch = encoder::scratch(c).max(decoder::scratch(c));
        Ok(Core {
            kernel,
            team: Team::new(threads, scratch, encoder::steps(c).max(decoder::steps(c))).map_err(Error::Io)?,
            frontend: Frontend::new(),
            encoder: Encoder::new(c, panels).ok_or(Error::Memory)?,
            decoder: Decoder::new(c).ok_or(Error::Memory)?,
            stores: vec![],
            users: vec![],
            panels,
            spent: Spent::default(),
            model,
        })
    }

    /// Any number of chunks. The results are in the same order.
    pub fn hear(&mut self, chunks: &[Chunk]) -> Result<Vec<ChunkHeard>, Error> {
        let result = self.hear_all(chunks);
        if result.is_err() {
            self.decoder.stop();
            self.users.fill(0);
        }
        result
    }

    fn hear_all(&mut self, chunks: &[Chunk]) -> Result<Vec<ChunkHeard>, Error> {
        let mut heard: Vec<ChunkHeard> = chunks
            .iter()
            .map(|c| {
                let mels = if mels(c.sound.len()) < 2 || c.most == 0 { 0 } else { mels(c.sound.len()) };
                ChunkHeard { written: Written { ended: true, ..Written::default() }, mels, frames: frames(mels), letters: vec![] }
            })
            .collect();
        let mut queue = Queue::new(heard.iter().map(|h| h.frames));
        let (mut jobs, mut batches) = (vec![], 0);
        while !queue.is_empty() {
            let batch = queue.next(self.panels);
            let store = self.empty_store()?;
            self.encode(chunks, &batch, store)?;
            for (i, &id) in batch.iter().enumerate() {
                heard[id].letters = self.stores[store].letters(i).to_vec();
                jobs.push(Job { id, store, chunk: i, most: chunks[id].most });
            }
            batches += 1;
            if batches == POOL || queue.is_empty() {
                self.decode(std::mem::take(&mut jobs), !queue.is_empty(), &mut heard)?;
                batches = 0;
            }
        }
        Ok(heard)
    }

    fn empty_store(&mut self) -> Result<usize, Error> {
        if let Some(i) = self.users.iter().position(|&n| n == 0) {
            return Ok(i);
        }
        if self.stores.len() == STORES {
            return Err(Error::Internal("no store is empty".into()));
        }
        self.stores.push(Heard::new(&self.model.config, self.panels).ok_or(Error::Memory)?);
        self.users.push(0);
        Ok(self.stores.len() - 1)
    }

    /// Spectrograms, one chunk for each thread, and then all of them through the encoder.
    fn encode(&mut self, chunks: &[Chunk], batch: &[usize], store: usize) -> Result<(), Error> {
        let start = Instant::now();
        let spectrograms: Vec<Mutex<Vec<f32>>> = batch.iter().map(|_| Mutex::default()).collect();
        self.team
            .run(&|w| {
                while let Some(i) = w.take(batch.len()) {
                    let sound = chunks[batch[i]].sound;
                    let mut mel = vec![0.0; mels(sound.len()) * BANDS];
                    self.frontend.spectrogram(self.kernel, sound, &mut mel);
                    *spectrograms[i].lock().unwrap() = mel;
                }
            })
            .map_err(Error::Internal)?;
        let spectrograms: Vec<Vec<f32>> = spectrograms.into_iter().map(|m| m.into_inner().unwrap()).collect();
        let middle = Instant::now();
        self.spent.spectrograms += (middle - start).as_secs_f64();
        let all: Vec<&[f32]> = spectrograms.iter().map(|m| &m[..]).collect();
        self.encoder.run((&self.model, self.kernel), &mut self.team, &all, &mut self.stores[store], None)?;
        self.users[store] = batch.len();
        self.spent.encoder += middle.elapsed().as_secs_f64();
        Ok(())
    }

    fn decode(&mut self, mut jobs: Vec<Job>, more: bool, heard: &mut [ChunkHeard]) -> Result<(), Error> {
        let start = Instant::now();
        jobs.sort_by_key(|j| (std::cmp::Reverse(heard[j.id].frames), j.id));
        let model = (&self.model, self.kernel);
        let users = &mut self.users;
        let mut done = |job: Job, written| {
            heard[job.id].written = written;
            users[job.store] -= 1;
        };
        self.decoder.run(model, &mut self.team, &self.stores, jobs.into(), more, &mut done)?;
        // stragglers that are in the way of the next lot
        let empty = STORES - self.users.iter().filter(|&&n| n > 0).count();
        if more && empty < POOL {
            let users = &mut self.users;
            self.decoder.run(model, &mut self.team, &self.stores, Default::default(), false, |job, written| {
                heard[job.id].written = written;
                users[job.store] -= 1;
            })?;
        }
        self.spent.decoder += start.elapsed().as_secs_f64();
        Ok(())
    }
}

#[cfg(test)]
mod tests;
