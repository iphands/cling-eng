//! From recordings to text and word times: chunks go through the encoder in batches, and through the decoder in pools of those. See
//! `context/architecture.md`.
#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use crate::batch::Queue;
use crate::boundary;
use crate::config::BANDS;
use crate::decoder::{self, Decoder, Job, Written};
use crate::encoder::{self, Encoder, Heard as Kept, MOST_PANELS};
use crate::error::Error;
use crate::frontend::{cut, frames, mels, most_tokens, Frontend};
use crate::kernel::{Kernel, KernelChoice};
use crate::model::Model;
use crate::team::{cores, Team};
use crate::text::Text;
use crate::times::{times, Part};

/// How an engine is set up. The default is right for nearly all.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// Threads to work with. Without a number: one for each core, not counting those twice that can do two things at once.
    pub threads: Option<usize>,
    /// Which version of the inner loop. All give the same results.
    pub kernel: KernelChoice,
}

/// What was heard in a recording.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Heard {
    /// What was said.
    pub text: String,
    /// How likely the least certain token was, 0 to 1. 1 if nothing was said.
    pub certainty: f32,
    /// False if the text was stopped at the most tokens: the model was probably repeating itself.
    pub complete: bool,
    /// Every word that has a sound, in order. Empty or cut short if somebody speaks too fast to tell.
    pub words: Vec<Word>,
}

/// A word, and when it was said, in hundredths of a second from the start of the recording.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    /// As it is in the text, with its punctuation.
    pub text: String,
    /// When it begins.
    pub start: u32,
    /// When it is over.
    pub end: u32,
}

/// What an engine is made of.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Info {
    /// `small` for Transcribe 2.0 Nano, `large` for Transcribe 2.0, or else the size of its encoder.
    pub model: String,
    /// Which inner loop it uses: `asm`, `plain-avx` or `plain`.
    pub kernel: &'static str,
    /// How many threads it works with.
    pub threads: usize,
    /// Bytes that the weights take.
    pub weights: usize,
}

/// A model, loaded and ready. One job at a time, which uses all threads.
pub struct Engine {
    core: Core,
    text: Text,
}

/// Samples that are worked on together at most: an hour. What the timing needs of each chunk is kept until all of these are done.
const LOT: usize = 3600 * 16000;

/// Whatever is far beyond -1 to 1 isn't sound. Loudness makes no difference to the model, so numbers up to 32768 do as well; but from about
/// 1e18 on a spectrogram has infinities in it, and by way of sums of panels those would reach other recordings in the same batch.
const LOUDEST: f32 = 1e6;

impl Engine {
    /// `folder`: a model as it was published, with `config.json`, `model.safetensors`, `tokenizer.json` and
    /// `alignment_tokenizer/tokenizer.json`.
    pub fn open(folder: impl AsRef<Path>, options: Options) -> Result<Engine, Error> {
        let core = Core::open(folder.as_ref(), options.threads, options.kernel, MOST_PANELS)?;
        Ok(Engine { text: Text::open(folder.as_ref(), &core.model.config)?, core })
    }

    /// Any number of recordings of any length: one channel, 16,000 samples a second, from -1 to 1. The results are in the same order.
    ///
    /// Many at once are much faster than one after the other. After an error the engine can be used again.
    pub fn hear(&mut self, recordings: &[&[f32]]) -> Result<Vec<Heard>, Error> {
        for (i, r) in recordings.iter().enumerate() {
            if let Some(at) = r.iter().position(|x| x.is_nan() || x.abs() > LOUDEST) {
                return Err(Error::Audio(format!("recording {}: sample {} is {}, and not from -1 to 1", i + 1, at + 1, r[at])));
            }
        }
        let (mut heard, mut rest) = (vec![], recordings);
        while !rest.is_empty() {
            let mut total = 0;
            let fits = |r: &&[f32]| {
                total += r.len();
                total <= LOT
            };
            let n = rest.iter().copied().take_while(fits).count().max(1);
            let (lot, after) = rest.split_at(n);
            let result = catch_unwind(AssertUnwindSafe(|| self.lot(lot))).unwrap_or_else(|why| {
                self.core.stop();
                let why = why.downcast::<String>().map(|s| *s).or_else(|why| why.downcast::<&str>().map(|s| s.to_string()));
                Err(Error::Internal(why.unwrap_or_default()))
            });
            heard.extend(result?);
            rest = after;
        }
        Ok(heard)
    }

    /// What this engine is made of.
    pub fn info(&self) -> Info {
        let c = &self.core.model.config;
        Info {
            model: match (c.width, c.layers) {
                (768, 24) => "small".into(),
                (1280, 48) => "large".into(),
                (width, layers) => format!("{layers} layers of {width}"),
            },
            kernel: self.core.kernel.name(),
            threads: self.core.team.threads(),
            weights: self.core.model.size(),
        }
    }

    /// Seconds in each part, and steps, since this was opened.
    pub fn spent(&self) -> Spent {
        self.core.spent
    }

    fn lot(&mut self, recordings: &[&[f32]]) -> Result<Vec<Heard>, Error> {
        let (mut chunks, mut of): (Vec<Chunk>, Vec<Range<usize>>) = (vec![], vec![]);
        for r in recordings {
            let first = chunks.len();
            chunks.extend(cut(r).into_iter().map(|c| Chunk { sound: &r[c], most: most_tokens(r.len()) }));
            of.push(first..chunks.len());
        }
        let parts = self.core.hear(&chunks)?;
        let start = Instant::now();
        let results: Vec<Mutex<Option<Result<Heard, Error>>>> = recordings.iter().map(|_| Mutex::default()).collect();
        let (text, model, kernel) = (&self.text, &self.core.model, self.core.kernel);
        self.core
            .team
            .run(&|w| {
                while let Some(i) = w.take(results.len()) {
                    let heard = write(text, model, kernel, &parts[of[i].clone()]);
                    *results[i].lock().unwrap() = Some(heard);
                }
            })
            .map_err(Error::Internal)?;
        self.core.spent.words += start.elapsed().as_secs_f64();
        results.into_iter().map(|r| r.into_inner().unwrap().expect("each was taken by somebody")).collect()
    }
}

/// The chunks of a recording, put together.
fn write(text: &Text, model: &Model, kernel: Kernel, chunks: &[ChunkHeard]) -> Result<Heard, Error> {
    let written = || chunks.iter().map(|c| &c.written);
    let all: Vec<String> = written().map(|w| text.chunk(&w.tokens)).filter(|t| !t.is_empty()).collect();
    let all = all.join(" ");
    let chances = written().flat_map(|w| w.tokens.iter().zip(&w.chances)).filter(|(&t, _)| !text.special(t));
    let certainty = chances.fold(1.0, |least: f32, (_, &c)| least.min(c));
    let (words, labels): (Vec<String>, Vec<Vec<u32>>) = text.words(&all).into_iter().filter(|(_, l)| !l.is_empty()).unzip();
    let parts: Vec<Part> = chunks.iter().map(|c| Part { letters: &c.letters, marks: &c.marks }).collect();
    let labels: Vec<&[u32]> = labels.iter().map(|l| &l[..]).collect();
    let times = times(kernel, &model.labels, &parts, &labels)?;
    Ok(Heard {
        text: all,
        certainty,
        complete: written().all(|w| w.ended),
        words: words.into_iter().zip(times).map(|(text, (start, end))| Word { text, start, end }).collect(),
    })
}

/// Batches that are written down together, and how many can be kept: those that stragglers still need, too.
const POOL: usize = 8;
const STORES: usize = POOL + 4;

/// A piece of a recording, of 35 seconds at most.
#[derive(Clone, Copy)]
struct Chunk<'a> {
    pub sound: &'a [f32],
    /// The most tokens for it.
    pub most: usize,
}

/// What came of a chunk. With fewer than 2 rows of spectrogram there is nothing in it, and it is complete.
#[derive(Clone, Debug, PartialEq)]
struct ChunkHeard {
    pub written: Written,
    pub mels: usize,
    pub frames: usize,
    /// `[frame][width]`, for the letter head.
    pub letters: Vec<f32>,
    /// `[mel][2]`, starts and ends of words.
    pub marks: Vec<f32>,
}

/// Seconds spent in each part, and how the decoder was used.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Spent {
    /// From samples to spectrograms.
    pub spectrograms: f64,
    /// From spectrograms to frames: most of the work.
    pub encoder: f64,
    /// From frames to tokens.
    pub decoder: f64,
    /// Marks for starts and ends, letters, and word times.
    pub words: f64,
    /// Steps that the decoder took, and how many lanes and panels those had together.
    pub steps: usize,
    /// Tokens that went in, those before the text too.
    pub lanes: usize,
    /// Panels of 24 lanes, full or not.
    pub panels: usize,
}

pub fn kernel(choice: KernelChoice) -> Result<Kernel, Error> {
    Kernel::choose(choice).map_err(|e| Error::Io(std::io::Error::new(std::io::ErrorKind::Unsupported, e)))
}

struct Core {
    pub model: Model,
    pub kernel: Kernel,
    pub team: Team,
    frontend: Frontend,
    encoder: Encoder,
    decoder: Decoder,
    /// What the encoder made of whole batches, and for how many chunks of each it is still needed.
    stores: Vec<Kept>,
    users: Vec<usize>,
    /// Panels in a batch.
    panels: usize,
    pub spent: Spent,
}

impl Core {
    pub fn open(folder: &Path, threads: Option<usize>, kernel: KernelChoice, panels: usize) -> Result<Core, Error> {
        let kernel = self::kernel(kernel)?;
        let threads = threads.unwrap_or_else(cores).max(1);
        let model = Model::open(folder, &mut Team::new(threads, 0, 4).map_err(Error::Io)?)?;
        let c = &model.config;
        let scratch = encoder::scratch(c).max(decoder::scratch(c)).max(boundary::SCRATCH);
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
            self.stop();
        }
        result
    }

    /// Ready for the next job after one that didn't come to its end.
    fn stop(&mut self) {
        self.decoder.stop();
        self.users.fill(0);
    }

    fn hear_all(&mut self, chunks: &[Chunk]) -> Result<Vec<ChunkHeard>, Error> {
        let mut heard: Vec<ChunkHeard> = chunks
            .iter()
            .map(|c| {
                let mels = if mels(c.sound.len()) < 2 || c.most == 0 { 0 } else { mels(c.sound.len()) };
                ChunkHeard {
                    written: Written { ended: true, ..Written::default() },
                    mels,
                    frames: frames(mels),
                    letters: vec![],
                    marks: vec![],
                }
            })
            .collect();
        let mut queue = Queue::new(heard.iter().map(|h| h.frames));
        let (mut jobs, mut batches) = (vec![], 0);
        while !queue.is_empty() {
            let batch = queue.next(self.panels);
            let store = self.empty_store()?;
            let spectrograms = self.encode(chunks, &batch, store)?;
            for (i, (&id, spectrogram)) in batch.iter().zip(spectrograms).enumerate() {
                heard[id].letters = self.stores[store].letters(i).to_vec();
                jobs.push((Job { id, store, chunk: i, most: chunks[id].most }, spectrogram));
            }
            batches += 1;
            if batches == POOL || queue.is_empty() {
                let mut jobs = std::mem::take(&mut jobs);
                jobs.sort_by_key(|(j, _)| (std::cmp::Reverse(heard[j.id].frames), j.id));
                self.mark(&jobs, &mut heard)?;
                self.decode(jobs.into_iter().map(|(j, _)| j).collect(), !queue.is_empty(), &mut heard)?;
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
        self.stores.push(Kept::new(&self.model.config, self.panels).ok_or(Error::Memory)?);
        self.users.push(0);
        Ok(self.stores.len() - 1)
    }

    /// Spectrograms, which are returned, one chunk for each thread, and then all of them through the encoder.
    fn encode(&mut self, chunks: &[Chunk], batch: &[usize], store: usize) -> Result<Vec<Vec<f32>>, Error> {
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
        Ok(spectrograms)
    }

    /// Where words may start and end, one chunk for each thread. For a whole pool at once: in a single batch there can be fewer chunks than
    /// threads.
    fn mark(&mut self, jobs: &[(Job, Vec<f32>)], heard: &mut [ChunkHeard]) -> Result<(), Error> {
        let start = Instant::now();
        let marks: Vec<Mutex<Vec<f32>>> = jobs.iter().map(|_| Mutex::default()).collect();
        self.team
            .run(&|w| {
                while let Some(i) = w.take(jobs.len()) {
                    let (job, spectrogram) = &jobs[i];
                    let mut out = vec![0.0; spectrogram.len() / BANDS * 2];
                    let kept = self.stores[job.store].boundary(job.chunk);
                    boundary::marks(self.kernel, &self.model.boundary, spectrogram, kept, &mut out, w.scratch());
                    *marks[i].lock().unwrap() = out;
                }
            })
            .map_err(Error::Internal)?;
        for ((job, _), marks) in jobs.iter().zip(marks) {
            heard[job.id].marks = marks.into_inner().unwrap();
        }
        self.spent.words += start.elapsed().as_secs_f64();
        Ok(())
    }

    fn decode(&mut self, jobs: VecDeque<Job>, more: bool, heard: &mut [ChunkHeard]) -> Result<(), Error> {
        let start = Instant::now();
        let model = (&self.model, self.kernel);
        let users = &mut self.users;
        let mut done = |job: Job, written| {
            heard[job.id].written = written;
            users[job.store] -= 1;
        };
        self.decoder.run(model, &mut self.team, &self.stores, jobs, more, &mut done)?;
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
        [self.spent.steps, self.spent.lanes, self.spent.panels] = self.decoder.counts;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
