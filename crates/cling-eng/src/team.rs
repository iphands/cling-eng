//! A team of threads that all run the same program, and share out the work of each step of it.
//!
//! ```text
//! team.run(&|w| {
//!     while let Some(i) = w.take(40) { work(i) }     // 40 pieces, by whoever is free
//!     // here all 40 are done
//! })
//! ```
//!
//! **Nobody waits for a thread, only for work.** One that the system has put aside holds nobody up, unless it has a piece in hand. When it
//! comes back it finds the steps it missed done, skips through them, and joins in where the others are.
//!
//! What is written in a step can be read in the next one: whoever leaves a step has seen that all of its pieces were counted as done,
//! and counting comes after the work (release and acquire).
#![allow(dead_code)] // until the products are there

use std::any::Any;
use std::cell::UnsafeCell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::memory::{Buffer, Pages};

/// The counters of a step, on a cache line of their own.
#[repr(align(64))]
#[derive(Default)]
struct Step {
    /// The next piece to hand out. Goes past the number of pieces: everyone asks once more than there are.
    next: AtomicUsize,
    done: AtomicUsize,
    /// How many pieces there are, plus 1: everyone has to say the same.
    #[cfg(debug_assertions)]
    pieces: AtomicUsize,
}

type Program<'a> = dyn Fn(&mut Worker) + Sync + 'a;

struct Inner {
    threads: usize,
    steps: Box<[Step]>,
    program: UnsafeCell<Option<*const Program<'static>>>,
    /// Goes up with each program.
    turn: AtomicU32,
    /// Threads still in the program.
    busy: AtomicUsize,
    asleep: AtomicUsize,
    quit: AtomicBool,
    /// A piece of work has panicked: everybody out.
    failed: AtomicBool,
    /// The first panic's payload.
    why: Mutex<Option<Box<dyn Any + Send>>>,
}

// SAFETY: `program` is written only by `run`, while all other threads wait for `turn` to change, and read only after it did. What it
// points to is `Sync`, and outlives the program because `run` returns only when everyone is out. All else can be shared anyway.
unsafe impl Sync for Inner {}
// SAFETY: the same.
unsafe impl Send for Inner {}

/// What stops a thread whose colleague has panicked. Not shown to anyone.
struct Stop;

/// One thread's place in the program.
pub struct Worker<'a> {
    team: &'a Inner,
    scratch: &'a mut Buffer<f32>,
    me: usize,
    /// The step it is in.
    at: usize,
    /// It has a piece of that step that isn't counted as done yet.
    holding: bool,
}

impl Worker<'_> {
    /// The number of this thread. 0 is the one that called `run`.
    pub fn me(&self) -> usize {
        self.me
    }
    pub fn threads(&self) -> usize {
        self.team.threads
    }
    /// Memory of this thread's own, with whatever it left there.
    pub fn scratch(&mut self) -> &mut [f32] {
        self.scratch
    }

    /// The next of `n` pieces, or `None` when all are done, by whomever.
    ///
    /// Every thread has to come to the same steps in the same order with the same `n`. So `n` may only depend on what doesn't change
    /// during the program.
    pub fn take(&mut self, n: usize) -> Option<usize> {
        let team = self.team;
        let Some(step) = team.steps.get(self.at) else { panic!("more than {} steps in one program", team.steps.len()) };
        #[cfg(debug_assertions)]
        {
            let before = step.pieces.swap(n + 1, SeqCst);
            assert!(before == 0 || before == n + 1, "step {}: {n} pieces, but {} for another thread", self.at, before - 1);
            crate::memory::claims::nothing();
        }
        if self.holding {
            self.holding = false;
            step.done.fetch_add(1, Release);
        }
        if team.failed.load(Relaxed) {
            resume_unwind(Box::new(Stop));
        }
        // looking first keeps the line from going around between those who only come to see that there is nothing left
        if step.next.load(Relaxed) < n {
            let i = step.next.fetch_add(1, Relaxed);
            if i < n {
                self.holding = true;
                #[cfg(debug_assertions)]
                crate::memory::claims::now(self.team.step_number(self.at), i);
                return Some(i);
            }
        }
        let mut spins = 0;
        while step.done.load(Acquire) < n {
            if team.failed.load(Relaxed) {
                resume_unwind(Box::new(Stop));
            }
            relax(&mut spins, 4000);
        }
        self.at += 1;
        None
    }
}

/// A pause; after `most` of them, the processor is given away each time.
fn relax(spins: &mut u32, most: u32) {
    if *spins < most && !cfg!(miri) {
        *spins += 1;
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
}

impl Inner {
    /// Unique for every step of every program of every team, for the checks in debug builds.
    #[cfg(debug_assertions)]
    fn step_number(&self, at: usize) -> u64 {
        // steps of two teams can have the same number; but they don't share buffers
        self.turn.load(Relaxed) as u64 * self.steps.len() as u64 + at as u64 + 1
    }

    /// Runs the program as thread `me`. Says how many steps it went through. Doesn't panic.
    fn go(&self, me: usize, scratch: &mut Buffer<f32>) -> usize {
        // SAFETY: `run` has set it before `turn` changed, and changes it again only when everyone is out, see `Sync` above.
        let program = unsafe { (*self.program.get()).map(|p| &*p) }.expect("a program");
        let mut w = Worker { team: self, scratch, me, at: 0, holding: false };
        if let Err(why) = catch_unwind(AssertUnwindSafe(|| program(&mut w))) {
            if !why.is::<Stop>() {
                let mut first = self.why.lock().unwrap_or_else(|e| e.into_inner());
                first.get_or_insert(why);
            }
            self.failed.store(true, Release);
        }
        #[cfg(debug_assertions)]
        crate::memory::claims::nothing();
        let steps = w.at + 1;
        self.busy.fetch_sub(1, Release);
        steps
    }

    /// The life of all threads but the first.
    fn live(&self, me: usize, mut scratch: Buffer<f32>) {
        let mut seen = 0;
        loop {
            let mut spins = 0;
            while self.turn.load(Acquire) == seen {
                if spins < 20_000 && !cfg!(miri) {
                    spins += 1;
                    std::hint::spin_loop();
                    continue;
                }
                // `wake` changes `turn` first and looks for sleepers after, so one of the two notices the other
                self.asleep.fetch_add(1, SeqCst);
                if self.turn.load(SeqCst) == seen {
                    std::thread::park();
                }
                self.asleep.fetch_sub(1, SeqCst);
            }
            seen = self.turn.load(Acquire);
            if self.quit.load(Acquire) {
                return;
            }
            self.go(me, &mut scratch);
        }
    }
}

pub struct Team {
    inner: Arc<Inner>,
    others: Vec<JoinHandle<()>>,
    scratch: Buffer<f32>,
    /// Steps that have to be cleared before the next program.
    used: usize,
}

impl Team {
    /// `scratch`: numbers for each thread to work with. `steps`: the most in one program.
    pub fn new(threads: usize, scratch: usize, steps: usize) -> std::io::Result<Team> {
        let threads = threads.max(1);
        let inner = Arc::new(Inner {
            threads,
            steps: (0..steps).map(|_| Step::default()).collect(),
            program: UnsafeCell::new(None),
            turn: AtomicU32::new(0),
            busy: AtomicUsize::new(0),
            asleep: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            why: Mutex::new(None),
        });
        let memory = || Buffer::new(scratch, Pages::Huge).ok_or(std::io::Error::from(std::io::ErrorKind::OutOfMemory));
        let mut team = Team { inner, others: vec![], scratch: memory()?, used: 0 };
        for me in 1..threads {
            let (inner, scratch) = (team.inner.clone(), memory()?);
            // if this fails, dropping the team ends those that there are already
            team.others.push(std::thread::Builder::new().name(format!("cling-{me}")).spawn(move || inner.live(me, scratch))?);
        }
        Ok(team)
    }

    pub fn threads(&self) -> usize {
        self.inner.threads
    }

    /// Has every thread run the program, this one too, and waits until all are out. If one of them panics, the others stop at their
    /// next step, and what it said comes back as an error. The team can be used again after that.
    pub fn run(&mut self, program: &Program<'_>) -> Result<(), String> {
        let t = &*self.inner;
        for s in &t.steps[..self.used.min(t.steps.len())] {
            s.next.store(0, Relaxed);
            s.done.store(0, Relaxed);
            #[cfg(debug_assertions)]
            s.pieces.store(0, Relaxed);
        }
        t.failed.store(false, Relaxed);
        // SAFETY: only the lifetime changes. Nobody uses it after this function: it waits until all are out, and nothing in between
        // can panic.
        let program = unsafe { std::mem::transmute::<*const Program<'_>, *const Program<'static>>(program) };
        // SAFETY: all other threads wait for `turn` to change and don't look at it before.
        unsafe { *t.program.get() = Some(program) };
        t.busy.store(t.threads, Relaxed);
        self.wake();
        let mine = t.go(0, &mut self.scratch);
        let mut spins = 0;
        while t.busy.load(Acquire) > 0 {
            relax(&mut spins, 4000);
        }
        if !t.failed.load(Relaxed) {
            self.used = mine; // everyone went through the same
            return Ok(());
        }
        self.used = t.steps.len(); // someone may have been further
        let why = t.why.lock().unwrap_or_else(|e| e.into_inner()).take();
        Err(match why {
            None => "a thread stopped".into(),
            Some(why) => match why.downcast::<String>() {
                Ok(s) => *s,
                Err(why) => why.downcast_ref::<&str>().map_or("a thread panicked".into(), |s| s.to_string()),
            },
        })
    }

    fn wake(&self) {
        self.inner.turn.fetch_add(1, SeqCst);
        if self.inner.asleep.load(SeqCst) > 0 {
            for t in &self.others {
                t.thread().unpark();
            }
        }
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        self.inner.quit.store(true, Release);
        self.wake();
        for t in self.others.drain(..) {
            let _ = t.join();
        }
    }
}

/// One thread per core, not per hardware thread: two that share a core only get in each other's way.
pub fn cores() -> usize {
    let most = std::thread::available_parallelism().map_or(1, |n| n.get());
    let count = || {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let mine = numbers(status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?)?;
        let mut cores = std::collections::BTreeSet::new();
        for cpu in mine {
            cores.insert(std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")).ok()?);
        }
        Some(cores.len())
    };
    // fewer if the system allows this program less time than that
    count().map_or(most, |n| n.clamp(1, most))
}

/// `0-3,8` is 0, 1, 2, 3 and 8.
fn numbers(list: &str) -> Option<Vec<usize>> {
    let mut all = vec![];
    for part in list.trim().split(',') {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        let (a, b): (usize, usize) = (a.parse().ok()?, b.parse().ok()?);
        if b.checked_sub(a)? > 1 << 16 {
            return None;
        }
        all.extend(a..=b);
    }
    Some(all)
}

/// Has the thread panic without the usual message, for tests.
#[cfg(test)]
fn quiet_panic(why: &'static str) -> ! {
    resume_unwind(Box::new(why))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FEW: bool = cfg!(miri);

    fn random(s: &mut u64) -> usize {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*s >> 33) as usize
    }

    /// Steps of any size, in which each piece has to be done once, and all of the step before has to be there.
    fn steps(threads: usize, programs: usize, steps: usize, pauses: bool) {
        const MOST: usize = 40;
        let mut team = Team::new(threads, 8, steps).unwrap();
        let mut done = Buffer::<f32>::new(2 * MOST, Pages::Small).unwrap();
        for p in 0..programs {
            let done = done.share();
            let sizes: Vec<usize> = (0..steps).scan(p as u64, |s, _| Some(random(s) % (MOST + 1))).collect();
            let sizes = &sizes;
            team.run(&|w: &mut Worker| {
                let mut luck = w.me() as u64 + p as u64;
                for (s, &n) in sizes.iter().enumerate() {
                    // every step adds 1 to its own places, and checks those of the one before
                    let (now, was) = (s % 2 * MOST, (1 - s % 2) * MOST);
                    while let Some(i) = w.take(n) {
                        // SAFETY: each piece has a place of its own among those of this step.
                        let mine: &mut [f32] = unsafe { done.slice_mut(now + i..now + i + 1) };
                        mine[0] = s as f32 + 1.0;
                        if s > 0 && sizes[s - 1] > 0 {
                            let j = i % sizes[s - 1];
                            // SAFETY: nobody writes to the places of the step before.
                            let old = unsafe { done.slice(was + j..was + j + 1) };
                            assert_eq!(old[0], s as f32, "step {s}: piece {j} of the one before wasn't done");
                        }
                        w.scratch()[0] += 1.0;
                        if pauses && random(&mut luck).is_multiple_of(64) {
                            std::thread::yield_now();
                        }
                    }
                }
            })
            .unwrap();
        }
    }

    #[test]
    fn every_piece_is_done_in_time() {
        for threads in if FEW { vec![1, 3] } else { vec![1, 2, 3, 7, 10, 20] } {
            steps(threads, if FEW { 2 } else { 20 }, if FEW { 12 } else { 500 }, true);
        }
    }

    #[test]
    fn every_piece_is_done_once() {
        for threads in if FEW { vec![3] } else { vec![1, 2, 5, 10, 20] } {
            let mut team = Team::new(threads, 1, 100).unwrap();
            assert_eq!(team.threads(), threads);
            for n in [0, 1, 2, 19, if FEW { 20 } else { 5000 }] {
                let count: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
                team.run(&|w| {
                    for _ in 0..3 {
                        while let Some(i) = w.take(n) {
                            count[i].fetch_add(1, Relaxed);
                        }
                    }
                })
                .unwrap();
                assert!(count.iter().all(|c| c.load(Relaxed) == 3));
            }
        }
    }

    /// The test that the plan asks for: a million random steps.
    #[test]
    #[ignore = "takes a while"]
    fn a_million_steps() {
        std::thread::scope(|s| {
            for threads in [1, 2, 7, 10, 20] {
                s.spawn(move || steps(threads, 100, 2000, threads % 2 == 0));
            }
        });
    }

    #[test]
    fn a_panic_is_an_error() {
        let mut team = Team::new(if FEW { 3 } else { 10 }, 1, 100).unwrap();
        for round in 0..if FEW { 2 } else { 200 } {
            let after = AtomicU32::new(0);
            let why = team.run(&|w| {
                while let Some(i) = w.take(20) {
                    if i == round % 20 {
                        quiet_panic("piece failed");
                    }
                }
                after.fetch_add(1, Relaxed);
                while w.take(5).is_some() {}
            });
            assert_eq!(why, Err("piece failed".into()));
            assert_eq!(after.load(Relaxed), 0, "nobody goes on without that piece");
            // and it works again
            let sum = AtomicUsize::new(0);
            team.run(&|w| {
                while let Some(i) = w.take(100) {
                    sum.fetch_add(i, Relaxed);
                }
            })
            .unwrap();
            assert_eq!(sum.load(Relaxed), 4950);
        }
    }

    #[test]
    fn too_many_steps_are_an_error() {
        let mut team = Team::new(3, 1, 10).unwrap();
        let mut go = |steps| team.run(&|w| (0..steps).for_each(|_| while w.take(2).is_some() {}));
        assert!(go(10).is_ok());
        assert_eq!(go(11), Err("more than 10 steps in one program".into()));
        assert!(go(10).is_ok());
    }

    #[test]
    fn it_sleeps_and_wakes_up() {
        let mut team = Team::new(4, 1, 4).unwrap();
        for _ in 0..if FEW { 1 } else { 5 } {
            // soon on a quiet machine, but there is no saying when on a busy one
            let start = std::time::Instant::now();
            while !FEW && team.inner.asleep.load(SeqCst) < 3 {
                assert!(start.elapsed().as_secs() < 20, "they don't go to sleep");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let here = Mutex::new(0);
            team.run(&|w| {
                while w.take(4).is_some() {
                    *here.lock().unwrap() += 1
                }
            })
            .unwrap();
            assert_eq!(*here.lock().unwrap(), 4);
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    fn overlaps_are_noticed() {
        let mut b = Buffer::<f32>::new(100, Pages::Small).unwrap();
        let mut team = Team::new(2, 1, 10).unwrap();
        let mut go = |what: &(dyn Fn(usize, crate::memory::Shared<f32>) + Sync)| {
            let s = b.share();
            team.run(&|w| {
                for _ in 0..2 {
                    while let Some(i) = w.take(4) {
                        what(i, s);
                    }
                }
            })
        };
        // SAFETY (all four): nothing is done with the slices, so nothing can go wrong.
        assert!(go(&|i, s| _ = unsafe { s.slice_mut(i * 10..i * 10 + 10) }).is_ok());
        assert!(go(&|_, s| _ = unsafe { s.slice(0..100) }).is_ok());
        let why = go(&|i, s| _ = unsafe { s.slice_mut(i * 10..i * 10 + 11) });
        assert!(why.unwrap_err().contains("by two pieces"));
        // who notices depends on who comes first
        let why = go(&|i, s| {
            unsafe { s.slice(i * 10..i * 10 + 10) };
            unsafe { s.slice_mut((i + 1) % 4 * 10..(i + 1) % 4 * 10 + 1) };
        });
        assert!(why.unwrap_err().contains("another piece"));
    }

    #[test]
    fn counting_cores() {
        assert_eq!(numbers("0-3,8\n"), Some(vec![0, 1, 2, 3, 8]));
        assert_eq!(numbers(" 5"), Some(vec![5]));
        assert!(numbers("").is_none() && numbers("3-1").is_none() && numbers("0-99999999").is_none());
        assert!((1..=std::thread::available_parallelism().unwrap().get()).contains(&cores()));
    }
}
