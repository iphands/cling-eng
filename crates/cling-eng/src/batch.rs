//! Sharing chunks out into batches.
#![forbid(unsafe_code)]
#![allow(dead_code)] // until the engine is there

use crate::encoder::MOST_CHUNKS;
use crate::frontend::MOST_FRAMES;
use crate::kernel::FR;
use crate::product::GROUP;

/// What is still to do: chunks by number, with their frames, the longest first. Of equally long ones, the one that came first.
pub struct Queue(Vec<(usize, usize)>);

impl Queue {
    /// `frames`: of each chunk. Those with none are left out.
    pub fn new(frames: impl IntoIterator<Item = usize>) -> Queue {
        let mut all: Vec<_> = frames.into_iter().enumerate().filter(|c| c.1 > 0).collect();
        all.sort_by_key(|c| std::cmp::Reverse(c.1));
        Queue(all)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The chunks of the next batch, in their order in it. The longest, and then whatever still fits: a batch that is full to the brim
    /// wastes nothing. With several to go, they get about equally full, in whole groups of panels, since those are quicker.
    pub fn next(&mut self, panels: usize) -> Vec<usize> {
        let most = panels * FR;
        let all: usize = self.0.iter().map(|c| c.1).sum();
        let parts = all.div_ceil(most).max(1);
        let group = GROUP * FR;
        let even = (all / parts + group) / group * group;
        let fit = if parts == 1 { most } else { even.min(most) }.max(MOST_FRAMES);
        let (mut batch, mut frames) = (vec![], 0);
        self.0.retain(|&(chunk, n)| {
            let fits = batch.len() < MOST_CHUNKS && frames + n <= fit;
            if fits {
                batch.push(chunk);
                frames += n;
            }
            !fits
        });
        batch
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_comes_once_and_fits() {
        let mut r = 1u32;
        for panels in [19, 40, 80] {
            for n in [0, 1, 2, 50, 700] {
                let frames: Vec<usize> = (0..n)
                    .map(|_| {
                        r = r.wrapping_mul(1664525).wrapping_add(1013904223);
                        (r >> 8) as usize % (MOST_FRAMES + 1)
                    })
                    .collect();
                let mut q = Queue::new(frames.iter().copied());
                let mut seen = vec![];
                while !q.is_empty() {
                    let b = q.next(panels);
                    assert!(!b.is_empty() && b.len() <= MOST_CHUNKS);
                    assert!(b.iter().map(|&c| frames[c]).sum::<usize>() <= panels * FR);
                    assert!(b.windows(2).all(|p| (frames[p[1]], p[0]) < (frames[p[0]], p[1]) || frames[p[0]] > frames[p[1]]), "in order");
                    seen.extend(b);
                }
                seen.sort();
                assert!(seen.into_iter().eq((0..n).filter(|&c| frames[c] > 0)));
            }
        }
    }

    #[test]
    fn batches_are_about_equally_full() {
        // 6 x 400 frames are two batches: 1200 + 96 fit in each, so 3 and 3 and not 4 and 2
        let mut q = Queue::new([400; 6]);
        assert_eq!((q.next(80), q.next(80)), (vec![0, 1, 2], vec![3, 4, 5]));
        assert!(q.is_empty());
        let mut q = Queue::new([10; 200]);
        assert_eq!([q.next(80).len(), q.next(80).len(), q.next(80).len()], [96, 96, 8]);
    }
}
