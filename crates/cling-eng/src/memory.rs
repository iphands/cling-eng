//! Big buffers, and sharing one between threads that write to different parts of it.
#![allow(dead_code)] // until the engine is there

use std::marker::PhantomData;
use std::ops::{Deref, DerefMut, Range};

/// Numbers for which all bits zero is a value, and any other bits too.
pub trait Number: Copy + Send + Sync + 'static + private::Sealed {}
mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for u16 {}
    impl Sealed for i16 {}
}
impl Number for f32 {}
impl Number for u16 {}
impl Number for i16 {}

/// How the system should back a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pages {
    /// Of 2 MB where it has them: for what is used all the time.
    Huge,
    /// Of the usual size: for what is mostly never touched.
    Small,
}

const HUGE: usize = 2 << 20;

/// Zeros to begin with, straight from the system, so what is never touched takes no memory. Begins on 2 MB.
pub struct Buffer<T: Number> {
    at: *mut T,
    len: usize,
    #[cfg(not(miri))]
    _map: Option<memmap2::MmapMut>,
    #[cfg(debug_assertions)]
    claims: claims::Claims,
}

// SAFETY: it owns what it points to, and numbers can go to and be read from any thread.
unsafe impl<T: Number> Send for Buffer<T> {}
// SAFETY: a shared reference only gives out shared slices.
unsafe impl<T: Number> Sync for Buffer<T> {}

impl<T: Number> Buffer<T> {
    /// `None` if there isn't enough memory.
    pub fn new(len: usize, pages: Pages) -> Option<Buffer<T>> {
        let bytes = len.checked_mul(size_of::<T>())?;
        if bytes == 0 {
            let at = std::ptr::NonNull::dangling().as_ptr();
            return Some(Buffer {
                at,
                len: 0,
                #[cfg(not(miri))]
                _map: None,
                #[cfg(debug_assertions)]
                claims: claims::Claims::new(0),
            });
        }
        #[cfg(not(miri))]
        {
            let mut map = memmap2::MmapOptions::new().len(bytes.checked_add(HUGE)?).no_reserve_swap().map_anon().ok()?;
            let skip = map.as_ptr().align_offset(HUGE);
            #[cfg(target_os = "linux")]
            {
                let advice = if pages == Pages::Huge { memmap2::Advice::HugePage } else { memmap2::Advice::NoHugePage };
                let _ = map.advise(advice); // it works without, too
            }
            #[cfg(not(target_os = "linux"))]
            let _ = pages;
            let at = map[skip..][..bytes].as_mut_ptr().cast();
            Some(Buffer {
                at,
                len,
                _map: Some(map),
                #[cfg(debug_assertions)]
                claims: claims::Claims::new(len),
            })
        }
        #[cfg(miri)] // which doesn't know about mapping memory
        {
            let _ = pages;
            let layout = std::alloc::Layout::from_size_align(bytes, 4096).ok()?;
            // SAFETY: the size isn't 0.
            let at = unsafe { std::alloc::alloc_zeroed(layout) }.cast();
            Some(Buffer { at, len, claims: claims::Claims::new(len) })
        }
    }

    /// For the pieces of a step to write to different parts of it.
    pub fn share(&mut self) -> Shared<'_, T> {
        Shared {
            at: self.at,
            len: self.len,
            #[cfg(debug_assertions)]
            claims: &self.claims,
            _buffer: PhantomData,
        }
    }
}

#[cfg(miri)]
impl<T: Number> Drop for Buffer<T> {
    fn drop(&mut self) {
        if self.len > 0 {
            let layout = std::alloc::Layout::from_size_align(self.len * size_of::<T>(), 4096).unwrap();
            // SAFETY: allocated in `new` with the same layout, and nothing can refer to it any more.
            unsafe { std::alloc::dealloc(self.at.cast(), layout) }
        }
    }
}

impl<T: Number> Deref for Buffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `at` begins `len` numbers that this owns, all of them set: the system gives zeros.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}
impl<T: Number> DerefMut for Buffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, and `&mut self` means that nobody else has it.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }
}

/// A buffer that the threads of a team write to at the same time, each to parts of its own.
///
/// Which parts those are is known only by the maths, and Rust can't check it. So taking a part out is `unsafe`, and whoever does it says
/// why it doesn't overlap. Bounds are always checked. In debug builds overlaps are too: within one step (see `team`), no number may be
/// written by one piece and read or written by another.
pub struct Shared<'a, T: Number> {
    at: *mut T,
    len: usize,
    #[cfg(debug_assertions)]
    claims: &'a claims::Claims,
    _buffer: PhantomData<&'a mut [T]>,
}

impl<T: Number> Clone for Shared<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: Number> Copy for Shared<'_, T> {}

// SAFETY: it is used only by way of the two functions below, whose callers promise that nothing is written and used at the same time.
unsafe impl<T: Number> Send for Shared<'_, T> {}
// SAFETY: the same.
unsafe impl<T: Number> Sync for Shared<'_, T> {}

impl<'a, T: Number> Shared<'a, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn check(&self, r: &Range<usize>) {
        assert!(r.start <= r.end && r.end <= self.len, "{r:?} of {}", self.len);
    }

    /// To read.
    ///
    /// # Safety
    /// As long as the slice is in use, nobody writes to any of it.
    #[inline]
    #[track_caller]
    pub unsafe fn slice(&self, r: Range<usize>) -> &'a [T] {
        self.check(&r);
        #[cfg(debug_assertions)]
        self.claims.read(&r);
        // SAFETY: inside the buffer, as checked, which lives for `'a`; the caller promises that nobody writes to it.
        unsafe { std::slice::from_raw_parts(self.at.add(r.start), r.len()) }
    }

    /// To write.
    ///
    /// # Safety
    /// As long as the slice is in use, nobody else reads or writes any of it.
    #[inline]
    #[track_caller]
    #[allow(clippy::mut_from_ref)] // that is what it is for
    pub unsafe fn slice_mut(&self, r: Range<usize>) -> &'a mut [T] {
        self.check(&r);
        #[cfg(debug_assertions)]
        self.claims.write(&r);
        // SAFETY: inside the buffer, as checked, which lives for `'a`; the caller promises that nobody else uses it.
        unsafe { std::slice::from_raw_parts_mut(self.at.add(r.start), r.len()) }
    }
}

/// Who used which number last, for debug builds.
#[cfg(debug_assertions)]
pub mod claims {
    use std::cell::Cell;
    use std::ops::Range;
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

    /// A step's number, unique as long as the program runs, times 2^24, plus the piece.
    pub type Tag = u64;
    const PIECES: u32 = 24;
    const MANY: u64 = (1 << PIECES) - 1;

    thread_local! {
        /// The piece of work that this thread has in hand. 0: none.
        static NOW: Cell<Tag> = const { Cell::new(0) };
    }
    pub fn now(step: u64, piece: usize) {
        assert!((piece as u64) < MANY - 1 && step < 1 << (64 - PIECES));
        NOW.set(step << PIECES | (piece as u64 + 1));
    }
    pub fn nothing() {
        NOW.set(0);
    }

    pub struct Claims {
        written: Box<[AtomicU64]>,
        read: Box<[AtomicU64]>,
    }

    fn zeros(n: usize) -> Box<[AtomicU64]> {
        // SAFETY: all bits zero is a value of an `AtomicU64`.
        unsafe { Box::new_zeroed_slice(n).assume_init() }
    }

    impl Claims {
        pub fn new(n: usize) -> Claims {
            Claims { written: zeros(n), read: zeros(n) }
        }

        /// Two pieces of the same step?
        fn clash(a: Tag, b: Tag) -> bool {
            a != b && a >> PIECES == b >> PIECES
        }

        // Each notes itself first and looks at the other list after, so of two at the same time at least one sees the other.
        #[track_caller]
        pub fn write(&self, r: &Range<usize>) {
            let me = NOW.get();
            if me == 0 {
                return; // outside of a team there is only one thread
            }
            for i in r.clone() {
                let (w, r) = (self.written[i].swap(me, SeqCst), self.read[i].load(SeqCst));
                assert!(!Self::clash(w, me), "number {i} is written by two pieces of one step");
                assert!(!Self::clash(r, me), "number {i} is written while another piece of the step reads it");
            }
        }

        #[track_caller]
        pub fn read(&self, r: &Range<usize>) {
            let me = NOW.get();
            if me == 0 {
                return;
            }
            for i in r.clone() {
                let _ = self.read[i].try_update(SeqCst, SeqCst, |r| Some(if Self::clash(r, me) { me | MANY } else { me }));
                let w = self.written[i].load(SeqCst);
                assert!(!Self::clash(w, me), "number {i} is read while another piece of the step writes it");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers() {
        for pages in [Pages::Huge, Pages::Small] {
            let mut b = Buffer::<f32>::new(100_000, pages).unwrap();
            assert_eq!(b.len(), 100_000);
            assert!(b.as_ptr().addr().is_multiple_of(4096));
            assert!(b.iter().all(|&x| x == 0.0));
            b[99_999] = 1.0;
            assert_eq!(b.iter().sum::<f32>(), 1.0);
        }
        assert!(Buffer::<u16>::new(0, Pages::Huge).unwrap().is_empty());
        assert!(Buffer::<f32>::new(usize::MAX / 2, Pages::Huge).is_none());
        if !cfg!(miri) {
            // Miri would stop there and then
            assert!(Buffer::<f32>::new(1 << 60, Pages::Huge).is_none());
        }
    }

    #[test]
    fn what_is_never_touched_costs_nothing() {
        // far more than any machine has
        let mut b = Buffer::<f32>::new(if cfg!(miri) || cfg!(debug_assertions) { 1 << 20 } else { 1 << 40 }, Pages::Small).unwrap();
        let last = b.len() - 1;
        b[last] = 2.0;
        assert_eq!(b[last], 2.0);
    }

    #[test]
    #[allow(clippy::reversed_empty_ranges)]
    fn bounds_are_checked() {
        let mut b = Buffer::<f32>::new(10, Pages::Small).unwrap();
        let s = b.share();
        for r in [0..11, 11..11, 5..4, usize::MAX..usize::MAX] {
            // SAFETY: nobody else is using it.
            assert!(std::panic::catch_unwind(|| unsafe { s.slice(r.clone()).len() }).is_err());
            // SAFETY: nobody else is using it.
            assert!(std::panic::catch_unwind(|| unsafe { s.slice_mut(r.clone()).len() }).is_err());
        }
        // SAFETY: nobody else is using it.
        unsafe { s.slice_mut(3..5).fill(1.0) };
        assert_eq!(b[..], [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }
}
