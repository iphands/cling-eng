//! The innermost loop, and the choice between its versions: rows of weights times one panel of 24 frames.
//!
//! ```text
//! m[row][24] += w[row][k] * x[k][24]
//! ```
//!
//! `plain` says what is right; the assembly gives the same bits, only sooner. The reasons are in `context/kernels.md`.
#![allow(dead_code)] // until the products are there

mod plain;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

/// Frames side by side in a panel.
pub const FR: usize = 24;

/// Which version of the innermost loop to use. All give the same results, to the last bit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum KernelChoice {
    /// The fastest that this processor and this build have.
    #[default]
    Auto,
    /// Assembly, for x86-64 with AVX. Only in builds with the feature `asm`.
    Asm,
    /// Plain Rust, compiled for x86-64 with AVX.
    PlainAvx,
    /// Plain Rust, compiled for whatever the whole program is.
    Plain,
}

impl std::str::FromStr for KernelChoice {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Ok(match s {
            "auto" => KernelChoice::Auto,
            "asm" => KernelChoice::Asm,
            "plain-avx" => KernelChoice::PlainAvx,
            "plain" => KernelChoice::Plain,
            _ => return Err(format!("no kernel {s:?}: auto, asm, plain-avx or plain")),
        })
    }
}

/// A version that this processor can run: there is no other way to get one than `choose`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernel(Which);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Which {
    Plain,
    #[cfg(target_arch = "x86_64")]
    PlainAvx,
    #[cfg(all(target_arch = "x86_64", feature = "asm"))]
    Asm,
}

impl Kernel {
    /// The version asked for, or why it can't be had.
    pub fn choose(choice: KernelChoice) -> Result<Kernel, String> {
        #[cfg(target_arch = "x86_64")]
        let avx = is_x86_feature_detected!("avx");
        #[cfg(not(target_arch = "x86_64"))]
        let avx = false;
        let no = |what| Err(format!("this processor has no AVX, which {what} needs"));
        match choice {
            KernelChoice::Plain => Ok(Kernel(Which::Plain)),
            KernelChoice::PlainAvx if !avx => no("plain-avx"),
            KernelChoice::Asm if !cfg!(feature = "asm") => Err("this build has no assembly in it".into()),
            KernelChoice::Asm if !avx => no("asm"),
            KernelChoice::Auto if !avx => Ok(Kernel(Which::Plain)),
            #[cfg(all(target_arch = "x86_64", feature = "asm"))]
            KernelChoice::Asm | KernelChoice::Auto => Ok(Kernel(Which::Asm)),
            #[cfg(target_arch = "x86_64")]
            _ => Ok(Kernel(Which::PlainAvx)),
            #[cfg(not(target_arch = "x86_64"))]
            _ => Ok(Kernel(Which::Plain)),
        }
    }

    /// The name that `KernelChoice` is read from.
    pub fn name(self) -> &'static str {
        match self.0 {
            Which::Plain => "plain",
            #[cfg(target_arch = "x86_64")]
            Which::PlainAvx => "plain-avx",
            #[cfg(all(target_arch = "x86_64", feature = "asm"))]
            Which::Asm => "asm",
        }
    }

    /// `m[row][24] += w * x`, for `kc` inputs and any number of rows.
    ///
    /// - `kc` divides by 8. `x` is `[kc][24]`.
    /// - `w` holds three rows at a time, `[rows / 3][kc][3]`, and at the end `[kc][2]` or `[kc][1]` for what is left.
    /// - `lanes`: how many of the 24 are in use. Those after it are left alone, or are counted too.
    /// - `x` and `m` begin on 32 bytes.
    #[inline]
    pub fn rows(self, kc: usize, rows: usize, lanes: usize, w: &[f32], x: &[f32], m: &mut [f32]) {
        // The assembly relies on these, so they stay in release builds. With both under 2^24 no product overflows.
        assert!(kc > 0 && kc.is_multiple_of(8) && kc < 1 << 24 && rows < 1 << 24);
        assert!(lanes > 0 && lanes <= FR);
        let (w, x, m) = (&w[..kc * rows], &x[..kc * FR], &mut m[..rows * FR]);
        assert!(x.as_ptr().addr() % 32 == 0 && m.as_ptr().addr() % 32 == 0);
        match self.0 {
            Which::Plain => plain::rows(kc, lanes, w, x, m),
            // SAFETY: `choose` has made sure that the processor has AVX.
            #[cfg(target_arch = "x86_64")]
            Which::PlainAvx => unsafe { x86::plain_rows(kc, lanes, w, x, m) },
            // SAFETY: the same; and `kc`, all lengths and the places in memory were checked above.
            #[cfg(all(target_arch = "x86_64", feature = "asm"))]
            Which::Asm => unsafe { x86::asm_rows(kc, rows, lanes, w.as_ptr(), x.as_ptr(), m.as_mut_ptr()) },
        }
    }

    /// Runs `work`, compiled for AVX if this kernel uses that. For whole steps, not for each small function.
    ///
    /// **Only what is inlined into it is compiled so**: write `run(#[inline(always)] || …)`, and `#[inline(always)]` on what that calls.
    #[inline(always)]
    pub fn run<R>(self, work: impl FnOnce() -> R) -> R {
        match self.0 {
            Which::Plain => work(),
            // SAFETY: `choose` has made sure that the processor has AVX.
            #[cfg(target_arch = "x86_64")]
            _ => unsafe { x86::run(work) },
        }
    }
}
