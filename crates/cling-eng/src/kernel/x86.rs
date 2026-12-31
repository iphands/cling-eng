//! For x86-64 with AVX and nothing newer: the kernel in assembly, and plain Rust compiled for AVX.
//!
//! The processor this is for multiplies on one port and adds on another, 8 floats each per cycle. A step with 3 rows needs 9 of each,
//! and only 3 broadcasts and 3 loads, which leaves the other ports time enough: 95% of what is possible.

#[cfg(feature = "asm")]
use super::FR;

/// Plain Rust, compiled for AVX.
#[target_feature(enable = "avx")]
pub fn plain_rows(kc: usize, lanes: usize, w: &[f32], x: &[f32], m: &mut [f32]) {
    super::plain::rows(kc, lanes, w, x, m);
}

/// Any work, compiled for AVX as far as it is inlined.
#[target_feature(enable = "avx")]
pub fn run<R>(work: impl FnOnce() -> R) -> R {
    work()
}

/// The next eight inputs of the panel, for 8, 16 or 24 lanes.
#[cfg(feature = "asm")]
macro_rules! load {
    ($k:literal, 1) => {
        concat!("vmovaps ymm9, [{x} + 96*", $k, "]\n")
    };
    ($k:literal, 2) => {
        concat!(load!($k, 1), "vmovaps ymm10, [{x} + 96*", $k, " + 32]\n")
    };
    ($k:literal, 3) => {
        concat!(load!($k, 2), "vmovaps ymm11, [{x} + 96*", $k, " + 64]\n")
    };
}

/// One weight times those, onto the sums of its row. The last product goes in the weight's own register, which saves one.
#[cfg(feature = "asm")]
macro_rules! row {
    (@weight $k:literal, $rows:literal, $r:literal) => { concat!("vbroadcastss ymm12, [{w} + 4*", $k, "*", $rows, " + 4*", $r, "]\n") };
    (@inner $x:literal, $a:literal) => { concat!("vmulps ymm13, ymm12, ", $x, "\nvaddps ", $a, ", ", $a, ", ymm13\n") };
    (@last $x:literal, $a:literal) => { concat!("vmulps ymm12, ymm12, ", $x, "\nvaddps ", $a, ", ", $a, ", ymm12\n") };
    ($k:literal, $rows:literal, $r:literal, 1, $a:literal, $b:literal, $c:literal) => {
        concat!(row!(@weight $k, $rows, $r), row!(@last "ymm9", $a))
    };
    ($k:literal, $rows:literal, $r:literal, 2, $a:literal, $b:literal, $c:literal) => {
        concat!(row!(@weight $k, $rows, $r), row!(@inner "ymm9", $a), row!(@last "ymm10", $b))
    };
    ($k:literal, $rows:literal, $r:literal, 3, $a:literal, $b:literal, $c:literal) => {
        concat!(row!(@weight $k, $rows, $r), row!(@inner "ymm9", $a), row!(@inner "ymm10", $b), row!(@last "ymm11", $c))
    };
}

/// One input, for all rows.
#[cfg(feature = "asm")]
macro_rules! step {
    ($k:literal, 1, $v:tt) => {
        concat!(load!($k, $v), row!($k, 1, 0, $v, "ymm0", "ymm1", "ymm2"))
    };
    ($k:literal, 2, $v:tt) => {
        concat!(load!($k, $v), row!($k, 2, 0, $v, "ymm0", "ymm1", "ymm2"), row!($k, 2, 1, $v, "ymm3", "ymm4", "ymm5"))
    };
    ($k:literal, 3, $v:tt) => {
        concat!(
            load!($k, $v),
            row!($k, 3, 0, $v, "ymm0", "ymm1", "ymm2"),
            row!($k, 3, 1, $v, "ymm3", "ymm4", "ymm5"),
            row!($k, 3, 2, $v, "ymm6", "ymm7", "ymm8")
        )
    };
}

/// The sums, in from memory or out to it.
#[cfg(feature = "asm")]
macro_rules! sums {
    (@in $o:literal, $a:literal) => { concat!("vmovaps ", $a, ", [{m} + ", $o, "]\n") };
    (@out $o:literal, $a:literal) => { concat!("vmovaps [{m} + ", $o, "], ", $a, "\n") };
    ($way:tt, 1, 1) => { sums!(@$way 0, "ymm0") };
    ($way:tt, 1, 2) => { concat!(sums!(@$way 0, "ymm0"), sums!(@$way 32, "ymm1")) };
    ($way:tt, 1, 3) => { concat!(sums!(@$way 0, "ymm0"), sums!(@$way 32, "ymm1"), sums!(@$way 64, "ymm2")) };
    ($way:tt, 2, 1) => { concat!(sums!($way, 1, 1), sums!(@$way 96, "ymm3")) };
    ($way:tt, 2, 2) => { concat!(sums!($way, 1, 2), sums!(@$way 96, "ymm3"), sums!(@$way 128, "ymm4")) };
    ($way:tt, 2, 3) => { concat!(sums!($way, 1, 3), sums!(@$way 96, "ymm3"), sums!(@$way 128, "ymm4"), sums!(@$way 160, "ymm5")) };
    ($way:tt, 3, 1) => { concat!(sums!($way, 2, 1), sums!(@$way 192, "ymm6")) };
    ($way:tt, 3, 2) => { concat!(sums!($way, 2, 2), sums!(@$way 192, "ymm6"), sums!(@$way 224, "ymm7")) };
    ($way:tt, 3, 3) => { concat!(sums!($way, 2, 3), sums!(@$way 192, "ymm6"), sums!(@$way 224, "ymm7"), sums!(@$way 256, "ymm8")) };
}

/// `$rows` rows by 8 times `$v` lanes, eight inputs per turn. It asks for the weights 640 bytes ahead, since they come from the shared
/// cache, and for the results of the rows after these.
#[cfg(feature = "asm")]
macro_rules! kernel {
    ($name:ident, $rows:tt, $v:tt) => {
        /// # Safety
        /// The processor has AVX. `kc` divides by 8 and isn't 0. `w` has `rows * kc` numbers, `x` 24 `kc` and `m` `24 * rows`; the last
        /// two begin on 32 bytes.
        #[target_feature(enable = "avx")]
        #[inline]
        unsafe fn $name(kc: usize, w: *const f32, x: *const f32, m: *mut f32) {
            // SAFETY: reads and writes only what the caller promises. Asking for memory ahead can't fail, wherever it points.
            unsafe {
                std::arch::asm!(
                    "prefetcht0 [{m} + 288]", "prefetcht0 [{m} + 352]", "prefetcht0 [{m} + 416]",
                    "prefetcht0 [{m} + 480]", "prefetcht0 [{m} + 544]",
                    sums!(in, $rows, $v),
                    ".p2align 5",
                    "2:",
                    "prefetcht0 [{w} + 640]", "prefetcht0 [{w} + 704]",
                    step!(0, $rows, $v), step!(1, $rows, $v), step!(2, $rows, $v), step!(3, $rows, $v),
                    step!(4, $rows, $v), step!(5, $rows, $v), step!(6, $rows, $v), step!(7, $rows, $v),
                    concat!("add {w}, 32*", $rows),
                    "add {x}, 768",
                    "dec {n}",
                    "jnz 2b",
                    sums!(out, $rows, $v),
                    w = inout(reg) w => _, x = inout(reg) x => _, n = inout(reg) kc / 8 => _, m = in(reg) m,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _, out("ymm6") _,
                    out("ymm7") _, out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _, out("ymm12") _, out("ymm13") _,
                    options(nostack)
                );
            }
        }
    };
}
#[cfg(feature = "asm")]
mod kernels {
    kernel!(k3x24, 3, 3);
    kernel!(k3x16, 3, 2);
    kernel!(k3x8, 3, 1);
    kernel!(k2x24, 2, 3);
    kernel!(k2x16, 2, 2);
    kernel!(k2x8, 2, 1);
    kernel!(k1x24, 1, 3);
    kernel!(k1x16, 1, 2);
    kernel!(k1x8, 1, 1);

    /// The kernels for 3, 2 and 1 rows by some lanes.
    macro_rules! all_rows {
        ($name:ident, $k3:ident, $k2:ident, $k1:ident) => {
            /// # Safety
            /// As for `super::asm_rows`.
            #[target_feature(enable = "avx")]
            pub unsafe fn $name(kc: usize, rows: usize, w: *const f32, x: *const f32, m: *mut f32) {
                // SAFETY: rows `j` up to `rows` are inside what the caller promises, and so are their weights.
                unsafe {
                    let mut j = 0;
                    while j + 3 <= rows {
                        $k3(kc, w.add(j * kc), x, m.add(j * super::FR));
                        j += 3;
                    }
                    match rows - j {
                        2 => $k2(kc, w.add(j * kc), x, m.add(j * super::FR)),
                        1 => $k1(kc, w.add(j * kc), x, m.add(j * super::FR)),
                        _ => (),
                    }
                }
            }
        };
    }
    all_rows!(rows_24, k3x24, k2x24, k1x24);
    all_rows!(rows_16, k3x16, k2x16, k1x16);
    all_rows!(rows_8, k3x8, k2x8, k1x8);
}

/// # Safety
/// The processor has AVX. `kc` divides by 8 and isn't 0. `w` has `rows * kc` numbers, `x` has `kc * 24` and `m` has `rows * 24`; the last
/// two begin on 32 bytes.
#[cfg(feature = "asm")]
#[target_feature(enable = "avx")]
pub unsafe fn asm_rows(kc: usize, rows: usize, lanes: usize, w: *const f32, x: *const f32, m: *mut f32) {
    // SAFETY: the caller promises the same.
    unsafe {
        match lanes {
            0..=8 => kernels::rows_8(kc, rows, w, x, m),
            9..=16 => kernels::rows_16(kc, rows, w, x, m),
            _ => kernels::rows_24(kc, rows, w, x, m),
        }
    }
    // The compiler does this at the end of its own AVX code, but doesn't look into assembly. Without it, what comes next pays some 70
    // cycles for every change between old and new instructions.
    std::arch::x86_64::_mm256_zeroupper();
}

/// Whether the upper halves of the registers are in use, as the processor itself tells. `None` if it doesn't.
#[cfg(all(test, feature = "asm"))]
pub fn upper_halves_in_use() -> Option<bool> {
    // XGETBV with 1 in ECX says which parts of the state aren't in their first condition; bit 2 is the upper halves
    let leaf = std::arch::x86_64::__cpuid_count(0xd, 1);
    if !is_x86_feature_detected!("xsave") || leaf.eax & 4 == 0 {
        return None;
    }
    let state: u32;
    // SAFETY: the processor has the instruction, as was just asked, and it only reads.
    unsafe { std::arch::asm!("xgetbv", in("ecx") 1, out("eax") state, out("edx") _, options(nomem, nostack)) };
    Some(state & 4 != 0)
}
