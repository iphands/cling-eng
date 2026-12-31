//! The definition of what every kernel has to give: for each number of `m`, and for each `k` in order, one multiplication, rounded, and
//! one addition, rounded. It is compiled twice, see `x86::plain_rows`.
#![forbid(unsafe_code)]

use super::FR;

/// See `Kernel::rows`, which has checked everything.
#[inline(always)]
pub fn rows(kc: usize, lanes: usize, w: &[f32], x: &[f32], m: &mut [f32]) {
    match lanes {
        0..=8 => some_lanes::<8>(kc, w, x, m),
        9..=16 => some_lanes::<16>(kc, w, x, m),
        _ => some_lanes::<24>(kc, w, x, m),
    }
}

#[inline(always)]
fn some_lanes<const L: usize>(kc: usize, w: &[f32], x: &[f32], m: &mut [f32]) {
    let (three, rest) = m.as_chunks_mut::<{ 3 * FR }>();
    let mut w = w.chunks_exact(3 * kc);
    for (m, w) in three.iter_mut().zip(w.by_ref()) {
        block::<3, L>(w, x, m);
    }
    match rest.len() / FR {
        2 => block::<2, L>(w.remainder(), x, rest),
        1 => block::<1, L>(w.remainder(), x, rest),
        _ => (),
    }
}

/// `R` rows by `L` lanes.
#[inline(always)]
fn block<const R: usize, const L: usize>(w: &[f32], x: &[f32], m: &mut [f32]) {
    let mut a = [[0f32; L]; R];
    for (a, m) in a.iter_mut().zip(m.as_chunks::<FR>().0) {
        a.copy_from_slice(&m[..L]);
    }
    for (w, x) in w.as_chunks::<R>().0.iter().zip(x.as_chunks::<FR>().0) {
        let x: &[f32; L] = x[..L].try_into().unwrap();
        for r in 0..R {
            let b = w[r];
            for l in 0..L {
                a[r][l] += b * x[l];
            }
        }
    }
    for (a, m) in a.iter().zip(m.as_chunks_mut::<FR>().0) {
        m[..L].copy_from_slice(a);
    }
}
