use super::*;
use crate::kernel::KernelChoice;

struct Random(u32);
impl Random {
    fn below(&mut self, n: u32) -> i32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.0 >> 8) % n) as i32
    }
}

/// The value of a way through, or nothing if it isn't one.
fn value_of(path: &[Option<usize>], score: &[f32], classes: usize, label: &[usize]) -> Option<f64> {
    let (mut next, mut before) = (0, None);
    for &p in path {
        if p.is_some() && p != before {
            let skips_no_blank = before.is_some_and(|b: usize| label[b] == label[next.min(label.len() - 1)]);
            if p != Some(next) || skips_no_blank {
                return None;
            }
            next += 1;
        }
        before = p;
    }
    let class = |p: &Option<usize>| p.map_or(classes - 1, |p| label[p]);
    (next == label.len()).then(|| path.iter().enumerate().map(|(t, p)| score[t * classes + class(p)] as f64).sum())
}

#[test]
fn spread_finds_the_best_way() {
    let mut r = Random(1);
    let (mut fits, mut not) = (0, 0);
    for case in 0..1500 {
        // torchaudio's rule for ties isn't always the best one: if one on and two on are equal and better than staying, it stays
        let ties = case % 2 == 0;
        let (frames, labels) = (1 + r.below(7) as usize, 1 + r.below(3) as usize);
        let classes = 3;
        let label: Vec<usize> = (0..labels).map(|_| r.below(2) as usize).collect();
        let score: Vec<f32> = (0..frames * classes).map(|_| if ties { r.below(5) as f32 } else { r.below(1 << 20) as f32 }).collect();
        // every way to give each frame a label or none
        let mut best: Option<f64> = None;
        for mut n in 0..(labels + 1).pow(frames as u32) {
            let path: Vec<Option<usize>> = (0..frames)
                .map(|_| {
                    let p = n % (labels + 1);
                    n /= labels + 1;
                    p.checked_sub(1)
                })
                .collect();
            if let Some(v) = value_of(&path, &score, classes, &label) {
                best = Some(best.map_or(v, |b| b.max(v)));
            }
        }
        let got = spread(&score, classes, &label);
        let value = got.as_ref().map(|p| value_of(p, &score, classes, &label).expect("a way through"));
        assert!(value == best || ties && value.is_some() && value < best, "{value:?} {best:?}");
        if got.is_some() {
            fits += 1;
        } else {
            not += 1;
        }
    }
    assert!(fits > 300 && not > 100, "{fits} {not}");
    assert_eq!(spread(&[0.0; 6], 2, &[]), Some(vec![None; 3]));
}

#[test]
fn place_finds_the_best_places() {
    let mut r = Random(1);
    let (mut found, mut none) = (0, 0);
    for case in 0..250 {
        let (m, n) = (1 + r.below(15) as usize, 1 + r.below(2) as usize);
        let marks: Vec<f32> =
            (0..2 * m).map(|_| if case % 2 == 0 { (r.below(5) - 2) as f32 } else { r.below(1000) as f32 * 0.01 - 5.0 }).collect();
        let words: Vec<Span> = (0..n)
            .map(|_| {
                let a = r.below(m as u32) as usize;
                Span { a, b: a + 1 + r.below(3) as usize }
            })
            .collect();
        let value = |places: &[usize]| {
            let in_order = (1..2 * n).all(|b| places[b] >= places[b - 1] + b % 2 * LEAST);
            in_order.then(|| {
                let each = places.iter().enumerate().map(|(b, &p)| {
                    let anchor = if b % 2 == 1 { words[b / 2].b } else { words[b / 2].a };
                    let x = marks[p.min(m - 1) * 2 + b % 2] as f64;
                    -(-x).exp().ln_1p() - 0.05 * p.abs_diff(anchor) as f64
                });
                each.sum::<f64>()
            })
        };
        let mut best: Option<f64> = None;
        for mut i in 0..(m + 1).pow(2 * n as u32) {
            let places: Vec<usize> = (0..2 * n)
                .map(|_| {
                    let p = i % (m + 1);
                    i /= m + 1;
                    p
                })
                .collect();
            if let Some(v) = value(&places) {
                best = Some(best.map_or(v, |b| b.max(v)));
            }
        }
        match (place(&marks, &words), best) {
            (Some(got), Some(best)) => {
                let places: Vec<usize> = got.iter().flat_map(|w| [w.a, w.b]).collect();
                assert!((value(&places).expect("in order") - best).abs() < 1e-5);
                found += 1;
            }
            (None, None) => none += 1,
            (got, best) => panic!("{got:?} {best:?}"),
        }
    }
    assert!(found > 50 && none > 50, "{found} {none}");
}

/// 20,000 made-up recordings of up to five chunks, half of them with many ties: fast talkers, repeated letters, chunks with nothing in them,
/// words that run over a cut, and words that don't fit. The hash is that of the C engine's own function for the same.
#[test]
fn times_equal_the_c_engine() {
    const D: usize = 32;
    const LABELS: usize = 14965;
    let kernel = Kernel::choose(KernelChoice::Auto).unwrap();
    let mut r = Random(1);
    let (mut weights, mut bias) = (vec![0u16; LABELS * D], vec![0.0; LABELS]);
    for l in [0, 1, 2, 3, 4, LABELS - 1] {
        for w in &mut weights[l * D..][..D] {
            *w = (((r.below(9) - 4) as f32 * 0.25).to_bits() >> 16) as u16;
        }
        bias[l] = (r.below(5) - 2) as f32 * 0.5;
    }
    let labels = Labels::new(D, weights, bias);
    let mut hash = 0xcbf29ce484222325u64;
    let mut add = |x: u32| hash = (hash ^ x as u64).wrapping_mul(0x100000001b3);
    for case in 0..20_000 {
        let chunks = 1 + r.below(5);
        let ties = case % 2 == 0;
        let parts: Vec<(Vec<f32>, Vec<f32>)> = (0..chunks)
            .map(|_| {
                if r.below(10) == 0 {
                    return (vec![], vec![]);
                }
                let frames = 1 + r.below(40) as usize;
                let mels = 8 * frames - r.below(8) as usize;
                let letters =
                    (0..frames * D).map(|_| if ties { (r.below(5) - 2) as f32 } else { (r.below(2001) - 1000) as f32 * 0.002 }).collect();
                let marks =
                    (0..mels * 2).map(|_| if ties { (r.below(7) - 3) as f32 } else { (r.below(2001) - 1000) as f32 * 0.006 }).collect();
                (letters, marks)
            })
            .collect();
        let words: Vec<Vec<u32>> = (0..1 + r.below(20)).map(|_| (0..1 + r.below(4)).map(|_| r.below(5) as u32).collect()).collect();
        let parts: Vec<Part> = parts.iter().map(|(letters, marks)| Part { letters, marks }).collect();
        let words: Vec<&[u32]> = words.iter().map(|w| &w[..]).collect();
        let got = times(kernel, &labels, &parts, &words).unwrap();
        add(got.len() as u32);
        got.iter().for_each(|&(a, b)| {
            add(a);
            add(b);
        });
        assert!(times(kernel, &labels, &parts, &[]).unwrap().is_empty());
    }
    assert_eq!(hash, 0xb786e86e2f435988);
}
