use super::*;
use crate::config::BOUNDARY as N;
use crate::kernel::KernelChoice;
use crate::made_up::{Folder, MadeUp};
use crate::memory::{Buffer, Pages};
use crate::model::Model;
use crate::private::{cases, say, setting};
use crate::team::Team;

/// A weight, out of the order in which the kernel reads them.
fn weight(w: &Small, inputs: usize, row: usize, input: usize) -> f64 {
    let (n, k0) = (w.bias.len(), input / SMALL * SMALL);
    let kc = SMALL.min(inputs - k0);
    let (j, wide) = (row / 3 * 3, 3.min(n - row / 3 * 3));
    w.weights[n * k0 + j * kc + (input - k0) * wide + row - j] as f64
}

/// The network as its description has it, one number at a time.
fn plainly(b: &Boundary, mel: &[f32], heard: &[f32]) -> Vec<f64> {
    let m = mel.len() / BANDS;
    let mel_at = |t: isize, c: usize| if t < 0 || t >= m as isize { 0.0 } else { mel[t as usize * BANDS + c] as f64 };
    let mut x = vec![[0f64; N]; m];
    for t in 0..m {
        for c in 0..N {
            x[t][c] = (b.mel.bias[c] + heard[t / 8 * N + c] + b.encoder.bias.as_ref().unwrap()[c] + b.sub[t % 8 * N + c]) as f64;
            for i in 0..BANDS * 5 {
                x[t][c] += weight(&b.mel, BANDS * 5, c, i) * mel_at(t as isize + i as isize % 5 - 2, i / 5);
            }
        }
    }
    for (n, block) in b.blocks.iter().enumerate() {
        let count = (m * N) as f64;
        let mean = x.iter().flatten().sum::<f64>() / count;
        let f = 1.0 / (x.iter().flatten().map(|x| (x - mean).powi(2)).sum::<f64>() / count + 1e-5).sqrt();
        let z: Vec<Vec<f64>> = x
            .iter()
            .map(|x| (0..N).map(|c| (x[c] - mean) * f * block.norm.weights[c] as f64 + block.norm.bias[c] as f64).collect())
            .collect();
        for t in 0..m {
            let gelu = |x: f64| {
                // the integral of the bell curve, by many small steps
                let steps = 400;
                let h = x / steps as f64;
                let bell = |t: f64| (-t * t / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
                x * (0.5 + (0..steps).map(|i| bell((i as f64 + 0.5) * h) * h).sum::<f64>())
            };
            let y: Vec<f64> = (0..N)
                .map(|c| {
                    let sum: f64 = (0..N * 5)
                        .map(|i| {
                            let from = t as isize + (i as isize % 5 - 2) * (1 << n);
                            if from < 0 || from >= m as isize {
                                0.0
                            } else {
                                weight(&block.conv, N * 5, c, i) * z[from as usize][i / 5]
                            }
                        })
                        .sum();
                    gelu(sum + block.conv.bias[c] as f64)
                })
                .collect();
            for c in 0..N {
                x[t][c] += (0..N).map(|i| weight(&block.point, N, c, i) * y[i]).sum::<f64>() + block.point.bias[c] as f64;
            }
        }
    }
    x.iter().flat_map(|x| [0, 1].map(|j| (0..N).map(|i| weight(&b.out, N, j, i) * x[i]).sum::<f64>() + b.out.bias[j] as f64)).collect()
}

#[test]
fn marks_are_right() {
    let folder = Folder::new();
    MadeUp::new(256, 8).write(&folder, "");
    let model = Model::open(folder.path(), &mut Team::new(2, 0, 4).unwrap()).unwrap();
    let mut r = 1u32;
    let mut next = || {
        r = r.wrapping_mul(1664525).wrapping_add(1013904223);
        (r >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    let mut scratch = Buffer::new(SCRATCH, Pages::Small).unwrap();
    for m in [1, 7, 24, 61] {
        let mel: Vec<f32> = (0..m * BANDS).map(|_| next()).collect();
        let heard: Vec<f32> = (0..m.div_ceil(8) * N).map(|_| next()).collect();
        let right = plainly(&model.boundary, &mel, &heard);
        let mut first: Option<Vec<f32>> = None;
        for kernel in [KernelChoice::Plain, KernelChoice::PlainAvx, KernelChoice::Asm] {
            let Ok(kernel) = Kernel::choose(kernel) else { continue };
            scratch.fill(7e5); // what others leave there
            let mut out = vec![0.0; m * 2];
            marks(kernel, &model.boundary, &mel, &heard, &mut out, &mut scratch);
            for (i, (a, b)) in out.iter().zip(&right).enumerate() {
                assert!((*a as f64 - b).abs() < 2e-4, "{m} rows, number {i}: {a} {b}");
            }
            assert_eq!(*first.get_or_insert(out.clone()), out, "{}", kernel.name());
        }
    }
}

/// Of each chunk by itself, from the golden spectrogram and the golden frames.
#[test]
#[ignore = "needs private.toml and models"]
fn private_marks_equal_the_c_engine() {
    let kernel = Kernel::choose(KernelChoice::Auto).unwrap();
    for name in ["tuned_small", "tuned_large"] {
        let (cases, folder) = match cases(name).and_then(|c| Ok((c, setting("models", name)?))) {
            Ok(found) => found,
            Err(why) => {
                say(format!("{name} skipped: {why}"));
                continue;
            }
        };
        let model = Model::open(&folder, &mut Team::new(crate::team::cores(), 0, 4).unwrap()).unwrap();
        let mut scratch = Buffer::new(SCRATCH, Pages::Huge).unwrap();
        let (mut numbers, mut other) = (0, 0);
        for case in &cases {
            for i in 0..case.chunks().len() {
                let right = case.stage("marks", i);
                let mut out = vec![0.0; right.len()];
                marks(kernel, &model.boundary, &case.stage("mel", i), &case.stage("mid", i), &mut out, &mut scratch);
                other += out.iter().zip(&right).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                numbers += out.len();
            }
        }
        say(format!("{name}: {numbers} marks, {other} differ"));
        assert_eq!(other, 0);
    }
}
