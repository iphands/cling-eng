//! When each word was said: the best way to spread the words' letters over the frames, and then the marks for starts and ends nearby.
//! After Cohere's own code and torchaudio's `forced_align`, ties and all. See `context/word-times.md`.
#![forbid(unsafe_code)]

use crate::error::Error;
use crate::kernel::Kernel;
use crate::maths::{dot, widen};
use crate::model::Labels;

/// What is known of a chunk.
#[derive(Clone, Copy)]
pub struct Part<'a> {
    /// `[frame][width]`, for the letter head.
    pub letters: &'a [f32],
    /// `[mel][2]`: how much it looks like the start, or the end, of a word.
    pub marks: &'a [f32],
}

/// From the first frame to one past the last.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Span {
    a: usize,
    b: usize,
}

/// Which frames each label gets. `score`: `[frame][classes]`, the blank last. The result is the place in `label` for each frame, or `None`
/// for a blank. Nothing if they don't fit.
fn spread(score: &[f32], classes: usize, label: &[usize]) -> Option<Vec<Option<usize>>> {
    let (frames, labels) = (score.len() / classes, label.len());
    let states = 2 * labels + 1; // blank, label, blank, … label, blank
    let least = labels + repeats(label);
    if labels == 0 {
        return Some(vec![None; frames]);
    }
    if frames < least {
        return None;
    }
    const NONE: f64 = f64::NEG_INFINITY;
    let class = |i: usize| if i % 2 == 1 { label[i / 2] } else { classes - 1 };
    let (mut was, mut now) = (vec![NONE; states], vec![NONE; states]);
    let mut back = vec![0u8; frames * states];
    // the states that can still matter
    let (mut start, mut end) = (if frames > least { 0 } else { 1 }, 2);
    for i in start..end {
        now[i] = score[class(i)] as f64;
    }
    for t in 1..frames {
        if frames - t <= least {
            if start % 2 == 1 && label[start / 2] != label[start / 2 + 1] {
                start += 1;
            }
            start += 1;
        }
        if t <= least {
            if end % 2 == 0 && end < 2 * labels && label[end / 2 - 1] != label[end / 2] {
                end += 1;
            }
            end += 1;
        }
        std::mem::swap(&mut was, &mut now);
        now.fill(NONE);
        let (score, back) = (&score[t * classes..][..classes], &mut back[t * states..][..states]);
        for i in start..end {
            let stay = was[i];
            let one = if i > 0 { was[i - 1] } else { NONE };
            let two = if i % 2 == 1 && i > 1 && label[i / 2] != label[i / 2 - 1] { was[i - 2] } else { NONE };
            // ties go the way that torchaudio has them
            let (best, from) = if two > one && two > stay {
                (two, 2)
            } else if one > stay && one > two {
                (one, 1)
            } else {
                (stay, 0)
            };
            now[i] = best + score[class(i)] as f64;
            back[i] = from;
        }
    }
    let mut i = if now[states - 1] > now[states - 2] { states - 1 } else { states - 2 };
    let mut path = vec![None; frames];
    for t in (0..frames).rev() {
        path[t] = (i % 2 == 1).then_some(i / 2);
        i -= back[t * states + i] as usize;
    }
    Some(path)
}

/// How many labels are the same as the one before.
fn repeats(label: &[usize]) -> usize {
    label.windows(2).filter(|w| w[0] == w[1]).count()
}

/// The frames of each label.
fn spans(path: &[Option<usize>]) -> Vec<Span> {
    let mut spans: Vec<Span> = vec![];
    let mut before = None;
    for (t, &label) in path.iter().enumerate() {
        if label.is_some() {
            if label != before {
                spans.push(Span { a: t, b: t });
            }
            spans.last_mut().expect("there is one").b = t + 1;
        }
        before = label;
    }
    spans
}

/// How far a boundary may be from where the letters are, and how long a word is at least, in rows of the spectrogram.
const WINDOW: usize = 48;
const LEAST: usize = 6;

/// The logarithm of the sigmoid.
fn log_sigmoid(x: f32) -> f32 {
    if x < 0.0 {
        x - x.exp().ln_1p()
    } else {
        -(-x).exp().ln_1p()
    }
}

/// Where words start and end, near their letters. Nothing if there is no way.
fn place(marks: &[f32], words: &[Span]) -> Option<Vec<Span>> {
    const NONE: f64 = -1e18;
    /// What one boundary can do.
    struct Places {
        /// The first.
        low: usize,
        /// Where the boundary before is best, for each place.
        back: Vec<usize>,
    }
    let marks = marks.as_chunks::<2>().0;
    let m = marks.len();
    let mut all: Vec<Places> = vec![];
    // for the places of the boundary before: the best value up to each, and where that is
    let (mut best, mut at): (Vec<f64>, Vec<usize>) = (vec![], vec![]);
    let mut value: Vec<f64> = vec![];
    for b in 0..2 * words.len() {
        let end = b % 2;
        let anchor = if end == 1 { words[b / 2].b } else { words[b / 2].a };
        let (low, high) = (anchor.saturating_sub(WINDOW), (anchor + WINDOW).min(m));
        if low > high {
            return None;
        }
        let mut back = vec![];
        value.clear();
        for p in low..=high {
            // one more place after the last, for the end of the last word
            let mark = marks[p.min(m - 1)][end];
            let mut s = log_sigmoid(mark) as f64 - 0.05 * p.abs_diff(anchor) as f64;
            if let Some(before) = all.last() {
                let latest = (p as isize - (end * LEAST) as isize).min((before.low + best.len()) as isize - 1) - before.low as isize;
                let (q, from) = usize::try_from(latest).map_or((NONE, 0), |l| (best[l], at[l]));
                back.push(from);
                s = if q > NONE / 2.0 { s + q } else { NONE };
            }
            value.push(s);
        }
        if value.iter().all(|&v| v < NONE / 2.0) {
            return None;
        }
        best.clear();
        at.clear();
        for (i, &v) in value.iter().enumerate() {
            // of equal ones the later place
            let (b, a) = if i > 0 && best[i - 1] > v { (best[i - 1], at[i - 1]) } else { (v, i) };
            best.push(b);
            at.push(a);
        }
        all.push(Places { low, back });
    }
    // and here the earliest
    let mut i = 0;
    for (j, v) in value.iter().enumerate() {
        if *v > value[i] {
            i = j;
        }
    }
    let mut result = words.to_vec();
    for (b, places) in all.iter().enumerate().rev() {
        let word = &mut result[b / 2];
        *(if b % 2 == 1 { &mut word.b } else { &mut word.a }) = places.low + i;
        if b > 0 {
            i = places.back[i];
        }
    }
    Some(result)
}

/// Scores of just the labels in use, `[frame][class]`. Those of the whole alphabet would only add the same to all.
fn scores(kernel: Kernel, labels: &Labels, parts: &[Part], classes: &[usize], frames: usize) -> Result<Vec<f32>, Error> {
    let size = frames.checked_mul(classes.len()).ok_or(Error::Memory)?;
    let mut s = vec![];
    s.try_reserve_exact(size).map_err(|_| Error::Memory)?;
    s.resize(size, 0.0);
    let mut row = vec![[0.0; 8]; labels.width() / 8];
    for (j, &class) in classes.iter().enumerate() {
        let bias = labels.bias[class];
        kernel.run(
            #[inline(always)]
            || {
                for (to, x) in row.iter_mut().zip(labels.row(class).as_chunks().0) {
                    *to = widen(*x).0;
                }
                let frames = parts.iter().flat_map(|p| p.letters.chunks_exact(labels.width()));
                for (x, s) in frames.zip(s[j..].iter_mut().step_by(classes.len())) {
                    *s = dot(&row, x.as_chunks().0) + bias;
                }
            },
        );
    }
    Ok(s)
}

/// Start and end of each word, in hundredths of a second from the start of the recording. `parts`: its chunks; `words`: the labels of each
/// word, at least one. The last words get no times if they don't fit.
pub fn times(kernel: Kernel, labels: &Labels, parts: &[Part], words: &[&[u32]]) -> Result<Vec<(u32, u32)>, Error> {
    let parts: Vec<Part> = parts.iter().copied().filter(|p| !p.letters.is_empty()).collect();
    let of: Vec<usize> = words.iter().enumerate().flat_map(|(w, l)| l.iter().map(move |_| w)).collect();
    let n = of.len();
    if n == 0 || parts.is_empty() {
        return Ok(vec![]);
    }
    let mut classes: Vec<usize> = words.iter().flat_map(|w| w.iter().map(|&l| l as usize)).collect();
    classes.sort_unstable();
    classes.dedup();
    let label: Vec<usize> = words.iter().flat_map(|w| w.iter().map(|&l| classes.partition_point(|&c| c < l as usize))).collect();
    classes.push(labels.blank());
    let k = classes.len();

    // the first frame of each chunk, and the rows that each frame stands for
    let (mut first, mut rows, mut mels) = (vec![0], vec![], 0);
    for p in &parts {
        let (frames, m) = (p.letters.len() / labels.width(), p.marks.len() / 2);
        rows.extend((0..frames).map(|t| Span { a: mels + 8 * t, b: mels + if parts.len() == 1 { 8 * t + 8 } else { (8 * t + 8).min(m) } }));
        first.push(rows.len());
        mels += m;
    }
    let frames = rows.len();
    let score = scores(kernel, labels, &parts, &classes, frames)?;

    let mut got: Vec<Span> = vec![];
    if parts.len() == 1 {
        // for fast talkers each frame is cut in two
        let cut = if frames >= n + repeats(&label) { 1 } else { 2 };
        let path = if cut == 1 {
            spread(&score, k, &label)
        } else {
            let twice: Vec<f32> = score.chunks_exact(k).flat_map(|s| [s, s]).flatten().copied().collect();
            spread(&twice, k, &label)
        };
        let Some(path) = path else { return Ok(vec![]) };
        got = spans(&path).into_iter().map(|s| Span { a: s.a * 8 / cut, b: s.b * 8 / cut }).collect();
    } else {
        // over several chunks: three at a time, kept up to the first cut where nobody speaks
        let mut at = 0;
        for cut in 1..=parts.len() {
            if got.len() >= n {
                break;
            }
            let stop = (cut + 2).min(parts.len());
            let (last, from, some) = (stop == parts.len(), first[at], first[stop] - first[at]);
            let left = &label[got.len()..];
            let these = if last { left } else { &left[..left.len().min(some)] };
            let least = these.len() + repeats(these);
            let mut window = score[from * k..][..some * k].to_vec();
            if !last || some < least {
                // frames where any label costs nothing: those that aren't in the sound go there
                window.resize((some + least) * k, 0.0);
            }
            let path = spread(&window, k, these).ok_or_else(|| Error::Internal("labels don't fit, and they should".into()))?;
            let keep = first[cut] - from;
            if cut < parts.len() && (path[keep - 1].is_some() || path[keep].is_some()) {
                continue;
            }
            got.extend(spans(&path[..keep]).into_iter().map(|s| Span { a: rows[from + s.a].a, b: rows[from + s.b - 1].b }));
            at = cut;
        }
    }

    // words with all their letters
    while !got.is_empty() && got.len() < n && of[got.len()] == of[got.len() - 1] {
        got.truncate(of.partition_point(|&w| w < of[got.len()]));
    }
    let mut word: Vec<Span> = vec![];
    for (i, s) in got.iter().enumerate() {
        if i == 0 || of[i] != of[i - 1] {
            word.push(*s);
        }
        word.last_mut().expect("there is one").b = s.b;
    }
    let marks: Vec<f32> = parts.iter().flat_map(|p| p.marks).copied().collect();
    let placed = place(&marks, &word).unwrap_or_else(|| word.iter().map(|w| Span { a: w.a, b: w.b.min(mels) }).collect());
    Ok(placed.iter().map(|w| (w.a as u32, w.b as u32)).collect())
}

#[cfg(test)]
mod tests;
