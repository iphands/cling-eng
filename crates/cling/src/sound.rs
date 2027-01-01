//! Recordings out of files.

use std::io::Read;
use std::path::{Path, PathBuf};

pub const RATE: usize = 16000;

/// Samples without a header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    S16,
    F32,
}
impl std::str::FromStr for Kind {
    type Err = String;
    fn from_str(s: &str) -> Result<Kind, String> {
        match s {
            "s16le" => Ok(Kind::S16),
            "f32le" => Ok(Kind::F32),
            _ => Err("s16le or f32le".into()),
        }
    }
}

impl Kind {
    pub fn samples(self, bytes: &[u8]) -> Result<Vec<f32>, String> {
        let (size, name) = match self {
            Kind::S16 => (2, "s16le"),
            Kind::F32 => (4, "f32le"),
        };
        if !bytes.len().is_multiple_of(size) {
            return Err(format!("{} bytes aren't a whole number of {name} samples", bytes.len()));
        }
        Ok(match self {
            Kind::S16 => bytes.as_chunks().0.iter().map(|b| i16::from_le_bytes(*b) as f32 / 32768.0).collect(),
            Kind::F32 => bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        })
    }
}

/// A recording, or why there is none.
pub struct Sound {
    /// The name of the file, as it was given.
    pub name: String,
    /// Which one in the file, from 1, if it holds many.
    pub part: Option<usize>,
    pub samples: Result<Vec<f32>, String>,
}

/// All recordings, read when they are asked for. Only a bad list of lengths is an error for all.
pub fn read(files: &[PathBuf], raw: Option<Kind>, lengths: Option<&Path>) -> Result<Box<dyn Iterator<Item = Sound>>, String> {
    let one = move |file: &Path| {
        let bytes = if file == Path::new("-") {
            let mut bytes = vec![];
            std::io::stdin().lock().read_to_end(&mut bytes).map(|_| bytes)
        } else {
            std::fs::read(file)
        };
        let bytes = bytes.map_err(|e| e.to_string())?;
        match raw {
            Some(kind) => kind.samples(&bytes),
            None => cling_eng::wav::read(&bytes).map_err(|e| e.to_string()),
        }
    };
    let Some(lengths) = lengths else {
        let files: Vec<PathBuf> = files.to_vec();
        return Ok(Box::new(files.into_iter().map(move |f| Sound { name: f.display().to_string(), part: None, samples: one(&f) })));
    };
    let (list, name) = (lengths.display(), files[0].display().to_string());
    let text = std::fs::read_to_string(lengths).map_err(|e| format!("{list}: {e}"))?;
    let lengths: Vec<usize> = text
        .lines()
        .enumerate()
        .map(|(i, l)| l.trim().parse().map_err(|_| format!("{list}: line {} isn't a number", i + 1)))
        .collect::<Result<_, _>>()?;
    let all = one(&files[0]).map_err(|e| format!("{name}: {e}"))?;
    if lengths.iter().try_fold(0usize, |sum, &n| sum.checked_add(n)) != Some(all.len()) {
        return Err(format!("{list}: the lengths don't add up to the {} samples of {name}", all.len()));
    }
    let mut at = 0;
    Ok(Box::new(lengths.into_iter().enumerate().map(move |(i, n)| {
        at += n;
        Sound { name: name.clone(), part: Some(i + 1), samples: Ok(all[at - n..at].to_vec()) }
    })))
}

/// Lots of up to so many samples, or of a single recording that is longer.
pub fn lots(sounds: impl Iterator<Item = Sound>, most: usize) -> impl Iterator<Item = Vec<Sound>> {
    let mut sounds = sounds.peekable();
    std::iter::from_fn(move || {
        let size = |s: &Sound| s.samples.as_ref().map_or(0, |s| s.len());
        let first = sounds.next()?;
        let mut total = size(&first);
        let mut lot = vec![first];
        while let Some(next) = sounds.next_if(|s| total + size(s) <= most) {
            total += size(&next);
            lot.push(next);
        }
        Some(lot)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_samples() {
        assert_eq!(Kind::S16.samples(&[0, 0x40, 0, 0x80]).unwrap(), [0.5, -1.0]);
        assert_eq!(Kind::F32.samples(&0.25f32.to_le_bytes()).unwrap(), [0.25]);
        assert!(Kind::S16.samples(&[1]).is_err() && Kind::F32.samples(&[1, 2]).is_err());
    }

    #[test]
    fn files_and_lengths() {
        let folder = std::env::temp_dir().join(format!("cling-test-{}", std::process::id()));
        std::fs::create_dir(&folder).unwrap();
        let (sound, list) = (folder.join("x"), folder.join("lengths"));
        std::fs::write(&sound, [0u8; 20]).unwrap();
        let files = [sound];
        let sizes = |lengths: &str| {
            std::fs::write(&list, lengths).unwrap();
            read(&files, Some(Kind::S16), Some(&list)).map(|s| s.map(|s| (s.part.unwrap(), s.samples.unwrap().len())).collect::<Vec<_>>())
        };
        assert_eq!(sizes("3\n0\n 7\n"), Ok(vec![(1, 3), (2, 0), (3, 7)]));
        for bad in ["3", "3\n8", "3\nx\n7", "-3\n13", "18446744073709551615\n11"] {
            assert!(sizes(bad).is_err(), "{bad}");
        }
        // no WAV file, and none at all: both only concern themselves
        let files = [files[0].clone(), folder.join("none")];
        assert!(read(&files, None, None).unwrap().all(|s| s.samples.is_err()));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn lots_are_bounded() {
        let sound =
            |n: usize| Sound { name: String::new(), part: None, samples: if n == 99 { Err("bad".into()) } else { Ok(vec![0.0; n]) } };
        let sizes = |list: &[usize]| lots(list.iter().copied().map(sound), 10).map(|l| l.len()).collect::<Vec<_>>();
        assert_eq!(sizes(&[5, 5, 1, 20, 99, 10, 1]), [2, 1, 1, 2, 1]);
        assert!(sizes(&[]).is_empty());
    }
}
