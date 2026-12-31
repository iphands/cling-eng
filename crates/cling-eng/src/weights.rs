//! The file with the weights, `model.safetensors`: the length of the header in 8 bytes, the header in JSON, the numbers.
//!
//! Nothing in it is taken on trust: every length, place and shape is checked before it is used.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde_json::{Map, Value};

use crate::error::Error;

/// A number as it is in the file: the upper half of an `f32`, the low byte first. Not a `u16`, since nothing says that it lies at an even place.
pub type Bf16 = [u8; 2];

#[inline(always)]
pub fn float(b: Bf16) -> f32 {
    f32::from_bits((u16::from_le_bytes(b) as u32) << 16)
}

/// The header of the published models has 0.2 MB.
const MOST_HEADER: u64 = 16 << 20;

struct Entry {
    shape: Vec<usize>,
    from: usize,
}

/// It is read piece by piece, each by the thread that needs it. Mapping it would take a page fault for every few pages, and stop the
/// program if somebody cut the file short meanwhile.
pub struct WeightFile {
    file: File,
    entries: BTreeMap<String, Entry>,
}

#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    file: &'a File,
    pub shape: &'a [usize],
    from: usize,
    /// How many numbers there are for one output.
    row: usize,
}

impl Tensor<'_> {
    /// All numbers for outputs `r` up to `r + n`, added to `to`.
    pub fn read_rows(&self, r: usize, n: usize, to: &mut Vec<Bf16>) -> std::io::Result<()> {
        assert!(r + n <= self.shape.first().copied().unwrap_or(1));
        let at = to.len();
        to.resize(at + n * self.row, [0; 2]);
        read_at(self.file, to[at..].as_flattened_mut(), (self.from + r * self.row * 2) as u64)
    }
    pub fn read(&self) -> Result<Vec<Bf16>, Error> {
        let mut all = vec![];
        self.read_rows(0, self.shape.first().copied().unwrap_or(1), &mut all).map_err(Error::Io)?;
        Ok(all)
    }
    pub fn floats(&self) -> Result<Vec<f32>, Error> {
        Ok(self.read()?.into_iter().map(float).collect())
    }
}

#[cfg(unix)]
fn read_at(file: &File, to: &mut [u8], at: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, to, at)
}
#[cfg(windows)]
fn read_at(file: &File, mut to: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !to.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_read(file, to, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        (to, at) = (&mut to[n..], at + n as u64);
    }
    Ok(())
}

fn wrong(name: &str, why: &str) -> Error {
    Error::Model(format!("model.safetensors: {name} {why}"))
}

/// The header's text, and how many bytes of numbers come after it.
fn header(file: &mut impl Read, size: u64) -> Result<(Vec<u8>, usize), Error> {
    let bad = |why: &str| Error::Model(format!("model.safetensors {why}"));
    let mut first = [0; 8];
    file.read_exact(&mut first).map_err(|_| bad("is too short"))?;
    let header = u64::from_le_bytes(first);
    let data = size.saturating_sub(8).checked_sub(header).ok_or_else(|| bad("is cut short, or isn't a safetensors file"))?;
    if header > MOST_HEADER {
        return Err(bad("has too long a header"));
    }
    let mut text = vec![0; header as usize];
    file.read_exact(&mut text).map_err(Error::Io)?;
    Ok((text, usize::try_from(data).map_err(|_| Error::Memory)?))
}

/// The tensors of type `BF16`, by name, with their places in the file. A leading `model.` is left out: `transformers` puts it there.
/// `data`: how many bytes of numbers the file has.
fn entries(text: &[u8], data: usize) -> Result<BTreeMap<String, Entry>, Error> {
    let bad = |why: &str| Error::Model(format!("model.safetensors {why}"));
    let all: Map<String, Value> = serde_json::from_slice(text).map_err(|e| bad(&format!("has a header that can't be read: {e}")))?;
    let mut entries = BTreeMap::new();
    let mut places = vec![];
    for (name, value) in &all {
        if name == "__metadata__" {
            continue;
        }
        let numbers =
            |what: &str| -> Option<Vec<usize>> { value.get(what)?.as_array()?.iter().map(|v| usize::try_from(v.as_u64()?).ok()).collect() };
        let (Some(kind), Some(shape), Some(place)) =
            (value.get("dtype").and_then(Value::as_str), numbers("shape"), numbers("data_offsets"))
        else {
            return Err(wrong(name, "has an entry that can't be read"));
        };
        let &[from, to] = &place[..] else { return Err(wrong(name, "has an entry that can't be read")) };
        if from > to || to > data {
            return Err(wrong(name, "lies outside of the file"));
        }
        places.push((from, to, name));
        if kind != "BF16" {
            continue;
        }
        let bytes = shape.iter().try_fold(2usize, |n, &d| n.checked_mul(d));
        if bytes != Some(to - from) {
            return Err(wrong(name, "has another size than its shape says"));
        }
        let short = name.strip_prefix("model.").unwrap_or(name);
        let start = 8 + text.len();
        if entries.insert(short.to_string(), Entry { shape, from: start + from }).is_some() {
            return Err(wrong(short, "is there twice"));
        }
    }
    places.retain(|p| p.0 < p.1);
    places.sort_unstable();
    if let Some(p) = places.windows(2).find(|p| p[0].1 > p[1].0) {
        return Err(wrong(p[1].2, "overlaps with another"));
    }
    Ok(entries)
}

impl WeightFile {
    pub fn open(path: &Path) -> Result<WeightFile, Error> {
        let open = || {
            let file = File::open(path)?;
            let size = file.metadata()?.len();
            Ok((file, size))
        };
        let (mut file, size) = open().map_err(|e: std::io::Error| Error::Model(format!("model.safetensors can't be opened: {e}")))?;
        let (text, data) = header(&mut file, size)?;
        Ok(WeightFile { entries: entries(&text, data)?, file })
    }

    /// The names that begin with `start`.
    pub fn names<'a>(&'a self, start: &'a str) -> impl Iterator<Item = &'a str> {
        self.entries.keys().map(String::as_str).filter(move |n| n.starts_with(start))
    }

    #[cfg(test)]
    pub fn entry_shape(&self, name: &str) -> Vec<usize> {
        self.entries[name].shape.clone()
    }

    /// The tensor of that name, which has to have that shape. Ones at the end of a shape don't matter.
    pub fn get(&self, name: &str, shape: &[usize]) -> Result<Tensor<'_>, Error> {
        let e = self.entries.get(name).ok_or_else(|| wrong(name, "is missing"))?;
        fn whole(s: &[usize]) -> &[usize] {
            let ones = s.iter().rev().take_while(|&&d| d == 1).count();
            &s[..s.len() - ones]
        }
        if whole(&e.shape) != whole(shape) {
            return Err(wrong(name, &format!("has the shape {:?} and not {shape:?}", e.shape)));
        }
        let row = e.shape.iter().skip(1).product();
        Ok(Tensor { file: &self.file, shape: &e.shape, from: e.from, row })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(size: u64, text: &str, data: usize) -> Vec<u8> {
        [&size.to_le_bytes()[..], text.as_bytes(), &vec![0; data]].concat()
    }
    fn whole(text: &str, data: usize) -> Vec<u8> {
        file(text.len() as u64, text, data)
    }
    fn why(file: &[u8]) -> String {
        match header(&mut &file[..], file.len() as u64).and_then(|(text, data)| entries(&text, data)) {
            Ok(_) => "nothing wrong".into(),
            Err(e) => e.to_string(),
        }
    }
    fn entry(name: &str, kind: &str, shape: &str, place: &str) -> String {
        format!(r#""{name}":{{"dtype":"{kind}","shape":{shape},"data_offsets":{place}}}"#)
    }

    #[test]
    fn a_good_file() {
        let text = [
            "{\"__metadata__\":{\"format\":\"pt\"}".to_string(),
            entry("model.b", "BF16", "[2,3]", "[0,12]"),
            entry("a", "BF16", "[]", "[13,15]"),
            entry("n", "I64", "[]", "[15,23]") + "}",
        ]
        .join(",");
        let e = entries(text.as_bytes(), 23).unwrap();
        assert_eq!(e.keys().collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!((e["b"].shape.as_slice(), e["b"].from), (&[2, 3][..], 8 + text.len()));
        assert_eq!(why(&whole("{}", 0)), "nothing wrong");
    }

    #[test]
    fn hostile_files_are_errors() {
        for (file, part) in [
            (vec![], "too short"),
            (vec![1; 7], "too short"),
            (file(0, "", 0), "can't be read"),
            (file(100, "{}", 0), "cut short"),
            (file(u64::MAX, "{}", 0), "cut short"),
            (file(1 << 40, "{}", 0), "cut short"),
            (whole(&" ".repeat(MOST_HEADER as usize + 1), 0), "too long"),
            (file(1, "{}", 0), "can't be read"),
            (whole("[]", 0), "can't be read"),
            (whole(&"[".repeat(100_000), 0), "can't be read"),
            (whole("{\"a\":1}", 0), "a has an entry"),
            (whole("{\"a\":{}}", 0), "a has an entry"),
        ] {
            assert!(why(&file).contains(part), "{part}: {}", why(&file));
        }
        for (shape, place, part) in [
            ("[2]", "[0,5]", "another size"),
            ("[2]", "[0,2]", "another size"),
            ("[2]", "[4,0]", "outside"),
            ("[2]", "[8,12]", "outside"),
            ("[2]", "[0,18446744073709551615]", "outside"),
            ("[2]", "[0,18446744073709551616]", "can't be read"),
            ("[2]", "[-4,0]", "can't be read"),
            ("[2]", "[0]", "can't be read"),
            ("[2]", "[0,2,4]", "can't be read"),
            ("[-2]", "[0,4]", "can't be read"),
            ("[2.0]", "[0,4]", "can't be read"),
            ("2", "[0,4]", "can't be read"),
            ("[4294967296,4294967296,2]", "[0,4]", "another size"),
            ("[9223372036854775807]", "[0,4]", "another size"),
        ] {
            let text = format!("{{{}}}", entry("a", "BF16", shape, place));
            assert!(why(&whole(&text, 10)).contains(part), "{shape} {place}: {}", why(&whole(&text, 10)));
        }
        let two = |a: &str, b: &str, pa: &str, pb: &str| {
            whole(&format!("{{{},{}}}", entry(a, "BF16", "[2]", pa), entry(b, "BF16", "[2]", pb)), 10)
        };
        assert!(why(&two("a", "b", "[0,4]", "[2,6]")).contains("overlaps"));
        assert!(why(&two("a", "b", "[0,4]", "[0,4]")).contains("overlaps"));
        assert!(why(&two("a", "model.a", "[0,4]", "[4,8]")).contains("twice"));
        assert_eq!(why(&two("a", "b", "[0,4]", "[4,8]")), "nothing wrong");
    }
}
