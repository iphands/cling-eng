//! For the tests that need models or private recordings: where those are, and what the C engine gave for them.
//!
//! The settings are in `private.toml`, which isn't in the repository; see `context/testing.md`. Tests say when they skip something and
//! why. **They never print text, words or the names of files**: only numbers of cases, stages and chunks, and sizes of differences.
#![forbid(unsafe_code)]

use std::fmt::Display;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::Value;
use toml::Table;

/// Prints even when the test passes, which `eprintln!` doesn't.
pub fn say(what: impl Display) {
    let _ = writeln!(std::io::stderr(), "    {what}");
}

/// The settings, or why there are none. An error doesn't quote the file, which has private paths in it.
fn read(file: &Path) -> Result<Table, String> {
    let text = std::fs::read_to_string(file).map_err(|_| "no private.toml".to_string())?;
    text.parse().map_err(|e: toml::de::Error| {
        let line = e.span().map_or(0, |s| text[..s.start].matches('\n').count() + 1);
        format!("private.toml can't be read: line {line}")
    })
}

fn top() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// What `private.toml` says for `[section] name`. A path in it counts from the top of the repository. A file that is there but
/// damaged fails the test.
pub fn setting(section: &str, name: &str) -> Result<PathBuf, String> {
    let file = std::env::var_os("CLING_PRIVATE").map_or(top().join("private.toml"), PathBuf::from);
    let all = match read(&file) {
        Err(why) if file.exists() => panic!("{why}"),
        other => other?,
    };
    let value = all.get(section).and_then(|s| s.get(name)).and_then(|v| v.as_str());
    let path = top().join(value.ok_or(format!("private.toml has no {name} under [{section}]"))?);
    if path.exists() {
        Ok(path)
    } else {
        Err(format!("what {name} under [{section}] names isn't there"))
    }
}

/// One recording, by itself: its sound, what came out, and every stage of every chunk.
pub struct Case {
    folder: PathBuf,
    pub number: usize,
    pub result: Value,
    stages: Value,
}

impl Case {
    fn open(folder: PathBuf, number: usize) -> Case {
        let json = |name| {
            let text = std::fs::read(folder.join(name)).ok();
            text.and_then(|t| serde_json::from_slice(&t).ok()).unwrap_or_else(|| panic!("case {number}: {name} can't be read"))
        };
        Case { result: json("result.json"), stages: json("stages.json"), number, folder }
    }

    pub fn sound(&self) -> Vec<f32> {
        floats(&self.bytes("sound.f32"))
    }

    /// The chunks: from which sample up to which.
    pub fn chunks(&self) -> Vec<(usize, usize)> {
        let at = |v: &Value| v.as_u64().expect("a place in the sound") as usize;
        let list = self.result["chunks"].as_array().expect("a list of chunks");
        list.iter().map(|c| (at(&c[0]), at(&c[1]))).collect()
    }

    /// How many numbers a row of this stage has.
    pub fn width(&self, stage: &str) -> usize {
        let width = self.stages[stage].as_u64();
        width.unwrap_or_else(|| panic!("no stage {stage}")) as usize
    }

    /// A stage as `[row][number]`, with nothing but this chunk in the batch.
    pub fn stage(&self, stage: &str, chunk: usize) -> Vec<f32> {
        floats(&self.bytes(&format!("{stage}.{chunk}.f32")))
    }

    /// The same, with all chunks of the recording in one batch.
    pub fn stage_whole(&self, stage: &str, chunk: usize) -> Vec<f32> {
        floats(&self.bytes(&format!("whole/{stage}.{chunk}.f32")))
    }

    fn bytes(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.folder.join(name)).unwrap_or_else(|_| panic!("case {}: no {name}", self.number))
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0, "half a number at the end");
    bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

/// All cases of a model (`tuned_small` or `tuned_large`), or why there are none.
pub fn cases(model: &str) -> Result<Vec<Case>, String> {
    let folder = setting("golden", model)?;
    let cases: Vec<Case> =
        (1..).map(|n| (folder.join(format!("case-{n:02}")), n)).take_while(|(f, _)| f.exists()).map(|(f, n)| Case::open(f, n)).collect();
    if cases.is_empty() {
        return Err(format!("no golden data for {model}"));
    }
    Ok(cases)
}

/// What came of all cases of a model in one go: a list like that of `Case::result`.
pub fn together(model: &str) -> Result<Value, String> {
    let file = setting("golden", model)?.join("together/results.json");
    let text = std::fs::read(file).map_err(|_| format!("no golden data for all of {model} together"))?;
    serde_json::from_slice(&text).map_err(|_| "the golden data can't be read".to_string())
}

#[test]
fn settings_are_read() {
    let example = read(&top().join("private.example.toml")).unwrap();
    for (section, name) in [("models", "published_small"), ("golden", "tuned_large"), ("speed", "sounds"), ("leaks", "words")] {
        assert!(example[section][name].is_str(), "[{section}] {name}");
    }
    let none = read(Path::new("/nowhere/private.toml"));
    assert_eq!(none.unwrap_err(), "no private.toml");
}

#[test]
fn damaged_settings_are_not_quoted() {
    let file = std::env::temp_dir().join(format!("cling-settings-{}.toml", std::process::id()));
    std::fs::write(&file, "[models]\npublished_small = \"/secret\n").unwrap();
    let why = read(&file).unwrap_err();
    std::fs::remove_file(&file).unwrap();
    assert_eq!(why, "private.toml can't be read: line 2");
}

#[test]
#[ignore = "needs private.toml"]
fn private_golden_data_is_whole() {
    for model in ["tuned_small", "tuned_large"] {
        let cases = match cases(model) {
            Ok(cases) => cases,
            Err(why) => {
                say(format!("{model} skipped: {why}"));
                continue;
            }
        };
        let (mut chunks, mut files) = (0, 0);
        for case in &cases {
            let sound = case.sound();
            assert!(sound.iter().all(|x| x.is_finite()));
            let parts = case.chunks();
            assert_eq!(parts[0].0, 0);
            assert_eq!(parts[parts.len() - 1].1, sound.len());
            for (k, _) in parts.iter().enumerate() {
                let rows = |list: &str| case.result[list][k].as_u64().unwrap() as usize;
                for stage in ["mel", "sub", "ff1", "att", "conv", "layer0", "layer8", "last", "enc", "bridge", "mid", "marks", "kv"] {
                    let mels = matches!(stage, "mel" | "marks");
                    let size = rows(if mels { "mels" } else { "frames" }) * case.width(stage);
                    for x in [case.stage(stage, k), case.stage_whole(stage, k)] {
                        // not assert_eq!: nothing of the contents may be printed
                        assert!(x.len() == size, "case {}: {stage} {k}", case.number);
                        let numbers = stage == "kv" || x.iter().all(|x| x.is_finite());
                        assert!(numbers, "case {}: {stage} {k} has a NaN", case.number);
                        files += 1;
                    }
                }
                chunks += 1;
            }
        }
        say(format!("{model}: {} cases, {chunks} chunks, {files} stages", cases.len()));
    }
}
