//! Results as text.

use std::fmt::Write as _;
use std::io::{self, Write};

use cling_eng::Heard;
use serde_json::Value;

use crate::sound::{Sound, RATE};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Format {
    #[default]
    Json,
    Text,
}
impl std::str::FromStr for Format {
    type Err = String;
    fn from_str(s: &str) -> Result<Format, String> {
        match s {
            "json" => Ok(Format::Json),
            "text" => Ok(Format::Text),
            _ => Err("json or text".into()),
        }
    }
}

impl Format {
    /// A line for a recording. In text, one that failed has an empty line, so that the lines still go with the files.
    pub fn write(self, to: &mut impl Write, sound: &Sound, heard: &Result<Heard, String>) -> io::Result<()> {
        match (self, heard) {
            (Format::Text, heard) => writeln!(to, "{}", heard.as_ref().map_or("", |h| &h.text)),
            (Format::Json, heard) => {
                let mut line = format!("{{\"file\":{}", quoted(&sound.name));
                if let Some(part) = sound.part {
                    let _ = write!(line, ",\"part\":{part}");
                }
                match (heard, &sound.samples) {
                    (Ok(heard), Ok(samples)) => {
                        let _ = write!(line, ",{}", &json(heard, samples.len())[1..]);
                        // without its first brace
                    }
                    (Err(why), _) | (_, Err(why)) => {
                        let _ = write!(line, ",\"error\":{}}}", quoted(why));
                    }
                }
                writeln!(to, "{line}")
            }
        }
    }
}

fn quoted(s: &str) -> String {
    Value::from(s).to_string()
}

/// A result as an object. Times with two digits, straight from whole hundredths.
pub fn json(heard: &Heard, samples: usize) -> String {
    let time = |t: u32| format!("{}.{:02}", t / 100, t % 100);
    let words: Vec<String> = heard.words.iter().map(|w| format!("[{},{},{}]", quoted(&w.text), time(w.start), time(w.end))).collect();
    format!(
        "{{\"seconds\":{:.2},\"text\":{},\"certainty\":{:.3},\"complete\":{},\"words\":[{}]}}",
        samples as f64 / RATE as f64,
        quoted(&heard.text),
        heard.certainty,
        heard.complete,
        words.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(format: Format, sound: &Sound, heard: Result<Heard, String>) -> String {
        let mut out = vec![];
        format.write(&mut out, sound, &heard).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn lines() {
        let mut sound = Sound { name: "a \"b\".wav".into(), part: None, samples: Ok(vec![0.0; 160_320]) };
        let nothing = Heard::default();
        assert_eq!(
            line(Format::Json, &sound, Ok(nothing.clone())),
            "{\"file\":\"a \\\"b\\\".wav\",\"seconds\":10.02,\"text\":\"\",\"certainty\":0.000,\"complete\":false,\"words\":[]}\n"
        );
        sound.part = Some(3);
        let why = line(Format::Json, &sound, Err("no\nsound".into()));
        assert_eq!(why, "{\"file\":\"a \\\"b\\\".wav\",\"part\":3,\"error\":\"no\\nsound\"}\n");
        assert_eq!(line(Format::Text, &sound, Err("no".into())) + &line(Format::Text, &sound, Ok(nothing)), "\n\n");
    }
}
