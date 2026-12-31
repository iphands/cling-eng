//! Tokens to text, and words to letters: as much of Hugging Face's `tokenizers` as the two files that come with a model need. See
//! `context/tokenizers.md`.
#![forbid(unsafe_code)]
#![allow(dead_code)] // until there is a public interface

use std::path::Path;

use crate::config::Config;
use crate::error::Error;
use std::collections::HashMap;

use caseless::Caseless;
use fancy_regex::Regex;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

const SPACE: char = '\u{2581}';

/// White space as Python has it, which counts four more characters than Rust does.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// The two tokenizers of a model: for the text, and for the letters that words are timed by.
pub struct Text {
    main: Tokenizer,
    letters: Tokenizer,
}

impl Text {
    pub fn open(folder: &Path, config: &Config) -> Result<Text, Error> {
        let open = |name: &str| {
            let json = std::fs::read(folder.join(name)).map_err(|e| Error::Model(format!("{name} can't be read: {e}")))?;
            Tokenizer::new(&json).map_err(|e| Error::Model(format!("{name}: {e}")))
        };
        let text = Text { main: open("tokenizer.json")?, letters: open("alignment_tokenizer/tokenizer.json")? };
        if text.letters.pieces.keys().any(|&id| id as usize >= config.labels) {
            return Err(Error::Model("alignment_tokenizer/tokenizer.json has more letters than the model".into()));
        }
        Ok(text)
    }

    /// Whether a token isn't part of the text.
    pub fn special(&self, token: u32) -> bool {
        self.main.special(token)
    }

    /// The text of a chunk.
    pub fn chunk(&self, tokens: &[u32]) -> String {
        self.main.decode(tokens).trim_matches(is_space).to_string()
    }

    /// The words of a text, each with the labels it is timed by. Some have none: a lone comma has no sound.
    pub fn words(&self, text: &str) -> Vec<(String, Vec<u32>)> {
        let text: Vec<&str> = text.split(is_space).filter(|w| !w.is_empty()).collect();
        let s = self.main.normalize(&text.join(" ")).replace(' ', "\u{2581}");
        let starts = s.match_indices(SPACE).map(|(i, _)| i).filter(|&i| i > 0).chain([s.len()]);
        let (mut words, mut from) = (vec![], 0);
        for to in starts {
            if to > from {
                let word = join([&s[from..to]].into_iter());
                let labels = self.labels(&word);
                words.push((word, labels));
            }
            from = to;
        }
        words
    }

    fn labels(&self, word: &str) -> Vec<u32> {
        let folded: String = word.nfkc().collect::<String>().chars().default_case_fold().collect();
        let space = self.letters.id("\u{2581}");
        self.letters.encode(&folded).into_iter().filter(|&i| Some(i) != space).collect()
    }
}

struct Tokenizer {
    ids: HashMap<String, u32>,
    pieces: HashMap<u32, String>,
    /// Added tokens: found in a text before anything else is done to it.
    added: Vec<(String, u32)>,
    special: Vec<u32>,
    /// Two pieces side by side: how early they are joined, and to what.
    joins: HashMap<(u32, u32), (u32, u32)>,
    unknown: Option<u32>,
    normal: Vec<Normal>,
}

enum Normal {
    Regex(Regex, String),
    Replace(String, String),
    Strip(bool, bool),
    Table(Table),
    Prepend(String),
}

/// SentencePiece's table of replacements: a trie as a double array, then the replacements, each ended by a zero.
struct Table {
    trie: Vec<u32>,
    texts: String,
}

impl Table {
    fn new(b: &[u8]) -> Option<Table> {
        let n = u32::from_le_bytes(b.get(..4)?.try_into().ok()?) as usize;
        let (trie, texts) = b[4..].split_at_checked(n)?;
        let trie: Vec<u32> = trie.as_chunks().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        Some(Table { trie, texts: String::from_utf8(texts.to_vec()).ok()? })
    }

    /// What the *shortest* entry that `s` begins with is replaced by. That the shortest one counts, for all of `s`, is
    /// how `tokenizers` does it.
    fn find(&self, s: &str) -> Option<&str> {
        let next = |at: usize, unit: u32| at ^ ((unit >> 10) as usize) << ((unit & 1 << 9) >> 6);
        let mut at = next(0, *self.trie.first()?);
        for &c in s.as_bytes() {
            if c == 0 {
                return None;
            }
            at ^= c as usize;
            let unit = *self.trie.get(at)?;
            if unit & (1 << 31 | 0xff) != c as u32 {
                return None;
            }
            at = next(at, unit);
            if unit >> 8 & 1 == 1 {
                let from = (self.trie.get(at)? & 0x7fff_ffff) as usize;
                let rest = self.texts.get(from..)?;
                return Some(&rest[..rest.find('\0').unwrap_or(rest.len())]);
            }
        }
        None
    }

    fn apply(&self, s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for g in s.graphemes(true) {
            if let Some(t) = if g.len() < 6 { self.find(g) } else { None } {
                out.push_str(t);
                continue;
            }
            for c in g.chars() {
                match self.find(c.encode_utf8(&mut [0; 4])) {
                    Some(t) => out.push_str(t),
                    None => out.push(c),
                }
            }
        }
        out
    }
}

fn base64(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut bits, mut n) = (0u32, 0);
    for &c in s.trim_end_matches('=').as_bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        bits = bits << 6 | v as u32;
        n += 6;
        if n >= 8 {
            n -= 8;
            out.push((bits >> n) as u8);
        }
    }
    Some(out)
}

fn text<'a>(v: &'a Value, what: &str) -> Result<&'a str, String> {
    v[what].as_str().ok_or(format!("no {what}"))
}

impl Normal {
    fn read(v: &Value, out: &mut Vec<Normal>) -> Result<(), String> {
        out.push(match text(v, "type")? {
            "Sequence" => {
                for v in v["normalizers"].as_array().ok_or("a sequence without a list")? {
                    Normal::read(v, out)?;
                }
                return Ok(());
            }
            "Replace" => {
                let to = text(v, "content")?.to_string();
                match (v["pattern"]["String"].as_str(), v["pattern"]["Regex"].as_str()) {
                    (Some(s), _) => Normal::Replace(s.into(), to),
                    (_, Some(r)) => Normal::Regex(Regex::new(r).map_err(|e| format!("{e}"))?, to),
                    _ => return Err("a replacement without a pattern".into()),
                }
            }
            "Strip" => Normal::Strip(v["strip_left"] == true, v["strip_right"] == true),
            "Prepend" => Normal::Prepend(text(v, "prepend")?.into()),
            "Precompiled" => {
                let b = base64(text(v, "precompiled_charsmap")?);
                Normal::Table(b.and_then(|b| Table::new(&b)).ok_or("its table is damaged")?)
            }
            other => return Err(format!("normalizer {other:?} isn't known here")),
        });
        Ok(())
    }

    fn apply(&self, s: String) -> String {
        match self {
            // it only fails on texts so odd that it gives up, which then stay as they are
            Normal::Regex(r, to) => r.try_replacen(&s, 0, fancy_regex::NoExpand(to)).map(|t| t.into_owned()).unwrap_or(s),
            Normal::Replace(from, to) => s.replace(from, to),
            Normal::Strip(left, right) => {
                let t = if *left { s.trim_start() } else { &s };
                (if *right { t.trim_end() } else { t }).to_string()
            }
            Normal::Table(t) => t.apply(&s),
            Normal::Prepend(p) => {
                if s.is_empty() {
                    s
                } else {
                    format!("{p}{s}")
                }
            }
        }
    }
}

impl Tokenizer {
    fn new(json: &[u8]) -> Result<Tokenizer, String> {
        let v: Value = serde_json::from_slice(json).map_err(|e| format!("{e}"))?;
        let model = &v["model"];
        if model["type"] != "BPE" {
            return Err("only BPE is known here".into());
        }
        let mut ids = HashMap::new();
        for (piece, id) in model["vocab"].as_object().ok_or("no vocabulary")? {
            let id = id.as_u64().and_then(|i| u32::try_from(i).ok()).ok_or("a bad number in the vocabulary")?;
            ids.insert(piece.clone(), id);
        }
        let mut joins = HashMap::new();
        for (rank, m) in model["merges"].as_array().ok_or("no merges")?.iter().enumerate() {
            let (a, b) = match m {
                Value::String(s) => s.split_once(' '),
                _ => m[0].as_str().zip(m[1].as_str()),
            }
            .ok_or("a bad merge")?;
            let id = |s: &str| ids.get(s).copied().ok_or("a merge of pieces that don't exist");
            joins.insert((id(a)?, id(b)?), (rank as u32, id(&format!("{a}{b}"))?));
        }
        let (mut added, mut special) = (vec![], vec![]);
        let mut pieces: HashMap<u32, String> = ids.iter().map(|(p, &i)| (i, p.clone())).collect();
        for t in v["added_tokens"].as_array().into_iter().flatten() {
            let id = t["id"].as_u64().and_then(|i| u32::try_from(i).ok()).ok_or("a bad added token")?;
            let piece = text(t, "content")?.to_string();
            if t["special"] == true {
                special.push(id);
            }
            pieces.insert(id, piece.clone());
            if !piece.is_empty() {
                added.push((piece, id));
            }
        }
        special.sort_unstable();
        let mut normal = vec![];
        if !v["normalizer"].is_null() {
            Normal::read(&v["normalizer"], &mut normal)?;
        }
        let unknown = model["unk_token"].as_str().and_then(|u| ids.get(u).copied());
        Ok(Tokenizer { ids, pieces, added, special, joins, unknown, normal })
    }

    fn id(&self, piece: &str) -> Option<u32> {
        self.ids.get(piece).copied()
    }

    fn special(&self, id: u32) -> bool {
        self.special.binary_search(&id).is_ok()
    }

    fn normalize(&self, s: &str) -> String {
        self.normal.iter().fold(s.to_string(), |s, n| n.apply(s))
    }

    /// Without the special tokens.
    fn decode(&self, tokens: &[u32]) -> String {
        join(tokens.iter().filter(|&&t| !self.special(t)).filter_map(|t| self.pieces.get(t)).map(|s| &s[..]))
    }

    fn encode(&self, s: &str) -> Vec<u32> {
        let (mut out, mut rest) = (vec![], s);
        while !rest.is_empty() {
            // the first added token; of several at the same place the longest
            let hit = self.added.iter().filter_map(|(t, id)| Some((rest.find(&t[..])?, usize::MAX - t.len(), *id))).min();
            let (upto, after, id) = match hit {
                Some((at, len, id)) => (at, at + (usize::MAX - len), Some(id)),
                None => (rest.len(), rest.len(), None),
            };
            self.pieces_of(&self.normalize(&rest[..upto]), &mut out);
            out.extend(id);
            rest = &rest[after..];
        }
        out
    }

    fn pieces_of(&self, s: &str, out: &mut Vec<u32>) {
        let mut p: Vec<u32> = vec![];
        let mut was_unknown = false;
        for c in s.chars() {
            let mut b = [0; 4];
            let c = &*c.encode_utf8(&mut b);
            if let Some(&id) = self.ids.get(c) {
                p.push(id);
                was_unknown = false;
                continue;
            }
            let bytes: Option<Vec<u32>> = c.bytes().map(|b| self.id(&format!("<0x{b:02X}>"))).collect();
            if let Some(bytes) = bytes {
                p.extend(bytes);
                was_unknown = false;
            } else if !was_unknown {
                p.extend(self.unknown); // several in a row are one
                was_unknown = true;
            }
        }
        // the earliest merge first, and of equal ones the leftmost
        const NONE: (u32, u32) = (u32::MAX, 0);
        let join = |p: &[u32], i: usize| p.get(i + 1).and_then(|&b| self.joins.get(&(p[i], b)).copied()).unwrap_or(NONE);
        let mut joins: Vec<(u32, u32)> = (0..p.len()).map(|i| join(&p, i)).collect();
        while let Some(at) = (0..p.len()).min_by_key(|&i| joins[i].0).filter(|&i| joins[i] != NONE) {
            p[at] = joins[at].1;
            p.remove(at + 1);
            joins.remove(at + 1);
            joins[at] = join(&p, at);
            if at > 0 {
                joins[at - 1] = join(&p, at - 1);
            }
        }
        out.extend(p);
    }
}

/// Pieces to text: `▁` is a space, pieces like `<0xE2>` are bytes, and one space at the front goes.
fn join<'a>(pieces: impl Iterator<Item = &'a str>) -> String {
    fn flush(bytes: &mut Vec<u8>, out: &mut String) {
        match std::str::from_utf8(bytes) {
            Ok(s) => out.push_str(s),
            Err(_) => out.extend(bytes.iter().map(|_| '\u{fffd}')),
        }
        bytes.clear();
    }
    let (mut out, mut bytes) = (String::new(), vec![]);
    for p in pieces {
        let byte = p.strip_prefix("<0x").and_then(|p| p.strip_suffix('>')).filter(|h| h.len() == 2);
        if let Some(b) = byte.and_then(|h| u8::from_str_radix(h, 16).ok()) {
            bytes.push(b);
            continue;
        }
        flush(&mut bytes, &mut out);
        out.extend(p.chars().map(|c| if c == SPACE { ' ' } else { c }));
    }
    flush(&mut bytes, &mut out);
    match out.strip_prefix(' ') {
        Some(s) => s.to_string(),
        None => out,
    }
}

#[cfg(test)]
mod tests;
