use serde_json::json;

use super::*;
use crate::made_up::{Folder, MadeUp};
use crate::private::{cases, say, setting};

fn made_up() -> (Folder, Config) {
    let folder = Folder::new();
    let model = MadeUp::new(256, 8);
    model.write_zeros(&folder);
    let config = Config::read(model.config.to_string().as_bytes()).unwrap();
    (folder, config)
}

#[test]
fn made_up_words() {
    let (folder, config) = made_up();
    let t = Text::open(folder.path(), &config).unwrap();
    // specials are left out, and bytes that aren't UTF-8 become a sign for that
    assert_eq!(t.chunk(&[7, 9, 8, 3, 12, 16]), "bbba be\u{fffd}");
    assert_eq!(t.chunk(&[]), "");
    assert!(t.special(3) && !t.special(9));
    let words = t.words("  abc\t\x1cFACE  f af \u{ff41}\u{ff42} zz");
    let right = [("abc", vec![7, 4]), ("FACE", vec![2, 4, 6]), ("f", vec![]), ("af", vec![2, 0]), ("ab", vec![7]), ("zz", vec![0])];
    let got: Vec<(&str, Vec<u32>)> = words.iter().map(|(w, l)| (&w[..], l.clone())).collect();
    assert_eq!(got.len(), right.len());
    for (i, (got, right)) in got.iter().zip(&right).enumerate() {
        assert_eq!(got.1, right.1, "labels of word {i}");
        // full-width letters stay in the word
        assert_eq!(got.0, if i == 4 { "\u{ff41}\u{ff42}" } else { right.0 });
    }
    assert!(t.words(" \n ").is_empty());
}

/// The merges are gone through as in the simplest way to write it, and a very long word takes no time.
#[test]
fn merges() {
    let vocab = json!({"a": 0, "b": 1, "ab": 2, "ba": 3, "aba": 4, "abab": 5, "aa": 6});
    let model = json!({"type": "BPE", "vocab": vocab, "merges": ["a b", ["b", "a"], "ab a", "ab ab", "a a"]});
    let t = Tokenizer::new(json!({ "model": model }).to_string().as_bytes()).unwrap();
    let simple = |s: &str| {
        let mut p: Vec<u32> = s.chars().map(|c| t.ids[&c.to_string()]).collect();
        while let Some((_, at, id)) =
            p.windows(2).enumerate().filter_map(|(i, w)| t.joins.get(&(w[0], w[1])).map(|&(r, id)| (r, i, id))).min()
        {
            p[at] = id;
            p.remove(at + 1);
        }
        p
    };
    for n in 0..1u32 << 10 {
        let s: String = (0..10).map(|i| if n >> i & 1 == 1 { 'a' } else { 'b' }).collect();
        for l in 0..10 {
            assert_eq!(t.encode(&s[..l]), simple(&s[..l]), "{}", &s[..l]);
        }
    }
    assert_eq!(t.encode(&"ab".repeat(5000)), vec![5; 2500]);
}

/// One entry: A becomes b.
#[test]
fn a_table_of_replacements() {
    let mut trie = vec![0u32; 400];
    trie[0] = 256 << 10;
    trie[256 ^ 0x41] = 0x41 | 1 << 8 | 3 << 10;
    trie[256 ^ 0x41 ^ 3] = 1 << 31;
    let bytes: Vec<u8> = [1600].iter().chain(&trie).flat_map(|x| x.to_le_bytes()).chain(*b"b\0").collect();
    let t = Table::new(&bytes).unwrap();
    assert_eq!(t.apply("xAAy\u{e9}\0A"), "xbby\u{e9}\0b");
    // with a mark on it it is one grapheme, and the shortest entry replaces all of that
    assert_eq!(t.apply("A\u{301}."), "b.");
    for n in [0, 3, 4, 500, 1603] {
        assert!(Table::new(&bytes[..n]).is_none());
    }
    // damaged, but not in a way that shows before
    for at in 0..400 {
        let mut b = bytes.clone();
        b[at * 4 + 4..at * 4 + 8].fill(0xff);
        Table::new(&b).unwrap().apply("AbA");
    }
    assert_eq!(base64("aGk+/w==").unwrap(), b"hi>\xff");
    assert!(base64("a*").is_none());
}

#[test]
fn damaged_files_are_an_error() {
    let (folder, config) = made_up();
    let fails = |name: &str, change: &dyn Fn(&mut Value)| {
        let path = folder.path().join(name);
        let old = std::fs::read(&path).unwrap();
        let mut v = serde_json::from_slice(&old).unwrap();
        change(&mut v);
        std::fs::write(&path, v.to_string()).unwrap();
        let e = Text::open(folder.path(), &config).err().map(|e| e.to_string()).expect("an error");
        assert!(e.starts_with(name), "{e}");
        std::fs::write(&path, old).unwrap();
    };
    for name in ["tokenizer.json", "alignment_tokenizer/tokenizer.json"] {
        fails(name, &|v| *v = json!(3));
        fails(name, &|v| v["model"]["type"] = json!("WordPiece"));
        fails(name, &|v| v["model"]["vocab"]["x"] = json!(-1));
        fails(name, &|v| v["model"]["merges"] = json!(["a zz"]));
        fails(name, &|v| v["model"]["merges"] = json!([3]));
        fails(name, &|v| v["normalizer"]["type"] = json!("NFD"));
        fails(name, &|v| v["normalizer"] = json!({"type": "Replace", "pattern": {"Regex": "("}, "content": ""}));
        fails(name, &|v| v["normalizer"] = json!({"type": "Precompiled", "precompiled_charsmap": "AAAA"}));
    }
    fails("alignment_tokenizer/tokenizer.json", &|v| v["model"]["vocab"]["x"] = json!(8));
    std::fs::remove_file(folder.path().join("tokenizer.json")).unwrap();
    assert!(Text::open(folder.path(), &config).is_err());
}

/// The files of a real model; all that there are have the same.
fn real() -> Option<Text> {
    for name in ["published_small", "published_large", "tuned_small", "tuned_large"] {
        if let Ok(folder) = setting("models", name) {
            let config = Config::read(&std::fs::read(folder.join("config.json")).unwrap()).unwrap();
            return Some(Text::open(&folder, &config).unwrap());
        }
    }
    say("skipped: no model");
    None
}

/// Made-up words, with what Python's `tokenizers` 0.23.3 and its own Unicode tables make of them.
#[test]
#[ignore = "needs private.toml and models"]
fn words_and_labels_equal_the_python() {
    let Some(t) = real() else { return };
    let list: Vec<Value> = serde_json::from_str(include_str!("words.json")).unwrap();
    for line in &list {
        let got: Vec<Value> = t.words(line[0].as_str().unwrap()).into_iter().map(|(w, l)| json!([w, l])).collect();
        assert_eq!(json!(got), line[1], "{}", line[0]);
    }
    say(format!("{} made-up texts, all the same", list.len()));
}

/// Every token by itself, and 10,000 runs of them, as a hash of what Python gives.
#[test]
#[ignore = "needs private.toml and models"]
fn tokens_equal_the_python() {
    let Some(t) = real() else { return };
    let mut hash = 0xcbf29ce484222325u64;
    let mut add = |tokens: &[u32]| {
        for b in t.main.decode(tokens).bytes().chain([0xff]) {
            hash = (hash ^ b as u64).wrapping_mul(0x100000001b3);
        }
    };
    (0..16384).for_each(|i| add(&[i]));
    let mut r = 1u32;
    let mut next = |n: u32| {
        r = r.wrapping_mul(1664525).wrapping_add(1013904223);
        (r >> 8) % n
    };
    for _ in 0..10_000 {
        // many single bytes, which are the tokens from 255 on
        let run: Vec<u32> = (0..1 + next(40)).map(|_| if next(10) < 7 { next(16384) } else { 255 + next(265) }).collect();
        add(&run);
    }
    assert_eq!(hash, HASH);
}

#[test]
#[ignore = "needs private.toml and models"]
fn private_texts_equal_the_python() {
    for name in ["tuned_small", "tuned_large"] {
        let (cases, _) = match cases(name).and_then(|c| Ok((c, setting("models", name)?))) {
            Ok(found) => found,
            Err(why) => {
                say(format!("{name} skipped: {why}"));
                continue;
            }
        };
        let Some(t) = real() else { return };
        let mut n = 0;
        for case in &cases {
            let numbers = |v: &Value| -> Vec<u32> { v.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect() };
            let chunks: Vec<String> =
                case.result["tokens"].as_array().unwrap().iter().map(|c| t.chunk(&numbers(c))).filter(|c| !c.is_empty()).collect();
            let text = chunks.join(" ");
            // nothing of the contents may be printed
            assert!(case.result["text"] == json!(text), "case {}: another text", case.number);
            let words: Vec<Value> = t.words(&text).into_iter().map(|(w, l)| json!([w, l])).collect();
            assert!(case.result["labels"] == json!(words), "case {}: other words or labels", case.number);
            n += words.len();
        }
        say(format!("{name}: {} texts with {n} words, all the same", cases.len()));
    }
}

/// Made with the same numbers in Python.
const HASH: u64 = 0x2eabe6e79d00f1e2;
