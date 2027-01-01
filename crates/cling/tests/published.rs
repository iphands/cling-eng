//! The finished program with the published models and the two English samples that come with them. Needs `private.toml`, for where the
//! models are: see `context/testing.md`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

const FILES: [&str; 2] = ["en_us-1671__row_000110.wav", "en_us-1852__row_000300.wav"];

fn model(name: &str) -> Option<PathBuf> {
    let file = std::env::var_os("CLING_PRIVATE").map_or(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../private.toml"), PathBuf::from);
    let all: toml::Table = std::fs::read_to_string(file).ok()?.parse().unwrap();
    let found = all.get("models")?.get(name)?.as_str().map(PathBuf::from);
    if found.is_none() {
        eprintln!("    {name} skipped");
    }
    found
}

fn cling(args: &[&str], folder: &Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_cling"));
    c.args(args).current_dir(folder.join("tests/audio"));
    c
}

/// Without the name of the file, which the server doesn't know.
fn nameless(line: &str) -> String {
    format!("{{{}", line.split_once(',').unwrap().1)
}

#[test]
#[ignore = "needs private.toml and models"]
fn the_command() {
    for (name, right) in
        [("published_small", include_str!("published-small.jsonl")), ("published_large", include_str!("published-large.jsonl"))]
    {
        let Some(folder) = model(name) else { continue };
        let dir = folder.to_str().unwrap();
        let out = cling(&["transcribe", "--model", dir, FILES[0], "no-such-file.wav", FILES[1]], &folder).output().unwrap();
        let lines = String::from_utf8(out.stdout).unwrap();
        let lines: Vec<&str> = lines.lines().collect();
        assert_eq!(out.status.code(), Some(1), "a file is missing");
        assert!(lines[1].starts_with(r#"{"file":"no-such-file.wav","error":"#), "{}", lines[1]);
        assert_eq!([lines[0], lines[2]].join("\n") + "\n", right);
        // the same by way of standard input, and as text
        let sound = std::fs::File::open(folder.join("tests/audio").join(FILES[0])).unwrap();
        let out = cling(&["transcribe", "--model", dir, "--format", "text", "-"], &folder).stdin(sound).output().unwrap();
        assert!(out.status.success());
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(!text.trim().is_empty() && right.lines().next().unwrap().contains(&format!("\"text\":\"{}\"", text.trim_end())));
    }
}

struct Running(Child);
impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn post(to: &str, body: &[u8]) -> (String, String) {
    let mut s = TcpStream::connect(to).unwrap();
    write!(s, "POST /v1/transcribe HTTP/1.1\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
    s.write_all(body).unwrap();
    let mut all = String::new();
    s.read_to_string(&mut all).unwrap();
    let (head, body) = all.split_once("\r\n\r\n").unwrap();
    (head.lines().next().unwrap().to_string(), body.to_string())
}

/// 50 requests at once get what the command gives; then a clean end on SIGTERM, and nothing of what was said in the log.
#[test]
#[ignore = "needs private.toml and models"]
fn the_server() {
    let Some(folder) = model("published_small") else { return };
    let mut server = cling(&["serve", "--model", folder.to_str().unwrap(), "--listen", "127.0.0.1:0"], &folder);
    let mut server = Running(server.stderr(Stdio::piped()).spawn().unwrap());
    let mut log = BufReader::new(server.0.stderr.take().unwrap());
    let mut first = String::new();
    log.read_line(&mut first).unwrap();
    let address = first.trim().split_once("http://").unwrap_or_else(|| panic!("{first}")).1;
    let sounds = FILES.map(|f| std::fs::read(folder.join("tests/audio").join(f)).unwrap());
    let right: Vec<String> = include_str!("published-small.jsonl").lines().map(nameless).collect();
    std::thread::scope(|scope| {
        for i in 0..50 {
            let (sound, right) = (&sounds[i % 2], &right[i % 2]);
            scope.spawn(move || {
                let (head, body) = post(address, sound);
                assert_eq!(head, "HTTP/1.1 200 OK");
                assert_eq!(body, *right);
            });
        }
    });
    assert_eq!(post(address, b"no sound").0, "HTTP/1.1 422 Unprocessable Content");
    assert!(Command::new("kill").arg(server.0.id().to_string()).status().unwrap().success());
    assert!(server.0.wait().unwrap().success());
    let mut rest = String::new();
    log.read_to_string(&mut rest).unwrap();
    assert!(rest.ends_with("stopping\n"));
    let said = ["Congress", "congress", "Appropriate", "appropriate"];
    assert!(!said.iter().any(|w| rest.contains(w)), "the log has words in it");
    assert!(TcpStream::connect(address).is_err());
}
