//! As much of HTTP/1.1 as two addresses need, strictly: one request for each connection, with a length, a limit and a deadline.

use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::time::{Duration, Instant};

/// Bytes that the first line and the headers may have.
const MOST_HEAD: usize = 16 << 10;

#[derive(Debug, PartialEq)]
pub struct Head {
    pub method: String,
    pub path: String,
    /// What follows a `?`.
    pub query: String,
    pub length: Option<usize>,
    /// Without what follows a `;`, in lower case.
    pub kind: String,
    /// The client waits for a word before it sends the body.
    pub expects: bool,
}

/// What goes back.
#[derive(Debug, PartialEq)]
pub struct Answer {
    pub code: u16,
    pub body: String,
}

impl Answer {
    pub fn error(code: u16, why: &str) -> Answer {
        Answer { code, body: format!("{{\"error\":{}}}", serde_json::Value::from(why)) }
    }
}

/// The head, from all bytes before the empty line.
fn parse(head: &[u8]) -> Result<Head, Answer> {
    let bad = |why: &str| Answer::error(400, why);
    let head = std::str::from_utf8(head).map_err(|_| bad("the request isn't text"))?;
    let mut lines = head.split("\r\n");
    let first: Vec<&str> = lines.next().unwrap_or_default().split(' ').collect();
    let &[method, target, version] = &first[..] else { return Err(bad("not a request")) };
    if method.is_empty() || !method.bytes().all(|b| b.is_ascii_uppercase()) || !target.starts_with('/') {
        return Err(bad("not a request"));
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(Answer::error(505, "this speaks HTTP/1.1"));
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let mut h = Head { method: method.into(), path: path.into(), query: query.into(), length: None, kind: String::new(), expects: false };
    for line in lines {
        let (name, value) = line.split_once(':').ok_or_else(|| bad("a header without a colon"))?;
        if name.is_empty() || name.bytes().any(|b| b.is_ascii_whitespace() || b.is_ascii_control()) {
            return Err(bad("a bad name of a header"));
        }
        let value = value.trim();
        match &name.to_ascii_lowercase()[..] {
            "content-length" => {
                // `parse` alone would take a plus sign
                let n = if value.bytes().all(|b| b.is_ascii_digit()) { value.parse().ok() } else { None };
                if h.length.replace(n.ok_or_else(|| bad("a bad length"))?).is_some() {
                    return Err(bad("two lengths"));
                }
            }
            "transfer-encoding" => return Err(Answer::error(411, "send the body in one piece, with its Content-Length")),
            "content-type" => h.kind = value.split(';').next().unwrap_or_default().trim().to_ascii_lowercase(),
            "expect" => h.expects = value.eq_ignore_ascii_case("100-continue"),
            _ => {}
        }
    }
    Ok(h)
}

/// A connection with a request on it. All reading has to be over at the deadline.
pub struct Connection {
    stream: TcpStream,
    deadline: Instant,
    /// What came after the head.
    early: Vec<u8>,
}

impl Connection {
    pub fn new(stream: TcpStream, patience: Duration) -> Connection {
        Connection { stream, deadline: Instant::now() + patience, early: vec![] }
    }

    fn read(&mut self, to: &mut [u8]) -> Result<usize, Answer> {
        let late = || Answer::error(408, "the request took too long to arrive");
        loop {
            let left = self.deadline.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()).ok_or_else(late)?;
            let result = self.stream.set_read_timeout(Some(left)).and_then(|_| self.stream.read(to));
            match result {
                Ok(0) => return Err(Answer::error(400, "the request was cut short")),
                Ok(n) => return Ok(n),
                Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => return Err(late()),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => return Err(Answer::error(400, "the connection broke")),
            }
        }
    }

    pub fn head(&mut self) -> Result<Head, Answer> {
        let (mut got, mut some) = (vec![], [0; 4096]);
        loop {
            let from = got.len().saturating_sub(3);
            let n = self.read(&mut some)?;
            got.extend_from_slice(&some[..n]);
            if let Some(end) = got[from..].windows(4).position(|w| w == b"\r\n\r\n").map(|i| from + i) {
                if end > MOST_HEAD {
                    break;
                }
                self.early = got.split_off(end + 4);
                return parse(&got[..end]);
            }
            if got.len() > MOST_HEAD {
                break;
            }
        }
        Err(Answer::error(431, "too many headers"))
    }

    pub fn body(&mut self, head: &Head) -> Result<Vec<u8>, Answer> {
        let length = head.length.ok_or_else(|| Answer::error(411, "the request has no Content-Length"))?;
        if head.expects && self.early.is_empty() {
            let _ = self.stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        }
        let mut body = std::mem::take(&mut self.early);
        body.truncate(length);
        // it grows with what arrives, and not with what was promised
        let mut some = vec![0; 1 << 16];
        while body.len() < length {
            let most = some.len().min(length - body.len());
            let n = self.read(&mut some[..most])?;
            body.extend_from_slice(&some[..n]);
        }
        Ok(body)
    }

    /// Sends the answer, and closes.
    pub fn answer(mut self, a: &Answer) {
        let name = match a.code {
            200 => "OK",
            400 => "Bad Request",
            404 => "Not Found",
            405 => "Method Not Allowed",
            408 => "Request Timeout",
            411 => "Length Required",
            413 => "Content Too Large",
            415 => "Unsupported Media Type",
            422 => "Unprocessable Content",
            431 => "Request Header Fields Too Large",
            503 => "Service Unavailable",
            505 => "HTTP Version Not Supported",
            _ => "Internal Server Error",
        };
        let more = match a.code {
            503 => "Retry-After: 5\r\n",
            _ => "",
        };
        let head = format!(
            "HTTP/1.1 {} {name}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{more}\r\n",
            a.code,
            a.body.len()
        );
        let _ = self.stream.set_write_timeout(Some(Duration::from_secs(10)));
        if self.stream.write_all(&[head.as_bytes(), a.body.as_bytes()].concat()).is_err() {
            return;
        }
        // Closing while the client still sends would throw the answer away before it is read. So listen for a little.
        let _ = self.stream.shutdown(Shutdown::Write);
        self.deadline = Instant::now() + Duration::from_secs(2);
        let mut some = [0; 1 << 14];
        while self.read(&mut some).is_ok() {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(head: &str) -> u16 {
        parse(head.as_bytes()).err().map_or(200, |a| a.code)
    }

    #[test]
    fn good_heads() {
        let h = parse(b"POST /v1/x?format=f32le&a HTTP/1.1\r\nHost: a:1\r\ncontent-LENGTH:  12 \r\nContent-Type: Audio/WAV; x=y\r\nExpect: 100-Continue").unwrap();
        let right = Head {
            method: "POST".into(),
            path: "/v1/x".into(),
            query: "format=f32le&a".into(),
            length: Some(12),
            kind: "audio/wav".into(),
            expects: true,
        };
        assert_eq!(h, right);
        assert_eq!(code("GET / HTTP/1.0"), 200);
    }

    #[test]
    fn bad_heads() {
        for (head, right) in [
            ("", 400),
            ("GET /", 400),
            ("GET  / HTTP/1.1", 400),
            ("get / HTTP/1.1", 400),
            ("GET http://x/ HTTP/1.1", 400),
            ("GET / HTTP/2", 505),
            ("GET / HTTP/1.1\r\nno colon", 400),
            ("GET / HTTP/1.1\r\n: x", 400),
            ("GET / HTTP/1.1\r\nContent-Length : 3", 400),
            ("GET / HTTP/1.1\r\nA: b\r\n folded: x", 400),
            ("GET / HTTP/1.1\r\nContent-Length: -3", 400),
            ("GET / HTTP/1.1\r\nContent-Length: +3", 400),
            ("GET / HTTP/1.1\r\nContent-Length:", 400),
            ("GET / HTTP/1.1\r\nContent-Length: 99999999999999999999999", 400),
            ("GET / HTTP/1.1\r\nContent-Length: 3\r\nContent-Length: 3", 400),
            ("GET / HTTP/1.1\r\nTransfer-Encoding: chunked", 411),
        ] {
            assert_eq!(code(head), right, "{head:?}");
        }
        assert_eq!(parse(b"GET /\xff HTTP/1.1").unwrap_err().code, 400);
    }
}
