use std::io::{Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::thread;

use super::*;

/// Sends bytes, and gives back the code and the body of the answer.
fn send(to: SocketAddr, bytes: &[u8]) -> (u16, String) {
    let mut s = TcpStream::connect(to).unwrap();
    let _ = s.write_all(bytes);
    let mut all = String::new();
    s.read_to_string(&mut all).unwrap();
    let (head, body) = all.split_once("\r\n\r\n").expect("a head");
    assert!(head.contains(&format!("Content-Length: {}\r\n", body.len())) && head.contains("Connection: close"));
    assert_eq!(head.contains("Retry-After"), head.starts_with("HTTP/1.1 503"));
    (head.split(' ').nth(1).unwrap().parse().unwrap(), body.to_string())
}
fn post(to: SocketAddr, target: &str, kind: &str, body: &[u8]) -> (u16, String) {
    send(
        to,
        &[format!("POST {target} HTTP/1.1\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\r\n", body.len()).as_bytes(), body].concat(),
    )
}
fn raw(to: SocketAddr, samples: usize) -> (u16, String) {
    post(to, "/v1/transcribe?format=s16le", "application/octet-stream", &vec![0; samples * 2])
}

/// A server, and an engine that only counts samples, and takes as long as `slow` says.
fn with(limits: Limits, slow: Duration, test: impl FnOnce(SocketAddr, &Server, &AtomicUsize)) {
    let server = Server::start(TcpListener::bind("127.0.0.1:0").unwrap(), limits, "small", "asm").unwrap();
    let lots = AtomicUsize::new(0);
    thread::scope(|scope| {
        scope.spawn(|| {
            server.work(|sounds| {
                lots.fetch_add(1, SeqCst);
                thread::sleep(slow);
                let hear = |s: &Sound| {
                    let n = s.samples.as_ref().unwrap().len();
                    let mut heard = Heard::default();
                    heard.text = format!("{n} samples");
                    if n == 13 {
                        Err("bad luck".to_string())
                    } else {
                        Ok(heard)
                    }
                };
                sounds.iter().map(hear).collect()
            })
        });
        struct Stop<'a>(&'a Server);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.stop();
            }
        }
        let _stop = Stop(&server); // also if the test fails, or it would hang
        test(server.address(), &server, &lots);
    });
}

#[test]
fn many_at_once() {
    with(Limits::default(), Duration::from_millis(100), |to, _, lots| {
        thread::scope(|scope| {
            for n in 100..150 {
                scope.spawn(move || {
                    let (code, body) = raw(to, n);
                    assert_eq!(code, 200);
                    assert!(body.contains(&format!("\"text\":\"{n} samples\"")), "{body}");
                });
            }
        });
        assert!(lots.load(SeqCst) <= 10, "they should go together: {}", lots.load(SeqCst));
        assert_eq!(
            send(to, b"GET /v1/health HTTP/1.1\r\n\r\n"),
            (200, r#"{"ready":true,"model":"small","kernel":"asm","waiting":0}"#.into())
        );
    });
}

#[test]
fn what_is_wrong_is_said() {
    let limits = Limits { size: 1000, patience: Duration::from_millis(400), ..Limits::default() };
    with(limits, Duration::ZERO, |to, server, _| {
        let code = |bytes: &[u8]| send(to, bytes).0;
        assert_eq!(code(b"GET / HTTP/1.1\r\n\r\n"), 404);
        assert_eq!(code(b"GET /v1/transcribe HTTP/1.1\r\n\r\n"), 405);
        assert_eq!(code(b"nonsense\r\n\r\n"), 400);
        assert_eq!(code(b"POST /v1/transcribe HTTP/1.1\r\n\r\n"), 411);
        assert_eq!(code(&[&b"GET / HTTP/1.1\r\nA: "[..], &[b'x'; 40_000]].concat()), 431);
        assert_eq!(code(b"POST /v1/transcribe HTTP/1.1\r\nContent-Length: 1001\r\n\r\n"), 413);
        assert_eq!(code(b"POST /v1/transcribe HTTP/1.1\r\nContent-Length: 18446744073709551615\r\n\r\n"), 413);
        // refused while it is still sending, and the answer arrives all the same
        assert_eq!(post(to, "/v1/transcribe", "audio/wav", &vec![0; 3_000_000]).0, 413);
        assert_eq!(post(to, "/v1/transcribe", "audio/wav", b"no wav").0, 422);
        assert_eq!(post(to, "/v1/transcribe", "audio/mpeg", b"").0, 415);
        assert_eq!(post(to, "/v1/transcribe", "application/octet-stream", b"").0, 400);
        assert_eq!(post(to, "/v1/transcribe?format=mp3", "application/octet-stream", b"").0, 400);
        assert_eq!(post(to, "/v1/transcribe?format=f32le", "application/octet-stream", b"12345").0, 422);
        assert_eq!(raw(to, 13), (422, r#"{"error":"bad luck"}"#.into()));
        // too slow, in the head and in the body
        assert_eq!(code(b"POST /v1/tr"), 408);
        assert_eq!(code(b"POST /v1/transcribe HTTP/1.1\r\nContent-Length: 10\r\n\r\n123"), 408);
        // gone in the middle
        drop(TcpStream::connect(to).unwrap());
        TcpStream::connect(to).unwrap().write_all(b"POST /v1/transcribe HTTP/1.1\r\nContent-Length: 10\r\n\r\n1").unwrap();
        assert_eq!(raw(to, 20).0, 200);
        thread::sleep(Duration::from_millis(100));
        assert_eq!(server.lock().waiting, 0, "places come back");
    });
}

#[test]
fn it_waits_for_a_word_before_the_body() {
    with(Limits::default(), Duration::ZERO, |to, _, _| {
        let mut s = TcpStream::connect(to).unwrap();
        s.write_all(b"POST /v1/transcribe?format=s16le HTTP/1.1\r\nContent-Type: application/octet-stream\r\nExpect: 100-continue\r\nContent-Length: 4\r\n\r\n").unwrap();
        let mut word = [0; 25];
        s.read_exact(&mut word).unwrap();
        assert_eq!(&word, b"HTTP/1.1 100 Continue\r\n\r\n");
        s.write_all(&[0; 4]).unwrap();
        let mut rest = String::new();
        s.read_to_string(&mut rest).unwrap();
        assert!(rest.contains("2 samples"));
    });
}

#[test]
fn too_many_and_stopping() {
    let limits = Limits { waiting: 3, ..Limits::default() };
    with(limits, Duration::from_millis(600), |to, server, lots| {
        thread::scope(|scope| {
            let first = scope.spawn(move || raw(to, 50));
            while lots.load(SeqCst) == 0 {
                thread::sleep(Duration::from_millis(5));
            }
            // the engine is at the first; three may wait
            let rest: Vec<_> = (0..3).map(|_| scope.spawn(move || raw(to, 60))).collect();
            while server.lock().jobs.len() < 3 {
                thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(raw(to, 70).0, 503);
            assert!(send(to, b"GET /v1/health HTTP/1.1\r\n\r\n").1.ends_with("\"waiting\":3}"));
            server.stop();
            assert_eq!(first.join().unwrap().0, 200, "what was begun is finished");
            for r in rest {
                assert_eq!(r.join().unwrap().0, 503, "the others are refused");
            }
        });
    });
}
