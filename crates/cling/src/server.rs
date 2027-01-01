//! A small server for programs on the same machine. One thread has the engine, and always takes all that is waiting: full batches are
//! where the speed is. It never writes down what was said, only sizes and times.

use std::collections::VecDeque;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use cling_eng::Heard;

use crate::http::{Answer, Connection, Head};
use crate::output::json;
use crate::sound::{Kind, Sound, RATE};

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Bytes in a request.
    pub size: usize,
    /// Requests that are being received or waiting. The ones that the engine is at don't count.
    pub waiting: usize,
    /// How long a request may take to arrive.
    pub patience: Duration,
}
impl Default for Limits {
    fn default() -> Limits {
        Limits { size: 100_000_000, waiting: 64, patience: Duration::from_secs(30) }
    }
}

/// Samples that the engine gets at a time, if there are so many: an hour.
const LOT: usize = 3600 * RATE;

struct Job {
    sound: Sound,
    answer: Sender<Result<Heard, String>>,
}

#[derive(Default)]
struct State {
    jobs: VecDeque<Job>,
    /// Requests that have a place, those in `jobs` too.
    waiting: usize,
    connections: usize,
    closing: bool,
}

pub struct Server {
    state: Mutex<State>,
    changed: Condvar,
    limits: Limits,
    address: SocketAddr,
    /// `"model":…,"kernel":…`
    about: String,
}

/// A place among those that wait, until it is given back.
struct Place<'a>(&'a Server);
impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.0.lock().waiting -= 1;
    }
}

const CLOSING: &str = "the server is stopping";

impl Server {
    /// Takes connections from now on, and answers once `work` is called.
    pub fn start(listener: TcpListener, limits: Limits, model: &str, kernel: &str) -> io::Result<Arc<Server>> {
        let about = format!("\"model\":{},\"kernel\":{}", serde_json::Value::from(model), serde_json::Value::from(kernel));
        let server = Arc::new(Server { state: Mutex::default(), changed: Condvar::new(), limits, address: listener.local_addr()?, about });
        let s = server.clone();
        std::thread::Builder::new().name("accept".into()).spawn(move || s.accept(listener))?;
        Ok(server)
    }

    pub fn address(&self) -> SocketAddr {
        self.address
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn accept(self: Arc<Server>, listener: TcpListener) {
        for stream in listener.incoming() {
            if self.lock().closing {
                return;
            }
            let Ok(stream) = stream else {
                // too many open files, most likely: there will be fewer
                std::thread::sleep(Duration::from_millis(50));
                continue;
            };
            let _ = stream.set_nodelay(true);
            {
                // some more than may wait, for questions about its health, and for saying no
                let mut s = self.lock();
                if s.connections >= self.limits.waiting * 2 + 64 {
                    continue;
                }
                s.connections += 1;
            }
            let server = self.clone();
            let go = move || {
                server.connection(stream);
                server.lock().connections -= 1;
                server.changed.notify_all();
            };
            if std::thread::Builder::new().name("connection".into()).spawn(go).is_err() {
                self.lock().connections -= 1;
            }
        }
    }

    fn connection(&self, stream: TcpStream) {
        let mut c = Connection::new(stream, self.limits.patience);
        let answer = c.head().and_then(|head| self.request(&mut c, &head)).unwrap_or_else(|no| no);
        c.answer(&answer);
    }

    fn request(&self, c: &mut Connection, head: &Head) -> Result<Answer, Answer> {
        match (&head.path[..], &head.method[..]) {
            ("/v1/health", "GET") => {
                let s = self.lock();
                Ok(Answer { code: 200, body: format!("{{\"ready\":{},{},\"waiting\":{}}}", !s.closing, self.about, s.waiting) })
            }
            ("/v1/transcribe", "POST") => self.transcribe(c, head),
            ("/v1/health" | "/v1/transcribe", _) => Err(Answer::error(405, "GET /v1/health, POST /v1/transcribe")),
            _ => Err(Answer::error(404, "there is /v1/transcribe and /v1/health")),
        }
    }

    fn transcribe(&self, c: &mut Connection, head: &Head) -> Result<Answer, Answer> {
        let start = Instant::now();
        let format = head.query.split('&').find_map(|q| q.strip_prefix("format="));
        let raw: Option<Kind> = match (&head.kind[..], format) {
            ("application/octet-stream", Some(format)) => {
                Some(format.parse().map_err(|e: String| Answer::error(400, &format!("format is {e}")))?)
            }
            ("application/octet-stream", None) => return Err(Answer::error(400, "raw samples need ?format=f32le or ?format=s16le")),
            ("" | "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave", _) => None,
            _ => return Err(Answer::error(415, "audio/wav, or application/octet-stream for raw samples")),
        };
        if head.length.is_some_and(|n| n > self.limits.size) {
            return Err(Answer::error(413, &format!("no more than {} bytes", self.limits.size)));
        }
        let place = {
            let mut s = self.lock();
            if s.closing {
                return Err(Answer::error(503, CLOSING));
            }
            if s.waiting >= self.limits.waiting {
                return Err(Answer::error(503, "too many are waiting"));
            }
            s.waiting += 1;
            Place(self)
        };
        let body = c.body(head)?;
        let samples = match raw {
            Some(kind) => kind.samples(&body),
            None => cling_eng::wav::read(&body).map_err(|e| e.to_string()),
        }
        .map_err(|e| Answer::error(422, &e))?;
        drop(body);
        let n = samples.len();
        let (answer, heard) = channel();
        {
            let mut s = self.lock();
            if s.closing {
                return Err(Answer::error(503, CLOSING));
            }
            s.jobs.push_back(Job { sound: Sound { name: String::new(), part: None, samples: Ok(samples) }, answer });
            std::mem::forget(place); // `work` gives it back
            self.changed.notify_all();
        }
        // whoever has the other end either answers or drops it
        let heard = heard.recv().map_err(|_| Answer::error(503, CLOSING))?.map_err(|e| Answer::error(422, &e))?;
        eprintln!("{:.1} s of sound, answered after {:.2} s", n as f64 / RATE as f64, start.elapsed().as_secs_f64());
        Ok(Answer { code: 200, body: json(&heard, n) })
    }

    /// Hands all that wait to `hear`, until the server is stopped. Then the rest are refused, and what is done gets sent.
    pub fn work(&self, mut hear: impl FnMut(&[Sound]) -> Vec<Result<Heard, String>>) {
        loop {
            let mut s = self.lock();
            while s.jobs.is_empty() && !s.closing {
                s = self.changed.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            if s.closing {
                s.waiting -= s.jobs.len();
                s.jobs.clear();
                break;
            }
            let (mut sounds, mut answers, mut total) = (vec![], vec![], 0);
            while let Some(job) = s.jobs.pop_front() {
                let n = job.sound.samples.as_ref().map_or(0, |s| s.len());
                if total > 0 && total + n > LOT {
                    s.jobs.push_front(job);
                    break;
                }
                total += n;
                sounds.push(job.sound);
                answers.push(job.answer);
            }
            s.waiting -= sounds.len();
            drop(s);
            for (answer, heard) in answers.iter().zip(hear(&sounds)) {
                let _ = answer.send(heard); // who asked may be gone
            }
        }
        let end = Instant::now() + Duration::from_secs(5);
        let mut s = self.lock();
        while s.connections > 0 {
            let Some(left) = end.checked_duration_since(Instant::now()) else { break };
            s = self.changed.wait_timeout(s, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// From any thread. What the engine is at is finished.
    pub fn stop(&self) {
        self.lock().closing = true;
        self.changed.notify_all();
        // `accept` only looks when somebody comes
        let mut to = self.address;
        match to.ip() {
            IpAddr::V4(ip) if ip.is_unspecified() => to.set_ip(Ipv4Addr::LOCALHOST.into()),
            IpAddr::V6(ip) if ip.is_unspecified() => to.set_ip(Ipv6Addr::LOCALHOST.into()),
            _ => {}
        }
        let _ = TcpStream::connect_timeout(&to, Duration::from_secs(1));
    }
}

#[cfg(test)]
mod tests;
