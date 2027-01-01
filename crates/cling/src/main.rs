//! The command `cling`: speech to text for files. See `context/command-and-server.md` in the repository.
#![forbid(unsafe_code)]

mod http;
mod output;
mod server;
mod sound;

use std::io::Write;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use cling_eng::{Engine, Error, Heard, KernelChoice, Options, Spent};
use lexopt::prelude::*;

use output::Format;
use server::{Limits, Server};
use signal_hook::consts::{SIGINT, SIGTERM};
use signal_hook::iterator::Signals;
use sound::{Kind, Sound, RATE};

const HELP: &str = "\
Speech to text with Cohere's Transcribe 2.0 models.

  cling transcribe --model DIR [--format json|text] FILE...
  cling serve      --model DIR [--listen ADDRESS]
  cling info       [--model DIR]
  cling bench      --model DIR [--minutes N] [--turns N] FILE...

FILE: WAV with one channel and 16000 samples a second. - is standard input.

  --model DIR       a folder with config.json, model.safetensors and the two tokenizers
  --format FORMAT   json: a line for each recording, with the times of all words (the default)
                    text: only what was said
  --raw KIND        the files aren't WAV, but samples alone: s16le or f32le
  --lengths FILE    with --raw and a single FILE: it holds many recordings. This one says how many
                    samples each has, a number on each line
  --threads N       not one for each core
  --kernel KERNEL   auto, asm, plain-avx or plain. All give the same results
  --listen ADDRESS  serve: 127.0.0.1:8765 if it isn't given. There are no passwords: put something in
                    front of it before you open it to a network
  --most-mb N       serve: the size of a request, 100 if it isn't given
  --waiting N       serve: requests that may wait, 64 if it isn't given
  --patience N      serve: seconds that a request may take to arrive, 30 if it isn't given
  --minutes N       bench: no more sound than this, 5 if it isn't given
  --turns N         bench: how often, 3 if it isn't given
  -h, --help        this
  -V, --version

Results go to standard output, all else to standard error. The exit code is 1 if any file failed, and
2 for wrong arguments.
";

/// Everything that can be asked for.
#[derive(Default)]
struct Args {
    command: String,
    model: Option<PathBuf>,
    format: Format,
    raw: Option<Kind>,
    lengths: Option<PathBuf>,
    options: Options,
    minutes: Option<f64>,
    turns: Option<usize>,
    listen: Option<String>,
    limits: Limits,
    files: Vec<PathBuf>,
}

enum Asked {
    For(Box<Args>),
    Help,
    Version,
}

fn arguments(mut from: lexopt::Parser) -> Result<Asked, lexopt::Error> {
    let mut a = Args::default();
    while let Some(arg) = from.next()? {
        match arg {
            Short('h') | Long("help") => return Ok(Asked::Help),
            Short('V') | Long("version") => return Ok(Asked::Version),
            Long("model") => a.model = Some(from.value()?.into()),
            Long("format") => a.format = from.value()?.parse()?,
            Long("raw") => a.raw = Some(from.value()?.parse()?),
            Long("lengths") => a.lengths = Some(from.value()?.into()),
            Long("threads") => a.options.threads = Some(from.value()?.parse().and_then(at_least_one)?),
            Long("kernel") => a.options.kernel = from.value()?.parse::<KernelChoice>()?,
            Long("minutes") => a.minutes = Some(from.value()?.parse()?),
            Long("turns") => a.turns = Some(from.value()?.parse().and_then(at_least_one)?),
            Long("listen") => a.listen = Some(from.value()?.string()?),
            Long("most-mb") => a.limits.size = from.value()?.parse().and_then(at_least_one)?.saturating_mul(1_000_000),
            Long("waiting") => a.limits.waiting = from.value()?.parse().and_then(at_least_one)?,
            Long("patience") => a.limits.patience = Duration::from_secs(from.value()?.parse().and_then(at_least_one)? as u64),
            Value(command) if a.command.is_empty() => a.command = command.string()?,
            Value(file) => a.files.push(file.into()),
            other => return Err(other.unexpected()),
        }
    }
    let wrong = |what: &str| Err(lexopt::Error::from(what.to_string()));
    match &a.command[..] {
        "" => return wrong("what to do? transcribe, serve, info or bench; --help says more"),
        "transcribe" | "bench" | "serve" if a.model.is_none() => return wrong("--model is missing"),
        "transcribe" | "bench" if a.files.is_empty() => return wrong("no files"),
        "transcribe" | "bench" => {}
        "info" | "serve" if a.files.is_empty() => {}
        "info" | "serve" => return wrong("this takes no files"),
        other => return wrong(&format!("{other:?} isn't something that this does; --help says more")),
    }
    if a.lengths.is_some() && (a.raw.is_none() || a.files.len() != 1) {
        return wrong("--lengths goes with --raw and a single file");
    }
    if a.command != "bench" && (a.minutes.is_some() || a.turns.is_some()) {
        return wrong("--minutes and --turns are for bench");
    }
    Ok(Asked::For(Box::new(a)))
}

fn at_least_one(n: usize) -> Result<usize, lexopt::Error> {
    if n == 0 {
        Err("0 is too few".to_string().into())
    } else {
        Ok(n)
    }
}

fn main() -> ExitCode {
    let a = match arguments(lexopt::Parser::from_env()) {
        Ok(Asked::For(a)) => a,
        Ok(Asked::Help) => {
            print!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Ok(Asked::Version) => {
            println!("cling {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Err(why) => {
            eprintln!("cling: {why}");
            return ExitCode::from(2);
        }
    };
    let result = match &a.command[..] {
        "transcribe" => transcribe(&a),
        "bench" => bench(&a),
        "serve" => serve(&a),
        _ => info(&a),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(why) => {
            eprintln!("cling: {why}");
            ExitCode::from(1)
        }
    }
}

fn open(a: &Args) -> Result<Engine, String> {
    let folder = a.model.as_ref().expect("looked at with the arguments");
    Engine::open(folder, a.options).map_err(|e| format!("the model in {}: {e}", folder.display()))
}

/// Gives each recording its result. One that can't be used doesn't keep the others from theirs.
fn hear(engine: &mut Engine, sounds: &[Sound]) -> Vec<Result<Heard, String>> {
    let good: Vec<&[f32]> = sounds.iter().filter_map(|s| s.samples.as_deref().ok()).collect();
    let mut heard = match engine.hear(&good) {
        Ok(heard) => heard.into_iter().map(Ok).collect(),
        Err(Error::Audio(_)) => good.iter().map(|s| engine.hear(&[s]).map(|mut h| h.remove(0)).map_err(|e| alone(&e))).collect(),
        Err(e) => good.iter().map(|_| Err(e.to_string())).collect::<Vec<_>>(),
    }
    .into_iter();
    sounds.iter().map(|s| s.samples.as_ref().map_err(|e| e.clone()).and_then(|_| heard.next().expect("one for each"))).collect()
}

/// The engine counts recordings; where there is one, its number says nothing.
fn alone(e: &Error) -> String {
    let e = e.to_string();
    e.strip_prefix("recording 1: ").unwrap_or(&e).to_string()
}

fn transcribe(a: &Args) -> Result<bool, String> {
    let sounds = sound::read(&a.files, a.raw, a.lengths.as_deref())?;
    let mut engine = open(a)?;
    let mut all_good = true;
    let mut out = std::io::stdout().lock();
    // as much as the engine takes at a time, so that memory stays bounded and results come early
    for lot in sound::lots(sounds, 3600 * RATE) {
        let heard = hear(&mut engine, &lot);
        for (sound, heard) in lot.iter().zip(heard) {
            if let Err(why) = &heard {
                all_good = false;
                eprintln!("cling: {}: {why}", sound.name);
            }
            a.format.write(&mut out, sound, &heard).map_err(|e| format!("can't write the results: {e}"))?;
        }
        out.flush().map_err(|e| format!("can't write the results: {e}"))?;
    }
    Ok(all_good)
}

fn serve(a: &Args) -> Result<bool, String> {
    let listen = a.listen.as_deref().unwrap_or("127.0.0.1:8765");
    // first of all, so that a taken address doesn't show only after the model is loaded
    let listener = TcpListener::bind(listen).map_err(|e| format!("can't listen on {listen}: {e}"))?;
    let mut engine = open(a)?;
    let info = engine.info();
    let server = Server::start(listener, a.limits, &info.model, info.kernel).map_err(|e| e.to_string())?;
    let mut signals = Signals::new([SIGINT, SIGTERM]).map_err(|e| e.to_string())?;
    let stopping = server.clone();
    std::thread::spawn(move || {
        for (i, _) in signals.forever().enumerate() {
            if i > 0 {
                std::process::exit(130); // asked twice
            }
            eprintln!("stopping");
            stopping.stop();
        }
    });
    eprintln!("{} model, kernel {}, {} threads, on http://{}", info.model, info.kernel, info.threads, server.address());
    server.work(|sounds| hear(&mut engine, sounds));
    Ok(true)
}

fn info(a: &Args) -> Result<bool, String> {
    let cpu = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let cpu = cpu.lines().find_map(|l| l.strip_prefix("model name")).map(|l| l.trim_start_matches([' ', '\t', ':']));
    println!("cling {}", env!("CARGO_PKG_VERSION"));
    println!("processor  {}", cpu.unwrap_or(std::env::consts::ARCH));
    println!("kernel     {}", cling_eng::kernel_name(a.options.kernel).map_err(|e| e.to_string())?);
    println!("threads    {}", a.options.threads.unwrap_or_else(cling_eng::cores));
    if a.model.is_some() {
        let start = Instant::now();
        let info = open(a)?.info();
        println!("model      {}", info.model);
        println!("weights    {:.2} GB, loaded in {:.2} s", info.weights as f64 / 1e9, start.elapsed().as_secs_f64());
    }
    Ok(true)
}

/// Times only, never what was said.
fn bench(a: &Args) -> Result<bool, String> {
    let most = a.minutes.unwrap_or(5.0) * 60.0 * RATE as f64;
    let mut total = 0;
    let mut sounds = vec![];
    for sound in sound::read(&a.files, a.raw, a.lengths.as_deref())? {
        if total as f64 >= most {
            break;
        }
        let samples = sound.samples.map_err(|e| format!("{}: {e}", sound.name))?;
        total += samples.len();
        sounds.push(samples);
    }
    let sounds: Vec<&[f32]> = sounds.iter().map(|s| &s[..]).collect();
    let seconds = total as f64 / RATE as f64;
    let start = Instant::now();
    let mut engine = open(a)?;
    let info = engine.info();
    println!("{} model, kernel {}, {} threads, opened in {:.2} s", info.model, info.kernel, info.threads, start.elapsed().as_secs_f64());
    for _ in 0..a.turns.unwrap_or(3) {
        let (before, start) = (engine.spent(), Instant::now());
        let heard = engine.hear(&sounds).map_err(|e| e.to_string())?;
        let (took, now) = (start.elapsed().as_secs_f64(), engine.spent());
        let part = |f: fn(&Spent) -> f64| f(&now) - f(&before);
        let count = |f: fn(&Spent) -> usize| f(&now) - f(&before);
        println!(
            "{} recordings, {:.1} min in {took:.2} s: {:.2}x  spectrograms {:.2}  encoder {:.2}  decoder {:.2}  words {:.2}  \
             steps {}  lanes {}  panels {}  said {}",
            sounds.len(),
            seconds / 60.0,
            seconds / took,
            part(|s| s.spectrograms),
            part(|s| s.encoder),
            part(|s| s.decoder),
            part(|s| s.words),
            count(|s| s.steps),
            count(|s| s.lanes),
            count(|s| s.panels),
            heard.iter().map(|h| h.text.split_whitespace().count()).sum::<usize>(),
        );
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Asked, String> {
        arguments(lexopt::Parser::from_args(line.split_whitespace())).map_err(|e| e.to_string())
    }

    #[test]
    fn right_arguments() {
        let Ok(Asked::For(a)) = parse("transcribe --model m --format=text --raw f32le --lengths l --threads 3 --kernel plain x") else {
            panic!()
        };
        assert_eq!((a.format, a.raw, a.options.threads, a.options.kernel), (Format::Text, Some(Kind::F32), Some(3), KernelChoice::Plain));
        let Ok(Asked::For(a)) = parse("bench --minutes 2.5 --model m a - b") else { panic!() };
        assert_eq!((a.minutes, a.files.len()), (Some(2.5), 3));
        assert!(matches!(parse("info"), Ok(Asked::For(_))));
        assert!(matches!(parse("transcribe --help"), Ok(Asked::Help)));
        assert!(matches!(parse("-V"), Ok(Asked::Version)));
    }

    #[test]
    fn wrong_arguments() {
        for line in [
            "",
            "sing",
            "transcribe a.wav",
            "transcribe --model m",
            "transcribe --model",
            "transcribe --model m --format xml a",
            "transcribe --model m --raw mp3 a",
            "transcribe --model m --lengths l a",
            "transcribe --model m --raw f32le --lengths l a b",
            "transcribe --model m --threads 0 a",
            "transcribe --model m --threads many a",
            "transcribe --model m --kernel gpu a",
            "transcribe --model m --turns 2 a",
            "transcribe --model m --loud a",
            "info a",
            "serve",
            "serve --model m a",
            "serve --model m --waiting 0",
        ] {
            assert!(parse(line).is_err(), "{line}");
        }
    }
}
