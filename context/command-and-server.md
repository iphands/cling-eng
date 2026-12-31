# The command and the server

One program, `cling`, in its own crate, so that whoever uses the library doesn't get any of this.

```
cling transcribe --model DIR [--format json|text] FILE...     # - reads raw samples from standard input
cling serve      --model DIR [--listen 127.0.0.1:8765]
cling info       [--model DIR]                                 # processor, kernel, threads, sizes
cling bench      --model DIR [--minutes N] [--turns N] FILE... # see performance.md
```

Common: `--threads N`, `--kernel auto|asm|plain-avx|plain`. Results go to standard output, all else to standard error. Exit code: 0; 1 if any file failed; 2 for wrong arguments.

## Sound

- WAV: mono, 16 kHz, 16-bit whole numbers or 32-bit floats. Anything else is refused, with a message that says what it is and how to convert it (`ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav`). Nothing is resampled or mixed down quietly.
- Raw: `--raw f32le` or `--raw s16le`, for many recordings by way of `--lengths FILE` (the number of samples of each, one per line), so that another program can hand over sound it decoded itself.
- Compressed files: later. **Another decoder gives other samples, and so sometimes other words.**

Read the WAV header by hand (60 lines). Take care of extra chunks, `WAVE_FORMAT_EXTENSIBLE`, a wrong length in the header, and files cut short.

## Output

A line for each recording, in the order given, as soon as its lot is done:

```json
{"file":"a.wav","seconds":10.02,"text":"Congress began funding …","certainty":0.866,"complete":true,"words":[["Congress",0.47,0.89],["began",0.89,1.23]]}
{"file":"b.wav","error":"stereo: this takes one channel at 16 kHz"}
```

Times with two digits, from whole hundredths. Many files are read in lots of up to an hour of sound, so that memory stays bounded.

## The server

Small on purpose: one model, loaded once, for programs on the same machine.

| | |
|---|---|
| `POST /v1/transcribe` | body: one WAV (`audio/wav`), or raw samples (`application/octet-stream`, with `?format=f32le` or `s16le`). Answer: the JSON above without `file` |
| `GET /v1/health` | `{"ready":true,"model":"small","kernel":"asm","waiting":0}` |

- **One thread owns the engine.** Requests go in a queue; that thread takes *all* that are waiting (up to an hour of sound) and hands them over together. That is where the speed is: many at once are up to three times as quick as one by one.
- Listens on `127.0.0.1` unless told otherwise. No passwords, no TLS: whoever opens it to a network puts something in front of it. The README has to say that.
- Limits, each with a setting: 100 MB per request (413), 64 waiting (503 with `Retry-After`), 30 s to send the body.
- **Never logs text or sound**, only sizes and times.
- Stops cleanly on Ctrl-C and SIGTERM: finishes what it is doing, refuses the rest. `std` has no signals; a crate for it (`ctrlc` or `signal-hook`) has to be Rust only as well.
- `tiny_http` is simple, blocks, and is enough. Check first that it is still looked after; if not, HTTP/1.1 for two addresses by hand on `std::net` is possible, but then malformed requests need thorough tests.

Not now: OpenAI's address and format (`/v1/audio/transcriptions`, which needs multipart), streaming, several models.
