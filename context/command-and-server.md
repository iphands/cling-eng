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
- Raw: `--raw f32le` or `--raw s16le`, for many recordings by way of `--lengths FILE` (the number of samples of each, one per line), so that another program can hand over sound it decoded itself. Each line of the output then has `"part"` as well, the number of the recording in the file.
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

- **One thread owns the engine.** Requests go in a queue; that thread takes *all* that are waiting (up to an hour of sound) and hands them over together. Full batches are where the speed is.
- Listens on `127.0.0.1` unless told otherwise. No passwords, no TLS: whoever opens it to a network puts something in front of it. The README has to say that.
- Limits, each with a setting: 100 MB per request (`--most-mb`), 64 waiting (`--waiting`; 503 with `Retry-After`), 30 s to send the request (`--patience`).
- **Never logs text or sound**, only sizes and times.
- Stops cleanly on Ctrl-C and SIGTERM: finishes what it is doing, refuses the rest. Asked a second time, it ends at once. `std` has no signals, hence `signal-hook`.
- HTTP/1.1 by hand on `std::net` (`http.rs`), strictly: one request for each connection, `Content-Length` needed, nothing in pieces (`chunked`). `tiny_http` is out: its last release is old, and it doesn't let go of the socket, so there could be no deadline for the body.
- Errors are `{"error":"…"}`: 400 not a request, 404, 405, 408 too slow, 411 no length, 413 too big, 415 another type, 422 no sound in it that can be used, 431 too many headers, 503 full or stopping.

Not now: OpenAI's address and format (`/v1/audio/transcriptions`, which needs multipart), streaming, several models.
