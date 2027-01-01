# cling-eng: notes for whoever builds it

A speech-to-text engine in pure Rust that runs Cohere's two Transcribe 2.0 models on an ordinary processor, as fast as that processor allows.
It is a rewrite of an engine in C. It is written and does what [goals.md](goals.md) asks for. These notes came first, as the plan, and now say how it works and why; [plan.md](plan.md) has what turned out differently.

## Read in this order

| | |
|---|---|
| [goals.md](goals.md) | what it is, what it isn't, what has been decided, when it is done |
| [architecture.md](architecture.md) | crates, modules, the public interface, memory, errors, where `unsafe` may live |
| [plan.md](plan.md) | **the work, step by step, each with a test that says it is finished** |
| [model.md](model.md) | the two models: sizes, tensors, names, tokens |
| [frontend.md](frontend.md) | sound to spectrogram |
| [encoder.md](encoder.md) | spectrogram to frames: 90% of the time goes here |
| [decoder.md](decoder.md) | frames to text |
| [word-times.md](word-times.md) | when each word was said |
| [tokenizers.md](tokenizers.md) | tokens to text, words to letters |
| [kernels.md](kernels.md) | the innermost loop, in assembly and in plain Rust, and how one test proves both |
| [products.md](products.md) | matrix products: panels, packing, Strassen |
| [threads.md](threads.md) | sharing out the work; tiny numbers |
| [target-cpu.md](target-cpu.md) | the processor this is built for |
| [command-and-server.md](command-and-server.md) | the command line and the small server |
| [testing.md](testing.md) | the layers of tests, private recordings, keeping them private |
| [performance.md](performance.md) | how fast it has to be, how to measure, what was tried before |
| [later.md](later.md) | what to leave out of the first version |

`priv/` is not in git. If you have it, read `priv/README.md` as well: it says where the private test data and the target machine are.
`../vendor/` isn't either: it has the C engine. If you don't have those two, everything here can still be built and tested with the
published models.

## Rules

1. **This repository is public.** No recordings, no transcripts of private recordings, no fine-tuned weights, no names of machines, people, folders or
   networks. Not in code, comments, tests, notes, file names, commit messages or test output that gets pasted somewhere. `testing.md` says how that is checked.
2. **The same words.** A change that alters the text or the word times of any test recording is a bug until someone has shown otherwise.
3. **Every kernel gives the same bits.** The assembly is an optimisation of the plain Rust, never a different calculation.
4. **No C, no C++.** Nothing in the dependency tree may compile any. Inline assembly in Rust is fine, in the one file meant for it.
5. **It always builds without the assembly**, on any processor Rust supports.
6. Measure before and after anything that is meant to be faster, and write the outcome in `performance.md`, also when it was no use.
7. Small commits. The owner pushes; you don't.

## Words used here

- **recording**: what the user hands in, of any length. **chunk**: a piece of at most 35 s of it, which is what the model sees.
- **mel frame**: 10 ms of the spectrogram, 128 numbers. **frame**: 80 ms, one vector in the encoder.
- **panel**: 24 frames side by side in memory. **group**: 4 panels, which go through Strassen together.
- **batch**: up to 80 panels (1,920 frames, 154 s) of chunks that go through the encoder in one go. **pool**: 8 batches, which are decoded together.
- **large**: Transcribe 2.0, 2B parameters. **small**: Transcribe 2.0 Nano, 450M parameters.
- **GMAC/s**: billions of multiply-and-adds a second, counted as for the plain product, also where Strassen saves some.
- **the C engine**: the existing one. **the reference**: Cohere's own PyTorch code in Hugging Face's `transformers`.
