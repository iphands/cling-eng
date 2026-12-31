# Sharing out the work

## The idea

All threads run the **same program**, a function that goes through the steps of the whole encoder. In each step they take pieces from a counter until there are none left:

```rust
team.run(&|w: &mut Worker| {
    while let Some(i) = w.take(40) { work(i) }     // 40 pieces, by whoever is free
    // here all 40 are done
});
```

**A step is over when its work is done, not when every thread has been there.** One that the system has put aside holds nobody up, unless it has a piece in hand. When it comes back it finds the steps it missed done, skips
through them, and joins in where the others are. That matters on a machine that does other things too. Ordinary barriers, and `rayon`, wait for everyone at each of 25,000 steps.

## How `take(n)` works

Each step has two counters, `next` and `done`, on a cache line of their own. A worker has its place in the list of steps, and a flag *holding*.

```
if holding: done += 1 (release)
i = next (relaxed); if i < n: i = next++ (relaxed)
if i < n: holding = true; return i
holding = false
wait until done >= n (acquire)      # 4,000 times a pause, after that give the processor away each time
place += 1
return None
```

- Every worker has to come to the same steps in the same order with the same `n`. So `n` may only depend on things that don't change during the program.
- What was written in a step can be read in the next: `done` with release and acquire takes care of that, also for someone who arrives late.
- The large model takes about 25,000 steps per batch. The counters are cleared before the next program, once everyone is out. In C it is a fixed list of 65,536 and the program stops if that is too few. In Rust `Team::new` is told how many, and one too many is an error from `run`.

Between programs a thread spins 20,000 pauses, then sleeps. In Rust, `std::thread::park` or a `Condvar` will do.

**Panics.** A worker that panics with a piece in hand would leave the others waiting for ever. Catch it at the edge of the program, set a flag that the waiting loops look at, let everyone out, and return an error from
`run`. Test this.

**Number of threads.** One per *core*, not per thread: count the different `thread_siblings_list` among the processors this process may use; elsewhere `available_parallelism`. Pinning threads to cores gained nothing.

## Shared memory in Rust

The pieces of a step write to different parts of the same buffer, and which parts is known only by the maths. Rust can't check that. So:

- one small type, say `Shared<f32>`: a pointer and a length, `Sync`, with an `unsafe fn slice_mut(&self, range)` that checks the bounds always and, in debug builds, **that nobody else holds an overlapping piece in the same step**;
- each caller says in a `SAFETY:` comment why its pieces don't overlap;
- run the tests of the team and of the products with the plain kernel under **Miri**, with small sizes;
- a long test of `take` with random pauses: a million steps, 1 to 20 threads (`a_million_steps`). `loom` would need its own kind of every atomic, all through `team`; not worth it as long as Miri is content.
- How the overlap check works: in debug builds a buffer notes for each number which piece of which step wrote and read it last. Outside of a step nothing is checked.

Outcomes must not depend on the number of threads: test with 1, 2, 3, 7 and 10, bit for bit.

## Tiny numbers

Below 1.2e-38 floats lose digits, and this processor needs about 150 cycles for each. Softmax and GELU make plenty. The C engine tells the processor to take them for zero (two bits in MXCSR).

**Don't do that in Rust.** `_mm_setcsr` exists and compiles, but it has been deprecated since 1.75, and running ordinary floating-point code with those bits changed is undefined behaviour: the compiler assumes the usual settings. Assembly
is no way round it, since it has to put the register back before it ends.

**It isn't needed.** Make sure that they don't come up:

- `exp(x)` gives **0 for `x < -60`** (that is 1e-26, which can't change a sum that has a 1 in it);
- the sigmoid is `1 / (1 + exp(min(-x, 60)))`.

Measured in the C engine on the target, small model, 5 minutes of sound:

| | Speed | Word timing |
|---|---|---|
| processor's flag | 30.4x, 31.5x | 0.33 s |
| neither | 30.3x | 0.66 s |
| the two rules above | 31.5x, 31.2x | 0.33 s, 0.35 s |

The text, times and certainty of 10 recordings were the same with all three. It also helps on processors without such a flag. Have a test that counts tiny numbers in every stage's output and expects next to none.
