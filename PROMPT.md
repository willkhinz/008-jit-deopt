# SCALE & MEMORY CONSTRAINT — read this before writing any test

This whole project — building it AND verifying it — must run comfortably on a single
laptop with well under 1GB of RAM and well under a few minutes of wall-clock time for
the full test suite, even at maximum verification thoroughness. This is a hard
constraint, not a suggestion: a previous run of this exact harness crashed the host
machine (kernel panic from memory exhaustion) because verification harnesses were
generating and holding huge numbers of test cases, huge synthetic datasets, or huge
in-memory corpora simultaneously.

Wherever the brief below names a large scale — hundreds of thousands of fuzz cases,
millions of rows, billion-scale data, tens of thousands of benchmark instances — treat
that number as illustrative of the KIND of adversarial/thorough testing intended, not
a literal target. Replace it with a small, sharply chosen set: tens to a few hundred
cases is almost always enough if they're the right cases. Rigor comes from how well
you've targeted real edge cases and failure modes, not from statistical volume.

Concretely:
- Any generated test corpus must be small (KBs, not GBs) and should stream or be
  discarded rather than held entirely in memory when there's any chance it's large.
- Prefer a fixed, small, seeded set of adversarial/boundary cases over large random
  sampling. If you do randomized/property-based testing, cap it at a few hundred
  trials, not thousands or more.
- Never spawn more than a couple of heavy child processes (compilers, solvers,
  simulators) concurrently from within your own test harness.
- If a requirement below is only meaningful at large scale (e.g. "billion-scale
  storage", "10 million rows"), explicitly downscale it in your README (state the
  scale you actually tested at, e.g. "10,000 rows" or "50MB dataset") and explain why
  that's sufficient to validate the same algorithmic properties — the point is
  proving the mechanism is correct, not literally reproducing production scale.
- Your test suite's peak memory usage and wall-clock time are themselves things to
  measure and report in the README, the same way you report other metrics.

Everything else in this brief still applies at full rigor — this constraint governs
*scale*, not *correctness standards*.

---

# Build: a speculative JIT that is provably correct when every speculation fails

Write a tracing or method JIT for a dynamic language that speculates aggressively — type feedback, inline caches, escape analysis, inlining, loop-invariant hoisting — and that can deoptimize correctly at *any* point back into the interpreter with fully reconstructed state, including on-stack replacement in both directions.

## Why this is brutal
- Deoptimization requires reconstructing interpreter state from optimized machine state at arbitrary program points. Values may be in registers, spilled, sunk into escape-analyzed objects that were never allocated, or computed lazily. Materializing a scalar-replaced object during deopt is where JITs earn their reputation.
- OSR into an optimized loop mid-iteration, and back out again, must preserve exact semantics including in-flight exception state.
- Every optimization creates a deopt obligation. The bookkeeping is enormous and a single wrong metadata entry produces corruption that appears hours later.
- Speculation invalidation must be safe under concurrency: another thread patching a class while a frame is executing optimized code.
- Correctness is not testable by ordinary means; you need a harness that forces deoptimization at every possible point.

## Requirements
1. An interpreter plus a real optimizing JIT with an SSA IR, type feedback, inline caches, polymorphic dispatch, inlining, escape analysis with scalar replacement, LICM, and a register allocator.
2. Deoptimization metadata at every deopt point, sufficient to reconstruct exact interpreter state, including materializing scalar-replaced objects.
3. OSR in and out, including mid-loop, with in-flight exceptions.
4. Invalidation of speculations under concurrent class/shape mutation, with safepoints.
5. A tiering policy with measured thresholds; report warmup curves.
6. Performance: at least 10x over the baseline interpreter on a benchmark suite of 20+ programs, reported individually.
7. A debug mode that verifies reconstructed interpreter state against a shadow interpreter at every deopt.

## Harness and tests
- **Forced-deopt bisimulation, the centerpiece:** run every benchmark with a mode that deoptimizes at *every* deopt point in turn, and after each deopt compare full interpreter state — stack, locals, heap shape, pending exception — against a shadow interpreter that never optimized. Any divergence is a hard fail. This single harness is the project.
- **Materialization test:** an escape-analyzed object that must be materialized on deopt, then mutated and observed for identity. Identity must be preserved.
- **Concurrent invalidation:** 16 threads mutating class shapes while optimized code runs. No corruption, no missed invalidation.
- **OSR interleaving:** enter optimized code at iteration k for every k, and exit at every j > k. All combinations must produce identical results.
- **Exception through optimized frames:** throw from deep inside inlined optimized code with finalizers pending; compare stack traces to the interpreter's exactly.
- **Random-deopt fuzzing:** 300 generated programs with randomized deopt injection.
- **Warmup and steady-state:** report both, plus the pathological case where speculation always fails — performance must degrade gracefully, not collapse below the interpreter.

## Deliverable
A complete, buildable implementation plus the verification harness as a runnable CLI. Use git and commit incrementally so progress is inspectable. Write a README stating: the architecture and why you chose it, the invariants you rely on, your measured results against ground truth or the reference implementation, and an explicit limits section — what this cannot do, and why. Any number in the README you did not actually measure must be labeled unmeasured. Never report a metric you did not compute.

Scope note: this is a multi-day-sized problem for a human team. Do not deliver a sketch, a skeleton, a subset, or a "production-ready foundation". Build the real thing, run the harness, fix what it finds, and iterate until the numbers are genuinely good.

DO NOT ASK ME ANY QUESTIONS. MAKE ASSUMPTIONS. DO NOT STOP UNTIL YOU ARE CONVICTED OF THE PERFECTION OF YOUR WORK
