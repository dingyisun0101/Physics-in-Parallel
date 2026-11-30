# Exactness and downstream performance

The agreed contract retains f32 as the new preparation default and requires
exact numerical compatibility within each precision. This qualification extends
the [representation audit](REPRESENTATION-QUALIFICATION.md) with independently
built downstream source revisions and complete update-loop timings.

## Exactness method

`tests/migration/downstream.py` extracts immutable Git archives of each old and
new application and its matching PiP implementation. It inserts shared test
instrumentation, with small constructor/type adapters, into the disposable
archives. Scientific implementations never move between revisions. Both sides
use identical external dependency versions and checksums.

Finite floating values are compared by IEEE-754 bits after round-trip JSON
decoding, including signed zero. Integer states, labels, counts, times, changed
node IDs and topology retain exact comparison. No tolerance is used for these
trajectory comparisons. The small traces include initialization and 256 updates:

| Application | Cases | Recorded states per precision and worker count |
| --- | --- | ---: |
| OmniFluid | Langevin, archive dynamics, animated noisy mask; 35 particles | 771 |
| DSES | All four replacement variants on 257 sites, plus FFT observable | 1,029 |
| fandong | Three weighted graphs, 81 nodes; independent edge reference | 771 |

The old applications implement f64. Their f64 outputs are the migration oracle.
Native f32 is new: its trajectory hashes establish a separate regression baseline,
supported by independent native arithmetic checks, rather than claiming old f32
application output existed. Both precisions are checked for replay and equality
between one and four workers. Timed large runs also compare final states across
repetitions and worker counts; f64 additionally compares old and new sources.

PiP's original release probe checks eleven records at both worker counts. A new
512-step particle test checks every position and velocity bit against independent
scalar f32 and f64 arithmetic, with unequal masses, springs, semi-implicit Euler
and retained Langevin RNG coordinates. This reference shares the public indexed
RNG mapping; the release probe separately protects the legacy RNG stream.
Existing downstream fixtures remain unchanged.

## Timing method

Measurements use the Intel i9-13900KF, Rust 1.97.0, release opt-level 3, fat LTO,
one codegen unit, and CPU affinity 0/2/4/6. One and four workers use the same
caller-owned pool policy. No fast-math or arithmetic reordering is enabled.
Compilation and other checks finish before each timing phase.

Each old/new f64 pair uses identical inputs, RNG mapping, updates and final state.
Four rounds alternate execution order; each round contains warmup and three
samples, giving twelve update samples per case. Source construction, preparation,
allocation and initial pairing are measured separately from retained update
loops. Observations and JSON encoding happen outside those update timers.
Consumer timings include normal per-step validation, observations and scratch
work performed by their numerical controllers; Workflow and file I/O are excluded.

| Application | Timed work |
| --- | --- |
| OmniFluid | 4,096 particles, 100 updates per sample; all three dynamics cases |
| DSES | 16,384 sites, 100 sweeps per sample; all four replacement variants |
| DSES FFT | 16,384 sites, 30 reductions per sample; contact bins and correlations |
| fandong | 16,384 nodes, 200 updates per sample; three edge weights |

F32 timings describe the actual native f32 model. Its rounding and random mapping
can produce a different trajectory from f64, so a cross-precision speed comparison
is not an equal-trajectory regression test. DSES's f32 FFT measurement explicitly
requests six digits for that separate observable; its production default remains
twelve digits/f64 for the existing FFT accuracy gate.

The preparation benchmark separately reports borrowed and consuming tensor casts.
Borrowed casting includes output allocation and destruction. For consuming casts,
source ownership is established before timing and output destruction follows
timing; converting and releasing the consumed source are included.

## Reproduction and artifacts

Run `python3 tests/migration/downstream.py` from PiP. The committed
`tests/migration/downstream-qualification.json` records source revisions, trace
hashes, all timing samples and environment settings. Subsequent audits reject a
changed frozen trajectory hash. Updating this evidence is an explicit reviewed
baseline change, never an automatic consequence of a failing comparison.

Builds and raw records live under `target/downstream-audit`. Successful application
audits remove their disposable source and Cargo target trees. `--keep-builds`
retains them for investigation; `--reuse-builds` can reuse only Cargo caches from
an interrupted audit while re-extracting source. Compact evidence and committed
fixtures are preserved.

Exact results on the qualified CPU/compiler do not establish cross-platform libm
bit equality. Timing medians and ranges quantify the measured cases; they cannot
prove universally zero wall-clock overhead. Representation dispatch remains
outside scalar element loops, and explicit conversion stays at object boundaries.
