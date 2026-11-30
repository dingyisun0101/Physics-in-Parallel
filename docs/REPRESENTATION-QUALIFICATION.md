# Native representation and conversion qualification

The follow-up [downstream exactness and performance audit](DOWNSTREAM-QUALIFICATION.md)
records the agreed per-precision exactness contract, longer complete trajectories,
application update timings and explicit cast costs. The measurements below remain
the original representation qualification.

Numerical source: PiP `a0f7e707068681a81a961293256ea200960a0621`, branch
`codex/scalar-preparation-test`. Downstreams use `codex/pip-primitives-test`:
OmniFluid `0ada2b8`, DSES `333f967`, fandong `296e19b`.
[Machine-readable evidence](../tests/migration/representation-qualification.json)
retains source IDs, unchanged fixture hashes, results and timing samples.
[Representation contracts](REPRESENTATIONS.md) describe the actual API.

## Correctness

| Source | Passing checks | Explicitly ignored |
| --- | ---: | ---: |
| PiP release, all targets | 146 | 1 |
| PiP doctests, including scope checks | 6 | 0 |
| OmniFluid, including Workflow | 74 | 1 |
| DSES, including two custom Workflow checks | 62 | 0 |
| fandong workspace | 39 | 1 |

Strict Clippy passes with warnings denied in all four repositories. Consumer
suites use the final PiP source through temporary command-line Cargo overrides;
committed manifests and locks retain published dependency locators. This source
is not a published package. No production campaign or main-branch cutover ran.

The clean committed PiP source matches eleven immutable release-probe records
exactly with one and four workers, against original release `9108e4a`. Downstream
f64 fixtures retain their original SHA256 hashes and all pass: OmniFluid 64
snapshots, DSES 160 and fandong 96. The earlier
[extraction qualification](PRIMITIVE-QUALIFICATION.md) records their independently
executed original sources and capture provenance. This round does not regenerate
fixtures from candidate outputs. DSES's historical comparison explicitly requests
f64, independently of the new default f32 path.

New tests check native f32 spring/Euler/boundary and Langevin arithmetic, RNG
mapping, f32 mask transitions above 2^24, a discriminating native f32 ecological
acceptance decision, and native f32 FFT contacts against direct counts. The
fandong study factory executes both f32 and f64 against the independent integer
Ising engine, requiring zero disagreements and exact energy/recurrence checks.
F32 trajectories are not required to equal the old f64 trajectories.

Conversion checks retain exact 128-bit integer state, conserved lifetime bounds,
field/attribute identity, current iteration, replay counters and already-rounded
parameters. A copied computation can outlive its source. Bounds that collapse
under conversion fail. Widening a prepared 0.1f32 parameter retains that value;
it does not silently recover the original 0.1f64 literal. Stateful integer random
fillers cover all primitive widths and reject unrepresentable bounds atomically.

## Cost

Measurements use Intel i9-13900KF, Rust 1.97.0, Linux x86_64, opt-level 3, fat LTO,
one codegen unit and CPU affinity 0/2/4/6. No fast-math or changed reduction order
is enabled. Kernel baseline is the prior implementation at `4be4e63`.

| Case | Before, µs | Final, µs |
| --- | ---: | ---: |
| Euler, 10,000 particles × 3, one worker | 10.226 | 10.251 |
| Kinetic summary, same state, one worker | 27.207 | 20.935 |
| Spring force, 9,999 edges, one worker | 102.283 | 91.830 |
| Spring force, 9,999 edges, four workers | 106.205 | 91.682 |
| Compact u8/u32 events, concrete buffers | — | 164.569 |
| Same compact events, once-selected buffers | — | 145.636 |

The first generic spring implementation measured a repeatable small regression.
The accepted loop checks coordinate/output slices once per edge, preserving
component arithmetic and update order. Frozen trajectories and independent force
references pass afterward. Euler uses the existing f64 SIMD kernel. Neighbor
query medians vary by about 1–2% with overlapping sample ranges; these results
are not a universal proof of zero time overhead.

The compact example stores 100,003 labels in 100,003 bytes versus 800,024 bytes
for usize labels, with 28 bytes of u32 counts. The representation dispatch occurs
once before the typed event loop. Graph and warmed prepared-field allocation
gates continue to pass. This does not assert that every particle operation is
allocation-free: existing algorithm-specific scratch/validation still applies.

Prepared benchmarks retain a checked observation after every update. Small
fields show a fixed control/observation cost (tens of nanoseconds); this cost must
not be mislabeled as zero total API overhead. No per-element numeric tag,
representation conversion or virtual scalar arithmetic is introduced. Explicit
casts and preparation allocate, and their setup costs are reported separately.

## Limits and reproduction

Arithmetic precision is distinct from whole-model error. Requirements select
f32/f64 before construction; invalid updates never silently widen a running
object. Conserved integer bounds use the entire population and category domain,
including future states. Expression counters with no provable lifetime bound
still require a caller-supplied representation. Legacy concrete defaults remain
f64 for source compatibility. The new preparation default is f32.

Opaque custom fandong kernels require an explicit target implementation for
conversion. The legacy `UniformInt` configuration remains limited to inclusive
i64 input bounds, and indexed integer tensor filling remains unsupported. The
continuous typed paths qualified here are the selected downstream spring,
Langevin, boundary, mask and graph algorithms; this is not a claim that every
unrelated legacy PiP model has a prepared facade. GPU execution and device
residency remain future work.

Run PiP's release suite, doctests, strict Clippy and
`python3 tests/migration/compare.py`. Consumer commands add
`--config 'patch.crates-io.physics_in_parallel.path="../Physics-in-Parallel"'`;
DSES Workflow checks require child-process support. The historical
`tests/migration/primitives.py` runner belongs to the pinned extraction round;
it does not support these newer consumer APIs or compare different test sets.
Golden inputs remain committed. Disposable baseline source/build trees and
6.04 GiB of incremental caches were removed; compact evidence and logs remain.
