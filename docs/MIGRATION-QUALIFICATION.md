# Scalar preparation qualification

This is the first CPU migration slice on `codex/scalar-preparation-test`, not a
completed GPU backend or a full conversion of particle dynamics to f32.
The [API document](NEXT-API.md) proposes every layer and labels availability.

The original measurements below describe numerical implementation commit
`4ad431b2b107b1e5bb4678de3b56018b72de175b`. The
[boundary follow-up](BOUNDARY-QUALIFICATION.md) records the subsequent refactor,
independent layer checks, repeated consumer suites and nested-expression fix.

## Frozen sources and scope

PiP baseline: `9108e4af6d1eae5f574e8ef6dcd98f3716cc5f2e` (`4.2.0-alpha`).
The baseline runner is extracted with `git archive`; it never imports candidate
numerical code. Both probe runners use the same frozen dependency lock.
`target/migration/comparison.json` records the tested candidate commit, dirty
status, compiler, probe hash and dependency-lock hash.

| Consumer | Inspected revision | Original dependency | Candidate result |
| --- | --- | --- | --- |
| [OmniFluid](https://github.com/dingyisun0101/OmniFluid/tree/d9f0ebee0a42fcef140ac64fe0f4eff1b9a52b84) | `d9f0ebee0a42fcef140ac64fe0f4eff1b9a52b84`, `sw-version` | PiP `=4.1.0-alpha`, Workflow `0.14.2` | 72 tests pass on baseline and candidate; one ignored |
| [DSES simulator](https://github.com/dingyisun0101/DSES-simulator/tree/c43f87cda5aae3f00cfbffdf450ffcf794ca3e38) | `c43f87cda5aae3f00cfbffdf450ffcf794ca3e38`, `sw-version` | PiP `=4.2.0-alpha`, Workflow `0.18.1` | 55 standard tests and two Workflow checks pass on both |
| [DSES dispatcher](https://github.com/dingyisun0101/DSES-dispatcher/tree/5e872d4da36a107cfdc14ce6902d7f00e125846b) | `5e872d4da36a107cfdc14ce6902d7f00e125846b`, `sw-version` | Study uses PiP `=4.2.0-alpha`; Workflow `0.18.1` | 15 tests pass on both |
| [DSES analysis](https://github.com/dingyisun0101/DSES-analysis/tree/b648114c6ed4f51710bfaf6c0f5909be3f772032) | `b648114c6ed4f51710bfaf6c0f5909be3f772032`, `sw-version` | Python Workflow reader; no direct PiP dependency | 44 pass, one skipped; Python 3.14.10 |
| fandong | `81148f48dbaf4bbe5d2150b182db5e3779b3ed80`, local tracked source | PiP `=4.2.0-alpha`, Workflow `0.18.1` | 37 workspace tests pass on both; one ignored |
| [DSES archived](https://github.com/dingyisun0101/DSES-archived/tree/26bc00e0b6994afed77554326cf36be1dd7df6c4) | `26bc00e0b6994afed77554326cf36be1dd7df6c4`, `main` | Historical ndarray/rand application; no PiP dependency | Source audit only; no current integration claim |

Consumers were copied into disposable snapshots. Their Rust sources were not
adapted. Candidate manifests patched crates.io PiP to this checkout; real
consumer dependencies and lockfiles were untouched. OmniFluid's exact version
pin was changed to `4.2.0-alpha` in its snapshot. That also changes some resolved
dependencies from its older lock, so its suite result is upgrade compatibility,
not proof that every 4.1 trajectory is bitwise identical to 4.2.

The DSES dispatcher snapshot's existing simulator path was relocated to the
pinned simulator snapshot. Required example/preset/instance fixtures came from
the same pinned commits. Baseline and candidate runs passed the same named test
sets. No production campaign, published dependency update or saved-data migration
was performed.

## Correctness evidence

- Frozen PiP release suite: 114 pass, one ignored. Candidate: 124 pass, one
  ignored. All-target release builds include examples and opt-in benchmarks.
- Eleven separately compiled old/new records match exactly with one and four
  workers: dense/sparse arithmetic and reductions, f32 bits, full-width u128
  serialization, anisotropic diffusion, indexed RNG, pairs, and a 100-step
  spring/integrator/boundary/Langevin particle trajectory plus wire data.
- New f32 and f64 field updates match independent same-representation arithmetic
  bitwise. New diffusion compares f64 against the existing stencil and f32
  against primitive f32 arithmetic for periodic, reflective and Neumann boundaries,
  including one-site axes.
- Every signed/unsigned primitive width, including i128/u128 extrema, is tested
  without an intermediate float. Complex32/64 updates match primitive complex
  references. Simultaneous writes, duplicate writes, shape errors, foreign handles,
  cloned-model identity and unrepresentable binding are checked.
- A warmed one-worker f32 diffusion plus u16 count run executes 100 steps with
  zero counted allocations. Existing allocation and SIMD regressions still pass.
- Clippy with warnings denied, doctests and the executable diffusion example pass.
  The example's total after 100 steps is about `0.9999999999999991` in f64 and
  `0.9999985` in f32; selecting f32 does not promise an identical f64 trajectory.

The downstream suites add relevant independent checks: DSES population invariants,
hand-reference pairwise updates and persisted Workflow results; fandong's strict
threshold comparisons, simultaneous decisions, integer decision fields and exact
Ising checks; OmniFluid's restart, deterministic dynamics, masks, boundaries and
thread-allocation behavior. These are bounded fixtures, not exhaustive validation
of every model, configuration or scientific observable.

## Compatibility and complete support are different gates

| Consumer need | Existing CPU integration | New prepared/f32 coverage still needed |
| --- | --- | --- |
| OmniFluid | `PhysObj`, custom attributes, spring laws, integrators, thermostats, indexed noise, boundaries and neighbor lists compile and pass tests | Canonical particle views, force/integration/boundary/thermostat arithmetic, retained RNG counters and mask interfaces must all bind consistently |
| DSES simulator | `SquareLattice<usize>`, counts, indexed streams, pair generators and weighted replacement remain usable | Ordered pair-event execution and integer-safe count/weight operations; ring FFT arithmetic is application-owned and currently f64 |
| DSES dispatcher | Current PiP/ecological/GLV integration remains usable | Dependency-owned f64 controls and energy calculations require separate dtype audit; a PiP profile cannot change another crate's concrete types |
| DSES analysis | Existing Python reader tests pass; wire formats unchanged | End-to-end f32 artifact/analysis accuracy fixtures; plotting/statistical precision remains an analysis choice |
| fandong | Existing geometry, vector containers, neighbor machinery, indexed initialization and exact decisions remain usable | Graph reductions and discrete phases; preserve `influence > threshold`, isolate behavior and i128 energy/decision contracts. Casting thresholds to f32 can change decisions and is not an automatic migration |

Schema-v2 tensor serialization is unchanged and exercised by the frozen probes.
Prepared CPU observations borrow existing typed tensors. Serialization of the
whole prepared program, device snapshots, GPU residency and checkpoint restoration
are not implemented. GPU i128 support cannot be presumed; capability checks must
reject unsupported representations rather than narrow decision fields silently.

## Performance qualification

Representation tags, shape checking and conversions occur during construction or
preparation. Prepared fields contain homogeneous primitive tensors. The execution
program and expressions are statically typed; element loops have no `Number`
switches, heap expression nodes or virtual scalar calls. Field/field arithmetic
calls the same `Scalar::binary_into` SIMD dispatch as existing concrete tensors.
The existing numerical kernel implementations remain unchanged.

The opt-in `preparation` benchmark compares equal dtype, caller pool, reusable
double buffers and update rule. It records nine samples after warmup and includes
separate preparation-plus-step measurements. Preparation may be much more
expensive than one numerical step; it is intended to be amortized over a run.

Timing results are recorded in the checked-in
[qualification evidence](../tests/migration/qualification.json), against numerical
implementation commit `4ad431b2b107b1e5bb4678de3b56018b72de175b`.

| Steady-state case | Workers | Concrete median, µs | Prepared median, µs |
| --- | --- | ---: | ---: |
| f64 addition, 262,147 elements | 1 | 99.50 | 83.72 |
| f32 addition, 262,147 elements | 1 | 39.84 | 40.82 |
| f64 addition, 262,147 elements | 4 | 23.20 | 23.14 |
| f32 addition, 262,147 elements | 4 | 11.43 | 11.67 |
| f64 diffusion, 128 × 128 | 1 | 16.28 | 16.25 |
| f64 diffusion, 128 × 128 | 4 | 10.82 | 10.73 |

These measurements show similar steady-state cost, including f32 addition
medians around 2–2.5% higher in this sample. The recorded sample ranges overlap;
neither this difference nor the f64 apparent speedup establishes a portable
performance result. **The whole-library zero-overhead acceptance gate remains
open**, particularly for the unimplemented layers. A single-machine
timing sample is not a universal zero-cost proof. The established claim is absence
of per-element representation dispatch and reuse of existing optimized kernels;
whole-run bookkeeping, preparation, cache behavior and scheduling still have costs.
Any repeatable equal-dtype slowdown remains an acceptance issue for the affected
path. Sparse prepared execution, reductions, nonlocal expression combinations,
particles and GPUs are not performance-qualified by these field benchmarks.

## Reproduce and retain evidence

From the PiP repository root:

```sh
cargo +1.97.0 test --release --all-targets --locked --offline
cargo +1.97.0 test --doc --locked --offline
cargo +1.97.0 clippy --all-targets --locked --offline -- -D warnings
python3 tests/migration/compare.py
cargo +1.97.0 run --release --locked --offline --example prepared_diffusion
taskset -c 0,2,4,6 cargo +1.97.0 bench --locked --offline --bench preparation -- --run
```

Offline runs require the locked dependencies to have been fetched. CPU affinity
is optional and must be adjusted for the host. Measurements used an Intel
i9-13900KF, Linux x86_64, Rust 1.97.0/LLVM 22.1.6, normal release settings
(`opt-level=3`, fat LTO, one codegen unit, no fast-math), and one/four caller-owned
Rayon workers.

For each Rust consumer, check out the pinned revision with complete tracked
fixtures, run its original `cargo +1.97.0 test --locked --lib --tests`
(add `--workspace` for dispatcher/fandong), then apply the disposable manifest
changes described above, resolve the lock and rerun with `--locked`. This run
used `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0`
to bound build-cache size. Workflow's engine-spawning DSES checks required a
process-capable environment. For analysis use Python 3.14 with its declared
dependencies and `PYTHONPATH=src python -m pytest -q`.

Compact logs, probe outputs and lock hashes are retained under the ignored
`target/migration` directory. The comparator removes its regenerable build targets
by default (`--keep-builds` opts out). Temporary consumer build caches and source
snapshots are removed after their results are captured.
