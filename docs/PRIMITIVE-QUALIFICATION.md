# Numerical primitive migration qualification

This records the historical extraction round. The later
[native representation qualification](REPRESENTATION-QUALIFICATION.md) supersedes
its source, coverage and current test counts.

PiP numerical source: `beff26093d40afe9476aa7d1d90b3cf65718527e`,
`codex/scalar-preparation-test`. Later documentation/evidence commits do not
change this numerical implementation.

[Actual before/after code](PRIMITIVE-MIGRATION-REVIEW.md) shows the adoption.
[Machine-readable evidence](../tests/migration/primitives-qualification.json)
records revisions, fixture and lock hashes, test outcomes and timing samples.

## Source and scientific comparison

| Repository | Frozen original | Migrated source | Passing checks in each run |
| --- | --- | --- | ---: |
| OmniFluid | `d9f0ebee0a42fcef140ac64fe0f4eff1b9a52b84` | `0902c42a1f6f4eab9c9dae98ae31a7fbcd6958cb` | 73, one ignored |
| DSES simulator | `c43f87cda5aae3f00cfbffdf450ffcf794ca3e38` | `b6bd30c4316f26ff9b2fb70f6d65453a9deb62e6` | 58 |
| Fandong | `81148f48dbaf4bbe5d2150b182db5e3779b3ed80` | `85349e135657f35ee12219547571fbb180fddb5d` | 38, one ignored |

All downstream candidates use `codex/pip-primitives-test`. Every original and
migrated source ran with one and four workers and passed the same successful
test set. Each set includes one new frozen-trajectory regression fixture.
Clippy passes with warnings denied for PiP and all three migrated workspaces.

The controlled round baseline is PiP `2ca8abf`, before extracting these primitives.
Sources come from Git archives, with identical locked dependency graphs on each
side. Both original and migrated applications use the same new fixture test;
expected data was captured only from the original sources and frozen PiP.
The committed tests provide no candidate-output regeneration mode.

- OmniFluid: 64 snapshots, covering 32 thermostat steps and 32 archive-dynamics
  steps, with complete particle, spring and statistics data.
- DSES: 160 snapshots, covering 40 sweeps each of pairwise, random target with
  and without source exclusion, and seeded replacement. Every label, count and
  time coordinate is checked.
- Fandong: 96 snapshots, covering 32 updates for each of three weighted kernels.
  Every microstate, influence f64 bit pattern and changed-node ID is checked.

JSON fixtures compare canonical serialized strings, retaining finite float
values and signed zero. Fandong explicitly records `f64::to_bits`. Existing
strict-threshold and independent integer Ising checks continue to pass. The
integer Ising engine retains its separate traversal; it does not delegate to the
base model's new neighborhood reduction.

Production manifests retain published dependencies. Snapshot validation uses
temporary command-line Cargo patches; original consumer locks are unchanged.
OmniFluid's test branch upgrades its published PiP pin from 4.1 to 4.2, with the
associated lock update. Its controlled comparison uses the same 4.2 graph on
both sides; it does not establish arbitrary 4.1/4.2 trajectory identity. The new
APIs are not in the published 4.2 package, so these consumer branches require
the documented PiP test checkout until a corresponding release is published.

## PiP checks

- Release all-target suite: **135 pass, one ignored**.
- Six doctests and six new independent primitive-reference tests pass.
- Eleven frozen-release records still match bit-for-bit with one/four workers
  against immutable PiP `9108e4af6d1eae5f574e8ef6dcd98f3716cc5f2e`.
  The comparator records a clean tested checkout.
- Graph tests cover original per-node addition order, f32/f64 in one/four pools,
  integer widths, complex weights, isolates, duplicate/invalid edges, invalid
  layouts and unrepresentable integer normalization divisors.
- Counted-field tests cover every unsigned width, independent label/count widths,
  late exact casts, overflow, underflow and atomic failure.
- Particle tests cover borrowed storage, typed f32 access, missing-mask rejection,
  named setters, acceleration clearing and alive/movable kinetic selection.
- A warmed one-worker allocation fixture counts zero allocations for graph
  reduction, count-preserving replacement, acceleration clearing and dense
  selection iteration.

## Steady-state cost

Release measurements use Intel i9-13900KF, Linux x86_64, Rust 1.97.0, opt-level 3,
fat LTO, one codegen unit and no fast-math. The final run uses CPU affinity
0/2/4/6, nine samples, 50 iterations per sample and five warmups. Full ranges and
three runs are retained in the JSON evidence.

| Equal-work case | Handwritten median, µs | PiP median, µs |
| --- | ---: | ---: |
| 100,003 sequential label events, seven categories | 188.89 | 170.81 |
| Graph mean, 20,003 nodes / 80,012 edges, one worker | 80.98 | 66.03 |
| Same graph, four workers | 81.08 | 24.54 |

Label timing includes identical buffer resets. Outputs are compared after timing.
The handwritten graph preserves its original serial scatter; PiP uses that same
paired traversal when serial and neighborhood rows when parallel. Both preserve
per-node addition order and division rather than multiplying by a reciprocal.
The first row-only implementation caused a measured serial slowdown and was
replaced before adoption. No measured slowdown remains in these fixtures;
single-machine timings are not a universal whole-library zero-cost proof.

Graph preparation allocates both traversal layouts and cached divisors. The
benchmark graph's logical f64 payload is 4,800,728 bytes, excluding metadata,
capacity slack and construction temporaries. This prepared storage is additional
to application-owned topology. No per-element representation switches, virtual
scalar calls, per-step graph rebuilding or whole-field casts occur in these loops.

## Reproduction and cleanup

With the three local Git repositories and cached locked dependencies:

```sh
python3 tests/migration/primitives.py
python3 tests/migration/compare.py
cargo +1.97.0 test --release --all-targets --offline --locked
cargo +1.97.0 clippy --offline --locked --all-targets -- -D warnings
taskset -c 0,2,4,6 cargo +1.97.0 bench --offline --locked --bench primitives -- --run
```

The downstream runner requires committed clean source and an environment that
permits Workflow child processes. It archives originals/candidates, installs the
same regression fixtures and locks in disposable snapshots, compares successful
test sets and removes its temporary source/build trees. `--target-dir` optionally
reuses a cache, which the caller then owns and cleans.

The qualification removed its disposable sources and 4.4 GiB shared build cache,
retaining compact logs and evidence. Golden fixtures remain committed test inputs.
There was no production campaign, package publication or downstream main-branch
cutover. Full prepared particle/event models and GPU execution remain future work.
