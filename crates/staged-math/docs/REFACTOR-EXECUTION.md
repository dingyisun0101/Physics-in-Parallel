# Completed refactor campaign

All three approved phases are complete. The [aggregate receipt](qualification/readiness/20261205T010053073326Z/report.json)
checks the final runtime, raw performance samples, resource limits and downstream
sources. [Readiness](READINESS.md) states the supported contract and limits.
Earlier checkpoints and unsuccessful attempts remain in
[the execution history](REFACTOR-HISTORY.md) and qualification directories.

## Phase 1: refactor

The public grammar uses domain-inferred mathematical definitions, optional labels,
late/batch initialization and one concrete representation binding per numerical
owner. Explicit result writers distinguish borrowed, in-place, supplied,
consuming and domain-changing operations. Canonical persistence, reusable factors
and independent layers remain part of the same API. Dense workspace is admitted
before filling; sparse source metadata and numerical failure preservation remain
explicit. The [tutorial](TUTORIAL.md) teaches each public family.

The final [CPU gate](qualification/refactor-foundation/20261204T130619209165Z/report.json) passes 422 tests with all 70 consumer
suites selected. It includes 22 kernel regression tests, strict linting, boundary
checks and ten independent feature configurations. The [public gate](qualification/refactor-final/20261205T010020723713Z/report.json)
checks doctests, CUDA-enabled linting, generated docs and the 220-export /
4,609-signature inventory. The [device gate](qualification/gpu-foundation/20261205T004841899014Z/report.json) and
[Workflow gate](qualification/workflow-final/20261205T005740857376Z/report.json) separately verify actual execution paths.

## Phase 2: three downstream ergonomics rounds

| Round | Focus | Result |
| --- | --- | --- |
| [1](qualification/ergonomics/round-1/20261204T034906848125Z/report.json) | Startup, parameters and typed inputs | 28 passed |
| [2](qualification/ergonomics/round-2/20261204T035258096601Z/report.json) | Kernel calls, cache ownership and views | 93 passed; one pre-existing ignored check |
| [3](qualification/ergonomics/round-3/20261204T040204874297Z/combined-report.json) | Scientific loops, names and full application checks | 173 passed; two pre-existing ignored checks |

DSES carries the count width into exact weighted selection and supplies named
sampling coordinates. OmniFluid uses meaningful random-coordinate names and
samples directly in its selected real type. Fandong names the native graph and
spatial cache owners explicitly. The [downstream examples](DOWNSTREAM-CHANGES.md)
and [verified commits](qualification/ergonomics/verified-commits.json) identify the
actual changes. The [final frozen gate](qualification/downstream/20261205T005353695594Z/report.json) passes all 36 exact
trajectory, replay and large-state comparisons in both precisions and workers
1/4, without rebuilding baseline producers.

## Phase 3: three performance rounds in each mode

CPU and mixed modes each completed inventory, correction and final qualification.
[Performance](PERFORMANCE.md) records all six rounds. The final full corpus passes
1,122 CPU cases and 1,130 mixed cases with zero misses. Both final reports match
the qualified runtime. Every earlier miss and its raw samples is retained.

Corrections remove redundant packing/zero-filling, specialize dense and canonical
sparse traversal, reuse unaliased transient storage, cache validated numerical
facts under owner locks, retain reusable factors and requested-direction FFT
plans, and isolate ordered native folds from diagnostic replay. The work preserves
finite checks, explicit admission, reduction order and failure diagnostics;
no acceptance threshold was widened. Small ordered sums improved from about
1.40 times their matched reference to about 1.02 times in the final CPU run.

All heavy checks and measurements enforce the authorized 30% resource ceiling.
CUDA placement is measured separately from CPU fallback. The final mixed device
ledger has six CPU cases and two GPU cases; it does not imply a GPU kernel for
every mathematical family.
