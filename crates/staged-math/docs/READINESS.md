# Mathematical crate readiness

The current [minimal API contract](MINIMAL-API.md) supersedes the earlier native
constructor exception. New numerical roots use declare, optional
with_representation and in-place with_initializer. Materialization acts on the
existing object; independent runs compose prepare with a prepared plan’s instantiate.
Raw checked scalar capabilities remain independent of compute and tensor layers.

[Current qualification](qualification/connected-review/20261208T202406642292Z/README.md)
records the complete connected-review refactor: 495 unique CPU library/consumer
tests, ten independent feature configurations, 98 CPU doctests, 20 scalar-only
tests, twelve connected examples, five README examples, the f32/f64 Workflow
fixture and 36 exact frozen downstream comparisons. Strict all-feature/CUDA
compilation, module boundaries and public API/effect audits pass under the 30%
resource cap. The [accepted grammar](CONNECTED-REVIEW.md) includes the prelude,
State, intrinsic Real norm inference and canonical saved-type restoration.
The earlier [24-category qualification](qualification/category-review/20261207T051404000707Z/README.md)
remains a historical checkpoint.

The operation-first grammar, direct recipe operands and explicit linear geometry
are documented in [the minimal API contract](MINIMAL-API.md) and
[linear geometry](LINEAR-GEOMETRY.md). All previous operation families remain
supported. Earlier numerical, device and performance reports below apply to
their own source captures; this refactor adds no new GPU/performance claim.

Current lifecycle: [materialization acts in place](EFFECTS.md), preserving the
mathematical role and identity. Independent-run factories use `instantiate`;
prepared checkpoint restoration uses `instantiate_from_checkpoint`. The
[whole-crate audit](EFFECT-AUDIT.md) covers every current public signature and
records intentional value-returning builders, commands, snapshots and views.
Earlier reports below describe their captured revisions; GPU/performance results
have not been rerun for this API migration.
[Earlier lifecycle verification](qualification/in-place-effects/20261206T025254724781Z/README.md)
records CPU regression, static/documentation checks and unchanged frozen data.

The [API ergonomics follow-up](../../../docs/STAGED-API-REDUCTION.md) removes
duplicate exports/RNG entry points, makes model-source association private and
allows Scalar expressions to compose as initializer recipes. Its
[focused evidence](qualification/ergonomics-surface/20261205T202422535608Z/summary.json)
is separate from the earlier full numerical/device/performance qualification.
The [declaration and literal-recipe contract](DECLARATION.md) now uses
structure-only `declare`, in-place `with_initializer`, and `materialize`.
The qualified optional-source implementation at `922bdad` is retained in
[its checkpoint](qualification/refactor-foundation/20261205T223820795679Z/README.md).
[Earlier API migration verification](qualification/recipe-grammar/20261205T235253602586Z/README.md) is recorded separately
from device/performance evidence below.

The approved CUDA expansion completed at `114c9b4` on
`codex/scalar-preparation-test`. The
[final aggregate](qualification/readiness/20261205T174834486881Z/report.json) verifies that recorded runtime
against source archives, completed resource receipts, raw samples and unchanged
frozen references. The earlier three-phase refactor remains qualified in its
[historical aggregate](qualification/readiness/20261205T010053073326Z/report.json).

| Gate | Result | Evidence |
| --- | --- | --- |
| Complete CPU correctness | 426 tests; all 70 consumer suites selected, plus library tests | [Report](qualification/refactor-foundation/20261205T160739495010Z/report.json) |
| Public documentation and static checks | 88 doctests; strict Clippy, independent scalar docs, API inventory | [Report](qualification/refactor-final/20261205T161152813827Z/report.json) |
| Actual-device qualification suite | 73 tests, no failures or ignored tests; 180 provider timing records | [Report](qualification/gpu-foundation/20261205T161258219186Z/report.json) |
| CPU performance, three complete rounds | 1,122 cases per round; zero budget misses in each | [Report](qualification/performance-rounds/cpu/round-3/20261205T173119058016Z/report.json) |
| Mixed performance, three complete rounds | 1,130 cases per round; zero budget misses in each | [Report](qualification/performance-rounds/mixed/round-3/20261205T173634400966Z/report.json) |
| Frozen downstream compatibility | 36 exact comparisons; f32/f64, workers 1/4 | [Report](qualification/downstream/20261205T174235182114Z/report.json) |
| Workflow integration | Exact engine/socket/admission/recording test in both precisions | [Report](qualification/workflow-final/20261205T174634131606Z/report.json) |

The public [tutorial](TUTORIAL.md) and generated [API index](PUBLIC-API.md)
identify the current exports and signatures. The earlier API snapshot below
contains 219 exports and 4,452 signatures. Independent scalar-only, deferred, tensor, algorithm,
sparse, structure, formulation, transform, random-stream and Serde configurations
pass. Lower layers do not depend on physics or Workflow. Definitions infer domains,
bind a representation once per owner, reject silent conversions and require
explicit ownership/result choices. Optional labels are encouraged.

The three downstream ergonomics rounds remain applicable: 28, 93 and 173 cases.
Their application sources were unchanged at that final aggregate. The API
follow-up updates three DSES test calls to generic sampling methods; production
scientific algorithms remain unchanged.
The last round discloses two pre-existing ignored extended/campaign tests, separate
from the zero-skip actual-device suite. [Execution](REFACTOR-EXECUTION.md) retains
the round records.

## CUDA coverage and numerical meaning

The expanded backend supports native elementary arithmetic, layout operations,
exclusive real chain fusion, ordered real/complex tensor algebra, scaled metrics,
native matrix products/actions, reusable Cholesky and triangular solves, Fourier
transforms, compressed sparse actions and graph reductions. [GPU coverage](GPU.md)
specifies supported dtype/storage/algorithm combinations and CPU placement limits.
Users keep the same mathematical API; coherent transfers and placement are internal.

The 73-test device suite also includes CPU library and backend lifecycle tests;
it is not a count of distinct GPU operations. Device numerical fixtures assert
actual dispatch/payloads. Thirty forced-provider profiles produce 180 timing
records across three rounds, with and without observation; those records do not
claim that automatic mixed placement selected GPU for every profile.

CPU comparisons preserve exact results within each precision. CUDA preserves
native representation and documented ordering; compiler contraction and qualified
BLAS/Cholesky/norm/Fourier algorithms use the documented scientific tolerances.
Unsupported combinations keep their native CPU algorithm. Full-pivot LU,
column-pivot QR, SVD, eigen/Schur and native sparse factorization are not claimed
as CUDA implementations. Factorizations of sparse inputs can require explicitly
admitted dense workspace. There is no silent cast or numerical retry on device
execution failure.

## Resources and limits

Every final gate uses the same runtime source. Heavy work is serial, limited to
nine of 32 CPU equivalents and 8 GiB RAM. CUDA uses a verified private partition
of 38/128 multiprocessors (29.6875%) and 6 GiB device memory; successful teardown
is recorded. Optional NVIDIA runtimes were installed only under ignored local
build artifacts, with no system or user Python environment changes.

CPU performance qualifies the recorded core-4 setup; earlier core-0 timing
misses remain documented. Passing means the finite declared corpus meets its
fixed budgets, not universal
parity for every shape, value, machine or algorithm. Tiny calls retain visible
lifecycle overhead. [Performance](PERFORMANCE.md) retains all rounds and misses.
Placement estimates remain conservative and hardware-dependent.

OmniFluid, DSES and fandong retain their scientific models and use the generalized
native mathematical tools. This is not a full migration to a staged physics crate.
[Downstream changes](DOWNSTREAM-CHANGES.md) describe that boundary. All 19 frozen
assets remain unchanged; no historical producer was rebuilt. Physical units,
metrics/frame identity and periodic minimum-image geometry remain application
responsibilities. Unpublished local paths are approved test-branch exceptions.
No main merge, publication, production study or stress/endurance campaign is included.
