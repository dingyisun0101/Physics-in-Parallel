# staged-math: phased implementation and qualification plan

Status: approved scope, implementation in progress on the test branch. The
[API draft](STAGED-MATH-API.md) concretizes the [agreed contracts](STAGED-MATH.md).
The [progress record](../crates/staged-math/docs/PROGRESS.md) separates actual
implementation and qualification from remaining work. Existing compute
qualification remains evidence for compute alone.

## Scope and sequence

Work stays on the authorized test branch. Add the independent `staged-math` crate
and an external consumer test package; do not replace public PiP or alter
downstream science before qualification. Do not publish a crate or merge a main
branch as part of these phases. Reuse compute, its existing CubeCL CPU pool,
native fast paths and optional CUDA backend. New upstream dependencies need a
specific need and the existing large-established-crate policy.

The user has directed that, after the current CPU/GPU foundation round, the next
major milestone is complete tensor, vector, matrix and linear algebra coverage
with qualified algorithm selection. The [completion inventory and gates](STAGED-MATH-COMPLETION.md)
make that objective explicit. Finish Phase 2's CUDA addition/reduction and mixed
execution gate first; then complete the necessary Phase 3 ownership/conversion
support and the expanded Phase 4 algebra scope before advancing to structures,
formulations or downstream cutover. A foundation checkpoint is not mathematical
operation completion.

The initial Phase 2 CPU/CUDA/mixed gate now has
[real-device and performance evidence](../crates/staged-math/docs/GPU.md): real
initialization/addition and ordered summation, independent representation and
component placement, repeated launches, coherent selected observation and failure
cleanup. Ordered GPU summation is serial and the placement model remains
conservative; those limits are explicit. The next implementation priority is the
Phase 3 ownership/conversion prerequisites followed by the complete Phase 4
inventory, without implying completion of tensor or linear algebra operations.

## Documentation entry point

The [current-API tutorial](../crates/staged-math/docs/TUTORIAL.md) consolidates
scalar-only use, staged initialization, mathematical indexing, preparation,
ownership, algebra, dense linear algebra, compressed observation/persistence and
retained execution. Its generated [public index](../crates/staged-math/docs/PUBLIC-API.md)
and reviewed signature inventory detect public API drift, including generated
overloads. Documentation completeness is distinct from remaining numerical,
storage/layout/backend and downstream qualification. This plan remains the
approved scope rather than a duplicate user manual.

## Remaining work before physics

The user has accepted roughly comparable performance as the passing gate;
further optimization follows later. The native CPU addition comparison is an
accepted foundation checkpoint. It does not establish coverage or performance
for operations that have not been implemented. Existing benchmark evidence and
historical budgets remain unchanged. Functional result destinations and reuse
interfaces remain required even when performance tuning is deferred.

The remaining sequence under the approved full-math scope is:

| Order | Remaining deliverable |
| --- | --- |
| 1 | Finish Phase 3 object lifecycle and input: executable ready writes, in-place/supplied-destination/consuming operations, independent copies and explicit casts, permutations/reindexing, initializer composition/extensions, encoded input and restoration. Preserve aliases, fixed bindings and failure ownership. |
| 2 | Complete Phase 4 tensor/vector/matrix algebra: entrywise and scalar actions, broadcasting, transpose/Hermitian transpose, selected-axis reductions, vector products/norms, matrix and batched products, tensor product and contraction, and the required dense/sparse/strided forms. |
| 3 | Complete Phase 4 linear algebra: reusable LU/QR/Cholesky, linear/triangular/positive-definite solves, least squares, eigenproblems and SVD, with declared real/complex precision and numerical diagnostics. |
| 4 | Implement Phase 5 mathematical structures and downstream-required algorithms: spaces/bases/coordinates, lattices/meshes/graphs, indexed RNG/sampling, categorical/count operations, graph reductions, spatial kernels and required transforms. |
| 5 | Complete Phase 6 formulations and integration: fields, coupled definitions, explicitly ordered/simultaneous retained updates, stable bindings and stochastic state, observation/checkpoint restoration and Workflow adapters. Physical laws remain with physics. |
| 6 | Close the coverage and compatibility gate: map every required old PiP operation, qualify supported CPU/CUDA/mixed and representation/layout/destination combinations, and validate representative OmniFluid/DSES/fandong candidates against retained references. Present before/after code without claiming full physics migration. |

The coverage ledger remains the implementation authority. Structure, algorithm
and formulation modules are still planned rather than implemented public layers.
Operation groups require independent mathematical/failure checks and roughly
comparable representative execution cost. Fine tuning, universal GPU coverage
and the fastest algorithm for every shape are not new prerequisites. Required
backend support must still execute and be qualified on that backend; an error
for a valid required but missing operation is unfinished work.

## Phase completion rules

Every phase finishes with a consumer-level correctness example and an updated
coverage/evidence report. Numerical phases also record their approved integration
and performance checks. A phase can be functionally complete with an explicitly
reported performance failure, but cannot be described as performance-qualified.
Do not advance a dependent cutover while its correctness gate is failing.
Every supported operation must satisfy the [numerical contract](../crates/staged-math/docs/NUMERICAL-CONTRACT.md)
or report a specific error. This includes intermediate calculations, not only
final finiteness. New operations require independent references and adversarial
failure cases before support is advertised.

| Phase | Implementation | Integrated completion gate |
| --- | --- | --- |
| 0. Prove the API and layer boundaries | Minimal unpublished crate and external consumer; destination adapter types, literal descriptors, native/definition/state roles, borrow and owned update signatures; feature/dependency checks. | Scalar-only consumer without compute; valid examples compile; invalid borrowing, reused adapters, hidden casts and invalid codomains fail at their actual enforcement boundary. Demonstrate ready-view lifetimes and owned deferred graph accesses without pretending borrowed references are `'static`. |
| 1. Native scalar foundation | All supported primitive integer widths, f32/f64, Boolean and paired-precision Complex; named arithmetic, finite/domain/overflow policies, explicit conversions and exact literals. | Same generic consumer algorithm across admissible representations; integer endpoint/overflow cases, conversion boundaries and independent small mathematical references. Measure native core cost separately from validation and setup. |
| 2. Bound dense containers and first execution | Axes/index signatures, Scalar/Vector/Matrix/Tensor definitions, zero/one/constant/typed-input recipes, per-object binding resolver, dense buffers and reusable plans. Implement a vertical slice of addition and reduction through CPU and supported CUDA paths. | One ordinary program runs in CPU and mixed mode with f32 default, f64 requirements and independent integer objects. Report actual bindings, enforce conflicts before filling, initialize twice independently, and verify logical indices and coherent observation. |
| 3. Views, conversion and encoded inputs | Basic regular selections, fixed indices, permutations/reindexing, disjoint mutable splits, explicit copies/casts, decoded input and optional persistence adapters. | Signed/zero/one-based indices and component labels retain meaning; view writes reach the owner only in selected regions; copies are independent; GPU packing/readback preserves aliases; malformed input/casts do not silently produce ready objects. Check copy execution timing and failure ownership. |
| 4. Complete tensor algebra and linear algebra | Complete the [operation inventory](STAGED-MATH-COMPLETION.md): entrywise/scalar actions, vector operations, explicit broadcasting, matrix/tensor products, contraction, transposes, reductions, linear solves, LU/QR/Cholesky, eigenproblems and SVD; supported dense/sparse and batched forms, accumulation policy and qualified CPU/CUDA algorithm selection. | Every required operation has consumer correctness and failure evidence, declared domain/precision/layout/destination/backend coverage, and representative performance against PiP where available and an established kernel reference. An unimplemented valid required combination prevents completion. Qualify tiny, strided, sparse, resident GPU and transfer-heavy paths; disclose unresolved performance gaps. |
| 5. Mathematical structures and scientific algorithms | Spaces/bases, coordinate maps, lattices and graphs; RNG/distributions, exact-count tools, graph reductions, spatial kernels and transforms required by the downstream inventory. | Lattice labels/counts preserve conservation and event order; graph reducers preserve the stated normalization/isolate semantics; RNG coordinates/versions remain explicit; transform and geometry conventions have independent references. Record CPU-only algorithms honestly. |
| 6. Formulations and Workflow integration | Structured fields and coupled outputs, retained ordered/simultaneous updates, state metadata/checkpoints and Workflow adapters consuming the math facade. | Repeated execution retains bindings, buffers and stochastic state; independent initializations do not alias; observations/checkpoint restoration preserve authoritative state; Workflow owns study policy and compute owns admitted execution. |
| 7. Downstream candidate qualification | Adapt OmniFluid, DSES-simulator and fandong candidate probes to the covered math API, using physics/application adapters for their laws; remove duplicate numerical helpers only after success. | Current candidates match the relevant frozen references or pass a separately justified scientific comparison; run both precisions and declared worker configurations, then compare full-controller time and memory. Present actual before/after code from all three repos. |

Phase 5 is sequenced internally by downstream demand: exact categorical/count
operations, graph neighborhood operations and then the spatial/transform kernels
needed by the selected probes. It is not a promise to implement every algorithm
in those mathematical subjects. Sparse storage is inventoried explicitly; an
unsupported sparse operation errors rather than silently changing storage.
Additional full PiP coverage is tracked as named work, not hidden in a completed
phase. Physical model migration remains with the physics owner.

## Initial coverage inventory

The first coverage ledger must enumerate operation, domain, representation,
native/CPU/CUDA support, index/layout restrictions, accuracy contract, source
reference and consumer case. It is created before implementation claims.

| Consumer | Required mathematical machinery | Science retained by its owner |
| --- | --- | --- |
| OmniFluid | Real vector fields and scalar attributes, masks, graph/pair reductions, spatial data, RNG, retained updates and observation. | Force laws, boundary/integrator/thermostat choices, update order and particle-selection meaning. |
| DSES-simulator | Bounded integer labels/counts, categorical lattices, local count-preserving replacement, weighted sampling, indexed RNG and applicable transform paths. | Source/target selection, acceptance law, sequential event order and ecological interpretation. |
| fandong | Graph structure, real edge weights, selected neighborhood reductions, integer state, retained simultaneous updates and observables. | State machine, strict threshold rules, isolate/normalization conventions and any separate exact-energy engine. |

This inventory is based on the retained
[downstream migration review](PRIMITIVE-MIGRATION-REVIEW.md),
[primitive contracts](PRIMITIVES.md) and
[frozen baseline provenance](../tests/migration/baselines/README.md).
Refresh it against current candidate source before each downstream adapter is
qualified. Availability of a tensor type does not demonstrate model support.

## Correctness and scientific comparison

Keep [frozen baseline assets](../tests/migration/baselines/manifest.json) immutable.
Start and finish relevant qualification rounds with:

```sh
python3 tests/migration/frozen.py --verify-only
```

Normal regressions build only current candidates. They do not rebuild historical
applications, regenerate expected outputs or replace a failing result with new
candidate output. Retain canonical payload hashes, source IDs, dependency locks,
compiler/profile, seeds, index mappings, arithmetic order and backend settings.

Use three complementary checks:

1. Independent small references establish mathematics, logical indexing, bounds,
   conversion and alias semantics. Include asymmetric dimensions, signed index
   origins, empty/singleton selections, complex conjugation, exceptional values
   under the selected policy and overflow paths. Test safety-relevant alias and
   lifecycle failures rather than mirroring implementation details.
2. Frozen regression checks retain exact within-precision comparisons where the
   reference path and operation order apply. The stored f32 payload is its own
   qualified reference; no historical f32 application is invented. A changed
   signature adapter must preserve the probe's mathematical meaning.
3. Backend comparisons use predeclared operation/observable accuracy criteria
   when floating execution differs. Retain exact mismatches as diagnostics.
   Specify absolute/relative or residual/invariant criteria with a justified
   scale; do not choose a tolerance after seeing a failure. Discrete state,
   prescribed update order, RNG identity, integer conservation and branch/event
   decisions retain their stronger requirements. A close final scalar alone is
   not enough to qualify a changed trajectory or threshold decision.

For ordinary finite numerical cases the finite policy and requested accumulation
remain active during qualification; do not turn checks off to obtain a faster
result. CPU/mixed/GPU tests report actual placement and hardware. A CPU fallback
or absent device is not reported as a passed GPU execution test.

## Performance qualification

Reuse the compute measurement methodology and
[retained CPU parity evidence](../crates/staged-compute/docs/CPU-PARITY.md), but
measure the mathematical facade itself. Compute parity is not inherited by new
casts, index maps, safety checks, kernels or full models.

For each numerical phase compare:

- Direct PiP/reference kernel, direct selected backend implementation and the
  complete staged-math call or retained computation.
- Definition construction, requirement resolution/preparation, initialization,
  first dispatch, warm repeated execution and observation separately. State
  whether compilation caches are ambient or controlled.
- f32 and f64, applicable integer widths, tiny/transition/large sizes, supported
  participation limits, contiguous/strided/permuted layouts, all result
  destinations, local scalar or fused work, and retained multi-operation work.
- CPU-only execution with and without CUDA compiled, mixed placement, supported
  resident GPU execution and workloads requiring repeated CPU/GPU access. Include
  packing, transfers and synchronization in the relevant end-to-end result.
- Logical live payload, planned scratch, allocation/reuse counts and process RSS
  separately. Observe each participating process rather than attributing all RSS
  to buffers or reporting logical payload as physical memory use.

Use paired controlled samples with matched compiler/profile, affinity, admission
and background load. Retain every case, including failures; report median ratios
and spread plus absolute latency for tiny cases. The previous compute report's
misses remain visible rather than becoming a math success claim.

The accepted gate is roughly comparable cost for equivalent representative
supported work, with native CPU fast paths when preparation selects them.
Further optimization is follow-up work rather than a requirement to find the
fastest implementation before moving to physics. There is no claim of parity for
every possible input. Before Stage 3, specify the case ledger and an acceptable
absolute/relative regression budget from measurement resolution and workload
needs; material representative slowdowns require investigation, an implementation
fix or an explicitly reviewed tradeoff. Known localized overhead remains visible
without imposing universal tiny-operation parity. Do not silently declare a new
percentage threshold after observing results. If correctness requires a
measurable check, show that cost and the conditions under which a proof removes it.

## Test commands and approval boundaries

Phase 0 adds the actual consumer package names and commands. The intended checks
include no-default-feature scalar consumption, feature/dependency inspection,
compile-pass/compile-fail API cases, crate correctness tests, CPU integration,
CUDA capability/real-device cases and Workflow integration. Avoid a new test
framework dependency if rustdoc and ordinary Cargo tests establish the contract.

Stage 1 basic correctness runs within authorized implementation. Stage 2
integration and Stage 3 performance require their existing explicit approval;
the proposed scope is the bounded checks and measurements in this plan for each
phase. Previous compute approvals do not by themselves claim approval for every
future math workload. Stage 4 stress/endurance, publishing, main-branch cutover,
new major dependencies and scientific-model changes are outside this plan's
execution authority. Request only the approvals actually needed for a concrete
scope, not separate approval for each routine signature.

This document and API drafting do not run those integration or benchmark suites.
Do not create pass counts for planned tests or label the sketches implemented.

## Evidence, cleanup and completion

Each phase records source/lock fingerprints, commands, backend/compiler/hardware
configuration, passes/failures/skips, binding and capability coverage, numerical
comparison and measured costs. Preserve expected results and compact evidence.
Clean disposable candidate checkouts, duplicated targets and reproduced large
outputs periodically and after successful archival; keep failures needed for
diagnosis until resolved. Do not delete stored baselines or unrelated user files.

Use one shared build target where appropriate instead of creating one expensive
CubeCL build tree per example or downstream. Check available space before builds
and benchmarks. Record actual reclaimed bytes separately from logical estimates.

A phase report states what remains unsupported. Overall completion requires the
declared math coverage, independent-layer/dependency checks, relevant numerical
and performance qualification, all three downstream compatibility reports and
reviewable before/after code. No release, universal GPU coverage or full physics
migration is implied by finishing an earlier phase.
