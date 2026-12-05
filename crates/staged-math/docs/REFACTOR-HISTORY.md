# Historical record

This page preserves earlier observations and checkpoints. Current completion and
limits are in [readiness](READINESS.md) and [performance](PERFORMANCE.md).

# Refactor and qualification execution record

The user authorized this procedure after completing the API review:

1. Refactor to the accepted contracts in [API-REVIEW.md](API-REVIEW.md).
2. Perform three ergonomics rounds using actual downstream code.
3. Perform three performance rounds in CPU mode and three in mixed mode.

Current status: phases 1 and 2 are complete. Phase 3 has completed CPU and mixed
rounds 1 and 2; round 3 optimization and qualification are active. CPU misses fell
from 157/972 to 43/972; mixed misses fell from 94/980 to 46/980. Original budgets
and failed samples remain preserved. Final performance acceptance is open.
The review-document checkpoint is commit `9237a46` on
`codex/scalar-preparation-test`; the user explicitly authorized pushing it.
On December 3 the user additionally approved the ten implementation commits
`6ee33b8` through `c0afb09`; those are pushed, with their remote branch verified.
The user subsequently approved all repository commits and pushes within the
authorized work. Commit `42598bd` is now pushed and synchronized; routine scoped
checkpoints on the existing test branch do not require repeated push approval.
The native-sampling/observation checkpoint `9ba00ac` is also pushed. The user
accepted independent snapshot ownership for weighted distributions.

## Limits and evidence

The latest user-authorized CPU/RAM ceiling is 30%. Run one admitted build/test or
benchmark job at a time, with verified kernel-enforced limits. Retain limit and
placement records. Mixed-mode evidence must report actual CPU/GPU placement;
CPU fallback alone does not qualify GPU execution. Detect hardware capabilities
before choosing GPU cases and disclose unavailable coverage. Read-only discovery
outside the restricted sandbox confirmed an NVIDIA GeForce RTX 4090 (24,564 MiB)
with driver 580.178.04; the initial sandbox-only discovery failure was not a host
driver failure.

Reuse the frozen baseline assets and their provenance; do not regenerate the
old baseline to compare a new candidate. Preserve the existing readiness,
downstream and scientific-tool receipts as historical evidence. Remove disposable
build artifacts periodically while retaining source and measurement receipts.

## Phase 1: refactor

- [x] Optional names, mathematical indices and uniform axis selectors.
- [x] Non-generic mathematical handles with checked domain inference.
- [x] Consistent base object builders and named initializer parameters.
- [x] Uninitialized declarations, late sources and model batch initialization.
- [x] Direct update/program lifecycle with automatic dependency capture.
- [x] Canonical persistence without public byte-order choices for current deferred object roles.
- [x] Shared deferred factor/basis identity and general LinearMap naming.
- [x] Mathematical weighted sampling and clear native boundaries.
- [x] Field forwarding and shared tensor identity.
- [x] Dense/sparse linear-algebra coverage and explicit workspace requirements.
- [x] Consolidated tutorial, independent feature layers and correctness gate.

Cross-cutting constraints: no silent casts/storage changes, one fixed binding per
ready owner, homogeneous native buffers, no numerical per-element dynamic
wrappers, and contextual errors for inadmissible work. Complete the terminology
audit without committing to performance policies before measurement.

## Phase 2: three ergonomics rounds

Each round must inspect and exercise actual OmniFluid, DSES-simulator and fandong
usage, fix discovered grammar/logic problems, then rerun affected checks. Record
before/after call sites and remaining findings rather than counting three
identical inspections as three rounds.

| Round | Focus | Status |
| --- | --- | --- |
| 1 | Declaration, input loading and initialization | Passed: 28 cases |
| 2 | Core model/update code, views and reusable algorithms | Passed: 93 cases |
| 3 | End-to-end composition, persistence, errors and tutorial examples | Passed: 173 cases; frozen candidates exact |

## Phase 3: three rounds for each execution mode

Inventory every public operation and map it to measured workloads, references
and numerical checks. Include realistic small/large shapes, representative
storage/dtypes, allocation/initialization cost, retained execution and peak
memory. Use prior comparable gates where applicable; document any operation
without a meaningful matching reference. Algorithm experiments must retain
numerical validation and reproducibility provenance.

| Mode | Round 1: measure and identify | Round 2: optimize and compare | Round 3: regressions and final gate |
| --- | --- | --- | --- |
| CPU | Measured: 972 cases, 157 misses | Measured: 972 cases, 43 misses | Active |
| Mixed | Measured: 980 cases, 94 misses | Measured: 980 cases, 46 misses | Active |

Record operation coverage and the actual placement in mixed mode, including
fallback, transfers and plan/cache reuse. A broad throughput average cannot hide
a materially inefficient individual operation. Do not claim universal parity or
mark this phase complete on compile-only checks or unmeasured cases.

## Phase 1 milestones

- Phase 1 final gate covers all 69 external consumer suites plus the library:
  **400 passing tests**. The complete consumer coverage proof is
  `qualification/refactor-foundation/20261204T034251328929Z/combined-report.json`.
  It retains the earlier failure: a stale sparse test still asserted the retired
  Unsupported/dense-copy contract. The continuation checks explicit workspace,
  unchanged solution values and source storage. No numerical fixture changed.
  The public gate `qualification/refactor-final/20261204T034612232793Z/report.json`
  passed all tutorial examples, scalar-only docs, strict all-feature CUDA-enabled
  consumer/example compilation, public rustdoc and the generated API audit.
  Stale domain imports in three benchmark examples and the CUDA-only test were
  removed; the original strict-check failures are retained. Runtime sources
  stayed unchanged through qualification. Frozen references remain immutable.

  The GPU partition probe verified 38/128 multiprocessors and a 6 GiB memory
  limit through a private NVIDIA MPS controller, with successful shutdown.
  Its receipt is `qualification/gpu-resource-control/20261204T033646Z/report.json`.
  This is resource-control evidence, not a GPU kernel or performance pass.
  The optional faer proposal is still unapproved and has not been added; the
  completed contract uses explicit, reported, admitted dense workspace with the
  already approved provider and native sparse/compact triangular substitution.


- Sparse/mixed linear algebra now retains canonical source storage and supports
  explicit one-use dense workspace through the same solve/factor methods.
  Preparation reports checked reservations; missing permission is a contextual
  Workspace error before filling. Sparse destinations, basis validation and
  canonical operator reload preserve their contracts. The dense provider keeps
  full-pivot LU and column-pivot QR semantics; no new dependency was added.
  Sparse triangular substitution remains native. A focused gate passed 65 tests
  plus independent features, strict linting, boundaries and unchanged frozen
  references: `qualification/refactor-foundation/20261204T033435582883Z/report.json`.
  The first strict feature gate caught unused sparse-only helpers and is retained;
  their cfg now matches their algorithm consumers. Final broad coverage and
  public documentation checks are still running before phase completion.


- `WeightedDistribution` now implements the accepted non-generic snapshot
  contract. Preparation proves an independent fixed summary capacity; weights
  retain their own native representation. Deferred draws share one immutable
  cache per run and return `SampledIndex`, including categorical/signed labels.
  Its private ordinal uses the smallest adequate unsigned representation.
  Ready owners support checked replacement, transfer, exclusion, independent
  copies/casts, consuming failure recovery and supplied destinations without
  silent casts. A source-vector write does not update a captured distribution.
  One typed Fenwick implementation serves both the facade and native helper;
  ordinary numerical buffers gain no new field or per-element dynamic wrapper.

  Canonical distribution records save authoritative current weights and lifetime
  requirements, then rebuild the cache. Realized selections have their own
  canonical role preserving the mathematical item set and validating the saved
  selection before initialization. No backend cache, RNG state or user-visible
  ordinal dtype is serialized. Retained checkpoints preserve captured weights
  after the source vector changes. The tutorial documents the full facade,
  destination/cast grammar, optional labels, CPU placement and dense internal
  cache cost even for sparse source vectors.

  The [final CPU gate](qualification/refactor-foundation/20261204T020926355461Z/report.json)
  passed 121 tests across 28 serial commands, including twelve new facade
  regressions, all Integer widths, wide totals, exact native draw comparisons,
  canonical I/O, source-write/checkpoint isolation and complete failure
  preservation. Strict consumer linting, independent feature layers, boundaries
  and unchanged frozen references passed. The preceding
  [core checkpoint](qualification/refactor-foundation/20261204T015517817096Z/report.json)
  passed 120 tests before the final structural-selection persistence adapter.
  Its [follow-up](qualification/handle-follow-up/20261204T015838568200Z/report.json)
  passed 177 documentation executions, five scalar-only model cases and the
  existing Workflow case in both precisions, plus strict linting and CUDA
  compilation. The [final documentation gate](qualification/weighted-distribution/20261204T021245254614Z/combined-report.json)
  passed 86 mathematical documentation cases, CUDA compilation, algorithms plus
  Serde without CPU dependencies, structures plus Serde without CPU dependencies,
  strict all-feature rustdoc and the API inventory (218 exports, 4,525 own
  signatures). The original final diff check caught a trailing blank line;
  its passing whitespace-only continuation and original failure are both retained.
  Qualified runtime/tutorial hashes remained unchanged. Completed resource
  records verify the 30% CPU/RAM ceiling. Cleanup removed four additional debug
  test executables (1.40 GiB), preserving source, baselines, libraries and release
  artifacts. No GPU kernel, ergonomics round or performance round ran.

  Dense/sparse linear algebra and final readiness remain pending. The optional
  [faer backend proposal](../../../docs/STAGED-MATH-SPARSE-BACKEND.md) awaits a
  separate major-dependency approval; no faer dependency, lockfile update or
  provider implementation has been added. Phase 1 remains active.

- Exact native weighted draws now share one bounded-Integer generator with
  indexed random selection. All twelve native Integer widths are covered;
  totals through `u128::MAX` avoid floating normalization and pointer-width
  narrowing. Bounds through `u64::MAX` retain the existing PiP draw mapping.
  Exclusion leaves the Fenwick cache unchanged, and failures preserve weights.
  [Exact sampling](EXACT-SAMPLING.md) documents coordinates, native ordinals,
  rejection arithmetic and the finite-generator qualification.

  The private mathematical observation contract now accepts definition context,
  allowing structural results to return categorical or signed mathematical
  indices. Numeric objects retain static adapters and the single-update function
  pointer; ordinary buffers gain no field or context closure. Private proofs
  exercise both joint collections and retained updates without publishing a
  partial deferred sampling facade.

  The [CPU checkpoint](qualification/refactor-foundation/20261203T202454860789Z/report.json)
  passed 109 tests across 27 serial commands, including exact old-PiP sequence
  comparisons, all Integer widths, wide mass, failure preservation, canonical
  I/O and retained owners. The [follow-up](qualification/handle-follow-up/20261203T202709712584Z/report.json)
  passed 174 documentation executions, five scalar-only model cases and the
  existing Workflow case in both precisions, plus strict linting, independent
  features, CUDA compilation and frozen-reference verification. The
  [public documentation gate](qualification/exact-sampling/20261203T203025283262Z/report.json)
  passed formatting, structures plus Serde without CPU dependencies, strict
  all-feature rustdoc and the API inventory (210 exports, 4,449 own signatures).
  Completed resource records verify the 30% CPU/RAM ceiling; frozen assets and
  runtime/tutorial hashes remained unchanged during their checks. Cleanup
  removed two completed debug test executables (0.50 GiB), preserving sources,
  frozen references, dependency libraries and release artifacts.

  At that checkpoint, distribution ownership was still open. The snapshot
  decision and facade/persistence implementation are recorded above. Dense/sparse
  working-storage coverage and final readiness consolidation remain pending.
  No GPU kernel, ergonomics
  round or performance round ran, and phase 1 remains active.

- NeighborGraph and SpatialIndex now have the shared canonical deferred I/O
  methods. Graph snapshots preserve mathematical node labels, supplied edge
  orientation/order and exact weights, storage and Integer bounds. Spatial
  snapshots capture positions, lower/upper bounds and cell width in one coherent
  observation, preserving distinct optional local names and mixed storage.
  Adjacency and cell membership are rebuilt under admission; no backend cache or
  executable is saved. Once-only explicit/exact conversion remains deferred.
  Topology/role errors fail before filling, while invalid numerical geometry,
  weights and inexact conversion fail on initialization with partial-owner cleanup.
  Graph construction imposes Numeric and spatial construction Real domains before
  callbacks. The accepted `on_nodes(...).with_edges(...).with_initializer(...)`
  graph grammar is implemented, with `declare`, `prepare_from` and one-call
  `initialize_from` for sources supplied later. Independent launches have
  independent cache owners and may choose different supported precisions.

  The [current CPU checkpoint](qualification/refactor-foundation/20261203T165930082331Z/report.json)
  passed 91 tests across 24 serial commands, including ten new structural
  regressions, retained owners, model batches, shared factors and checkpoints.
  Scalar-only and other independent feature checks, strict consumer linting,
  boundaries and frozen-reference verification passed. The collection root is
  now a thin organizational module; retained compiler access to private identity
  tokens stays confined to preparation. The
  [first layout check](qualification/refactor-foundation/20261203T165730732245Z/report.json)
  caught an access restriction made too narrow by this move; it was corrected
  without changing numerical behavior or expectations. Earlier intermediate
  structural gates passed [54](qualification/refactor-foundation/20261203T164536338259Z/report.json)
  and [56](qualification/refactor-foundation/20261203T165327818924Z/report.json)
  tests; they do not constitute additional ergonomics/performance rounds.

  The [final documentation gate](qualification/structure-io/20261203T170240070312Z/report.json)
  passed 82 mathematical documentation cases, strict CUDA compilation,
  structures plus Serde without CPU dependencies, formatting and the public API
  audit (209 exports, 4,440 own signatures). The preceding
  [follow-up](qualification/handle-follow-up/20261203T164702483451Z/report.json)
  passed 173 documentation executions, five scalar-only model cases and the
  existing Workflow case before the final graph-builder/module-layout increment.
  Runtime/tutorial hashes and completed limit records are retained; CPU/RAM
  remained within 30%. No frozen baseline producer, GPU kernel or benchmark ran.
  Weighted distributions, dense/sparse linear algebra and final tutorial/readiness
  consolidation remain pending. No phase or review/performance round is closed.

- Canonical standalone factorization I/O preserves original coefficients,
  algorithm and iteration limit, then rebuilds admitted factors at initialization.
  All seven algorithms and four supported field representations are covered;
  explicit/exact conversion, algorithm mismatch, malformed limits and deferred
  invalid numbers have regression checks. General eigenfactor dependencies now
  require Complex before numerical filling. The [affected-suite receipt](qualification/refactor-foundation/20261203T115835131879Z/report.json)
  passed 68 tests across 24 commands without repeating frozen baseline producers.

- Scalar, Tensor, Vector, Matrix and Field now expose optional `prepare_from`
  beside one-call `initialize_from`, using the existing compiler and owners.
  Field storage forwards to Tensor and reports its fixed choice. Field topology
  and value arguments compare ordered index sets, independently of optional
  local names; periodicity, dtype and failure-preservation checks remain.
  A canonical late source also retains the receiving declaration's local names.
  The [source-verified complete CPU gate](qualification/refactor-foundation/20261203T122211174621Z/combined-report.json)
  passed 365 tests across 80 distinct commands. Its
  [preceding run](qualification/refactor-foundation/20261203T121505284263Z/report.json)
  stopped at an obsolete assertion requiring rejection of renamed Field axes.
  Only that test changed between runs: same-index renaming now succeeds, and
  changed indices still fail without modifying the destination. The original
  numerical checks remain, with a zero-result check for the newly allowed
  assignment. Runtime hashes and frozen assets remained unchanged across the
  continuation. No baseline producer was rerun. The
  [follow-up](qualification/handle-follow-up/20261203T122630745013Z/report.json)
  passed 170 documentation executions, five scalar-only model cases and one
  Workflow integration case, plus strict linting, independent features and CUDA
  compilation. Public documentation/inventory passed (208 exports, 4,424 own
  signatures). Completed resource records verify the 30% ceiling. No GPU kernel,
  ergonomics round or performance round ran; remaining persistence adapters,
  weighted distributions and dense/sparse working-storage contracts are pending.

- Deferred factorization now has one private graph identity shared by solves and
  factor extraction. Initializing independent runs creates independent admitted
  factors. Retained runs keep immutable operator snapshots; changing the model's
  matrix does not silently refactor. Basis coordinates, rank checks and linear
  combinations share the same generating-vector snapshot. Checkpoints preserve
  the original factor operator and rebuild it without calling initializers.
  All decomposition component names now support deferred borrowed, consuming
  and supplied destinations with the existing codomain contract. The
  [CPU gate](qualification/refactor-foundation/20261203T113816405944Z/report.json)
  passed 357 tests across 79 serial commands, including eight shared-factor
  regressions. The [follow-up](qualification/handle-follow-up/20261203T114228407094Z/report.json)
  passed 170 documentation executions, four scalar-only model cases and one
  Workflow case, plus strict linting, independent features, CUDA compilation and
  frozen references. This gate removed 65 completed debug executables (32.7 GiB)
  and pruned test incrementals while retaining sources and baseline evidence.
  Strict public documentation and its inventory passed (208 exports, 4,413 own
  signatures). Ordinary scalar buffers gain no cache or mutation-tracking field. No GPU
  kernel or performance round ran. Dense/sparse working-storage coverage remains
  a separate required item.

- Stable whole-model input schemas now bind canonical batches by model revision
  and semantic field keys. Model authors register Scalar, Tensor, Vector, Matrix
  and Field declarations once; callers load the complete batch with one
  `model.initialize_from(prepare_model_inputs_from(source)?, context)` call.
  Raw batches remain reusable across independent runs, with an optional explicit
  conversion for each named input. Optional display names do not affect binding;
  ordered indices, roles and Field boundary conditions remain checked. Expression
  initializers create independent values while preserving the declaration's
  requested axes. The [CPU gate](qualification/refactor-foundation/20261203T111423933491Z/report.json)
  passed 349 tests across 78 serial commands. The
  [follow-up](qualification/handle-follow-up/20261203T111845754057Z/report.json)
  passed 170 documentation executions, four scalar-only model cases and one
  Workflow integration case, plus strict linting, independent layers, CUDA
  compilation and unchanged frozen references. Strict public documentation and
  the API inventory passed (208 exports, 4,361 own signatures). Completed resource
  records verify the 30% ceiling. No GPU execution or performance round ran.
  The permanent qualification runner now hashes and removes completed debug test
  executables, keeping sources, dependency libraries, release outputs and evidence.

- Deferred canonical file/stream I/O now retains endpoints without reads or
  writes until execution. Scalar/container definitions can consume prepared
  reads through `initialize_from`; loaded values keep their saved dtype unless
  one explicit conversion is requested. Field topology, coordinate-map spaces,
  basis generating vectors, structural descriptors and retained checkpoints have
  role-specific adapters. Basis rank is revalidated at initialization. Known
  nonfield basis/factorization requests now error during preparation before
  source callbacks. The existing pinned Serde JSON implementation handles only
  metadata; numerical payloads stay binary. It remains optional and adds no pool.
  The source-verified [CPU gate](qualification/refactor-foundation/20261203T103652745994Z/report.json)
  passed 342 tests across 77 commands. Its
  [interrupted predecessor](qualification/refactor-foundation/20261203T102357960606Z/report.json)
  stopped during symbol cleanup after 312 passing tests because accumulated debug
  executables exhausted disk space. Removing 208 disposable debug executables
  reclaimed 27.2 GiB; sources, frozen assets, dependency libraries and release
  outputs remained. The continuation verified identical source hashes and
  finished the remaining checks. The runner now removes completed debug test
  executables and incrementals instead of accumulating stripped copies.
  The [follow-up](qualification/handle-follow-up/20261203T104506041893Z/report.json)
  passed 170 documentation executions, four scalar-only model cases, one
  Workflow integration case, strict linting, CUDA compilation, boundaries and
  frozen references. No GPU kernel or performance round ran. Stable whole-model
  input schemas/files and the remaining phase-1 contracts are still pending.

- Canonical numerical envelopes now have one version across Dense, Sparse and
  compact storage. Byte order is internal throughout scalar/container
  observations, ready owners and retained checkpoints; no public byte-order
  selector remains. Source dtype, pointer width, indices, support and lifetime
  bounds remain recorded, with exact native bits and deferred decoding. Older
  experimental versions and byte-order override fields are rejected before
  numerical filling. The [CPU checkpoint](qualification/refactor-foundation/20261203T090957237795Z/report.json)
  passed 329 tests across 76 commands; the
  [follow-up](qualification/handle-follow-up/20261203T091515946933Z/report.json)
  passed 167 documentation executions, four scalar-only model cases, one
  Workflow case, strict linting, CUDA compilation, boundaries and frozen-asset
  checks. No numerical baseline was regenerated. The earlier failed lint
  attempt is preserved with its migration-helper correction; no numerical
  expectation was relaxed. Deferred file/stream operations, structural input
  schemas and whole-model files remain pending, so this does not close the full
  persistence item. See [the encoding contract](CANONICAL-ENCODING.md).

- Full Complex Fourier transforms now use the same Tensor/Vector/Matrix result
  grammar as the existing Real half-spectrum transforms. Real forward transforms
  also support the full conjugate-symmetric spectrum. Both native precisions,
  all normalizations, Dense/Sparse operands and compatible destinations, batched
  arguments, retained/in-place/consuming effects and failure recovery are covered.
  Short ambiguous inverse shapes prefer Complex only after hard domain constraints;
  explicit Real inverses still validate Hermitian endpoints. Empty Cartesian
  batches skip unused strides, plans and numerical workspace.
  The [CPU checkpoint](qualification/refactor-foundation/20261203T084732881010Z/report.json)
  passed 327 tests across 75 commands with unchanged frozen references. The
  [follow-up](qualification/handle-follow-up/20261203T085300379041Z/report.json)
  passed 167 documentation executions, four scalar-only model cases and one
  Workflow integration case, plus strict linting and CUDA compilation. A final
  [private-module check](qualification/full-fourier/20261203T085705083406Z/report.json)
  passed 21 focused regressions, all-feature linting, public documentation,
  boundaries and frozen references after separating the descriptor and native
  kernels behind a 39-line module root. Completed resource records are retained.
  This completes the Fourier coverage increment, not phase 1 or any performance
  round. No GPU kernel ran in these checks.

- The in-memory model batch contract now supports a single
  `model.initialize_from(inputs, context)` call. Model authors associate their
  complete source structure once through `MathematicalModel`; `Initializers`
  remains an advanced adapter. Seven focused tests passed for independent runs
  and dtypes, one-time read-only input filling, missing/conflicting/duplicate
  sources, cycles, cleanup on late failure, rank aliases and Field forwarding.
  Stable schemas and canonical whole-batch files remain pending; this milestone
  does not close the complete batch-initialization item.
  The [CPU receipt](qualification/refactor-foundation/20261203T073840131947Z/report.json)
  passed 317 tests across 74 commands. The
  [follow-up](qualification/handle-follow-up/20261203T074448130511Z/report.json)
  passed 164 documentation executions across three feature configurations,
  four scalar-only model cases, one Workflow integration case, strict linting,
  frozen-asset checks and layer boundaries. CUDA-enabled library/tests compile
  with strict linting; no GPU kernel ran in these checks.

- The [handle follow-up](qualification/handle-follow-up/20261203T072049936047Z/report.json)
  passed 33 native-only, 51 scalar/CPU and 78 full-math documentation tests,
  independent default/deferred checks, full consumer and Workflow linting, and
  the exact Workflow integration case. Preparation-time domain diagnostics
  replace obsolete compile-time examples; ownership/view proofs remain compile
  failures. The common math error now accepts compute environment failures, so
  helpers returning the math `Result` can use `?` consistently. Baseline assets
  and layer boundaries remained unchanged.

- Non-generic public handles passed 310 tests across 73 serial CPU commands,
  including all independent feature layers, strict consumer linting, and both
  frozen-baseline checks. The [receipt](qualification/refactor-foundation/20261203T071505642794Z/report.json)
  records unchanged source during the run and completed 30% resource accounting.
  Supplied magnitudes preserve Integer semantics or an explicit Real destination,
  including direct Integer-to-f64 results without an f32 intermediate. One
  declaration can initialize independent Integer, Real, Complex and Boolean runs.
  Documentation examples are being updated separately. This is an intermediate
  CPU checkpoint; no whole phase or ergonomics/performance round is complete.

- Optional axis names and one-based selectors: the focused argument-selection
  suite passed all five tests (unnamed views/writes, matrix algebra/permutation,
  invalid selectors and alias duplication, Fourier bins, unnamed persistence).
  This is a focused checkpoint, not completion of phase 1 or an ergonomics round.
- Resource wrapper verified 9 CPU equivalents and 8 GiB RAM under the 30% ceiling.
  Existing consumer migration and wider correctness checks are in progress.
- The shared graph now retains domain facts independently of frontend generic
  descriptors. Nine focused inference/ownership tests passed, including native
  integer execution, domain conflicts before decoding, fixed-dtype lookup, and
  distinct mutable declarations initialized from one shared immutable source.
  The public non-generic handle migration remains pending.
- Direct scalar/tensor/ranked updates and heterogeneous ordered/simultaneous
  tuples use the retained engine without manual collection construction. The
  focused direct-update, retained, checkpoint and scientific-tool run passed
  all 30 tests. View and permutation updates capture their actual owners.
- Direct field arithmetic forwards to Tensor after checking full lattice
  arguments and periodicity. Five focused field-operation tests passed;
  coordinate and field regression suites passed as well.
- Broadcasting now requires explicit target argument selectors and never uses
  names for implicit alignment. The seven argument-selection tests, seven
  algebra tests and four destination tests passed. Matrix/view scaling accepts
  positional selectors throughout.
- Seeded and indexed random recipes now use named parameters. Existing indexed
  replay/scientific-tool checks passed; the wider run includes the stateful
  comparison tests with their required `performance` feature and new missing-
  parameter tests. No random algorithm or stream-coordinate rule changed.
- Intermediate consumer clippy, layer-boundary and frozen-baseline verification
  passed. Independent-layer checks found two feature-gating warnings, now fixed;
  the corrected serial checkpoint passed 299 tests across 72 commands. Its
  [receipt](qualification/refactor-foundation/20261203T053317145397Z/report.json)
  records unchanged source during the run, unchanged baseline manifest and full
  completed resource accounting. No full-phase completion is claimed.
- Disposable debug symbols and test incrementals were cleaned with loaded-code,
  loaded-data and test-discovery verification, reclaiming 5.42 GiB. Baseline
  assets and historical qualification records were preserved.
- After that snapshot, the Workflow adapter adopted direct plan preparation and
  the current Axis builder. Its `math-workflow` clippy check passed, followed by
  the exact `mathematical_definitions_run_in_workflow_with_fixed_precision_and_no_host_state_mirror`
  integration test (one passed; 78.08 seconds). This is additional integration
  evidence, not an ergonomics or performance round.
- Package-scoped `cargo clean -p staged-math --profile dev` removed 7.4 GiB of
  disposable development artifacts. Release outputs, upstream dependency caches,
  qualification sources and frozen references were retained.
- The next binding increment separates domain equality from dtype equality for
  explicit canonical inclusions. It preserves existing field precision and
  rejects Complex projection or Boolean coercion. Shared primitive result and
  operand contracts now validate both graphs and ready operations before typed
  lowering, including empty objects. Seventeen library tests passed, including
  six new inclusion/admissibility/polymorphic-binding cases. The broader serial
  [checkpoint](qualification/refactor-foundation/20261203T062552149953Z/report.json)
  passed 305 tests across 72 commands, including independent layers, consumer
  clippy and unchanged frozen assets. The distribution-level test was moved to
  its owning algorithm module after the boundary check caught an upward test
  reference; no boundary rule was relaxed.
- Bernoulli binding now derives its domain from graph facts rather than a stored
  frontend type name. Real/Complex outcomes retain probability component-width
  constraints, while Integer/Boolean outcomes remain independent. Integer bounds
  are derived only for resolved Integer nodes; explicit lifetime requirements can
  constrain an otherwise polymorphic definition. Literal descriptors no longer
  expose an unnecessary domain type parameter.

### Round-one performance inventory and round-two correction

CPU round one: `qualification/performance-rounds/cpu/round-1/20261204T045808804974Z/report.json`.
Mixed round one: `qualification/performance-rounds/mixed/round-1/20261204T052927309780Z/report.json`.
Each retains raw samples, source archives, every miss, finalized resource limits,
and unchanged frozen references. Public mixed and private device correctness
passed 46 tests under verified 38/128 SM and 6GiB MPS limits:
`qualification/gpu-foundation/20261204T051757119033Z/report.json`.

The round-two batch includes native dense views, fused transposes, ordered sparse
cursors/products, direct floor division, proved real arithmetic, guarded norms,
last-use private owner recycling and fallible canonical-zero allocation. The
focused correctness/feature/lint gate passed 99 tests:
`qualification/refactor-foundation/20261204T055436175473Z/report.json`.
The earlier normalization rounding failure remains archived; its expected result
was retained and division now changes to multiplication only with an exact proof.
No round-two timing, final performance acceptance or phase-three completion is
claimed by this correctness checkpoint.
