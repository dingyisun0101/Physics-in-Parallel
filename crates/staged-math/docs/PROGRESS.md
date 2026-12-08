# Implementation progress

Work stays on the authorized test branch. The [readiness record](READINESS.md)
separates the current finite consumer contract and its required aggregate gates
from historical checkpoints. No publication or physics migration is implied.

<a id="active-completion-round"></a>

## Current completion

The [connected review](CONNECTED-REVIEW.md) is fully implemented, including the
feature-aware prelude, State lifecycle names, universal declarations, intrinsic
Real norms, bilinear-pairing terminology and consistent materialized persistence.
Canonical loading retains its saved representation without a repeated annotation.
The [completed qualification](qualification/connected-review/20261208T202406642292Z/README.md)
records 495 unique CPU library/consumer tests, all twelve connected examples,
independent feature and documentation gates, the f32/f64 Workflow fixture and
36 exact frozen downstream comparisons. Current inventory is 212 exported items,
2,640 own signatures and 113 operation families; all 1,835 earlier typed
completion cases remain. Real-device execution and performance were not rerun.

At `114c9b4`, the approved CUDA expansion, prior refactor, three downstream ergonomics rounds and three performance
rounds in each of CPU and mixed modes are complete. The final finite corpus has
zero budget misses (1,122 CPU / 1,130 mixed). Complete CPU correctness passes
426 tests, actual-device qualification passes 73 tests, and all 36 frozen
downstream comparisons are exact. See [readiness](READINESS.md),
[execution](REFACTOR-EXECUTION.md), [performance](PERFORMANCE.md) and
[downstream changes](DOWNSTREAM-CHANGES.md) for current evidence and limits.
All entries below are historical checkpoints.

## Historical qualification before the API refactor

The [aggregate readiness report](qualification/readiness/20261202T092949442454Z/report.json)
passed all required gates for the runtime sources at that checkpoint:

- [435 test/documentation cases across 93 commands](qualification/algebra/20261202T084624020724Z/report.json), including independent features/layers, strict Clippy, Workflow, CUDA compilation and CPU execution with CUDA enabled. Feature counts overlap; no GPU device work ran.
- [24 matched scientific-tool profiles, 432 samples](qualification/scientific-tools/20261202T085731270358Z/report.json), all passing their unchanged predeclared budgets.
- [Full downstream suites](qualification/downstream-suites/20261202T090758454853Z/report.json): 175 cases passed across OmniFluid, DSES and fandong, with strict linting; two pre-existing extended/campaign checks remain intentionally ignored.
- [36 exact frozen comparisons](qualification/downstream/20261202T092237193409Z/report.json): both precisions and workers 1/4, complete trajectories, replay and large final state. All 19 stored assets are unchanged; no historical producer was rebuilt.

The public tutorial covers 187 exports and 3,944 own signatures. The finite legacy
map accounts for 195 declarations/aliases (119 mapped, 76 explicit semantic
dispositions), with no pending/partial row. Fields remain independent of dense
linear algebra. New scientific families include generic categorical/weighted
tools, indexed/stateful initialization, graph/spatial caches, coordinates/bases,
real Fourier transforms and topology-bearing fields.

The 20% scopes enforced six CPU equivalents and 6 GiB RAM. Full qualification
peaked at 5.25 GiB with soft reclaim and no hard-limit/OOM events. Matched
scientific measurement peaked at 2.91 GiB, full downstream suites at 2.87 GiB.
Qualification cleanup stripped 25.17 GiB of completed harness metadata and removed
10.40 GiB of test incremental files, preserving loaded code/data and discovery.
Earlier development cleanup reclaimed another 6.23 GiB. Gross reclamation is not
net free-space growth because builds recreate disposable artifacts.

[READINESS.md](READINESS.md) states the consumer contract and explicit limits;
[DOWNSTREAM-CHANGES.md](DOWNSTREAM-CHANGES.md) presents actual code for review.
Historical four-worker timing uses a different physical-core layout and remains
diagnostic. New GPU algebra, sparse factorization, physical laws and publishing
are not implied. Physics can now build against this declared CPU mathematical
contract. All development failures and raw samples remain archived.

## Earlier compact-reduction checkpoint

The compact-reduction checkpoint passes [344 test/documentation cases across
70 commands](qualification/algebra/20261202T041213399872Z/report.json), including
both Workflow precisions, independent layers/features, strict Clippy, 134 public
exports/3,584 own signatures and all 19 frozen assets unchanged. Feature runs
overlap. Sources stayed unchanged during qualification. Full nonreflected compact
sums and equal-support pairings use ordered canonical slices; mixed pairings visit
the smaller compact support. Diagonal axis sums take O(n), with no dense matrix
expansion. All 16 numeric representations, reflected/rectangular/empty forms,
selected views, signed-zero/cancellation bits, minimal diagonal integer bounds,
first-failure coordinates and unchanged destinations have focused checks.

The [source-stable performance repeat](qualification/compact-reductions/20261202T041920620557Z/report.json)
retains 12 profiles and 432 samples. Every predeclared ordered Vec/PiP budget
passes. Million-entry f32/f64 sums and pairings are within 0.4% of PiP medians;
tiny complete calls take 0.32–0.38 µs. Nalgebra's differently ordered large dot
remains 2.5–4.0× faster. The original [failed sum measurement](qualification/structured/20261202T040300001118Z/report.json)
is retained: sums were about 37% slower. Separating the native slice fold from
checked replay removes the observed accumulator stack spills without reassociation.
Both runs and their code-generation evidence remain archived; no budgets changed.

The verified 20% scope enforced six CPU equivalents and 6 GiB RAM. Integrated
qualification peaked at 5.25 GiB with soft reclaim and no hard-limit/OOM events;
the performance repeat peaked at 2.59 GiB. Cleanup stripped 17.92 GB of debug
metadata and removed 4.14 GB of completed test incremental data, preserving
allocated code/data and test discovery. No GPU device work ran. Broader operation,
layout and destination coverage, scientific primitives, and actual scientific
downstream candidate qualification still gate the move to physics.

### Earlier qualified checkpoints

The selected-axis integer-sum follow-up passes [328 test/documentation cases
across 67 commands](qualification/algebra/20261202T020417222617Z/report.json),
including both Workflow precisions, independent features/layers, strict Clippy,
the public documentation audit and all 19 frozen assets. Sources stayed unchanged
during qualification. Shape-only proofs now cover every partial sum before
binding: three entries bounded at 100 select u16, while two fit u8. Diagonal
rows/columns use their at-most-one-contribution proof. Ready objects retain their
width and require an explicit conversion when necessary. Signed sums, order-zero
objects and empty shapes with otherwise overflowing dimension products pass.
Reduction descriptors keep their fields private; numerical loops are unchanged.

The 20% scope enforced six CPU equivalents and 6 GiB RAM, peaked at 5.25 GiB,
and recorded soft reclaim without hard-limit/OOM events. The run removed another
17.15 GB of debug metadata and 3.93 GB of completed test incremental files, with
allocated code/data and test discovery verified unchanged. The original failing
integer-sum regression is retained. At that checkpoint compact sums/pairings still traversed logical
entries. Their fast paths are qualified above; broader operation/layout coverage,
scientific primitives and downstream candidate qualification remain unfinished.
No GPU device work was launched.

The current ownership checkpoint adds raw canonical-owner checkpoints, independent
restoration with fixed axes/precision/storage/bounds, alias reconstruction and a
restored transition count. Original initializers are pruned from restoration.
The application supplies the program revision and owns persistence/provenance;
executable closures and external mutable callback state are not serialized.
Five focused checkpoint cases pass, including hidden owners, corruption, failed
state recovery, native pointer-width identity and Serde validation. The real
Workflow engine adapter passes f32 and f64 through the mathematical API without
an authoritative host mirror. An earlier cached executable crashed before main
in LLVM initialization; its trace is retained, and a rebuilt executable passes.
The precise cause of that artifact failure is not established.

Full diagonal/triangular canonical casts and zero-preserving unary operations
avoid logical background traversal; selected aliases preserve structural zeros
and explicitly stored signed zeros. Storage-aware integer proofs keep diagonal
matrix products/actions with `0..=7` operands in u8 (`0..=49` results), including
empty products, ready values and a diagonal right operand. A complete tensor
contraction still requires its multi-term bound. Six structured-algebra consumer
cases pass. Compact mutation and encoded metadata are confined to their owning
private modules, with thin roots and read-only access elsewhere.

The [longer structured measurement](qualification/structured/20261201T233913723764Z/report.json)
retains 12 profiles and 378 samples. All million-entry f32/f64 diagonal products
and actions pass their predeclared reference budgets; staged/Vec medians are
1.022–1.069. Four 4,096-entry Vec comparisons miss the strict budget by 64–373 ns;
the corresponding PiP/nalgebra comparisons pass. Every failure and exact source
archive is retained. Later integer-proof and structural-zero changes require
their own qualification; these measurements do not qualify all current algebra.
The [integrated CPU qualification](qualification/algebra/20261202T014459572040Z/report.json)
passes 325 test/documentation cases across 67 commands, including both Workflow
precisions, strict Clippy, 134 public exports/3,584 own signatures, independent
layers/features and all 19 frozen assets. Feature runs overlap. Sources stayed
unchanged during the run. The new 20% scope enforced six CPU equivalents and
6 GiB RAM, peaked at 5.25 GiB, and recorded soft reclaim without hard-limit/OOM
events. Cleanup removed 17.14 GB of debug metadata and 1.43 GB of completed
test incremental files, preserving all allocated code/data sections and test
discovery. Interrupted and failed attempts remain archived as such. Scientific
primitives, broader operation/layout coverage and scientific downstream
candidates remain open. No GPU device work was launched.

The structured-initialization/persistence checkpoint passes [312 CPU/documentation cases](qualification/algebra/20261201T230815658086Z/report.json)
across 63 commands. Strict Clippy, the 132-export/3,573-signature public audit,
independent feature/layer checks and all 19 frozen assets pass. Sources stayed
unchanged during qualification. The verified scope retained eight CPU equivalents
and 8 GiB RAM; peak memory was 7.00 GiB, with no hard-limit/OOM events. The full
run reclaimed 4.06 GB of test metadata, following 3.96 GB of focused cleanup.
The earlier full run's obsolete unsupported sparse-solve assertion and its failure
remain archived; it was replaced with a direct numerical solve assertion.

All seven compact storage families now share Matrix/Tensor bindings. Canonical
initializer composition and schema-three deferred compact persistence are
implemented. Reflected writes validate exact pairs and cannot change an
unselected mirror. Complex symmetry does not conjugate; invalid antisymmetric
inverses fail before publication. Structurally bounded products avoid implicit
zeros, and compact/sparse triangular substitution reads the original operator
without a dense coefficient copy. Independent references cover all native
symmetric widths, signed/Boolean inverse failures, selected aliases, both byte
orders and a million-entry diagonal product/solve. Reflected observations
currently materialize selected mirrors. This is functional checkpoint evidence;
representative structured-algebra performance, complete operation/layout support,
scientific primitives, retained restoration/Workflow and downstream migration
remain readiness work. No GPU device work was launched.


The compact-storage checkpoint passes [301 CPU/documentation cases](qualification/algebra/20261201T221231182049Z/report.json)
across 59 commands, including 68 combined and 25 scalar-only rustdoc cases
(feature runs overlap), strict Clippy, the current public-API inventory, feature
and layer checks, finite legacy mapping and all 19 unchanged frozen assets.
[CUDA-compiled CPU-only checks](qualification/algebra/20261201T221231182049Z/supplementary-packed-cuda-cpu.json)
pass strict all-target Clippy, nine compact-storage tests and the CPU-mode guard;
[scalar CUDA compilation without Tensor](qualification/algebra/20261201T221231182049Z/scalar-cuda-independent.json)
also passes. No GPU device work was launched. The combined qualification and
measurement scope enforced 8 CPU equivalents and 8 GiB RAM, peaked at 7.00 GiB,
and recorded soft reclaim without hard-limit or OOM events. Exact records,
cleanup proofs, archives and all focused development failures are retained.

The [compact lifecycle run](qualification/packed/20261201T221509141545Z/report.json)
retains 12 profiles and 360 samples. Million-entry zero initialization is within
1.2% and nonzero-source copying within 0.7% of PiP medians; zero-only copying
remains 1.8–1.9× slower and tiny ownership overhead remains explicit. The
[dense inner-product repeat](qualification/inner-products/20261201T221719695039Z/report.json)
retains ten profiles and 300 samples, with four large profiles within 1.1% of
PiP medians. All source fingerprints stayed unchanged during these runs. These
measurements do not qualify the full structured algebra or downstream milestone.

The diagnostic checkpoint passes [282 CPU/documentation cases](qualification/algebra/20261201T204339083618Z/report.json),
strict Clippy, all-feature public signature auditing, feature/layer checks and
verification of all 19 frozen assets. The [repeated bounded inner-product run](qualification/inner-products/20261201T204554037584Z/report.json)
retains ten profiles and 300 samples; four large f32/f64 profiles remain within
0.7% of PiP medians. Tiny lifecycle overhead and faster differently ordered
nalgebra reductions remain explicit. Sources stayed unchanged in both runs.
The sequential combined scope enforced 8 CPU equivalents and 8 GiB RAM, peaked
at 7.00 GiB, and recorded soft reclaim without hard-limit/OOM events. No device
work was launched. The full math/downstream milestone remains unfinished.

The stored-entry/tutorial checkpoint passes [278 CPU/documentation cases](qualification/algebra/20261201T203356811314Z/report.json),
including 67 combined and 25 scalar-only rustdoc cases (feature runs overlap),
all consumer suites, strict Clippy, independent feature/layer checks, all-feature
public documentation/signature audit, the finite legacy map and all 19 frozen
assets. Source fingerprints stayed unchanged throughout the run. Resource limits
were verified before launch; exact peak usage and cleanup proofs are retained
with the report. Development failures are retained separately. This is current
public-API documentation and traversal qualification, not the full math or
scientific downstream completion gate.

The fused inner-product checkpoint passes [236 CPU/documentation cases](qualification/algebra/20261201T200645534175Z/report.json),
including 56 runnable documentation cases, strict Clippy, independent feature and
layer checks, the finite API-map audit and verification of all 19 frozen assets.
A supplementary CUDA-enabled strict Clippy run and CPU-only mode test pass;
this checkpoint launches no GPU work under the resource ceiling. Kernel CPU/RAM
limits were verified before each job; the full CPU gate peaked at 6.66 GiB, with
no memory-limit or OOM events. Sources stayed unchanged throughout qualification.
The [bounded inner-product comparison](PERFORMANCE-HISTORY.md#fused-cpu-inner-products)
places four large real profiles within 0.6% of PiP medians; tiny lifecycle costs
and faster nalgebra reductions remain explicit limitations. This qualifies this
operation group, not the full math milestone or downstream applications.

The full math milestone remains in progress; the current-API tutorial and
public documentation audit are implemented in this checkpoint. The
approved optional internal nalgebra 0.35.0 CPU dependency is now enabled only by
`algorithms`; default scalar use retains its independent dependency graph.
The current work adds:

- Compact diagonal, upper/lower triangular and strict triangular storage through
  the existing Matrix/Tensor API, independently of all 17 native representations.
  One canonical support/address contract validates owners, rectangular/empty forms,
  whole/selected/retained writes and explicit storage changes. Full-owner copies
  touch stored entries only. Integer lifetime checks use canonical values and one
  background witness, preserving the first failing coordinate; a million-entry
  diagonal with bounds `0..=7` binds to u8 and 1 MB. Scalar/vector results from
  matrix borrows receive storage valid for their own role without rebinding the
  source or casting its numbers. The [runnable lesson](PACKED-STORAGE.md) and
  current tutorial/index describe support rules and explicit error cases.
  Canonical initializer composition, reflected formats and compact encoding are
  implemented in the later checkpoint above. Broader algebra/layout/performance
  qualification remains pending.
  The finite 195-declaration map now has 89 mapped, 7 partial, 56 pending and
  43 semantic rows; the five structured forms remain partial rather than being
  presented as complete inherited API support.

- Report-accurate general-operation diagnostics: primitive kernels supply local
  mathematical coordinates while the graph supplies its actual object ordinal
  and precise operation. Retained transitions preserve that identity through
  subgraph selection. General builtin sums/additions and integer lifetime checks
  also retain original labels. Immediate writes no longer invent a report-local
  object zero. Error decoration occurs only on failure and preserves numerical
  categories and compute source chains until the public math error boundary;
  no per-entry checks or formatting were added to
  successful kernels. Focused collection/retained/bounds checks pass.

- A consolidated [current public-API tutorial](TUTORIAL.md) covering the standalone
  scalar layer through initialization, mathematical indexing, preparation,
  ownership, tensor/vector/matrix operations, dense linear algebra, persistence
  and retained execution. All-feature public rustdoc feeds a reviewed inventory
  of 129 exported items and 3,565 own method signatures, including generated
  source/destination overloads. The [public index](PUBLIC-API.md) links lessons
  and records every family; audit drift is a qualification failure. Standard
  trait and native num-complex interoperability are explicitly delegated.
  Numerical/backend/layout completeness remains separate from documentation.

- Representation-checked stored-entry counts, collecting records and visitors on
  Tensor/Vector/Matrix observations. Mathematical coordinates follow local
  declared order for dense, sparse, reversed and permuted layouts. Sparse point
  reads use binary search without dense expansion. All 17 types, signed-zero
  components, empty/order-zero objects, callback failure prefixes and billion-
  entry logical shapes with compressed payload have focused consumer checks.
  Visitor scratch scales with tensor order; collecting records is an explicit
  allocation. New performance qualification remains separate work.

- Fused complete bilinear and Hermitian inner products over Tensor of any order,
  with Vector sharing the same primitive. The result is Scalar, with explicit
  new/supplied/consuming/retained destinations. Native contiguous loops avoid
  numerical index decoding and product arrays; strided/sparse inputs retain
  logical-order traversal. Integer execution checks every product and partial
  sum; field execution checks the completed fold and replays checked operations
  on failure to identify its first mathematical coordinate. The
  [pairing tutorial](INNER-PRODUCTS.md) describes precision, empty and ownership
  rules; integrated qualification is recorded above.

- Representation-deferred arithmetic progression recipes for Tensor/Vector/Matrix,
  composed through the existing `InitializerRecipe` contract. The result follows
  explicit successive-addition semantics along a sole or explicitly named axis,
  without numerical coordinate grids or broadcast intermediates. All 16 numeric
  representations, dense/sparse output, bounded integer prefix propagation,
  complex late binding, empty/singleton objects and failure cleanup have focused
  consumer checks. Initialization machinery keeps its adapter in Tensor rather
  than importing that upper layer. See the [initializer tutorial](INITIALIZATION.md).
  Complete CPU and mixed-device integration is recorded below.

- Constant assignment across all 17 representations and every ownership form,
  including selected ready/deferred views. Named-axis per-vector scalar
  multiplication reads its scale grid directly; Matrix accepts a Vector of
  scales, and no broadcast array is created. Matrix entry metrics now use the
  unambiguous Frobenius names. Scalar/Tensor/Matrix/Vector real-valued metrics
  support supplied destinations and additional consuming forms. A supplied Real
  destination selects a new Integer-to-Real result width directly, including
  native and scalar-only paths; existing field widths never silently change.
  Focused integration covers every numeric scaling width, middle/reversed axes,
  retained order, sparse writes, all four field precisions and failure preservation.
  Full CPU and real-device integration is recorded below. See the
  [runnable methods guide](FILLING-AND-METRICS.md).

- Optional sparse indexed owners, independently resolved storage and dtype, explicit
  storage copies/conversions, and sparse initializers using mathematical coordinates.
  Dense numerical fills retain their own monomorphized path; sparse output streams
  indexed entries without a dense temporary. Regular/reversed/permuted aliases,
  selected ready writes and retained assignments share one admitted sparse owner.
  Signed zero remains explicit. Compressed observations encode directly in schema 2;
  numerical bytes stay raw until initialization. Dense schema 1 remains unchanged.
  Sparse full native slice access explicitly creates a host observation cache.
  Matrix/Vector now forward the complete host-callback ownership grammar. Focused
  sparse integration passes 15 tests, including all 17 widths and both byte orders;
  full feature/device qualification is recorded below. Dense factorizations require
  explicit dense operands; sparse performance and full storage parity remain work.
  See the [runnable sparse guide](SPARSE-STORAGE.md).

- Exact textual scalar sources and precision-unresolved Complex Cartesian/imaginary
  initialization. Cartesian components share width before execution and are copied
  directly, preserving both signed zeros and branch cuts. Same-domain squared
  magnitude now spans native/scalar/tensor/ranked Integer and Real operations.
  Proven integer squared/absolute-value intervals participate in first binding;
  an unbound 0–20 source and its squares therefore select u16 together.

- Direct, triangular, positive-definite and retained-factor solves now accept
  Vector and Matrix right-hand sides through the same method names. Static RHS
  roles return Vector or Matrix without dummy column axes. Public generic RHS
  bounds expose no backend types. Supplies and consuming forms preserve original
  bindings and recover source/factor owners on failure. Factor recipes accept
  late precision requirements; factor/spectral extraction also supports consuming
  and supplied storage. The existing numerical kernels and diagnostics remain shared.

- Mathematical point access and explicit local axis renaming/reindexing, shared
  across Tensor/Matrix/Vector definitions, observations and ready owners. Reindexed
  aliases preserve original storage coordinates and constraints. Gram products
  can give the two free sample arguments distinct local names. Additional ranked
  ownership forms cover transpose/Hermitian transpose, matrix/vector products,
  cross/wedge, inner products, trace and full summation. Supplied exterior products
  use their destination's names. Invalid shapes or writes preserve covered owners.

- Signed arithmetic-progression axes and regular strided/reversed selections,
  composed with nested/permuted views. Exact progression intersection and
  containment prove interleaved disjoint writes and enforce retained alias
  bounds at their actual coordinates. Full-width label arithmetic and encoded
  origins/steps avoid floating metadata. Sequential strided copies, mappings,
  arithmetic and reductions use carry cursors rather than per-entry division.
  See [indexing](INDEXING.md) for the ordering and empty-selection rules.

- Native scalar unary parity and shared checked magnitude kernels. Principal
  complex square roots scale their components to handle maximum and subnormal
  finite inputs. Explicit canonical `domain_embedding` and codomain arithmetic
  leave new deferred field precision unresolved; existing field widths remain
  fixed. Integer metrics can explicitly request Real, and ranked unary/entrywise
  operations forward the same inclusion rules. Invalid projection, Boolean
  inclusion, field-width conflicts and consuming failures retain explicit errors.
  The [embedding guide](DOMAIN-EMBEDDINGS.md) contains executable native examples;
  deferred examples are in the scalar API proofs.

- Executable fixed-binding ready writes and checked disjoint selected writes;
  immediate new-object, in-place and supplied-destination arithmetic; consuming
  scalar/tensor/ranked arithmetic with source recovery through `OperationFailure`.
  Ready selected views support checked arithmetic without exposing another owner.
  Shared ready reads use shared locks, including reversed concurrent operands.
- Independent ready copies, explicit converted copies and consuming conversions;
  explicit deferred conversions preserve integer lifetime constraints. Conversion
  loops dispatch by source and target once and do not use a common f64 hub.
  Ready copies/casts now execute directly inside compute scopes rather than
  observing and reconstructing definitions.
- A shared `InitializerRecipe<Object>` contract for custom definition factories;
  built-ins and composed recipes use the same constructors. Scalar, Tensor,
  Vector and Matrix validate the requested signature before initialization.
  Identity matrices preserve the declared logical labels. `generated_native` adds
  explicit typed host functions of mathematical labels; these execute per launch,
  after admission. Typed scalar function application and unary/binary entrywise
  host mappings support new, update, supplied and consuming destinations. Typed
  callback requirements never silently override an existing binding.
- Immutable encoded sources with byte order and hard source dtype. Preparation
  does not decode; malformed values fail during initialization. Explicit source
  conversions remain separate recipes. `EncodedObject` now records versioned source
  type, byte order, logical axes, integer lifetime requirements and raw bytes.
  Optional pinned Serde validates headers and cardinality without decoding numerical
  values. Full-width endpoints use decimal strings; signed zero is preserved.
  Full-width integer axis origins also use decimal strings. Source pointer widths are recorded and a changed host width requires explicit
  conversion. Scalar/Tensor/Vector/Matrix definition restoration is supported;
  retained transition checkpoints remain unfinished.
- A heterogeneous mathematical DAG for explicit conversions and real/complex
  component-width relationships. The original addition compiler remains the
  specialized path for existing addition-only definitions. Independent numerical
  groups retain that path even beside an unrelated CPU-only primitive; connected
  groups needing such a primitive conservatively execute on CPU.
- Dense CPU subtraction/multiplication/division and domain-admitted unary,
  rounding and logical operations. Named-axis broadcasting, permutations and
  permuted views, selected-axis sums, tensor products/contractions/batched
  contractions, matrix products and vector products are implemented in the
  combinations named by the coverage ledger. Ready general and batched products,
  selected/full sums, broadcasts, permutations and scalar actions use the same
  index rules. Tensor destinations include deferred updates and consuming forms.
- Real/complex magnitudes, scaled norms and normalization, including per-axis
  vector batches. Zero-vector normalization and empty maximum magnitude report
  domain errors. Trace and bilinear/Hermitian inner products preserve their
  stated order and domain.
- Reusable full-pivot LU, column-pivot QR, Cholesky, thin SVD, Hermitian eigen and
  Schur factors; solves/least squares and factor extraction. General complex
  eigenpairs use explicit Complex embedding and report defective/unresolved
  complete eigenspaces. Public APIs contain no nalgebra types. Numerical rank
  is optional when an algorithm does not estimate it. Direct square/positive-definite
  solves, SVD minimum-norm least squares and checked forward/back substitution now
  share this contract. Scaled residual norms avoid spurious zero checks near
  underflow; unrepresentable diagnostics produce a specific accuracy error.

- Explicit `UpdatePlan::ordered()` and `UpdatePlan::simultaneous()` attach to
  `ObjectCollection::with_transition`. Initial and future values bind together;
  only initial roots fill during initialization. Repeated `execute()` reads live
  values. Simultaneous writes freeze all RHSs before committing and reject
  overlapping regions before filling. Retained aliases share their original
  owners; every permanent overlapping integer constraint is enforced at its
  actual coordinates. Compute owns admission, completed-step counts and poisoned
  failure state. Hidden parent allocations do not widen public writable regions.
  The generic transition contract lives in `execution`; future formulations can
  build on it without introducing upward dependencies into scalar or tensor.
  `retained.rs` and `destinations.rs` contain independent consumer checks.

The entrywise tensor names are `hadamard_product` and `entrywise_division`;
`tensor_product` denotes the full mathematical tensor product. Earlier draft names
on this test branch were removed, with no compatibility aliases.

The archived [CPU checkpoint](qualification/algebra/20261201T084357159474Z/report.json)
records 108 passing CPU/documentation cases, Clippy and dependency/layer checks,
with source archives. It precedes the custom initializer additions and the latest
internal factory changes; the newest [checkpoint pointer](qualification/algebra/latest.json)
identifies subsequent completed runs. Final full-math qualification remains
pending. Algorithm definitions independently compile without enabling a CPU
runtime, CubeCL or Rayon. Decompositions live in `algorithm`; tensor storage
fields remain private and a narrow checked owner interface supports that layer. The [GPU checkpoint](qualification/algebra-gpu/20261201T080303121376Z/report.json)
records two real-device consumer tests in both f32 and f64: coherent ready writes,
failed-write preservation, independent copies and automatic CPU arithmetic with
GPU writeback. This is CPU fallback evidence for multiplication, not a device
multiplication kernel. Later source changes require fresh final qualification.

The [scalar/domain checkpoint](qualification/algebra/20261201T115034889058Z/report.json)
records 149 passing CPU/documentation cases (including overlapping feature runs),
strict Clippy, definition-only dependency checks and unchanged frozen assets.
The corresponding [GPU checkpoint](qualification/algebra-gpu/20261201T115219773910Z/report.json)
passes both actual-device consumer tests with no absent-device skips. Neither
report qualifies a new GPU arithmetic kernel or complete mathematical coverage.

The [regular-view checkpoint](qualification/algebra/20261201T120310595487Z/report.json)
passes 156 CPU/documentation cases, including independent exact-set alias proofs,
and the [device check](qualification/algebra-gpu/20261201T120455198783Z/report.json)
passes both f32/f64 GPU consumer tests with reversed strided writes/restoration.
All 19 frozen assets remain unchanged. Disposal of closed incremental caches
reclaimed 2,375,688,192 filesystem bytes; sources, evidence, references and release
outputs were preserved in the recorded cleanup.

The [access/destination checkpoint](qualification/algebra/20261201T121442503149Z/report.json)
passes 164 CPU/documentation cases, strict feature/layer checks and all frozen
asset verification. Its [device checkpoint](qualification/algebra-gpu/20261201T121636397583Z/report.json)
passes both real-device tests, including coherent direct point observation and
writes at f32/f64. New-operation performance and the complete tutorial remain
unfinished; these reports establish only their stated correctness/integration scope.

The [vector/factor checkpoint](qualification/algebra/20261201T123015699279Z/report.json)
passes 171 CPU/documentation cases, strict feature/layer checks and all 19 frozen
assets. The initial stopped run is retained with its resolution: a new consumer
test used the wrong identity-constructor name and was corrected before the passing
run. Closed incremental-cache cleanup reclaimed 1,925,054,464 filesystem bytes.
This change adds CPU algorithm coverage; the preceding actual-device checkpoint
remains GPU evidence for its separate supported operations.

The [scalar-source checkpoint](qualification/algebra/20261201T124647041306Z/report.json)
passes 182 CPU/documentation cases (including overlapping scalar-only runs), strict
feature/layer checks and all frozen assets. The corresponding
[device regression](qualification/algebra-gpu/20261201T130055836380Z/report.json)
passes both actual f32/f64 GPU consumer tests. Removing only debug symbols from
16 candidate test executables reclaimed 3,152,666,624 filesystem bytes; every code
section hash and test listing was preserved. The separate closed incremental
cleanup reclaimed 1,082,171,392 bytes. Release outputs and references remain intact.

The [sparse-storage checkpoint](qualification/algebra/20261201T135432178317Z/report.json)
passes 199 CPU/documentation cases, including the 15 sparse integration tests and
all 17 native representations in both encoded byte orders. Strict Clippy,
scalar/sparse definition independence, layer/dependency checks and frozen-reference
verification pass. Its [real-device regression](qualification/algebra-gpu/20261201T140103191782Z/report.json)
passes both f32/f64 GPU consumers with independent sparse CPU objects in mixed
execution. Source files stayed unchanged during each run. These are correctness
and integration results; sparse performance parity remains unqualified.

Closed candidate incremental cleanup reclaimed 2,270,785,536 filesystem bytes.
Removing unneeded symbols from 97 rebuildable debug test executables reclaimed
3,790,568,496 file bytes; every allocated code/data section, address, size and test
listing was preserved. Development failures and their corrections, source archives,
qualification logs, all release artifacts and all 19 frozen assets remain retained.

The [filling and metric checkpoint](qualification/algebra/20261201T191512394881Z/report.json)
passes 218 CPU/documentation cases, strict Clippy and feature/layer checks, with
all 19 frozen assets unchanged. Its
[actual-device regression](qualification/algebra-gpu/20261201T192017217694Z/report.json)
passes both f32/f64 consumers, including selected constant assignment and per-vector
scaling followed by coherent device writeback. These operations execute CPU
kernels; this does not claim new CUDA arithmetic kernels. Sources stayed unchanged
during both qualifications. The earlier interrupted run is retained separately.

This qualification removed 12,352,351,952 bytes of disposable test symbols and
900,777,713 bytes of closed incremental objects. Every allocated executable
section, address, size and test listing was checked before and after stripping.
Sources, numerical references, reports and release executables remain preserved.

The [progression checkpoint](qualification/algebra/20261201T193232125259Z/report.json)
passes 227 CPU/documentation cases, including all six progression consumers and
three new executable initializer lessons. Strict Clippy, independent-feature
boundaries, the 195-declaration legacy API map and all 19 frozen assets pass.
The [mixed-device regression](qualification/algebra-gpu/20261201T193512246814Z/report.json)
passes both f32/f64 consumers with an independent CPU progression beside resident
GPU addition, exact resident accounting and no progression observation transfer.
No GPU progression kernel is claimed. Sources stayed unchanged during each run.
Qualification removed 12,723,668,840 bytes of disposable test symbols and
3,290,646,477 bytes of closed incremental objects with the existing executable
section/test-discovery preservation checks. Earlier failed development assumptions
and their corrections remain archived separately.

Checkpoint cleanup reclaimed 3.19 GiB of disposable incremental cache and about
4.5 GB of test debug sections. Archived sources/results, all 19 frozen baseline
assets, executable code and dependency archives were preserved. Further work
includes remaining result-destination/layout parity, further sparse qualification/optimization, further
mathematical initialization, retained checkpoint restoration, structures/algorithms,
downstream compatibility, representative performance and the consolidated
full tutorial. No full-math completion or current universal parity is claimed.

## Foundation checkpoint

The native scalar and representative definition/view ownership interfaces compile
in a separate consumer package. The qualified subset includes:

- One method/destination grammar over all twelve primitive integer widths,
  f32/f64 and complex f32/f64 components; separate Boolean logic.
- Checked overflow, finite defaults, explicit type-level IEEE propagation,
  integer quotient meanings, real rounding, explicit numeric conversions,
  optional exact conversions and source recovery after failed consuming casts.
- Exact literal descriptors, one-based defaults, signed integer index sets,
  component labels, explicit range/fixed-index views and owned update recipes.
- A dense CPU path across all twelve integer widths, real/complex f32/f64 and
  Boolean inputs/views, using compute's memory budget and
  initialization/observation lifecycle. Preparation does not fill arrays.
  Scalar execution is independently usable without the tensor feature. Shared
  graph/compiler support never imports public tensor operations. Connected
  addition/view/broadcast/summation constraints resolve before filling; typed inputs
  retain their representation. Independent launches have separate charged storage.
- Inclusive integer lifetime requirements select a minimal width before filling;
  addition derives bounds for its result. Every initialized object is validated
  against its requirements. Initial values alone are not lifetime bounds.
- Full logical-order summation returns a deferred Scalar, including strided and
  empty inputs. Integer intermediate bounds cannot be hidden by final bounds.
- Vector and Matrix definitions, prepared plans, ready states and observations
  share the tensor implementation. Component/row/column accessors preserve
  mathematical argument order. Wrappers add no storage fields or numerical
  copies; explicit general tensor access cannot replace their shape.
- ObjectCollection prepares heterogeneous scalar/container roots together. Shared
  aliases and operation constraints resolve before initialization; independent
  equality components select their own representations. Included roots retain
  shared dependencies once, and failed initialization releases every partial
  output. The same resolver also serves standalone objects.
- CUDA f32/f64 initialization/addition and ordered summation have explicit
  real-device checks. Automatic mixed preparation records independent component
  placement, and public matrix/integer examples verify coherent partial
  observation, repeated launches and cross-component failure cleanup. Ordered
  summation preserves the original fold and does not claim parallel speedup.
- The [numerical contract](NUMERICAL-CONTRACT.md) is a correctness admission gate.
  Raw arithmetic/rounding rejects nonfinite input; validated owners avoid repeated
  input checks. Unsafe complex division intermediates error specifically. Deferred
  errors preserve numerical categories and original mathematical coordinates.
- Finite initialization-local ranges prove safe native addition loops; failed
  proofs fall back to checked execution rather than rejecting valid paired data.

The [implemented coverage ledger](COVERAGE.md) names operations, actual backends,
precision/ordering limits and consumer evidence. The [retained report](qualification/foundation/report.json) records commands,
feature variants, actual pass/failure counts, compiler and source fingerprints.
Compiler checks include prohibited implicit casts/domains, single-use adapters,
private modules, escaping/invalidated ready views and conflicting mutable borrows.
The report contains actual test counts for each feature run. Counts across
scalar-only, definition and CPU feature runs overlap; they are not distinct cases.

Formatting, Clippy with warnings denied, Cargo dependency checks, implemented
layer-import checks and all 19 frozen baseline assets pass. Scalar-only use has
no compute/CubeCL/Rayon/Serde dependency. Tensor definitions add compute without
enabling its CPU/GPU backend. Common support is private to the crate; tensor/scalar wrappers share graph and
compiler machinery through narrow interfaces. Tensor-specific ownership remains
limited to the tensor module.

## Historical foundation scope

The continuing task now runs heavy jobs sequentially within the user's
[20% resource ceiling](../../../docs/STAGED-MATH-RESOURCE-BUDGET.md). The wrapper
verifies actual kernel CPU/memory caps, records peaks and never retries uncapped.
Current inner-product performance evidence covers one pinned CPU; new GPU
performance or stress runs are excluded from this capped checkpoint.

The [finite legacy API map](../../../docs/STAGED-MATH-PIP-API-MAP.md) now assigns
an individual row to each audited facade method, inherited structured-matrix
method, structured alias, random-fill capability and raw-storage operation.
Its checker compares exact source inventories/hashes without rerunning a baseline.
Mapped mathematical meaning is separate from complete support qualification;
structured canonical storage and random initialization remain explicit gaps.
Stored-entry traversal is now mapped with its focused consumer evidence.

The [native CPU crate comparison](PERFORMANCE-HISTORY.md#native-cpu-crates) covers 28
exactly checked allocating/preallocated case profiles against pinned ndarray,
nalgebra and native Vec references. All million-entry and eight-million-entry
allocating cases are within 2.1% of both crate medians on one core. Tiny prepared
launches remain about 18–21× their native allocating equivalents; the largest
preallocated native chains take about a quarter of staged allocating time.
Reusable destinations and safe buffer reuse remain explicit performance work;
neither comparison establishes full algebra coverage or universal parity.

The [native performance report](PERFORMANCE.md) retains all 192 scalar cases.
Facade overhead meets its predeclared checked-kernel budget, but policy costs
against unchecked PiP remain material. The separately retained dense CPU corpus
qualifies 72 contiguous initialization cases against the predeclared budget,
including million-entry addition chains. Tiny prepared launches retain a visible
relative gap; the report includes absolute latency rather than claiming parity.
Preparation selects typed controllers once, caches validation of immutable input
and compiles last-use releases instead of retaining every intermediate array.

The separately retained [container comparison](PERFORMANCE-HISTORY.md#ranked-container-comparison)
ran all 72 declared cases with PiP, Tensor, Vector and Matrix variants. Both the
existing full-initialization budget and the stricter wrapper/Tensor budget pass.
The source archive, exact case identities, raw samples and original budget ledger
are independently checked without rerunning historical measurements.

The [joint-object comparison](PERFORMANCE-HISTORY.md#joint-object-initialization) covers
24 cases with mixed real, bounded integer and Boolean objects. Joint preparation
meets the declared PiP and separate-owner budgets; joint/separate median time
ratios range from 0.798 to 1.008. A tiny collection still takes about 0.462 µs,
roughly 11× the direct PiP/native-field reference. The dense and ranked-container
corpora are rerun when shared binding/runtime changes; earlier evidence is kept.

At the foundation checkpoint the proof set covered only the implemented vertical
slice. Later algebra and scientific-tool gates are recorded above. The initial CPU/CUDA/mixed vertical slice is recorded separately in
[GPU support](GPU.md); its conservative placement model remains to be tuned.
Per-object binding additionally supports explicit conversion and real/complex
component-width constraints in the active completion round.

The historical foundation below predates ready writes and conversions. Retained
update checkpoint/restore, broad destination/storage coverage, persistence,
structures, scientific algorithms, fields and downstream candidates were not yet
implemented at that historical checkpoint. See the active-round inventory above for actual new
operations. No complete algebra coverage, universal performance parity or
downstream qualification is claimed.

## Completed category-review refactor (2026-12-07 UTC)

Implemented the final accepted review: operation-first destination-last typed
completion, identity-preserving object/recipe operands and exact-token arrays,
and explicit finite-dimensional linear geometry. Metric certification, basis
changes and adjoints reuse existing matrix/factor providers; indefinite pairings
remain separate from positive-definite norms. Current guides, examples and the
Workflow fixture use the same grammar. Native downstream APIs remain unchanged.

[Qualification](qualification/category-review/20261207T051404000707Z/README.md): 483 CPU tests, ten independent features,
95 doctests, 20 scalar-only tests, four README examples, the Workflow fixture
and 36 exact frozen downstream comparisons pass. All-feature/CUDA static checks,
boundaries and API/effect audits pass. No frozen baseline was regenerated;
no new device execution or performance result is claimed.
