# Staged API audit, second review

Later implementation: the [effect audit](../crates/staged-math/docs/EFFECT-AUDIT.md)
now makes ordinary materialization act in place and gives independent-run
factories the explicit name `instantiate`. The reviewed revision below remains
historical evidence; the linked contract owns current effect semantics.

Implementation follow-up: the user-approved uniform declaration lifecycle now
has its [own contract](../crates/staged-math/docs/DECLARATION.md). This report
remains evidence about the reviewed revision below; A1's former API spelling is
historical. Its revised grammar separates declaration and attachment and makes
literal macros return recipes. Conversion-effect completion (A2) and backend isolation (A3) are
separate recommendations, outside that declaration change.

Reviewed source: PiP `94aa419ed70ca2ff02dfde5ee31738b32fbfff99`, 2026-12-05.
This review supersedes the recommendations in [the first reduction pass](STAGED-API-REDUCTION.md),
not its implementation history or recorded verification. Accepted user decisions
remain in [API-REVIEW](../crates/staged-math/docs/API-REVIEW.md).

**Finding:** mathematical handles and explicit destinations provide a coherent
foundation, but the public API is not yet ergonomically consolidated. The most
useful work is completing the accepted lifecycle, completing conversion effects,
and enforcing the backend boundary. Removing the earlier 97 candidate method
slots is not an acceptance criterion.

This is an API audit and recommendation, not an implementation of new contracts.
No numerical code, public signature, dependency, saved baseline or downstream
source changes in this review.

## Scope and method

The current all-feature catalog accounts for **219 math exports, 104 distinct
ResultWriter operation names and 52 compute root exports**. Repeated generated
signatures, standard trait implementations and re-export paths are not distinct
user decisions. There is no claimed count of independent conceptual APIs.

The [coverage manifest](../crates/staged-math/docs/qualification/api-audit/20261205T205826Z/coverage.json)
lists every math export and its own method names. The
[evidence report](../crates/staged-math/docs/qualification/api-audit/20261205T205826Z/report.json)
records exact revisions, source/catalog hashes, compute exports, all 104 operation
names and focused checks. Inventory coverage is not proof of every operation's
correctness, efficiency or availability for every source/destination combination.

Review questions for each family:

1. Does it describe a different mathematical capability or observable effect?
2. Can an existing composition perform the same task, with the same ownership,
   invariants, error recovery and source semantics?
3. Does a merger shorten complete user code without requiring wrappers, new
   policies, callbacks or type annotations merely to select the old behavior?
4. Is the API intended for mathematical users, native numerical integration or
   trusted primitive authors? Does its dependency surface match that audience?
5. Does the proposed change preserve scalar-only use, fixed ready-object types,
   no silent casting and concrete numerical loops?

Source signatures and implementation owners were inspected alongside current
tutorials, consumer examples and DSES, OmniFluid, fandong and Workflow usage.
The applications' production integrations currently exercise native generalized
tools; consumer examples exercise the staged mathematical lifecycle. These are
different kinds of evidence and must not be conflated.

## Prioritized findings

### A1. Complete the accepted lifecycle before removing constructor alternatives

**Priority: high. Status: accepted direction, implementation incomplete.**

Current definitions still expose `from_initializer`, signature builders,
`initialize`/`initialize_from` and `prepare`/`prepare_from`.
`set_initializer` and `materialize` do not exist. Thus the first pass removed a
few duplicates without resolving the construction choices raised in the chat.
See [Scalar](../crates/staged-math/src/scalar/literal/descriptor.rs),
[its lifecycle](../crates/staged-math/src/scalar/state.rs), and
[ObjectBuilder](../crates/staged-math/src/initialization/builder.rs).

Preserve the accepted grammar: declare the mathematical role, optionally attach
a recipe in place, then materialize an independent owner. Direct literal
constructors such as `from_real_decimal` describe mathematical numbers and should
remain; forcing literal expressions through a declaration and setter adds work.

The accepted direction is illustrated below; this is **not current callable API**:

```rust,ignore
let mut temperature = Scalar::declare()?;
temperature.set_initializer(real!(273.15))?;
let temperature_state = temperature.materialize(&execution_context, None)?;

let pressure = Scalar::declare()?;
let pressure_state = pressure.materialize(&execution_context, Some(real!(101325)))?;
```

Stored source plus supplied source is an error; neither source is a missing-input
error. Run-local sources must not mutate the reusable model. Preparation remains
an optional route for diagnostics and repeated independent materializations.

Two implementation requirements cannot be hidden by new names:

- A setter must preserve the identity referenced by previously built equations.
  Replacing the handle loses that relationship. Current nodes are immutable Arc
  graphs; source association is per-run. Define alias visibility, source-cycle
  rejection, concurrent preparation and immutable prepared snapshots before
  changing that ownership. See [definition](../crates/staged-math/src/object/definition.rs)
  and [source association](../crates/staged-math/src/execution/initializers.rs).
- `Option<impl InitializerRecipe<_>>` cannot infer a plain `None`. A concrete
  `Option<Scalar>` can, but accepting another source through `From` does not
  implicitly convert the argument inside `Some`. The three retained Rust probes
  verify those language constraints, not a complete initializer design. Settle
  the canonical source boundary across scalar, tensors, borrowed/custom recipes
  and saved inputs before calling this grammar ready. Do not add dtype annotations
  to solve it.

Batch model startup is a first-class path, not repeated setters at task launch.
Retain one complete input structure and one startup call. The existing
[MathematicalModel](../crates/staged-math/src/execution/model.rs) already supplies
that path; align its naming with the accepted lifecycle without making users
construct per-object plans. Treat model input schemas as optional persistence
support, not a prerequisite for ordinary in-memory startup.

### A2. Conversion is an incomplete effect family, not merely duplicate spelling

**Priority: high. Status: recommendation; equivalent replacements are missing.**

`ResultWriter::conversion` and `exact_conversion` currently exist for borrowed
Scalar, Tensor and WeightedDistribution **definitions**. `storage_conversion`
exists for a borrowed Tensor definition. They are not equivalent replacements
for conversions on ready ScalarState, ranked containers, views, native scalar
values or the other structures. For example, ready tensor conversion lives in
[TensorState](../crates/staged-math/src/tensor/conversion.rs), while native
conversion has [static target types](../crates/staged-math/src/scalar/conversion/numeric.rs).

Therefore do not delete `try_clone_as` or `try_into_representation` by assuming
the result-writer equivalent already exists. Complete a capability table first:
object role × definition/ready/native × borrowed/consumed × representation/storage
conversion × exact/rounded. Mark invalid cases explicitly; an in-place dtype
change is invalid because it would rebind a ready owner. Preserve source recovery
on failed consuming operations and static specialization for native values.

After equivalent effects exist, use the already approved `write_result_to`
grammar consistently and remove competing shortcuts from those same roles.
Keep exactness explicit. The previous proposal to replace exact/nonexact pairs
with a mandatory ConversionPolicy enum is withdrawn as an automatic reduction:
an extra enum argument does not itself simplify a two-way choice. Compare complete
usage before adopting that additional public policy.

### A3. Public compute signatures still expose the backend implementation

**Priority: high. Status: source-confirmed boundary mismatch.**

Ordinary mathematical examples need no CubeCL imports, but that is weaker than
the agreed backend isolation:

- [CpuScope](../crates/staged-compute/src/lib.rs) is a direct re-export of
  `cubecl::cpu::native::Scope`. An alias does not give us ownership of its API.
- [KernelContext::launch](../crates/staged-compute/src/execution/kernel/scope.rs)
  and [launch_access](../crates/staged-compute/src/execution/kernel/access.rs)
  take callbacks containing CubeCL Client and Handle types.
- [launch_cuda_access](../crates/staged-compute/src/execution/kernel/cuda.rs)
  exposes raw device addresses and a stream integer. This is deliberately unsafe
  backend interoperability, not an ordinary numerical object operation.

The current compute contract documents trusted primitive extensions; this audit
does not classify that implementation as a memory-safety defect. It does mean
the stronger user-facing boundary is unfinished. An owned scoped-job facade can
replace the CpuScope alias. Backend-specific launch interoperability needs an
explicit adapter boundary, while mathematical users retain managed objects,
placement and coherent observations. Do not hide an unsafe contract behind a
renamed generic callback or remove the primitive extension needed by math.

The existing boundary checker validates math layer references and dependency
features; it does not enforce absence of upstream types in public signatures.
Add that distinct check when implementing the boundary correction.

### A4. Native randomness has an avoidable positional-argument hazard

**Priority: medium. Status: downstream-supported recommendation.**

OmniFluid uses `unit_as::<F>(iteration, stream, item, component, draw)` and
`standard_normal_as::<F>(iteration, stream, item, component)`. All coordinates
are u64, so exchanging them compiles and changes the random realization. DSES's
weighted sampler already uses named SamplingCoordinates. The separate
RandomCoordinates describes a flattened batch layout, not one sample; these two
structures must not be merged solely because their names resemble each other.

Recommend a common named sample-coordinate boundary for native distributions and
sampling, with an explicit draw coordinate where needed. Preserve the exact
coordinate mixing, normal sampler's draw allocation and method/seed provenance.
Use an ordinary small value specialized by the compiler, not dynamic per-sample
dispatch. This is a grammar recommendation; zero overhead and unchanged replay
must be verified on implementation. No RNG name or mapping changes in this pass.

### A5. View helpers are not interchangeable with copy operations

**Priority: medium. Status: reject blanket removal.**

`Matrix::element_view(row, column)` returns a Scalar definition with complete
coordinate checking. A general Selection view returns a container role and is
not a shorter replacement. Likewise, `renamed_view` and `reindexed_view` retain
alias semantics, while ResultWriter axis_renaming/reindexing makes an independent
result. Mutable views additionally encode borrow/disjointness guarantees.
See [element access](../crates/staged-math/src/tensor/access.rs) and
[reindexing](../crates/staged-math/src/tensor/reindex.rs).

Retain helpers with a distinct return role or materially clearer mathematical
intent. Consolidate internal transformation machinery where shared; remove a
public helper only after showing a shorter equivalent with the same effects.
No public generic transform object is justified merely to replace these names.

### A6. Builders and restoration must be assessed by their full responsibilities

**Priority: medium. Status: narrow the first pass's proposals.**

ObjectBuilder mainly selects early-source versus declared-input completion;
that duplication belongs in A1. FieldBuilder also composes lattice and component
axes. NeighborGraphBuilder validates edges, orientation/order and mathematical
node indices. Replacing either with a signature type can merely move or increase
the public vocabulary. Retain that information in concise role-specific declare
arguments or a justified signature builder; do not require one universal
declaration argument bag. See [field signatures](../crates/staged-math/src/formulation/field/builder.rs)
and [graph signatures](../crates/staged-math/src/structure/graph/builder.rs).

The role × conversion restoration matrix is a real composition opportunity, but
file plans already implement InitializerRecipe. Improve the EncodedObject route
at that same boundary rather than introducing a second loading system. Converted
restoration must preserve conversion **before native decoding**: saved pointer
integers can have another host width. Loading normally and then converting is
not always equivalent. Preserve metadata, rank, storage, signed zero and exactness
checks. See [encoded source](../crates/staged-math/src/input/frame/definition.rs)
and [portable decoding](../crates/staged-math/src/input/frame/representation.rs).

Keep `native_value`/`native_values` for now. They clearly distinguish native,
already rounded data from mathematical token literals. A generic From route is
not a simplification if every use then requires `.into()` or an extra annotation.

### A7. Tutorial complexity sometimes comes from examples rather than the API

**Priority: medium. Status: documentation follow-up.**

Examples repeatedly use `Axis::with_length(...).and_then(|declared_axis|
declared_axis.with_name(...))?`. Current Rust code can express the same operation
as `Axis::with_length(...)?.with_name(...)?`, without an intermediate callback.
Unused domain imports also obscure the successful removal of domain parameters
from mathematical handles. Fix those examples without inventing new constructors.

Teach three audiences separately: ordinary mathematical definitions and runs,
native numerical interoperability, and trusted compute primitive authors. This
does not require hiding independently usable layers or deleting extension APIs.
Within each audience teach one canonical path per task; label optional prepared
plans, sparse traversal, workspaces and raw envelopes by the task they solve.

## Coverage and retained distinctions

Every current math export is assigned to one of these public families. Counts
measure exported names, not independent concepts or review quality.

| Public family | Exports | Audit disposition |
| --- | ---: | --- |
| Root destinations, errors, macros | 11 | Keep explicit effects and consuming failure recovery; A2 addresses gaps. |
| Domain and mathematical indices | 14 | Keep optional domain requirements and names; mathematical index conventions remain. |
| Scalar | 24 | Keep native ScalarValue independent; consolidate deferred lifecycle under A1. |
| Initialization | 13 | Keep recipe composition/custom extension; review ObjectBuilder under A1/A6. |
| Input | 10 | Keep native/encoded distinctions; consolidate restoration only with A6 guarantees. |
| Serialization | 6 | Keep one package-owned format, explicit deferred I/O and size limits. |
| Execution/model input/update/checkpoint | 37 | Keep lifecycle states and batch startup; align names under A1, separate authoring tasks. |
| Tensor/vector/matrix, observations and views | 20 | Keep mathematical roles and storage choices; A2/A5/A6. |
| Structure | 14 | Keep topology, native graph/spatial access and index conventions; A2/A6. |
| Formulation/Field | 4 | Keep topology distinct from component axes and numeric values; A1/A6. |
| Linear algebra and reusable factors | 17 | Keep mathematical algorithm names, reusable factors, diagnostics and admitted dense workspace. |
| Coordinate maps and bases | 6 | Keep source/target spaces and checked basis independence. |
| Fourier | 5 | Keep transform normalization and reusable native workspaces. |
| Randomness | 22 | Keep indexed/seeded/advancing semantics and explicit method/seed; A4. |
| Categorical operations | 6 | Keep label validity and exact counts; native mutation remains explicit. |
| Weighted sampling | 10 | Keep order statistics distinct from random sampling and exact Integer mass. |

The 104 ResultWriter names cover arithmetic, reductions, products, index
transformations, maps, factors/solves, Fourier, categorical/weighted sampling,
field/graph operations and explicit conversions. Rigorous operation names are
not removed to satisfy a numerical API-count target. For example, select(order)
and weighted_sampling(random, coordinates) are different capabilities, as are
bilinear/Hermitian products, transpose/adjoint and Hadamard/matrix products.

Compute's 52 root exports were reviewed as lifecycle/composition, input/bindings,
resource/environment configuration, diagnostics/placement and primitive/backend
extension contracts. Preserve default CPU and mixed constructors alongside the
configured builder: a shorter ordinary setup is useful. Do not force every user
through a builder to save constructor names. The no-bindings lifecycle convenience
also need not acquire a mandatory `None`; math initializer sources and compute
policy bindings are different concepts. A3 is the substantive compute API issue.

## Actual downstream evidence

| Consumer and reviewed code | What it supports | What it does not establish |
| --- | --- | --- |
| DSES `src/replacement.rs`, `src/ring.rs`, `src/numerics.rs` at `b14427e` | Fixed-width exact weighted sampling, generic RNG and reusable typed real Fourier workspaces are useful. Keep deterministic select alongside stochastic sampling. | Production code has not adopted staged model declarations. Its Box<dyn Any> weighted cache/downcast is a remaining application/legacy dynamic-dispatch bridge, not solved by renaming model initialization. |
| OmniFluid `src/mask/modulation.rs`, `src/physics.rs`, `src/numerics.rs` at `73511d0` | Named sample coordinates would clarify repeated native RNG calls. Existing F specialization avoids per-element numeric tags. | The legacy-PiP/staged RNG seed adapter is still present. No evidence here that staged model startup is ergonomic. |
| fandong `core/src/graph.rs`, `core/src/system.rs`, `core/src/lib.rs` at `ff6f54d` | NativeNeighborGraph.mean_selected_into and NativeSpatialIndex support direct, allocation-conscious model kernels. Preserve native output slices and ordinal contracts. | Moving these kernels through deferred graphs is not automatically a simplification or a speedup. Scientific invariants remain model-owned. |
| Workflow simulation contract at `c48994b` | One define/start boundary, a bounded scientific advance and owned observations compose with an independent numerical library. Runtime/client avoid staged/CubeCL contracts. | Workflow should not own mathematical representation policy or repair A3's primitive API boundary. |

Real downstream code is evidence against deleting native workspaces and
low-level generic tools. It is not evidence against a simpler staged facade for
ordinary mathematical models. Keep both at their actual abstraction layers.

## Revised order and acceptance

1. Finish A1 as one coherent lifecycle change, including plain None inference,
   heterogeneous custom/borrowed/file sources, stable declaration identity,
   prepared snapshots and late batch startup. Migrate current examples together;
   do not retain parallel old spellings as compatibility aliases.
2. Complete A2's explicit effects and failure behavior, then remove equivalent
   conversion/clone shortcuts role by role. Keep exactness explicit; do not add a
   policy enum simply to reduce method names.
3. Correct A3 without changing pool ownership, automatic transfers, admission or
   CPU-only independence. Add public-signature boundary coverage.
4. Address A4 and documentation clarity. Reassess A5/A6 only against complete
   equivalent examples. Update the paused manual review sequence after the
   surface settles, preserving every recorded comment.

For each implemented merger, require compiling common code with meaningful names,
no new dtype labels above Scalar, optional labels, no dummy values, no redundant
execute/materialize calls, and preserved ownership/error semantics. Retain
concrete inner loops; verify numerical behavior and performance under the
previously agreed gates when implementations change. This audit makes no new
performance claim and does not rerun historical baseline producers.

## Verification for this review

The existing public catalog and layer/dependency checks pass; the latter examines
336 math source files and independent feature dependency graphs. The three tiny
Rust 1.97.0 inference probes produce the expected results: generic None fails
E0283, a fixed role accepts None/Some, and From does not implicitly convert inside
Some (E0308). They do not validate a complete proposed lifecycle implementation.

The [resource record](../crates/staged-math/docs/qualification/api-audit/20261205T205826Z/resource-limits.json)
verifies a nine-CPU-equivalent quota on a 32-CPU machine and an 8 GiB memory cap,
within the authorized 30%. Actual recorded job peak memory is about 82 MiB.
Temporary compiler metadata was removed. Existing dependency caches, numerical
evidence and frozen baselines remain intact. No GPU operation, benchmark,
production study or broad numerical suite was run for this documentation audit.
