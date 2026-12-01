# Target architecture: definitions and specialized execution

Status: complete target-design proposal, replacing the earlier incremental
initialization plan. These are desired contracts, not APIs already implemented
or a sequence of intermediate migrations. Numerical baselines are retained
separately.

The [design philosophy](DESIGN-PHILOSOPHY.md) records the agreed naming principles.
The [math design](STAGED-MATH.md) records the approved internal layers, explicit
result-destination grammar and remaining public-contract decisions. The
[compute qualification](../crates/staged-compute/docs/GPU-QUALIFICATION.md) records
the implemented CPU/mixed foundation; math and physics package extraction remain
target work.

## Organizing principle

Scalars, tensors, graphs and physical models contribute values and operations to
a program. Their mathematical/scientific meaning is independent of eventual
machine representation. Initialization is the first execution of that program.
Deserialization supplies definitions or materialized inputs. Subsequent evolution
has explicit state and update semantics.

| Axis | Describes |
| --- | --- |
| Semantic layer | General computation contracts, mathematics, physical models |
| Lifecycle | Definition, bound executable, materialized state |
| Execution choice | Numeric representation, storage, backend, placement and numerical contract |

Keeping these axes distinct lets mathematical objects remain natural to construct,
physical models reuse numerical tooling, and concrete scalar arithmetic remain
usable without creating an execution graph.

## Packages

Use three independently usable packages in a workspace. The staged family names
below are approved target names; package extraction and publication have not yet
occurred.

| Package | Owns | Boundary |
| --- | --- | --- |
| `staged-compute` | Typed value/operation identity; dependencies and composition; definition/binding/materialization contracts; initialization planning; executable and input ownership protocols; capability and lifecycle errors | Independent of PiP. Numeric domains, tensor layouts, physics, Serde, Rayon and a GPU API are not mandatory prerequisites. |
| `staged-math` | Mathematical domains and expression rules; representation requirements; scalars, tensors, algebra, reductions, RNG/distributions, exact counts, generic geometry/graphs; general numerical formulations; numeric initializers and backend lowering | Uses the execution contract for deferred operations. Direct native scalar arithmetic can omit deferred, tensor, parallel, serialization and GPU features. |
| `staged-physics` | Physical state and laws; particles; physical integration, thermostats and boundaries; physical-model composition | Uses math operations and the shared lifecycle exposed through math. It does not redefine numeric domains, random filling or binding. |

Math owns general tooling even when physics uses it: graphs, histograms, neighbor
search, lattices and field formulations have no inherent particle dependency.
Physical selection rules and force laws compose those tools. Applications and
Workflow own scientific studies, file acquisition/verification, orchestration and
persistence/retention policy.

Start with one math package and focused feature boundaries. Scalar-only use needs
no separate scalar/tensor packages. The ordinary deferred frontend can enable
staged-compute; native consumers select minimal features. CUDA machinery belongs
to an optional backend in staged-compute. The target parallel execution backend
is CubeCL for both CPU and GPU. Direct scalar arithmetic remains ordinary Rust
without a mandatory CubeCL, LLVM or Rayon dependency. Backends declare their
worker ownership and resource requirements.

Direct third-party dependencies must be established, widely adopted projects with
credible maintenance and downstream use. Assess project families together, and
inspect their transitive dependencies and enabled features. Smaller or little-known
crates may inform the design and serve as licensed source references; they are not
upstream crate dependencies. Similar APIs alone do not justify another framework.

Cross-package contracts are narrow, deliberate public interfaces. Implementations
remain private or `pub(crate)` within their owner. Move mathematical types with
coherent storage and optimized kernels. Compatibility reexports preserve type
identity where practical. Audit Rust trait/type ownership when moving advanced
and serialization implementations; crate boundaries do not justify exposing all
existing internals.

## Mathematical meaning

Ordinary definitions carry mathematical domains, shape and constraints, without
machine-width parameters throughout user code. Operation signatures determine
their codomains: combining integer and real quantities produces real quantities
when the explicit codomain constraints permit that operation. Predicates produce
Boolean values; mathematical square root has a real result on its admissible
domain. Integer square root, rounded division and modular arithmetic have explicit
semantics. Storage width does not choose the meaning of an operation. Existing
concrete APIs retain their documented native semantics; adopting a new
mathematical-domain API must not disguise a changed equation.

The new mathematical frontend uses named methods. Scalar division of integer
quantities has a Real codomain, selected explicitly through
`write_result_to(NewObject.codomain::<Real>())`. Floor division and Euclidean
division explicitly request their respective integer results. Invalid real
square roots report a domain error rather than clamping. Count subtraction has
an integer result unless nonnegativity is established. Conversions to constrained
state domains are validated. These rules are independent of int8/int64 or f32/f64.

Literal metadata preserves what was actually supplied. Exact integers/decimal
tokens can remain exact descriptors; imported f32/f64 values retain their already-
rounded values. Ordinary Rust floating literals have already rounded before API
conversion. A mathematical recipe does not imply exact arbitrary real arithmetic.

Concrete kernels have narrowly scoped arithmetic capability traits, with no
mandatory persistence requirement or physical integration method. Every width is
covered wherever the mathematical operation is supported; target capabilities
explain unsupported representations through the same public surface.

Real values and both components of Complex values are finite by default. Non-finite
inputs fail validation, mathematical domain violations error, and finite arithmetic
overflowing to infinity reports numerical overflow. Subnormal values and signed
zero retain their floating-point behavior. An explicit IEEE 754 propagation policy
can permit exceptional values for operations that document support; it does not
authorize implicit casts or relax integer conversion. Bounds can establish
check-free paths; necessary kernel checks have measurable cost. The
[special-value policy](STAGED-MATH.md#numerical-policies-nan-and-infinity) records
the approved rules and failure behavior.

Combining or changing mathematical domains requires explicit codomain selection.
The selection authorizes the mathematical domain embedding needed by that
operation under the conversion rules; it does not authorize unrelated changes
between already-bound f32/f64 objects or dropping imaginary components. A Real
containing an integral value remains Real, and a Complex value with zero imaginary
component remains Complex until explicitly converted. Complex-to-Real casts
require a zero imaginary component; other projections are named mathematical
operations. Boolean arithmetic requires an explicit conversion or named counting
operation. The [mixed-domain contract](STAGED-MATH.md#numerical-policies-operations-across-mathematical-domains)
records these approved rules.

## Lifecycle and binding

```text
Definition -- bind/prepare --> Bound executable -- initialize --> Ready state
                                                                  |
                                                              execute/observe
```

Binding resolves each object's requirements once and fixes its profile: real
precision, count/label widths and layout. Flags need not use floating storage.
The root gathers compatible constraints across shared definitions; children use
resolved bindings. Separate objects may have different profiles: DSES FFT can
require f64 while replacement arithmetic uses f32.

The ordinary `definition.initialize(options)` convenience binds, prepares and
materializes in one call. Advanced users can retain a bound executable and
produce multiple independent states. Definitions remain immutable/reusable.
Ready state has no representation setter. Consuming cast and independent clone-as
create objects with new bindings while preserving current state, clocks, counters
and already-rounded constants according to the conversion contract.

F32 remains the default real requirement. Requested precision and bounds can
require another profile; they do not establish a scientific trajectory-error
guarantee. Integer bounds cover the entire lifetime; initial observed values alone
cannot establish a minimal permanent width. In the new mathematical API, integer
overflow reports an error by default. Bounds for values and intermediate
calculations can establish check-free paths; declaration alone is not proof that
arbitrary updates preserve a bound. Unproven arithmetic uses checked kernels.
Modular and saturating behavior require explicitly named operations. Necessary
checks have measurable cost, and core check-free algorithms must be qualified
against PiP. Value-dependent output sizes can be allocated after dependencies run
without reconsidering dtype.

Imported ready state is already bound. Composition adopts it when compatible or
requires explicit conversion; checkpoints are never silently rebound.

Unbound mathematical definitions resolve compatible requirements together before
binding. A hard f64 requirement can override the f32 preference where other hard
requirements permit it; conflicting hard requirements are rejected. Ordinary
arithmetic between already-bound f32 and f64 arrays requires explicit conversion.
Destination bindings remain fixed. Different operand roles, such as integer
indices, Boolean masks and real values, retain operation-specific compatibility.
Encoded inputs retain their source dtype, and backend transfers preserve the
bound representation. Every attempted implicit cast, including lossless widening,
is an error at the earliest stage with enough information to detect it. A valid
explicit conversion follows its documented numerical policy without an additional
warning merely for performing the requested conversion. The
[math contract](STAGED-MATH.md#explicit-conversion-rules-and-diagnostics) records
the user rules and agreed enforcement stages.

For finite conversions in the new math API, integer-to-integer conversion is exact
or errors; real-to-integer conversion requires an integral value that fits.
Fractional conversion needs an explicit rounding operation. Floating targets
preserve values exactly where possible and otherwise round to nearest with ties
to even. Conversion overflow errors; underflow follows the rounding rule,
including subnormal values or zero. An optional exact-value requirement rejects
value changes. First binding uses the same floating-point rounding rule without
erasing known input dtypes. The
[conversion policy](STAGED-MATH.md#numerical-policies-explicit-conversions-and-rounding)
records these approved rules and the deliberate difference from legacy truncating
float-to-integer casts.

Arithmetic reductions use input representation for accumulation and result by
default. Explicit `accumulate_as::<Target>()` authorizes a different accumulator
representation without changing source objects; the result retains that selected
representation. Integer bounds cover partial sums as well as final results.
Multiplication precision remains distinct from accumulation precision. Parallel
reduction trees follow the scientific accuracy contract; stricter reproducibility
requirements must be declared and supported before execution. The
[accumulation contract](STAGED-MATH.md#numerical-policies-reductions-and-accumulation)
records the approved semantics and planned grammar.

Elementwise addition and Hadamard products require exact shapes. Broadcasting,
reshaping, singleton-axis removal and axis permutation are explicit. Matrix
products require matching inner dimensions, and existing destinations match the
result shape without automatic resizing. Scalar multiplication retains its
defined scalar action; adding a scalar to every tensor entry requires an explicit
broadcast. Broadcasts can be fused into consumers without expanded arrays but
never authorize casts or overlapping writes. Known shapes are checked during
preparation; data-dependent shapes are validated before affected execution. The
[shape contract](STAGED-MATH.md#shapes-compatibility-and-explicit-broadcasting)
records these approved rules. Reduction and contraction axes are explicit;
remaining axes retain their documented mathematical order. Public indexing
expresses mathematical and physical index sets independently of backend storage
addresses. The [axis contract](STAGED-MATH.md#axes-explicit-selection-and-mathematical-order)
records the approved result ordering and concrete indexing convention: one-based
defaults with explicitly declared alternative index sets. The
[logical compatibility contract](STAGED-MATH.md#logical-index-compatibility)
requires matching index sets and declared ordering, with compatible declared
spaces and bases. Names never cause implicit alignment. Construction/access
signatures remain implementation specification. Explicit
views borrow source elements without copying them; independent copies preserve
values, logical indices and representation with independent mutation. Automatic
packing and transfers must preserve these semantics and enter the resource plan.
The [view/copy contract](STAGED-MATH.md#views-copies-and-storage) records the
approved detailed semantics; selector/access signatures and lowering coverage
remain to be specified.
The [concrete math API draft](STAGED-MATH-API.md) and
[phased implementation plan](STAGED-MATH-IMPLEMENTATION.md) turn those contracts
into planned signatures, coverage and qualification gates. They do not claim
implemented mathematical kernels or a compile-checked public interface.

## Composition and effects

The shared protocol supports inputs, operations with explicit dependencies,
structured objects/multiple outputs, and references. Explicit destination selection
and named mathematical methods build operations. Each operation consumes its
destination adapter, requiring another explicit choice for the next operation.
User functions normally compose known definitions. New primitives
declare metadata and provide lowering/native implementations for supported targets.

Initialization composition follows the same rule: functions normally return
mathematical definitions, and `initialize` remains the terminal convenience for
creating ready state. The [extension direction](STAGED-MATH.md#initialization-composition-and-extension-direction)
reuses compute's existing operation lifecycle instead of introducing a second
initializer protocol. Routine API choices follow the agreed philosophy without
another approval round; material semantic or performance tradeoffs require review.

Initialization dependencies form an acyclic graph. Reusing a handle shares one
result per launch; it does not request a second random sample. Separate launches
share no mutable state. Random operations declare seed, method, stream identity
and index/attempt coordinates. Adding an unrelated node or changing scheduling
must not alter another stream. Independent samples use independent streams;
existing mappings remain versioned and protected by exact baselines.

An operation can contain an algorithm and bounded loops. Quantiles with an
explicit tie rule, rejection sampling, exact-count shuffling and variable-size
topology are operations; their internal work need not become millions of graph
nodes.

Persistent execution declares effects and order. Simultaneous assignments,
ordered Monte Carlo replacements, force accumulation and retained stochastic
state have distinct semantics. Feedback between timesteps belongs to executable
state/loops, not cyclic initialization dependencies. State-changing operations
cannot be deduplicated as pure values. Initialization returns ready state only
after success and releases partial resources on error. Stateful-step atomicity
belongs to its declared operation contract; arbitrary kernels do not promise it.

## Encoded inputs and persistence

| Route | Result and binding |
| --- | --- |
| Decode a definition | Restore operations, domains and parameters; binding may remain unresolved. |
| Attach deferred numerical input | Retain encoded data with shape, encoding and source dtype. Initialization decodes/adopts/converts under an explicit target policy. |
| Restore ready state/checkpoint | Materialize in the saved representation, preserving authoritative values, iteration, RNG state and other retained state. |

Encoded inputs retain owned/shared immutable bytes or a verified immutable source
whose lifetime covers materialization. Attaching bytes is not dtype binding.
Metadata is checked early; value validation can occur during decoding before
ready state is returned. Untagged formats need a documented policy or caller dtype;
source precision is not reliably inferable.

Checkpoints distinguish authoritative state from derived caches. Restoration
rebuilds caches/compiled machinery without resampling inputs or resetting clocks.
F32 defaults never reinterpret an f64 checkpoint. Conversion is separate from
faithful restoration.

Serialization is optional and attached to owning types/codecs. Portable operation
definitions need stable operation/codec identities and versions, parameters and
dependencies. Pointers, runtime Rust type IDs and arbitrary closures are not a
portable format. Math-owned Serde implementations stay with math-owned types
behind an optional feature; arithmetic traits have no Serde supertraits. Physical
checkpoint schemas and application file policy remain with their owners.

## Backends and performance

The backend consumes a bound numerical program and owns concrete buffers,
specialized kernels, scratch and synchronization. Preparation validates operation,
dtype and numerical-mode capabilities. An arbitrary Rust closure is not presumed
GPU portable. Unsupported targets are reported explicitly.

Inputs, intermediates and persistent state stay in backend-managed storage.
PiP manages required transfers. Observation/snapshot is an explicit synchronization
and materialization boundary; model execution does not require borrowed host
tensor slices after each operation. Placement policies can describe supported
mixed execution without manual array transport.

Core numerical loops remain primitive specialized code. Definition interpretation,
capability checks, dispatch and allocation stay outside them. Retained execution
needs compiled/native loop paths and reusable buffers. Launch/control work has
measurable cost: zero-cost claims apply to qualified core algorithms, not every
facade call. Measure cross-crate inlining, profiles, memory and full controllers.

The shared crate owns the execution protocol/lifecycle. Numeric lowering and
optimization belong to math/backend implementations. Reuse established graph
utilities such as [petgraph](https://docs.rs/petgraph/latest/petgraph/algo/fn.toposort.html).
[CubeCL](https://github.com/tracel-ai/cubecl) is the selected target for shared CPU
and GPU parallel kernel implementations, compilation, buffers and execution.
Hardware-specific specializations may differ; one programming model does not
establish equal performance on every target. Existing native Rust kernels and
frozen outputs remain qualification references. The new parallel stack uses
CubeCL; Rayon remains a concern of independent existing Workflow workloads.

CubeCL CPU compilation/launch cost, steady-state performance and operation/type
coverage still require qualification. The reviewed 0.11.4
[CPU capability table](https://github.com/tracel-ai/cubecl/blob/d092bd99b1323d58c3c58c042da237b46bb17dfd/crates/cubecl-cpu/src/runtime.rs)
does not list i128/u128, so full scalar coverage cannot be claimed for its parallel
backend without additional implementation. Direct Rust scalar support remains
independent. CubeCL's CPU runtime has its own global kernel worker pool and LLVM
JIT. The coordinated test branches implement exclusive CPU admission through
Workflow without applying its Rayon allocation to CubeCL workers. Production
PiP numerical dependencies remain unchanged; the new compute package enables
CubeCL only with its cpu feature.

[Burn Fusion](https://burn.dev/books/burn/advanced/backend-extension/) and
[Polars LazyFrame](https://docs.pola.rs/api/rust/dev/polars_lazy/index.html) are useful
references. Deferral alone does not delay numeric binding: Burn's generated
Fusion metadata, for example, needs output shape/dtype before reading tensor
contents. Small graph/execution crates such as computegraph remain design/source
references under the upstream policy above.

### Workflow integration

Workflow surrounds the staged stack as an independent experiment orchestrator.
It is not a fourth numerical layer. The dependency direction remains
staged-physics -> staged-math -> staged-compute -> optional CubeCL backend; direct
math users can omit physics and standalone users can omit Workflow entirely.

An application-owned ExecutionUnit connects Workflow's scientific lifecycle to
the chosen staged model or mathematical computation. A small application adapter
maps Workflow resource facts and observation boundaries to the staged runtime's
public contracts. No staged crate depends on Workflow; Workflow's core scheduling
contract needs neither mathematical/physical model internals nor CubeCL-specific
handles. Existing Workflow numerical dependencies are a separate migration concern.

| Owner | Responsibility |
| --- | --- |
| Workflow | Studies, captured inputs/software, seeds, task admission, operational budgets, cancellation, observations, durable results and reproduction |
| Application ExecutionUnit | Scientific controls, model composition, coordinated step and member completion |
| staged-physics / staged-math | Physical laws and numerical operations, representation constraints, kernels and owning value/checkpoint codecs |
| staged-compute / CubeCL | Binding and executable lifecycle, backend resources, resident buffers, kernel dispatch, synchronization and required transfers |

The proposed integration has one launch lifecycle:

1. Effect-free planning resolves the selected backend's capabilities and resource
   requirements from the captured launch inputs. It starts no workers or compiler.
2. Workflow admits the task and grants an enforceable resource lease. Unsupported
   allocation requests fail before initialization; runtime settings own operational
   policy, while model definitions own scientific/precision requirements.
3. Inside that lease, ExecutionUnit initialization binds the definition once,
   prepares its executable and materializes state. The unit retains the ready
   state, backend identity and explicit logical stream for subsequent steps.
4. Workflow invokes bounded coordinated steps. Before a successful return, the
   adapter checks completion of every authoritative output. Only then may it
   advance/expose the completed scientific iteration. Workflow handles scheduling
   and cancellation between complete steps; resources cannot be released while
   backend work remains in flight.
5. At selected observation boundaries the owning codecs materialize recorded
   values automatically. Workflow persists them and their provenance. Unrecorded
   intermediates stay resident; member inspection does not trigger transfers.

Models keep initialize/step semantics. They receive execution/input facts through
the application adapter, not scheduling or persistence internals. Standalone
launches supply equivalent execution resources directly. Backend and representation
selection are not repeated by Workflow after the object has been bound.

Scientific-Workflow 0.18.1 owns task admission, CPU pool allocation, observations,
durability and reproduction capture. An application-owned ExecutionUnit retains
its staged state and executable. Initialize backend resources during initialization;
preflight remains effect-free. Each successful step must complete and validate its
output buffers before advancing scientific time. In CubeCL 0.11.4 a plain sync
barrier does not report every failed output: use the buffer-aware completion
contract. Explicit logical stream ownership must survive replacement Rayon pools;
implicit per-thread streams do not establish stable task ownership.

The target Workflow boundary separates resource admission from worker execution.
Workflow grants a resource lease; the selected execution provider declares worker
ownership, sharing scope, required parallelism, supported limits/reconfiguration
and completion/error behavior. Workflow keeps cancellation, scheduling, allocation
accounting and provenance. The staged-compute adapter owns kernel execution and
backend resources. Provider dispatch occurs at launch/step boundaries, outside
numerical loops. Backend-specific types stay out of Workflow's scientific unit
contract and client-only builds.

| Execution provider | Worker ownership | Allocation contract |
| --- | --- | --- |
| CubeCL CPU (staged target) | CubeCL's process-wide compiled-kernel pool | Shared backend resource; no task-private resizing or caller-pool injection in the reviewed 0.11.4 API |
| CubeCL CUDA (staged target) | Backend device/streams plus declared host work | Device admission and buffer-aware completion, with host CPU work accounted separately |
| Existing native Workflow workloads | Workflow's task-private Rayon pool | Existing fixed allocation, or safe-boundary resizing for units that declare thread-count invariance |

CubeCL's pool is a compiled-kernel scheduler, not a general Rust closure executor.
Its dispatcher starts workers for the active CPU set and can grow when a kernel's
cube barrier requires more concurrent units. A Rayon install call does not move
that work into Rayon. Conversely, ordinary Rayon algorithms cannot be submitted
to CubeCL's kernel pool. These are different execution implementations under one
resource authority, not interchangeable pool handles. See the reviewed
[threadpool](https://github.com/tracel-ai/cubecl/blob/d092bd99b1323d58c3c58c042da237b46bb17dfd/crates/cubecl-cpu/src/compute/threadpool/mod.rs)
and [dispatcher](https://github.com/tracel-ai/cubecl/blob/d092bd99b1323d58c3c58c042da237b46bb17dfd/crates/cubecl-cpu/src/compute/threadpool/scheduler/dispatcher.rs).

With the current CubeCL CPU implementation, conservative in-process admission
reserves the backend's whole allowed CPU set and excludes competing numerical
work until checked completion. This bounds competing allocations, not the number
of CubeCL OS threads. Strict task-specific limits or independently partitioned
CubeCL CPU tasks require an upstream executor/resource hook or isolated worker
processes with OS-enforced CPU boundaries established before backend startup.
Capability validation must reject unsupported allocation promises. CubeCL's
barrier concurrency requirements must remain satisfiable under any such limit.
The target Workflow resource request therefore describes CPU capacity, backend
sharing/exclusivity and, for GPUs, device identity and declared memory needs.
Provider capabilities determine which limits can actually be enforced. Reports
distinguish reserved capacity, active tasks and worker counts; they must not label
every CubeCL task as owning its own full pool. The coordinated test branches
implement `ExecutionUnit::COMPUTE`, `ComputeRequirement::ExclusiveCpu` and an
opaque `CpuAllocation` lifetime token. GPU resource requests remain a proposal;
they are not part of the released Workflow 0.18.1 API.

Users select the execution backend once in launch options. Workflow resolves its
provider and resource lease automatically; model code retains initialize/step
semantics and never moves data or selects a second thread pool. A native operation
used alongside CubeCL must have an explicit CPU allocation; it cannot silently
start another machine-wide pool. Only providers supporting reconfiguration can
participate in automatic per-task resizing.

Recorded GPU payloads need math-owned optional serialization with automatic
readback at selected observation boundaries. Member inspection stays side-effect
free. Raw device handles are not portable checkpoints, and cloning a buffer handle
does not establish an independent scientific snapshot. Restore authoritative
values and representation; rebuild executable and device resources separately.

Workflow currently admits CPU threads, not GPU devices or VRAM. Concurrent GPU
units need an explicit operational admission policy before shared-device scheduling
is qualified. Keep GPU resource policy with Workflow and backend execution with
staged-compute. Configure CubeCL's process-wide settings/cache environment once
before concurrent tasks; never switch the global environment per unit or use an
uncaptured ambient cubecl.toml as scientific policy. Cache files stay outside
authored input trees. Reproduction needs explicit backend/compiler/device/numerical
provenance and declared dynamically loaded libraries; an ldd-only closure does not
capture all runtime-loaded CUDA/compiler libraries.

The published CubeCL 0.11.4 default LLVM GPU lowering permits FMA contraction.
Contraction is compatible with the scientific-accuracy contract below; different
floating bits alone do not disqualify a backend. Actual kernels still need accuracy,
invariant and performance qualification. The host integration probes did not run
GPU kernels or establish their scientific accuracy. Optional backend features
must remain absent from scalar-only and Workflow client-only builds.

## Completeness and evidence

The architecture must express established downstream semantics:

- OmniFluid: coupled mass/inverse-mass/velocity, reflected jittered positions,
  variable topology and spring properties, physical phases and exact restoration.
- DSES: categorical sampling, exact composition, spatial overrides, histograms,
  ordered replacement, compact lifetime-safe counts and separate FFT precision.
- Fandong: rejection-sampled thresholds, strict cutoffs/quantiles with tie rules,
  fixed topology, simultaneous updates, stable IDs and independent exact integer
  Ising fields, energy and recurrence controls.

The numerical contract is scientifically acceptable accuracy, replacing the
earlier requirement of exact floating equality within each precision. Native CPU
and device paths may use FMA, fusion, different reduction trees and appropriate
device math when their errors meet the model's requirements. This permits
optimizations; it does not authorize changing update laws, prescribed phase/event
order, domains, integer/count semantics or RNG identity.

Acceptance belongs to the operation/model and its observables. Use established
absolute/relative error bounds, conservation/error budgets, or statistical
comparisons where appropriate. Chaotic or stochastic models can require observable
or ensemble comparisons instead of pointwise trajectory agreement. Define those
criteria from the science before qualification; there is no universal epsilon.
Floating results near a threshold may produce different trajectories even when
the comparison rule is preserved; assess their scientific impact. Exact tests
remain useful for discrete semantics, serialization and declared deterministic
replay. RNG mappings remain versioned; transformed floating samples need not have
identical bits across backends.

[Stored complete outputs](../tests/migration/baselines/README.md) remain immutable
references without rebuilding historical implementations. The existing frozen
runner retains its exact native-migration checks; a floating-bit mismatch is
diagnostic evidence, not automatic scientific rejection of a new backend.
Backend acceptance needs separately declared scientific comparisons. Legacy f64
and separately qualified native f32 outputs remain distinct. Independent references,
scientific invariants and normal tests remain necessary. This is the proposed target
design; no package extraction or numerical implementation is claimed by this
documentation change.
