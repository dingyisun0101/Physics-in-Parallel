# Target architecture: definitions and specialized execution

Status: complete target-design proposal, replacing the earlier incremental
initialization plan. These are desired contracts, not APIs already implemented
or a sequence of intermediate migrations. Numerical baselines are retained
separately.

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
to an optional backend in staged-compute. The caller owns CPU thread pools.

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
machine-width parameters throughout user code. Integer plus real produces real;
predicates produce Boolean values; mathematical square root has a real result
on its admissible domain. Integer square root, rounded division and modular
arithmetic have explicit semantics. Storage width does not choose the meaning
of an operation. Existing concrete APIs retain their documented native semantics;
adopting a new mathematical-domain API must not disguise a changed equation.

For the new mathematical frontend, integer `/` yields a real expression;
`floor_div`/Euclidean division explicitly request an integer result. Invalid real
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
guarantee. Integer bounds cover the entire lifetime. Unknown/unbounded growth
requires declared bounds or an explicit overflow policy; initial observed values
alone cannot establish a minimal permanent width. Value-dependent output sizes
can be allocated after dependencies run without reconsidering dtype.

Imported ready state is already bound. Composition adopts it when compatible or
requires explicit conversion; checkpoints are never silently rebound.

## Composition and effects

The shared protocol supports inputs, operations with explicit dependencies,
structured objects/multiple outputs, and references. Expression syntax builds
operations. User functions normally compose known definitions. New primitives
declare metadata and provide lowering/native implementations for supported targets.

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
utilities such as [petgraph](https://docs.rs/petgraph/latest/petgraph/algo/fn.toposort.html)
and the caller's [Rayon pool](https://docs.rs/rayon/latest/rayon/struct.ThreadPool.html).
The first CPU implementation retains specialized native Rust kernels. CUDA
adapters can reuse [cudarc](https://docs.rs/cudarc/latest/cudarc/driver/index.html)
or [CubeCL](https://github.com/tracel-ai/cubecl) rather than rebuilding their driver,
compiler and runtime machinery. No new backend dependency is adopted by this
document. CubeCL's CPU runtime has its own global worker pool and LLVM JIT, so it
does not currently satisfy Workflow's caller-owned CPU pool contract.

[Burn Fusion](https://burn.dev/books/burn/advanced/backend-extension/) and
[Polars LazyFrame](https://docs.pola.rs/api/rust/dev/polars_lazy/index.html) are useful
references. Deferral alone does not delay numeric binding: Burn's generated
Fusion metadata, for example, needs output shape/dtype before reading tensor
contents. Small graph/execution crates such as computegraph remain design/source
references under the upstream policy above.

### Workflow and optional CubeCL integration

Scientific-Workflow 0.18.1 owns task admission, CPU pool allocation, observations,
durability and reproduction capture. An application-owned ExecutionUnit retains
its staged state and executable. Initialize backend resources during initialization;
preflight remains effect-free. Each successful step must complete and validate its
output buffers before advancing scientific time. In CubeCL 0.11.4 a plain sync
barrier does not report every failed output: use the buffer-aware completion
contract. Explicit logical stream ownership must survive replacement Rayon pools;
implicit per-thread streams do not establish stable task ownership.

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
It is not a qualified implementation of our exact per-precision numerical
contract. A strict adapter must establish the required rounding, reduction and
RNG behavior against the stored baselines before acceptance. Optional backend
features must also remain absent from scalar-only and Workflow client-only builds.

## Completeness and evidence

The architecture must express established downstream semantics:

- OmniFluid: coupled mass/inverse-mass/velocity, reflected jittered positions,
  variable topology and spring properties, physical phases and exact restoration.
- DSES: categorical sampling, exact composition, spatial overrides, histograms,
  ordered replacement, compact lifetime-safe counts and separate FFT precision.
- Fandong: rejection-sampled thresholds, strict cutoffs/quantiles with tie rules,
  fixed topology, simultaneous updates, stable IDs and independent exact integer
  Ising fields, energy and recurrence controls.

The numerical contract is exact equality within each precision. Preserve operation
and reduction order, RNG mapping and rounding points. Fusion, reassociation or
device math cannot silently weaken it. Backend operations require qualification
for their declared mode; a backend name promises no universal cross-hardware bit
equality.

[Stored complete outputs](../tests/migration/baselines/README.md) provide the oracle
without rebuilding historical implementations. Legacy f64 and separately qualified
native f32 outputs remain distinct. Independent scientific invariants and normal
tests remain necessary. This is the proposed target design; no package extraction
or numerical implementation is claimed by this documentation change.
