# Deferred initialization refactor plan

Status: proposed implementation sequence. The current test branch provides
native typed kernels and model preparation; the shared definitions and deferred
initialization described here are not implemented yet.

## Contract

Users describe mathematical values, shapes, initialization and model rules before
selecting machine representations. A root definition's `initialize(options)`
consumes the definition, resolves representation/backend requirements, executes
initialization and returns ready state. Constructors and builder methods compose
recipes without generating numerical state. Existing concrete APIs remain usable.

- Scalar, tensor, spatial and model definitions are independently usable. Lower
  layers never depend on a model, workflow, serialization or application policy.
- Mathematical domains remain meaningful before binding: integers, counts,
  reals, complex values and discrete labels/flags are distinct from storage widths.
- A shared definition node has one binding and one result per initialization.
  Reusing an immutable handle shares that initial value. Separate launches own
  independent mutable state; independent random samples require distinct streams.
- Each object binds once before its first representation-sensitive computation.
  Child operations receive resolved bindings. Requirements conflict explicitly;
  there is no hidden widening or retry after partial initialization.
- Default real arithmetic remains f32, with f64 available when required. Integer
  widths use bounds covering the entire object's lifetime, not just initial data.
  Unknown ranges require declared bounds, a conservative representation or checked
  failure. No inference policy promises automatic dynamical error estimation.
- Initialized objects retain explicit consuming casts and independent clone-as
  operations. Widening an existing rounded value cannot recover lost precision.
- Definitions allocate metadata; imported buffers may already exist. PiP does not
  allocate and fill numerical state merely to construct a deferred expression.
- Numerical loops use concrete specialized kernels. Planning, capability checks
  and representation dispatch happen outside element/update loops. Existing
  native arithmetic, traversal, reductions, RNG coordinates and rounding points
  are preserved where exact compatibility is required.

The initialization grammar is `Input`, `Operation(parameters, dependencies)`,
`Object(named components)` and `Reference`. Arithmetic provides convenient syntax
for operations. Operations can return structured/multiple outputs, determine
output sizes from earlier values, and contain bounded algorithms such as rejection
sampling. Cycles in initialization dependencies are errors. Persistent updates,
continuation runs and orchestration remain execution/application concerns.

## Implementation sequence and acceptance gates

| Step | Change | Required gate before continuing |
| --- | --- | --- |
| 0. Freeze evidence | Preserve complete expected results, provenance, dependency inputs and timing samples in Git. Add candidate-only comparisons. | All retained payloads verify against their pinned hashes; current candidates pass without building old source. |
| 1. Establish the shared contract | Specify definition identity, dependencies, input ownership, binding constraints, the definition-to-ready transition, errors and extension boundaries. Implement the first thin end-to-end slice in an independent workspace crate with a provisional API. | A standalone consumer initializes custom values without depending on PiP; scalar arithmetic, a shared random tensor dependency and a restored typed input demonstrate the contract through PiP adapters. |
| 2. Extract the mathematical foundation | Move domains and shared expression definitions below `formulation`. Define domain promotion and result rules, predicates and shape metadata. Keep legacy primitive semantics behind existing concrete APIs. Move persistence requirements and integration-specific hooks out of foundational arithmetic. | Scalar-only expressions initialize without tensors/models; all supported integer widths, f32/f64 and complex domains remain covered; legacy fixtures remain exact. |
| 3. Add shared definition identity and planning | Provide typed immutable handles, explicit dependencies, multiple outputs, metadata validation and a planner. Separate definition/ready-state types. Keep compiler, planner internals and storage adapters private or `pub(crate)`; expose only deliberate extension contracts. | Shared nodes initialize once; incompatible bindings and cycles fail; independent launches share no mutable state; no unintended cross-layer imports. |
| 4. Deliver the first complete CPU slice | Implement scalar/tensor `initialize`, imported values, constants, ranges/grids, expressions, broadcasting, predicates and explicit seeded distributions. Resolve once, lower to existing f32/f64/integer kernels and allocate outputs/scratch deliberately. | Natural scalar/tensor examples compile independently; no numerical state generation during definition; exact native arithmetic and RNG tests pass; no warmed-loop allocations/element dispatch. |
| 5. Complete algorithmic initialization | Add reductions, selection/quantiles with explicit ties, histograms, exact-count placement/shuffling, indexed gather/scatter with conflict rules, bounded rejection and topology construction. Support data-dependent output allocation. | DSES and fandong initialization policies are expressible, preserve stable identities/counts and strict decisions, and reproduce frozen traces in each precision. |
| 6. Compose stateful objects and restoration | Add particle/spatial/model definitions, coupled fields and derived caches. A root call plans children together. Accept restored authoritative state, clocks and RNG state; rebuild caches without resampling. Retain initialized components through explicit input/adoption rules. | OmniFluid mass/inverse-mass/velocity and position/topology dependencies work; restore/continue matches uninterrupted execution; composed and standalone initialization agree. |
| 7. Migrate downstream adapters | Move DSES, OmniFluid and fandong construction to definitions, one repository at a time. Keep scientific rules, workflow ownership, persistence and configuration with their applications. Preserve exact independent integer Ising controls. Show before/after core code for review. | Complete frozen comparisons and each repository's normal release checks pass. Compare preparation, initialization, retained updates, observation, casting, memory and allocations separately. |
| 8. Establish the backend boundary | Make operation capabilities and buffer ownership/residency explicit. Implement the CPU contract first and then qualify GPU operations incrementally. Observations/snapshots express required synchronization; PiP manages transfers. | Unsupported operations fail during capability checking, without silent fallback. Each GPU operation has a declared numerical contract and measured transfer-inclusive benefit. GPU implementation is a later milestone. |

Each step is a checked test-branch milestone. Do not combine arithmetic changes,
storage changes and downstream scientific changes into an unexplained migration.
The retained baseline is an oracle; passing the old API beside a newly added API
alone does not qualify the new API. Adapters must actually exercise the new path.

## Standalone shared crate

Develop the shared contract first and validate it immediately with minimal usable
machinery. The first implementation should live in a standalone workspace crate
(working name `deferred-core`; package name/availability is not decided). Start
with a provisional API and stabilize independent versioning after the vertical
slices establish the boundary. This planning commit does not create or publish it.

| Owner | Responsibilities |
| --- | --- |
| Shared crate | Typed definition handles and identity; explicit dependency/composition protocol; binding/validation lifecycle; dependency ordering and cycle errors; input ownership contracts; returning ready outputs and initialization failure cleanup. |
| PiP adapters | Mathematical domains and promotion; precision and lifetime-bound policies; numerical expressions, samplers, geometry, particles and scientific state invariants; domain-specific input and checkpoint codecs. |
| Backend adapters | Concrete buffers and kernels, memory residency, transfer/synchronization rules, compilation/cache implementation and capability declarations. Initially route to qualified native CPU kernels. |
| Applications/Workflow | File acquisition and verification, checkpoint locations and retention, orchestration, scientific experiment policy and named seed provenance. |

The shared crate must not depend on PiP, its `Scalar` trait, concrete tensors,
particle models, Serde, Rayon or a GPU API as mandatory prerequisites. Numeric
domains and dtype choices are supplied by PiP adapters through declared metadata
and binding policy. It must support heterogeneous outputs without a tagged value
interpreter inside numerical loops. Backend and policy selection belongs at the
root boundary; child initialization uses the resolved context.

Specify these contracts before expanding machinery: immutable recipe identity and
per-launch sharing; owned versus borrowed/encoded inputs and their lifetime;
known and value-dependent metadata; binding constraints and conflicts; a consumed
definition yielding independently owned ready state; supported-operation checks;
and errors that identify the input or operation. Then prove them with three PiP
slices: a scalar expression, composed tensor sampling with a shared dependency,
and a typed checkpoint/import. The independent consumer should exercise custom
value types and dependencies without mathematical/scientific imports.

Pure definition composition is shared. Stateful execution phases remain explicit:
simultaneous updates, ordered forces, recurrence and feedback across timesteps do
not become cyclic initialization graphs. The common lifecycle does not imply
one universal numerical algorithm or one universal checkpoint schema.

Serialization is an optional adapter capability. Encoded operation definitions
need stable operation/codec identities and versions; in-memory Rust type IDs,
pointers and arbitrary closures are not a portable wire format. Existing PiP
typed-state formats remain domain-owned. A source dtype can be known before the
target binding, and a ready checkpoint retains its existing binding.

Evaluate existing graph/compiler/runtime pieces below before implementing their
corresponding machinery. Keep the PiP-facing lifecycle small and use the frozen
results to qualify every replacement. Independent layer use and unchanged warmed
kernel costs are acceptance requirements for the crate boundary itself.

## Established patterns and reusable libraries

The general pattern is deferred execution. Representing a computation as data and
specializing/executing it in a later stage is staged programming; the numerical
surface is an embedded DSL with an intermediate representation (IR). Deferred
materialization describes retaining encoded input until numerical storage is
needed. Ordinary Rust iterator adapters demonstrate the simpler lazy-composition
pattern ([standard library](https://doc.rust-lang.org/std/iter/)). Deferred
execution alone does not imply delayed dtype selection or a portable GPU compiler.

Evaluate reusable pieces before implementing the planner/backend milestones:

| Candidate | Verified capability | Evaluation boundary for PiP |
| --- | --- | --- |
| [Polars LazyFrame](https://docs.pola.rs/api/rust/dev/polars_lazy/index.html) | Expressions build a logical plan executed at `collect`; lazy data readers exist. | A useful public-API/planning example. Its domain is tabular queries; scientific state initialization still needs PiP's contracts. |
| [Burn Fusion](https://burn.dev/books/burn/advanced/backend-extension/) | Registers tensor operations lazily and supports custom backend extensions and structured outputs. | Assess reuse for tensor execution. Generated Fusion metadata requires shapes/dtypes and non-tensor results before reading tensor contents, so value-dependent topology needs additional handling. |
| [CubeCL](https://github.com/tracel-ai/cubecl) | Rust kernel language extension, JIT compilation and CPU/GPU runtimes with specialized generic kernels. | A GPU/backend candidate. Check scalar-width capabilities, RNG mapping, exact arithmetic order, reductions, transfer ownership and measured overhead against retained baselines. |
| [petgraph](https://docs.rs/petgraph/latest/petgraph/algo/fn.toposort.html) | Topological ordering and cycle detection for dependency graphs. | A possible planning utility; it does not supply numerical domains, kernels or buffer residency. |

This is a source-based shortlist, not an adoption decision or completed numerical
qualification. Keep the existing qualified CPU kernels as the first execution
target. PiP owns the small mathematical/scientific contract and assesses reusable
graph/compiler/runtime components through bounded prototypes. No new library
dependency is introduced by this planning milestone. Record the choice before
committing the corresponding implementation milestone.

## Public ergonomics and extension rules

The proposed user lifecycle is `definition.initialize(options)` followed by the
ready object's ordinary operations (`step`, `advance`, observations). Existing
`prepare` users receive an additive migration path; remove no concrete API during
qualification. Final names and signatures are reviewed with compiling examples
at each layer rather than introducing all speculative constructors at once.

Object definitions contribute initialization operations to one shared plan. Most
custom initializers are ordinary functions composing known operations. A new
primitive declares mathematical input/output domains, shape/bounds, dependencies,
RNG behavior and supported backends, then supplies specialized kernels. Arbitrary
Rust closures are not automatically GPU portable. Low-level kernel extension
contracts are separate from the ordinary recipe interface.

Imported data preserves source precision/provenance and has an explicit conversion
policy for the target binding. Application-owned code reads and verifies files;
PiP consumes validated numerical inputs. Checkpoint state supersedes fresh-value
recipes for restored fields. Rebuilding scratch or compiled machinery must not
reset the authoritative iteration or random stream.

Deserialization has three contracts. Decoding a definition restores mathematical
domains, parameters and recipes while leaving execution representation unresolved.
Importing a materialized numerical array requires its source dtype; target
conversion may remain deferred. Restoring a ready object/checkpoint binds it
immediately to its saved representation, preserving clocks, RNG state and existing
rounded values. The f32 default never silently reinterprets an f64 checkpoint.
Existing bound inputs are adopted when compatible; requested conversion is
explicit and produces a new object. Untagged formats require a documented decoding
policy or caller-supplied dtype; source precision cannot be inferred reliably.
Generic interchange and persistence remain above scalar arithmetic. Include
definition/state round trips, legacy decoding and explicit conversion in each
layer's acceptance tests, preserving current wire-schema compatibility.

Provide an explicit deferred-input decoding path: read shape, mathematical domain,
encoding and source dtype metadata, and attach the encoded numerical payload to
the definition. Retain owned/shared immutable bytes or an application-verified
immutable source whose lifetime covers initialization. `initialize` resolves the
target binding and decodes values into backend-managed storage; validation errors
identify the affected input/field. Attaching bytes is not representation binding.
Existing eager deserializers remain available, including direct restoration of
ready state in its saved dtype. Scalar parameters may be decoded as definition
metadata without materializing a numerical tensor or model state.

## Qualification and stored baselines

Use [the frozen regression runner](../tests/migration/baselines/README.md) for
routine candidate comparisons. It never builds historical source and never
rewrites expected results. Complete compressed outputs allow a first differing
field/index to be reported, not merely a checksum mismatch. The historical
[downstream qualification](DOWNSTREAM-QUALIFICATION.md) retains matched old/new
performance samples and the original correctness provenance.

The exactness contract is equality within each precision. Old f64 applications
provide the f64 compatibility oracle; native f32 has its own qualified regression
outputs and independent references. Do not compare f32 against f64 as an equality
gate. Recorded CPU results do not promise bit equality on every future GPU/CPU.

Add initialization-specific tests as each new behavior arrives: shared versus
independent random nodes, domain promotions, invalid bounds/ties, dynamic shapes,
partial-failure cleanup, imported state, restoration and explicit casts. Baselines
do not replace independent scientific invariants or normal repository tests.

Recorded timing distributions are historical performance references tied to the
compiler, hardware, profile, work and worker count. Candidate-only timing checks
report comparisons and metadata; substantial or noisy changes require controlled
investigation. A stored time is not a universal hard CI threshold. Measure launch
cost separately from retained kernels; the zero-cost target applies to abstraction
overhead in core algorithms, not to planning and initialization themselves.

Preserve fixtures, sources and compact evidence in Git. Remove only disposable
build trees and regenerable run outputs after verified snapshots are retained.
