# Representation-independent numerical API

This document specifies the CPU test-branch migration from the immutable
`4.2.0-alpha` baseline, commit `9108e4af6d1eae5f574e8ef6dcd98f3716cc5f2e`.
It is a contract and implementation checklist, not a GPU availability claim.

The [target architecture](TARGET-ARCHITECTURE.md) reconsiders shared execution,
independent mathematics and physics packages as a complete design. Numerical
qualification uses [stored baseline results](../tests/migration/baselines/README.md).
Its numerical policy now accepts scientifically acceptable floating differences
across backends. The exact CPU migration gates below retain their original
regression scope; they are not a blanket bit-equality requirement for new backends.

## Use the layer you need

Model preparation is optional. Each public layer remains directly usable:

| Need | Import | Example |
| --- | --- | --- |
| Numbers only | `math::scalar::{Scalar, Complex, Number}` | [Scalar-only calculation](../examples/scalar_only.rs) |
| Concrete arrays and algebra | `math::{Tensor, Matrix, VectorList, Backend}` | [Tensor and matrix guide](guide/4-tensors-matrices-and-vectors.md) |
| Explicit randomness | `rng::{ResolvedRng, IndexedRng, RngMethod}` | [Randomness guide](guide/5-randomness-and-sampling.md) |
| Geometry and pairing | `space` | [Spatial guide](guide/6-spaces-lattices-and-pairs.md) |
| Particle state and dynamics | `models` | [Dynamics guide](guide/8-forces-integration-and-thermostats.md) |
| Representation-independent models | `formulation` | The example below |

Scalar code can use ordinary primitive numbers and `T: Scalar`. It needs no
tensor, model, preparation or thread pool. `Number` is useful when a setup value's
representation will be chosen later; it is not a required wrapper for arithmetic.
Existing `math::{Scalar, Complex, Number}` imports also remain valid.
Independent use means independent API entry points within the same crate;
Cargo does not yet offer separate scalar-only dependency features.

[Layer boundaries](LAYERS.md) describes the enforced implementation scopes.

## Available on the test branch

```rust
use physics_in_parallel::prelude::basic::*;

let geometry = SquareLatticeGeometry::periodic(&[64, 64])?;
let mut model = Model::new();
let density = model.field("density", &[64, 64], vec![0.0; 64 * 64])?;
let count = model.counts("observations", &[1], [0])?;
let model = model
    .evolve(density, density + 0.1 * laplacian(density, &geometry))
    .evolve(count, count + 1);

let mut run = model.prepare_with(Representation::F32.with_count::<u32>())?;
run.advance(100);
let density_values: &Tensor<f32> = run.field(density)?;
let count_values: &Tensor<u32> = run.field(count)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Omit `prepare_with` and call `prepare()` for f32 reals/complex components,
i64 signed integers and u64 counts. `with_integer::<i8/i16/i32/i64/i128/isize>`
and `with_count::<u8/u16/u32/u64/u128/usize>` select representations only at
this boundary. Values that do not fit are rejected before execution.
`integers`, `counts` and `complex` describe mathematical domains; they are not
separate algorithm families. `field` is the ordinary real-valued default.
Construction accepts arrays, vectors and borrowed slices of primitive numbers.

Factories can hide expression types while leaving precision selection to their
caller. Application-owned drivers can accept `S: Prepared`:

```rust
use physics_in_parallel::formulation::{Field, Formulation, Model, ModelError, Prepared, Representation};

fn relaxation() -> Result<(impl Formulation, Field), ModelError> {
    let mut model = Model::new();
    let x = model.field("x", &[1], [1.0])?;
    Ok((model.evolve(x, 0.99 * x), x))
}

let (model, x) = relaxation()?;
let mut run = model.prepare_with(Representation::F32)?;
run.advance(10);
let value: f32 = run.field(x)?.get(&[0])?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`Formulation` and `Prepared` are sealed public contracts. Internal compiler,
storage and execution types do not appear in the bounds application code needs.
Import `Prepared` for its methods, or use `prelude::basic::*`.

This first slice implements dense fields, static `+ - * /` expressions,
simultaneous assignments, scalar real lattice Laplacians, preparation and typed
read-only observation. It supports f32/f64, every primitive integer width and
both complex widths. Setup `Number` values preserve 128-bit integers directly;
no intermediate f64 is involved in integer-to-integer binding. Arithmetic inside
prepared loops uses ordinary primitive scalar semantics, including the existing
integer division and build-profile overflow behavior. There is no automatic
arbitrary-precision arithmetic or implicit cross-domain promotion.

All pre-existing concrete APIs remain available. **This is not yet complete
preparation support for every existing PiP algorithm.** The following table
separates the delivered surface from the proposed remaining migration.

| Layer | Delivered | Next proposed API (not implemented) |
| --- | --- | --- |
| Scalar foundation | One existing `Scalar`; exact setup `Number`; real/integer/count/complex binding | Broader expression functions (`sqrt`, `conj`, norms) preserving existing scalar semantics |
| Containers | Concrete tensor families unchanged; dense mathematical fields and typed borrowing | Field constructors from existing dense/sparse tensors, matrix/vector views and explicit storage policy |
| Algebra | Static elementwise expressions and existing SIMD dispatch for field/field arithmetic | `matmul(a, b)`, reductions and reusable lowered intermediates |
| RNG/sampling | Existing explicit seeded/indexed API unchanged | `random(distribution, stream.at(step, index))` expressions with prepared dtype-specific mapping |
| Geometry | Existing topology/boundaries unchanged; prepared f32/f64 scalar Laplacian | Prepared continuous boundaries, neighbors and interleaved stencil components |
| Particles | Heterogeneous `PhysObj`; native f32/f64 forces, integration, thermostats, sampling and boundaries | `model.particles(...)` handles with canonical real columns and independent integer/flag attributes |
| Dynamics | Existing forces, integrators and thermostats unchanged | Explicit ordered `phase` / `then` composition over particle handles; parameters bind at preparation |
| Discrete updates | Simultaneous field assignment; all integer widths | Ordered pair replacement and scatter/reduction primitives with explicit conflict policies |
| Execution | CPU; caller-owned pool; no allocation in warmed tested updates | `prepare_on(device, representation)` with capability validation before execution |
| Observation | Borrowed typed CPU tensors, existing schema-v2 Serde unchanged | Owned snapshots/checkpoints and residency-aware observations for devices |

## Proposed complete API shape

The remaining layers should follow the same boundary, rather than making users
thread scalar parameters through every model type. These are design sketches,
not callable signatures on this branch:

```text
model.field / integers / counts / complex / particles     mathematical state
model.evolve(target, expression)                          simultaneous field rule
model.phase(...).then(...)                               explicitly ordered rules
model.prepare()                                         default CPU specialization
model.prepare_with(representation)                       explicit precision
model.prepare_on(device, representation)                 later device selection
run.advance(n)                                          execute retained state
run.field(handle)                                       typed CPU borrow today
run.observe(selection) / checkpoint()                    later residency boundary
```

The proposed algebra/RNG/particle/discrete surfaces should compose numerical
handles from that same model (schematic API, not available functions):

```text
product = matmul(left_matrix_field, right_matrix_field)
stream = model.stream(resolved_rng, application_domain)
noise = random(distribution, stream.at(step, site, component))

particles = model.particles(name, canonical_initial_state)
springs = model.spring_network(particles, pairs, laws)
model = model.phase("step", (
    clear_acceleration(particles),
    spring_force(springs, particles, selection),
    semi_implicit_euler(particles, dt),
    reflect(particles, bounds),
    langevin(particles, temperature, friction, stream),
))

model = model.ordered_pairs(sampler, replacement_rule)      DSES event semantics
model = model.evolve(spins, strict_threshold(graph_sum(spins), decision_fields))
                                                         fandong simultaneous rule
```

No particle law or sampler needs a public `f32` type parameter in that surface.
Integer IDs/counts/decision fields remain independently represented. Topology,
storage (`Backend::Dense` / `Sparse`) and execution device are distinct choices.
The sampler still supplies its original global event order and random coordinates;
parallelism is allowed only when the explicit numerical contract permits it.
Application-owned FFTs, statistics, mask implementations and GLV solvers need their
own precision contracts even when PiP supplies their state or primitive kernels.

Particle phases must state clear-acceleration, force accumulation, integrator,
boundary and thermostat order. Preparation should bind the existing scientific
algorithm, not infer or reorder those choices. DSES's sequential pair events
must have a distinct explicit ordered phase; they cannot be lowered to the
simultaneous `evolve` rule. Fandong's decision-equivalent integer fields must
remain distinct from its analytic real observables.

A future GPU preparation owns residency and reusable buffers for the whole run.
`advance` does not copy host/device arrays. An observation or host callback is
the explicit synchronization boundary. Preparation rejects unsupported kernels
and scalar widths with a concrete capability report; it must not silently move
individual operations to the CPU. Backend execution errors, asynchronous
completion and borrowed-device observations need a separate reviewed contract
before GPU support is exposed. The present infallible synchronous CPU `advance`
must not be advertised as that completed GPU contract.

Public roots remain `math`, `rng`, `space`, `models`, `threading`, with
`formulation` supplying the representation-independent composition layer.
Low-level users can still write generic `T: Scalar` kernels. Ordinary users
select a profile value and let Rust infer specialized implementation types.

## Remaining migration sequence and acceptance gates

1. Freeze the immutable release, consumer revisions, locks and small numerical
   probes. Keep these independent of the candidate implementation.
2. Deliver the additive preparation/scalar/field/lattice slice on the test branch.
   Require exact old/new probes, independent f32 references, allocation checks,
   SIMD reuse and equal-dtype steady-state measurements.
3. Generalize one existing numerical family at a time: scalar functions and
   algebra, then real geometry, random fills, canonical particle state, forces,
   integration and thermostat arithmetic. Existing f64 entry points delegate
   only after their old/new checks pass. Do not rewrite scientific kernels in
   parallel with changing scalar representation.
4. Add ordered pair events, reductions and scatter policies against DSES and
   fandong fixtures. Require exact state/count/decision comparisons; statistical
   agreement alone cannot replace replay or threshold equivalence.
5. Migrate representative consumer models using the prepared API and measure
   end-to-end cost. Full f32 support is accepted only when all numerical layers
   in each selected model execute in f32, with independent accuracy criteria.
6. Add a device capability/residency contract and one GPU kernel family. Compare
   explicit CPU/GPU observables and transfer-inclusive cost before expanding.

Each gate records evidence in [migration qualification](MIGRATION-QUALIFICATION.md).
No downstream cutover, release publication or GPU claim follows from a build alone.

## User contract

Describe mathematical quantities and updates first. Select their machine
representations at preparation. Execute concrete, specialized arithmetic.
Existing concrete CPU entry points retain their behavior and wire formats.

The normal route is `Model` → `prepare` / `prepare_with` → `advance` → typed
observation. Numerical preparation is not experiment orchestration: Workflow
continues to own studies, scheduling, capture, persistence policy and retention.

Scalar capabilities and expression implementation types are machinery, not
choices required of an ordinary model author. Integer counts, signed integer
quantities, real fields and complex quantities retain their mathematical roles.
Changing a width never silently changes the meaning of division, square root,
overflow, casting, boundary resolution, update ordering or random coordinates.

## Abstraction layers

| Layer | Public contract | Compatibility requirement |
| --- | --- | --- |
| Numbers | One `Scalar` contract; setup numbers retain integer inputs exactly. Internal capabilities describe valid algorithms. | Preserve all existing primitive and complex scalar semantics. |
| Representation | One preparation profile chooses real, integer and count representations. New preparation defaults to f32. | No per-element dtype switches, boxing or implicit promotion in execution. |
| Containers | Existing `Tensor`, `Matrix`, `VectorList` remain the concrete numerical values. Model field handles carry domain and identity, not a width. | Keep shape, backend, output reuse, indexing and existing signatures. |
| Algebra | Build typed scalar expressions from field handles and numbers. Preparation lowers them into concrete arithmetic. | No interpreted expression tree in the numerical loop; reuse SIMD for matching primitive kernels. |
| Randomness | Preserve method, seed, named domain and indexed coordinates. Distribution parameters bind to the selected domain at preparation. | Preserve existing streams; record new dtype-specific mappings explicitly. |
| Geometry | Separate lattice topology from real spacing and coefficients. Prepare numerical geometry once. | Preserve boundary laws, axis order, site units and nonperiodic neighbor distances. |
| Particle state | Heterogeneous `PhysObj` attributes remain supported. Prepared canonical numerical views select one consistent real representation. | Masks, custom integer attributes, stable IDs, mass consistency and selection retain their contracts. |
| Dynamics | Formulate force, integration, boundary and thermostat order explicitly; specialize the whole numerical loop. | Preserve existing f64 accumulation, splitting, stochastic counters and failure atomicity. |
| Execution | CPU initially. Select representations outside numerical loops and retain caller-owned Rayon scheduling. | GPU support is subsequent work; unsupported execution must never be advertised as available. |
| Interchange | Observe concrete typed values; serialize with validated existing Serde codecs. | Keep schema-v2 tensor payloads and full-width integers; never relabel saved data to convert precision. |
| Applications | Applications own scientific stepping, units, experiments and checkpoint policy. | Preserve direct CPU integration while explicitly assessing migration to prepared computation. |

## Preparation semantics

Field identity and shape are checked before execution. Every assignment reads the
state at the beginning of the update; assignments commit together. Declaring
two writes to the same field is an error. Models requiring sequential phases
must express those phases separately. This default is necessary for discrete
simultaneous-update consumers and explicit Euler; it must not be replaced with
an in-place traversal as an optimization.

Representation binding validates conversion before exposing executable state.
The default prepared real representation is f32. `Representation::F64` remains
available when needed. A profile changes the complete prepared real computation,
including arithmetic and random mapping. Wider accumulation is explicit.
Legacy concrete constructors keep their f64 defaults for source compatibility.
Integer and count representation choices are independent of real precision.

Dynamic model construction may allocate setup metadata. Prepared numerical
loops may not allocate expression nodes, inspect dtype tags per element or
convert an entire field between representations. Validation and allocation costs
must be reported separately and also included in end-to-end measurements.

## Verification

Build baseline and candidate probes separately from locked source. Feed the same
inputs to both. Compare integer values, layouts, indexing, RNG replay and
transactional failures exactly. Compare floating bits where the existing
contract requires equality, and otherwise retain the documented independent
reference tolerances. Do not enlarge a tolerance to pass the migration.

New f32 models require an independent f32 arithmetic reference and accuracy
checks against appropriately initialized f64 calculations; an old f64 trajectory
is not a same-representation baseline. Existing one/four-worker correctness,
SIMD and allocation tests remain mandatory. Performance qualification compares
equal dtype, semantics, allocation reuse and threading; repeatable regressions
block acceptance of the zero-overhead requirement.

## Consumer audit

The owning compatibility report must pin the inspected consumer revision, branch,
dependency versions, used PiP APIs, check commands and outcomes. Keep four claims
separate: source compatibility, scientific equivalence, saved-data compatibility,
and complete preparation/f32 coverage. A successful build establishes only the
first. Archived DSES is historical evidence and must not be mistaken for the
current DSES simulator/dispatcher/analysis stack.

## Representation conversion

[Representation contracts and casts](REPRESENTATIONS.md) specify one-time binding,
minimal bounded integer storage, native real arithmetic and explicit conversion.
`try_cast::<Target>(self)` consumes an object; `try_clone_as::<Target>(&self)`
creates independent target state. No dtype setter or implicit run-time widening
exists. Prepared casts preserve the current fields, already-bound constants and
completed-update counter, then rebuild target execution caches.
