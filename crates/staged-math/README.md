# staged-math

> Execution and mathematics now have independent repositories:
> [staged-compute](https://github.com/dingyisun0101/staged-compute) and
> [staged-math](https://github.com/dingyisun0101/staged-math).
> Their source, current contracts, tutorials and verification belong there.
> The staged copies and development records in this repository are retained
> for historical reproducibility and existing migration fixtures.

An unpublished mathematical foundation on the scalar-preparation test branch.
The [design contracts](../../docs/STAGED-MATH.md),
[historical API proposal](../../docs/STAGED-MATH-API.md) and
[implementation plan](../../docs/STAGED-MATH-IMPLEMENTATION.md) distinguish the
implemented subset below from future coverage.
The [numerical operation contract](docs/NUMERICAL-CONTRACT.md) requires a valid
result or a specific error for every supported operation. The
[progress record](docs/PROGRESS.md) links retained qualification evidence.
Start with the [complete current-API tutorial](docs/TUTORIAL.md), from scalar-only
use through containers, linear algebra, persistence, retained execution and the
scientific structure/randomness/transform families. Its
[public API index](docs/PUBLIC-API.md) accounts for all-feature exports and generated
method signatures. Runnable specialist lessons cover [initialization](docs/INITIALIZATION.md),
[indexing](docs/INDEXING.md), [filling and metrics](docs/FILLING-AND-METRICS.md),
[inner products](docs/INNER-PRODUCTS.md), [sparse storage/traversal](docs/SPARSE-STORAGE.md) and
[compact matrix storage](docs/PACKED-STORAGE.md).
The accepted API refactor is active. [Execution status](docs/REFACTOR-EXECUTION.md)
tracks current checkpoints and unfinished requirements; [readiness](docs/READINESS.md)
retains the earlier handoff evidence and its exclusions.
The [connected review](docs/CONNECTED-REVIEW.md) records the subsequent accepted
grammar, prelude, naming corrections and explicit interoperability boundaries.

Start mathematical modules with the feature-aware prelude:

```rust
use staged_math::prelude::*;
```

It brings common objects, operation and native scalar capability traits, literal
macros, initializer helpers and execution types into scope. Enabled features add
their corresponding tools; importing the prelude enables no features or runtime.
Use `random::domain(...)` and `serialization::reader(...)` / `writer(...)` for
the qualified helpers. Explicit imports from each defining module remain valid.

## Declare mathematical objects

Start every ordinary numerical root with `declare(...)`. Choose a native width
only when required, through a follow-up `with_representation::<R>()` requirement.
Attach the initializer in place, then materialize the existing object at execution:

```rust
use staged_math::prelude::*;

let mut particle_count = Scalar::declare()?.with_representation::<u16>()?;
particle_count.with_initializer(integer!(1200))?;
let execution_context = ExecutionContext::cpu()?;
particle_count.materialize(&execution_context)?;
assert_eq!(particle_count.observe()?.native_value::<u16>()?, 1200);
# Ok::<(), staged_math::Error>(())
```

Enable `deferred` for scalar declarations and `cpu` for their CPU execution;
neither requires tensors. Initializer attachment can occur far from declaration.
Omit the representation requirement when no width is prescribed. Real components
normally select f32; decimal representability requirements can require f64.
Integer lifetime bounds select a sufficient representation.

Already typed data uses the same declaration: attach
`value` or `values` through
`with_initializer`. Its native ABI must match the object's representation;
conflicts error without casting. Raw native input does not select that
representation: add `with_representation` when the default does not match.
Canonical loading instead preserves the binding already recorded in the file.
Selecting representation does not change execution timing.
See the [declaration contract](docs/DECLARATION.md) and [effect contract](docs/EFFECTS.md).

## Containers and mathematical structure

Vector, Matrix and Tensor use the same grammar, with their mathematical axes
supplied to `declare`. Enable `tensor` alongside the selected execution backend:

```rust
use staged_math::prelude::*;

let row_axis = Axis::with_integer_indices(-1..=0)?.with_name("site")?;
let column_axis = Axis::with_labels(["x", "y", "z"])?.with_name("component")?;
let mut field = Matrix::declare(row_axis, column_axis)?.with_representation::<f32>()?;
field.with_initializer(initialization::constant(real!(0.25)))?;
let execution_context = ExecutionContext::cpu()?;
field.materialize(&execution_context)?;
assert_eq!(field.observe()?.native_values::<f32>()?, &[0.25; 6]);
# Ok::<(), staged_math::Error>(())
```

Axes use mathematical labels, one-based by default; Matrix arguments are rows
then columns. Names are optional but encouraged. `Vector::declare(component_axis)`
and `Tensor::declare(axes)` follow the same initialization and representation rules.
Choose storage independently of dtype. All supported dense/sparse operations retain
one mathematical interface; see [storage guidance](docs/SPARSE-STORAGE.md) and
[compact storage](docs/PACKED-STORAGE.md) for algorithm-specific support and costs.

## Equations, batches and retained execution

Build the complete staged program before materializing it. Mathematical operations
require an explicit result destination. Borrowed `NewObject` operations describe a
new mathematical result; deferred existing-destination operations return commands.
A retained program's `execute` applies its transition to the existing owner.

```rust
use staged_math::prelude::*;

let mut temperature = Scalar::declare()?;
let mut particle_count = Scalar::declare()?.with_representation::<u16>()?;
let mut objects = State::declare().include(&temperature).include(&particle_count);
// Sources may be attached together immediately before launch.
temperature.with_initializer(real!(273.15))?;
particle_count.with_initializer(integer!(1200))?;
let execution_context = ExecutionContext::cpu()?;
objects.materialize(&execution_context)?;
assert_eq!(temperature.observe()?.native_value::<f32>()?, 273.15_f32);
assert_eq!(particle_count.observe()?.native_value::<u16>()?, 1200);
# Ok::<(), staged_math::Error>(())
```

Aliases share fixed bindings and observe the same live run. Conflicting requirements,
missing sources and duplicate materialization report errors. Failed initialization
publishes no partial owner. `prepare` returns a fixed reusable plan; explicit
`instantiate` factories return independent runs rather than resetting an object.
[Retained execution](docs/TUTORIAL.md#10-retained-execution-and-orchestration-boundaries)
and [model inputs](docs/MODEL-INITIALIZATION.md) cover per-run source batches,
ordered/simultaneous updates, checkpoints and failure semantics.

## Independent scalar kernels

Default features remain empty. Checked scalar capability traits operate directly
on Rust values without compute, CubeCL, Rayon, tensors or Serde. There is no public
native scalar wrapper or alternate object constructor. Mathematical scalar objects
use the same declaration grammar as containers, with the optional `deferred` layer.
See [scalar-only programs](docs/TUTORIAL.md#2-scalar-only-programs) and the
[minimal API rule](docs/MINIMAL-API.md). Numerical checks and explicit casts retain
their existing contracts; no runtime numerical type tag enters native kernels.

## CPU and automatic mixed execution

Enable `cuda` alongside `tensor` to admit the CUDA implementation. User code uses
the same definitions, operations and observations:

```rust
use staged_math::prelude::*;
let environment = ComputeEnvironment::inspect();
let context = ExecutionContext::builder().mode(ExecutionMode::Mixed).build()?;
# let _ = (environment, context);
# Ok::<(), staged_math::Error>(())
```

`require_gpu()` on the builder requires an admitted accelerator; it does not force
every mathematical object onto GPU. `ExecutionContext::cpu()` does not initialize
CUDA, even in a CUDA-enabled build. Representation remains fixed independently
of placement. `binding_report().placements` describes prepared controllers;
`binding_report().operations` describes generalized numerical alternatives and
runtime prerequisites. Actual dispatch and transfers appear in
`ExecutionContext::report()`. A host controller can dispatch device primitives.
Observation restores native values automatically.

The CUDA expansion covers elementary native arithmetic, resident layouts and
exclusive chains, ordered tensor algebra, scaled metrics, native products,
Cholesky/triangular solves, Fourier transforms, compressed sparse actions and
graph reductions. Eligibility depends on the bound dtype, storage, algorithm,
provider availability and admitted environment. Unsupported combinations retain
their exact native CPU representation. The expansion record distinguishes
implemented coverage, device correctness and measured complete costs.
See [GPU support and limits](docs/GPU.md) and the actual qualification evidence.

## Current coverage and limits

The [coverage ledger](docs/COVERAGE.md) is authoritative for operation/domain,
ownership, storage, layout and backend support. Current CPU execution includes
checked entrywise operations, scalar actions, norms, named-axis products and
contractions, ranked vector/matrix operations, regular/reversed selections,
ready and retained writes, explicit copies/conversions and deferred encoded input.
Mathematical initialization includes constants, identities and arithmetic
progressions; arbitrary typed host generators remain explicit native sources.

Optional `algorithms` adds an internal nalgebra 0.35.0 CPU provider for reusable
LU/QR/Cholesky, systems/least squares, eigen/Schur and SVD. It exposes only our API,
adds no worker pool or external BLAS requirement, and accepts all four field
representations where mathematically admissible. Deferred solves and component
extractions share one factor identity per run; retained factors preserve their
original operator snapshot through updates and checkpoints. See [shared
factorizations](docs/SHARED-FACTORIZATIONS.md). Sparse operands use explicitly
admitted dense working arrays for these providers; native sparse factorization
remains a separate provider.

The optional `sparse` format has indexed initialization, checked selected writes,
arithmetic and compressed encoding, with independent dtype/storage binding.
Compact diagonal/triangular/reflected formats, stored-entry traversal and retained
checkpoint restoration use the same public object and destination contracts.

`structures` adds Cartesian topology, coordinate spaces, generic neighbor graphs
and nonperiodic cell indices; `formulations` adds fields without requiring dense
linear algebra. `algorithms` also supplies exact categorical/weighted tools,
indexed initializers and coordinate maps/bases. `random-streams` adds the same
pinned native rand family already used by PiP. `transforms` adds Real half/full
spectra and full Complex Fourier transforms with the approved optional internal
RustFFT 6.4.1 backend and attributed Real packing source. Tensor, Vector and Matrix
share the transform and destination grammar. No backend handle or new worker
pool escapes.

The [legacy API map](../../docs/STAGED-MATH-PIP-API-MAP.md) accounts for 195
source declarations/aliases with implemented mappings or explicit semantic
changes. [Downstream code](docs/DOWNSTREAM-CHANGES.md) shows actual adoption.
Sparse decomposition uses explicitly admitted dense working arrays where
required; native sparse factorization is a separate provider. Additional CUDA
algorithms and the physics crate remain separate work. Coverage and performance
are scoped to recorded workloads; [readiness](docs/READINESS.md) and the
[CUDA expansion record](docs/CUDA-EXPANSION.md) distinguish completed campaigns
from subsequent changes awaiting qualification.

Mathematical CPU allocations use compute's budgeted native storage and lifecycle. No second
worker pool or manual user data transport is introduced. CUDA kernels have their
own real-device qualification; compute support alone is not sufficient evidence.

## Verification

The external `staged-math-consumer` package verifies only public APIs. Rustdoc
checks invalid casts/domains, adapter reuse, private modules and view lifetimes.
Dependency and source-import checks enforce standalone scalar consumption and
downward mathematical-layer dependencies.

```sh
python3 tests/staged-math-consumer/limited_run.py --record /tmp/staged-math-limits.json -- \
  python3 tests/staged-math-consumer/qualify_algebra.py
python3 tests/migration/audit_math_surface.py
python3 tests/migration/frozen.py --verify-only
```

The runner uses the existing workspace Cargo cache/shared target, retains compact
compressed logs and hashes, and verifies all frozen baseline assets unchanged.
It runs basic/consumer correctness, independent-feature checks, boundary checks, the public API documentation audit
and runnable combined/scalar-only documentation. Numerical performance and wider scientific/GPU
qualification are reported separately. Frozen verification only checks existing
reference assets; it never rebuilds a historical producer.

Sparse storage is available with `sparse` and uses the same Tensor/Matrix/Vector
interfaces. See the [runnable sparse storage guide](docs/SPARSE-STORAGE.md) for
independent precision/storage binding, mathematical indexed input, explicit
storage copies and compressed deferred restoration. This CPU storage checkpoint
is part of the 435-case/93-command CPU qualification. The complete tutorial,
matched scientific measurements and 36 exact frozen candidate checks are linked
in [readiness](docs/READINESS.md). Historical checkpoints stay in
[progress](docs/PROGRESS.md); they do not override current coverage limits.

The completed category review uses [operation-first composition](docs/MINIMAL-API.md)
and [explicit linear geometry](docs/LINEAR-GEOMETRY.md). The
[full tutorial](docs/TUTORIAL.md) is the current user-facing API reference.
