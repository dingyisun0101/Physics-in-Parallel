# staged-math

An unpublished mathematical foundation on the scalar-preparation test branch.
The [design contracts](../../docs/STAGED-MATH.md),
[target API](../../docs/STAGED-MATH-API.md) and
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
[inner products](docs/INNER-PRODUCTS.md) [sparse storage/traversal](docs/SPARSE-STORAGE.md) and
[compact matrix storage](docs/PACKED-STORAGE.md).
The accepted API refactor is active. [Execution status](docs/REFACTOR-EXECUTION.md)
tracks current checkpoints and unfinished requirements; [readiness](docs/READINESS.md)
retains the earlier handoff evidence and its exclusions.

## Native scalar use

Default features are empty. Scalar use depends on the established num-complex and
num-traits foundation, without compute, CubeCL, Rayon, tensors or Serde.

```rust
use staged_math::{scalar::ScalarValue, NewObject, ThisObject, WriteResultTo};

let initial_count = ScalarValue::try_from_native(12_u8)?;
let increment = ScalarValue::try_from_native(3_u8)?;
let mut next_count = (&initial_count)
    .write_result_to(NewObject)
    .scalar_addition(&increment)?;
(&mut next_count)
    .write_result_to(ThisObject)
    .scalar_multiplication(&increment)?;
assert_eq!(next_count.native_value(), 45_u8);
# Ok::<(), staged_math::Error>(())
```

The same methods cover all primitive signed/unsigned integer widths, f32/f64 and
complex values with f32/f64 components where the operation is mathematically
admissible. Boolean logic has separate named methods. Integer division requests
floor/Euclidean semantics or an explicit Real codomain. Numerical casts are
explicit; a failed consuming native cast returns its unchanged source.

The default policy requires finite real/complex values and reports arithmetic
overflow. Explicit `Ieee754Propagation` selects documented propagation for native arithmetic
and rounding. It does not relax integer overflow or conversion rules. The policy
is a type parameter: no mode field is stored or inspected dynamically.

`ScalarValue` is transparent over its representation; successful native arithmetic
does not allocate. This is not a claim that necessary overflow/finite checks have
zero cost. Performance must distinguish mathematical checks from facade overhead.

## Deferred CPU use

Enable `deferred` for scalar definitions and `cpu` for their execution; neither
requires the tensor API. For example, `real!(0.1)` and `real!(0.25)` use
`.write_result_to(NewObject).scalar_addition(&increment)`, then
`.prepare(&context)?.initialize()?`. Preparation binds precision without filling
numbers. Scalar-only execution shares the compiler with tensors and never imports
an upper mathematical layer. Literal definitions expose
`literal_descriptor() -> Option<&Literal<_>>`; computed scalars have no literal.

Also enable `tensor` for container definitions and this initialized execution path:

```rust
use staged_math::{
    domain::Real, execution::ExecutionContext, initialization, real,
    tensor::{Axis, Tensor}, NewObject, WriteResultTo,
};

let sites = Axis::with_integer_indices("site", -2..=2)?;
let values = Tensor::<Real>::from_initializer(
    [sites.clone()], initialization::constant(real!(0.1)),
)?;
let offsets = Tensor::<Real>::from_initializer(
    [sites], initialization::constant(real!(0.25)),
)?;
let combined = (&values).write_result_to(NewObject).tensor_addition(&offsets)?;
let context = ExecutionContext::cpu()?;
let prepared = combined.prepare(&context)?;
assert!(prepared.binding_report().objects.iter().all(|object| object.representation == "f32"));
let state = prepared.initialize()?;
let observed = state.observe()?;
assert_eq!(observed.native_values::<f32>()?, &[0.35_f32; 5]);
# Ok::<(), staged_math::Error>(())
```

Real definitions prefer f32. Hard compatible f64 constraints, finite nonzero literal
representability requirements or existing f64 inputs retain f64. Conflicting
constraints fail before numerical allocation.
Literal macros retain exact tokens rather than evaluating an intermediate f64.
Repeated initialization creates independent arrays and admission reservations.

The same initialization, input, view and addition grammar supports every native
integer width and both complex component precisions. Boolean inputs and views
retain Boolean storage; they do not gain numerical arithmetic. `native_values`
retains its source representation, including full-width u128 values.

For untyped integers, declare lifetime bounds once:

```rust
use staged_math::{domain::Integer, initialization, integer, scalar::IntegerBounds, tensor::{Axis, Tensor}};
let populations = Tensor::<Integer>::from_initializer(
    [Axis::with_length("category", 8)?], initialization::constant(integer!(0)),
)?
.with_integer_bounds(IntegerBounds::inclusive(0..=1_000)?)?;
# Ok::<(), staged_math::Error>(())
```

This binds to u16. Addition derives result bounds from operand lifetime bounds,
which can require a wider first binding for the connected component. Summation
also accounts for every intermediate partial sum, even with a tighter final bound. A hard
representation must cover those requirements. Out-of-bounds values fail rather
than rebinding storage. Initial observed values alone never select an integer's
lifetime bound.

Dense initialization collects finite range facts during source validation.
When endpoint sums prove all results representable, the core addition loop uses
native arithmetic without per-entry checks. Inconclusive proofs retain checked
execution. These facts belong to one immutable initialization and cannot justify
unchecked future mutations.

Range and fixed-index view definitions retain original logical labels and alias
the source allocation within an initialization. Ready views have actual owner
borrows; multiple mutable capabilities require a checked disjoint split.

## Vectors and matrices

`Vector` requires one component axis. `Matrix` requires row and column axes in
that order. Their definitions, prepared plans, ready states and observations
preserve those invariants and use the same graph, bindings, storage and numerical
kernels as `Tensor`:

```rust
use staged_math::{
    domain::Real, execution::ExecutionContext, initialization, real,
    tensor::{Axis, Matrix}, NewObject, WriteResultTo,
};

let row_axis = Axis::with_integer_indices("site", -1..=0)?;
let column_axis = Axis::with_labels("component", ["x", "y", "z"])?;
let field = Matrix::<Real>::from_initializer(
    row_axis, column_axis, initialization::constant(real!(0.25)),
)?;
let doubled_field = (&field).write_result_to(NewObject).tensor_addition(&field)?;
let context = ExecutionContext::cpu()?;
let state = doubled_field.initialize(&context)?;
let observed = state.observe()?;
assert_eq!(observed.row_axis().len(), 2);
assert_eq!(observed.column_axis().len(), 3);
assert_eq!(observed.native_values::<f32>()?, &[0.5; 6]);
# Ok::<(), staged_math::Error>(())
```

`tensor_addition` preserves the Vector/Matrix wrapper; `summation` returns a
Scalar. Their other destination forms describe owned future update recipes.
`Vector::from_tensor(&source)` and `Matrix::from_tensor(&source)` check the order
and share definition identity without filling/copying values. `as_tensor()`
explicitly borrows the general interface; `into_tensor()` moves the same owner or
observation. There is no mutable tensor escape that could replace the wrapper's
shape. A selection may remove axes, so `view()` explicitly returns the general
tensor view interface, preserving original labels and allocation.

Matrix products, transpose/Hermitian transpose, matrix-vector multiplication and
vector inner/cross/exterior products have named methods with explicit result
destinations. Matrix entry norms use Frobenius names; Vector uses Euclidean names.

## Preparing several objects together

`ObjectCollection` resolves shared identity and operation constraints across all
included definitions. Disconnected objects can choose different representations;
collection membership does not impose a global width. This works with scalar-only
CPU execution and with enabled tensor/vector/matrix definitions:

```rust
use staged_math::{
    execution::{ExecutionContext, ObjectCollection}, integer, real,
    scalar::IntegerBounds,
};

let temperature = real!(0.25);
let count = integer!(7)
    .with_integer_bounds(IntegerBounds::inclusive(0..=100)?)?;
let definitions = ObjectCollection::new().include(&temperature).include(&count);
let context = ExecutionContext::cpu()?;
let prepared = definitions.prepare(&context)?;
assert_eq!(prepared.representation_of(&temperature)?, "f32");
assert_eq!(prepared.representation_of(&count)?, "u8");
let state = prepared.initialize()?;
assert_eq!(state.observe(&temperature)?.native_value::<f32>()?, 0.25);
assert_eq!(state.observe(&count)?.native_value::<u8>()?, 7);
# Ok::<(), staged_math::Error>(())
```

All aliases contribute requirements before selection. Addition, broadcast, views
and same-precision summation connect compatible representations. Typed inputs
retain their type. Conflicting aliases or connected inputs error before filling;
an independent f64 object does not widen unrelated f32 or Integer objects.
`binding_report()` records each object's domain, representation, equality
component, indices and bounds. `outputs` identifies explicitly retained object
ordinals in first-include order, with duplicate identities deduplicated.

The original definition identifies an included object for `observe` and
`representation_of`. Observations keep the scalar/vector/matrix/tensor role and
copy only the requested object's logical values. Transitive dependencies are
retained as outputs only when explicitly included. Shared dependencies initialize
once; source/view outputs can share one charged allocation. Each launch owns an
independent collection. A failed launch releases all partial outputs and never
exposes a ready collection.

Ready collections have no Clone or representation setter. Lookup rejects a
foreign definition or a new incompatible requirement. Collection access provides
independent observations. Attach an explicitly ordered or simultaneous `UpdatePlan`
with `with_transition` for retained execution; included aliases preserve their
bindings and storage. Explicit conversions and component-width relationships
participate in the shared resolver. A failed transition poisons its state and is
never automatically retried.

## CPU and automatic mixed execution

Enable `cuda` alongside `tensor` to admit the CUDA implementation. User code uses
the same definitions, operations and observations:

```rust
use staged_math::execution::{ComputeEnvironment, ExecutionContext, ExecutionMode};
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
factorizations](docs/SHARED-FACTORIZATIONS.md). Sparse operands still require an
explicit dense conversion for these dense providers; this remains a refactor gap.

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
