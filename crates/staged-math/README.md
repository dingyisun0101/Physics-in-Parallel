# staged-math

An unpublished mathematical foundation on the scalar-preparation test branch.
The [design contracts](../../docs/STAGED-MATH.md),
[target API](../../docs/STAGED-MATH-API.md) and
[implementation plan](../../docs/STAGED-MATH-IMPLEMENTATION.md) distinguish the
implemented subset below from future coverage.
The [numerical operation contract](docs/NUMERICAL-CONTRACT.md) requires a valid
result or a specific error for every supported operation. The
[progress record](docs/PROGRESS.md) links retained qualification evidence.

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

## Current coverage and limits

Implemented dense execution covers numerical CPU initialization, constant and
native inputs, scalar/tensor addition, full logical-order summation into a scalar
and basic view mappings, plus Boolean inputs/views. It is an initial vertical slice,
not completion of Phase 2. Addition/view/broadcast/summation edges impose equality constraints in one
connected component; the full multi-object relational resolver remains planned.

Update recipes own definition identities and are must-use, but attaching/executing
retained tensor updates is not implemented yet. Ready mutable view capabilities
have no write or host-pointer escape method yet. Tensor casts, other algebra,
GPU math kernels, persistence, structures,
formulations and downstream cutover remain unqualified work in later phases.

CPU allocations use compute's budgeted native storage and lifecycle. No second
worker pool or manual user data transport is introduced. Existing compute CUDA
support does not establish CUDA support for these mathematical operations.

## Verification

The external `staged-math-consumer` package verifies only public APIs. Rustdoc
checks invalid casts/domains, adapter reuse, private modules and view lifetimes.
Dependency and source-import checks enforce standalone scalar consumption and
downward mathematical-layer dependencies.

```sh
python3 tests/staged-math-consumer/qualify.py
```

The runner uses the existing workspace Cargo cache/shared target, retains compact
compressed logs and hashes, and verifies all frozen baseline assets unchanged.
It runs basic/consumer correctness and boundary checks; numerical performance
and wider scientific/GPU qualification are reported separately.
