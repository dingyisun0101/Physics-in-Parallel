# staged-math

An unpublished mathematical foundation on the scalar-preparation test branch.
The [design contracts](../../docs/STAGED-MATH.md),
[target API](../../docs/STAGED-MATH-API.md) and
[implementation plan](../../docs/STAGED-MATH-IMPLEMENTATION.md) distinguish the
implemented subset below from future coverage.
The [progress record](docs/PROGRESS.md) links retained qualification evidence.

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

## Deferred real CPU use

Enable `tensor` for definitions and `cpu` for this initialized execution path:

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

Real definitions default to f32. Hard compatible f64 constraints or existing
f64 inputs retain f64. Conflicting constraints fail before numerical allocation.
Literal macros retain exact tokens rather than evaluating an intermediate f64.
Repeated initialization creates independent arrays and admission reservations.

Range and fixed-index view definitions retain original logical labels and alias
the source allocation within an initialization. Ready views have actual owner
borrows; multiple mutable capabilities require a checked disjoint split.

## Current coverage and limits

Implemented dense execution covers Real f32/f64 CPU initialization, constant and
native inputs, addition and basic view mappings. It is an initial vertical slice,
not completion of Phase 2. Addition/view edges impose equality constraints in one
connected component; the full multi-object relational resolver remains planned.

Update recipes own definition identities and are must-use, but attaching/executing
retained tensor updates is not implemented yet. Ready mutable view capabilities
have no write or host-pointer escape method yet. Tensor casts, other algebra,
staged integer/complex execution, GPU math kernels, persistence, structures,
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
