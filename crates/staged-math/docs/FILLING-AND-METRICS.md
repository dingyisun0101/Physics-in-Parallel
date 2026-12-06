# Constant values, vector batches and real-valued results

Every operation starts with `write_result_to`. Use a shared source and
`NewObject` for an independent result, a mutable source and `ThisObject` for an
in-place operation, or an existing mutable destination for a checked overwrite.
Moving the source into a new-object writer consumes it on success; an immediate
failure returns `OperationFailure` with the unchanged source.

`constant_assignment` puts one scalar at every index. It preserves the receiver's
numerical representation and storage. `axis_scalar_multiplication` assigns one
scale to each vector along the selected component axis. Its scaling tensor has
the remaining ordered index sets; local axis names do not imply alignment. A
Matrix accepts a Vector of scales. Neither operation creates a broadcast operand.
The same methods describe deferred updates or act on initialized objects.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::domain::Real;
use staged_math::execution::ExecutionContext;
use staged_math::tensor::{Axis, Matrix, Vector};
use staged_math::{NewObject, ThisObject, WriteResultTo, initialization, input, real};

let environment = ExecutionContext::cpu()?;
let mut vectors = Matrix::declare(
    Axis::with_labels(["first", "second"])?.with_name("sample")?,
    Axis::with_labels(["x", "y", "z"])?.with_name("component")?,
)?;
vectors.with_initializer(initialization::zeros())?;
let mut vector_state = vectors.instantiate(&environment)?;
let mut common_value = staged_math::scalar::Scalar::declare()?;
common_value.with_initializer(real!(3))?;
let common_value = common_value.instantiate(&environment)?;
(&mut vector_state)
    .write_result_to(ThisObject)
    .constant_assignment(&common_value)?;

let mut scales = Vector::declare(vector_state.row_axis().clone())?;
scales.with_initializer(input::native_values(vec![1_f32, 2.]))?;
let scales = scales.instantiate(&environment)?;
(&mut vector_state)
    .write_result_to(ThisObject)
    .axis_scalar_multiplication("component", &scales)?;
assert_eq!(
    vector_state.observe()?.native_values::<f32>()?,
    &[3., 3., 3., 6., 6., 6.]
);

let squared_length = (&vector_state)
    .write_result_to(NewObject.codomain::<Real>())
    .squared_frobenius_norm()?;
assert!(
    (squared_length.observe()?.native_value::<f32>()? - 135.).abs()
        <= 16. * f32::EPSILON * 135.
);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Matrix entry norms are named `frobenius_norm`, `squared_frobenius_norm` and
`frobenius_normalization`. These describe all matrix entries. They do not mean a
spectral/operator norm. Vectors use `euclidean_norm` and
`euclidean_normalization`; a general Tensor explicitly uses its complete entry
collection or a named component axis. Magnitudes, norms and their squares return
Real even for Complex inputs. A new result therefore uses
`NewObject.codomain::<Real>()`.

An existing destination already specifies its mathematical domain and precision.
For example, `.write_result_to(&mut magnitude).absolute_value()` can put a
Complex scalar's real magnitude into an existing Real scalar. Field operations
preserve the source's component width: a `Complex<f32>` or Real f32 source cannot
silently write a f64 metric. Convert the source explicitly when another field
precision is required. Sparse destinations retain their own storage.

Integer-to-Real metrics introduce a new field representation. With a new default
result they select f32; an existing f64 destination selects f64 directly, before
conversion or arithmetic. There is no provisional f32 value. The original
integer remains unchanged. This applies to native values, deferred definitions
and initialized scalar/tensor/ranked objects.

```rust
use staged_math::{WriteResultTo, scalar::native::ScalarValue};

let exact_count = ScalarValue::try_from_native(u128::MAX)?;
let mut magnitude = ScalarValue::try_from_native(0_f64)?;
(&exact_count)
    .write_result_to(&mut magnitude)
    .absolute_value()?;
assert_eq!(magnitude.native_value(), u128::MAX as f64);
assert_eq!(exact_count.native_value(), u128::MAX);
# Ok::<(), staged_math::Error>(())
```

```rust
# #[cfg(feature="cpu")] {
use staged_math::execution::ExecutionContext;
use staged_math::{WriteResultTo, input, scalar::Scalar};

let environment = ExecutionContext::cpu()?;
let mut exact_count = Scalar::declare()?;
exact_count.with_initializer(input::native_value(u128::MAX))?;
let exact_count = exact_count.instantiate(&environment)?;
let mut magnitude = Scalar::declare()?;
magnitude.with_initializer(input::native_value(0_f64))?;
let mut magnitude = magnitude.instantiate(&environment)?;
(&exact_count)
    .write_result_to(&mut magnitude)
    .absolute_value()?;
assert_eq!(
    magnitude.observe()?.native_value::<f64>()?,
    u128::MAX as f64
);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Norms use scaled accumulation, allowing normalization even when the complete norm
cannot itself fit the selected representation. A zero vector cannot be normalized;
an empty norm is zero and an empty maximum magnitude is an error. Squared metrics
report overflow when their result is unrepresentable. Supplied ready writes
validate the complete result before modifying a destination. Consuming immediate
failures recover the source. Deferred failures occur at their preparation or
initialization boundary; constructing an update never mutates numerical data.
