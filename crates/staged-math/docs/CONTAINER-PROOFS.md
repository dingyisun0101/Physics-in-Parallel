
Vectors and matrices preserve their mathematical index slots through preparation:

```
use staged_math::{domain::Real, initialization, tensor::{Axis, Matrix, Vector}, NewObject, MathematicalOperations};
let row_axis = Axis::with_integer_indices(-1..=1)?.with_name("row")?;
let component_axis = Axis::with_labels(["x", "y"])?.with_name("component")?;
let mut field = Matrix::declare(row_axis, component_axis.clone())?;
field.with_initializer(initialization::zeros())?;
let mut offset = Vector::declare(component_axis)?;
offset.with_initializer(initialization::ones())?;
let shifted_offset: Vector = (&offset).tensor_addition(&offset).write_result_to(NewObject)?;
assert_eq!(field.row_axis().len(), 3);
assert_eq!(shifted_offset.component_axis().len(), 2);
# Ok::<(), staged_math::Error>(())
```

Ready matrix owners cannot clone into aliases:

```compile_fail
use staged_math::{domain::Real, tensor::MatrixState};
fn alias(owner: MatrixState) { let _copy = owner.clone(); }
```

Their general tensor interface cannot replace the shape through a mutable handle:

```compile_fail
use staged_math::{domain::Real, tensor::{MatrixState, TensorState}};
fn replace(owner: &mut MatrixState, arbitrary_tensor: TensorState) {
    *owner.as_tensor() = arbitrary_tensor;
}
```

The same invariant holds for a vector definition:

```compile_fail
use staged_math::{domain::Real, tensor::{Tensor, Vector}};
fn replace(vector: &mut Vector, arbitrary_tensor: Tensor) {
    *vector.as_tensor() = arbitrary_tensor;
}
```

Ready views cannot outlive the vector that owns them:

```compile_fail
use staged_math::{domain::Real, tensor::{ReadyTensorView, Selection, VectorState}};
fn escape(owner: &VectorState) -> ReadyTensorView<'static> {
    owner.view(Selection::new()).unwrap()
}
```

A mutable view prevents moving the matrix owner:

```compile_fail
use staged_math::{domain::Real, tensor::{MatrixState, Selection}};
fn invalidate(mut owner: MatrixState) {
    let region = owner.view_mut(Selection::new()).unwrap();
    let _tensor = owner.into_tensor();
    assert!(!region.axes().is_empty());
}
```

Boolean containers do not acquire numerical arithmetic, even when empty:

```rust
# #[cfg(feature="cpu")] {
use staged_math::{
    ErrorKind, NewObject, MathematicalOperations,
    execution::ExecutionContext,
    input,
    tensor::{Axis, Vector},
};
let mut flags = Vector::declare(Axis::with_length(0)?)?;
flags.with_initializer(Vec::<bool>::new())?;
let result = (&flags)
    .tensor_addition(&flags)
    .write_result_to(NewObject)?;
assert_eq!(
    result
        .prepare(&ExecutionContext::cpu()?)
        .err()
        .unwrap()
        .kind(),
    ErrorKind::Domain
);
# }
# Ok::<(), staged_math::Error>(())
```

A matrix and a vector cannot be added with mismatched argument signatures.
Operand recipes and existing objects share the same checked boundary; completing
this operation reports the index mismatch before numerical initialization:

```rust
# #[cfg(feature="tensor")] {
use staged_math::{ErrorKind, tensor::{Axis, Matrix, Vector}, NewObject, MathematicalOperations};
let components = Axis::with_length(2)?;
let matrix = Matrix::declare(components.clone(), components.clone())?;
let vector = Vector::declare(components)?;
let error = (&matrix).tensor_addition(&vector).write_result_to(NewObject).unwrap_err();
assert_eq!(error.kind(), ErrorKind::Indices);
# }
# Ok::<(), staged_math::Error>(())
```
