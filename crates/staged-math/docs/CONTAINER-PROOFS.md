
Vectors and matrices preserve their mathematical index slots through preparation:

```
use staged_math::{domain::Real, initialization, tensor::{Axis, Matrix, Vector}, NewObject, WriteResultTo};
let row_axis = Axis::with_integer_indices(-1..=1).and_then(|declared_axis| declared_axis.with_name("row"))?;
let component_axis = Axis::with_labels(["x", "y"]).and_then(|declared_axis| declared_axis.with_name("component"))?;
let field = Matrix::<Real>::from_initializer(row_axis, component_axis.clone(), initialization::zeros())?;
let offset = Vector::<Real>::from_initializer(component_axis, initialization::ones())?;
let shifted_offset: Vector<Real> = (&offset).write_result_to(NewObject).tensor_addition(&offset)?;
assert_eq!(field.row_axis().len(), 3);
assert_eq!(shifted_offset.component_axis().len(), 2);
# Ok::<(), staged_math::Error>(())
```

Ready matrix owners cannot clone into aliases:

```compile_fail
use staged_math::{domain::Real, tensor::MatrixState};
fn alias(owner: MatrixState<Real>) { let _copy = owner.clone(); }
```

Their general tensor interface cannot replace the shape through a mutable handle:

```compile_fail
use staged_math::{domain::Real, tensor::{MatrixState, TensorState}};
fn replace(owner: &mut MatrixState<Real>, arbitrary_tensor: TensorState<Real>) {
    *owner.as_tensor() = arbitrary_tensor;
}
```

The same invariant holds for a vector definition:

```compile_fail
use staged_math::{domain::Real, tensor::{Tensor, Vector}};
fn replace(vector: &mut Vector<Real>, arbitrary_tensor: Tensor<Real>) {
    *vector.as_tensor() = arbitrary_tensor;
}
```

Ready views cannot outlive the vector that owns them:

```compile_fail
use staged_math::{domain::Real, tensor::{ReadyTensorView, Selection, VectorState}};
fn escape(owner: &VectorState<Real>) -> ReadyTensorView<'static, Real> {
    owner.view(Selection::new()).unwrap()
}
```

A mutable view prevents moving the matrix owner:

```compile_fail
use staged_math::{domain::Real, tensor::{MatrixState, Selection}};
fn invalidate(mut owner: MatrixState<Real>) {
    let region = owner.view_mut(Selection::new()).unwrap();
    let _tensor = owner.into_tensor();
    assert!(!region.axes().is_empty());
}
```

Boolean containers do not acquire numerical arithmetic, even when empty:

```compile_fail
use staged_math::{domain::Boolean, initialization, tensor::{Axis, Vector}, NewObject, WriteResultTo};
let flags = Vector::<Boolean>::from_initializer(Axis::with_length(0).and_then(|declared_axis| declared_axis.with_name("component")).unwrap(), initialization::zeros()).unwrap();
let _sum = (&flags).write_result_to(NewObject).tensor_addition(&flags);
```

A matrix and a vector require an explicit general tensor operation or mapping:

```compile_fail
use staged_math::{domain::Real, tensor::{Matrix, Vector}, NewObject, WriteResultTo};
fn mismatched(matrix: &Matrix<Real>, vector: &Vector<Real>) {
    let _sum = matrix.write_result_to(NewObject).tensor_addition(vector);
}
```
