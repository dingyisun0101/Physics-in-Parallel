
Updates own definition identities instead of retaining borrowed callbacks:

```
use staged_math::{domain::Real, initialization, real, tensor::{Axis, Selection, Tensor}, ThisObject, MathematicalOperations};
fn require_owned<T: Send + Sync + 'static>(_: T) {}
let axis = Axis::with_integer_indices(-2..=2)?.with_name("site")?;
let mut state = Tensor::declare([axis.clone()])?;
state.with_initializer(initialization::zeros())?;
let mut increment = Tensor::declare([axis])?;
increment.with_initializer(initialization::constant(real!(0.25)))?;
let update = {
    let mut selected = state.view_mut(Selection::new())?;
    (&mut selected).tensor_addition(&increment).write_result_to(ThisObject)?
};
require_owned(update);
assert_eq!(state.axes()[0].len(), 5);
# Ok::<(), staged_math::Error>(())
```

Ready views borrow their actual initialized owner:

```
use staged_math::{domain::Real, tensor::{ReadyTensorViewMut, Selection, TensorState}};
fn borrow_region(owner: &mut TensorState) -> ReadyTensorViewMut<'_> {
    owner.view_mut(Selection::new()).unwrap()
}
```

```compile_fail
use staged_math::{domain::Real, tensor::{ReadyTensorView, Selection, TensorState}};
fn escape(owner: &TensorState) -> ReadyTensorView<'static> {
    owner.view(Selection::new()).unwrap()
}
```

Two mutable borrows cannot bypass checked region splitting:

```compile_fail
use staged_math::{domain::Real, tensor::{Selection, TensorState}};
fn conflicting_views(owner: &mut TensorState) {
    let first = owner.view_mut(Selection::new()).unwrap();
    let second = owner.view_mut(Selection::new()).unwrap();
    assert_eq!(first.axes(), second.axes());
}
```

Moving or dropping an owner cannot invalidate a live view:

```compile_fail
use staged_math::{domain::Real, tensor::{Selection, TensorState}};
fn invalidate_owner(owner: TensorState) {
    let selected = owner.view(Selection::new()).unwrap();
    drop(owner);
    assert!(!selected.axes().is_empty());
}
```

Cloning a mutable access capability cannot create an alias:

```compile_fail
use staged_math::{domain::Real, tensor::{Selection, TensorState}};
fn clone_mutable_view(owner: &mut TensorState) {
    let selected = owner.view_mut(Selection::new()).unwrap();
    let duplicate = selected.clone();
}
```

Domains do not change silently during arithmetic:

```rust
# #[cfg(feature="cpu")] {
use staged_math::{
    ErrorKind, NewObject, MathematicalOperations,
    execution::ExecutionContext,
    initialization, integer, real,
    tensor::{Axis, Tensor},
};
let axis = Axis::with_length(3)?.with_name("site")?;
let mut integers = Tensor::declare([axis.clone()])?;
integers.with_initializer(initialization::constant(integer!(0)))?;
let mut reals = Tensor::declare([axis])?;
reals.with_initializer(initialization::constant(real!(0)))?;
let result = (&integers)
    .tensor_addition(&reals)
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

Mathematical literals never discard a machine suffix or accept an expression:

```compile_fail
use staged_math::real;
let mut _ambiguous = staged_math::scalar::Scalar::declare()?;
_ambiguous.with_initializer(real!(0.1_f64))?;
```

```compile_fail
use staged_math::real;
let mut _expression = staged_math::scalar::Scalar::declare()?;
_expression.with_initializer(real!(1.0 + 2.0))?;
```

```compile_fail
use staged_math::real;
let mut _adjacent_literals = staged_math::scalar::Scalar::declare()?;
_adjacent_literals.with_initializer(real!(1 2))?;
```

Tensor lowering remains a private implementation detail:

```compile_fail
use staged_math::tensor::prepare;
```
