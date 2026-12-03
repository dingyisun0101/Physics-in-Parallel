
Updates own definition identities instead of retaining borrowed callbacks:

```
use staged_math::{domain::Real, initialization, real, tensor::{Axis, Selection, Tensor}, ThisObject, WriteResultTo};
fn require_owned<T: Send + Sync + 'static>(_: T) {}
let axis = Axis::with_integer_indices(-2..=2).and_then(|declared_axis| declared_axis.with_name("site"))?;
let mut state = Tensor::<Real>::from_initializer([axis.clone()], initialization::zeros())?;
let increment = Tensor::<Real>::from_initializer([axis], initialization::constant(real!(0.25)))?;
let update = {
    let mut selected = state.view_mut(Selection::new())?;
    (&mut selected).write_result_to(ThisObject).tensor_addition(&increment)?
};
require_owned(update);
assert_eq!(state.axes()[0].len(), 5);
# Ok::<(), staged_math::Error>(())
```

Ready views borrow their actual initialized owner:

```
use staged_math::{domain::Real, tensor::{ReadyTensorViewMut, Selection, TensorState}};
fn borrow_region(owner: &mut TensorState<Real>) -> ReadyTensorViewMut<'_, Real> {
    owner.view_mut(Selection::new()).unwrap()
}
```

```compile_fail
use staged_math::{domain::Real, tensor::{ReadyTensorView, Selection, TensorState}};
fn escape(owner: &TensorState<Real>) -> ReadyTensorView<'static, Real> {
    owner.view(Selection::new()).unwrap()
}
```

Two mutable borrows cannot bypass checked region splitting:

```compile_fail
use staged_math::{domain::Real, tensor::{Selection, TensorState}};
fn conflicting_views(owner: &mut TensorState<Real>) {
    let first = owner.view_mut(Selection::new()).unwrap();
    let second = owner.view_mut(Selection::new()).unwrap();
    assert_eq!(first.axes(), second.axes());
}
```

Moving or dropping an owner cannot invalidate a live view:

```compile_fail
use staged_math::{domain::Real, tensor::{Selection, TensorState}};
fn invalidate_owner(owner: TensorState<Real>) {
    let selected = owner.view(Selection::new()).unwrap();
    drop(owner);
    assert!(!selected.axes().is_empty());
}
```

Cloning a mutable access capability cannot create an alias:

```compile_fail
use staged_math::{domain::Real, tensor::{Selection, TensorState}};
fn clone_mutable_view(owner: &mut TensorState<Real>) {
    let selected = owner.view_mut(Selection::new()).unwrap();
    let duplicate = selected.clone();
}
```

Domains do not change silently during arithmetic:

```compile_fail
use staged_math::{domain::{Integer, Real}, initialization, tensor::{Axis, Tensor}, NewObject, WriteResultTo};
let axis = Axis::with_length(3).and_then(|declared_axis| declared_axis.with_name("site")).unwrap();
let integers = Tensor::<Integer>::from_initializer([axis.clone()], initialization::zeros()).unwrap();
let reals = Tensor::<Real>::from_initializer([axis], initialization::zeros()).unwrap();
let _result = (&integers).write_result_to(NewObject).tensor_addition(&reals);
```

Mathematical literals never discard a machine suffix or accept an expression:

```compile_fail
use staged_math::real;
let _ambiguous = real!(0.1_f64);
```

```compile_fail
use staged_math::real;
let _expression = real!(1.0 + 2.0);
```

```compile_fail
use staged_math::real;
let _adjacent_literals = real!(1 2);
```

Tensor lowering remains a private implementation detail:

```compile_fail
use staged_math::tensor::prepare;
```
