
Joint preparation describes roots without filling numbers:

```
use staged_math::{execution::ObjectCollection, integer, real, scalar::IntegerBounds};
let temperature = real!(0.25);
let count = integer!(7).with_integer_bounds(IntegerBounds::inclusive(0..=100)?)?;
let definitions = ObjectCollection::new().include(&temperature).include(&count);
# let _ = definitions;
# Ok::<(), staged_math::Error>(())
```

Ready collections cannot clone into aliases of mutable state:

```compile_fail
use staged_math::execution::ObjectCollectionState;
fn alias(state: ObjectCollectionState) { let _other = state.clone(); }
```

Only mathematical definitions can be included, not already initialized owners:

```compile_fail
use staged_math::{execution::ObjectCollection, scalar::ScalarState, domain::Real};
fn include_ready(state: &ScalarState<Real>) {
    let _definitions = ObjectCollection::new().include(state);
}
```

An observed object retains its frontend role:

```compile_fail
use staged_math::{domain::Real, execution::ObjectCollectionState, scalar::{Scalar, ScalarValue}};
fn change_role(state: &ObjectCollectionState, scalar: &Scalar<Real>) -> ScalarValue<f32> {
    state.observe(scalar).unwrap()
}
```
