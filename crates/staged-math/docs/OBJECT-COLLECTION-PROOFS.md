
Joint preparation describes roots without filling numbers:

```
use staged_math::{execution::ObjectCollection, integer, real, scalar::IntegerBounds};
let mut temperature = staged_math::scalar::Scalar::declare()?;
temperature.with_initializer(real!(0.25))?;
let mut count = staged_math::scalar::Scalar::declare()?;
count.with_initializer(integer!(7))?;
let count = count.with_integer_bounds(IntegerBounds::inclusive(0..=100)?)?;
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
fn include_ready(state: &ScalarState) {
    let _definitions = ObjectCollection::new().include(state);
}
```

An observed object retains its frontend role:

```compile_fail
use staged_math::{domain::Real, execution::ObjectCollectionState, scalar::{Scalar, native::ScalarValue}};
fn change_role(state: &ObjectCollectionState, scalar: &Scalar) -> ScalarValue<f32> {
    state.observe(scalar).unwrap()
}
```
