Deferred scalar definitions use the same destination grammar as native values:

```
use staged_math::{real, NewObject, WriteResultTo};
let initial = real!(0.1);
let increment = real!(0.25);
let combined = (&initial).write_result_to(NewObject).scalar_addition(&increment)?;
assert!(combined.literal_descriptor().is_none());
# Ok::<(), staged_math::Error>(())
```

Explicit mathematical embeddings keep deferred field precision unresolved. The
new result can receive its own first-binding constraint before preparation. An
existing Real/Complex operand still fixes component width. Integer lifetime
bounds belong to the original owner and do not turn into Real lifetime bounds.

```
use staged_math::{integer, NewObject, WriteResultTo, domain::Real, scalar::IntegerBounds};
let count = integer!(3).with_integer_bounds(IntegerBounds::inclusive(0..=10)?)?;
let divisor = integer!(2).with_integer_bounds(IntegerBounds::inclusive(1..=10)?)?;
let ratio = (&count).write_result_to(NewObject.codomain::<Real>()).scalar_division(&divisor)?;
let _double_precision_ratio = ratio.with_representation::<f64>()?;
# Ok::<(), staged_math::Error>(())
```

Configuration tokens and Cartesian components also remain mathematical
definitions. Cartesian construction copies components directly when initialized,
including signed zeros; every component agrees with the selected field width.

```
use staged_math::{NewObject, WriteResultTo, domain::{Complex, Real}, scalar::{ComplexValue, Scalar}};
let real_component = Scalar::from_real_decimal("0.125")?;
let imaginary_component = Scalar::from_real_decimal("-0.0")?;
let value = Scalar::from_cartesian(&real_component, &imaginary_component)?
    .with_representation::<ComplexValue<f64>>()?;
let imaginary_unit = Scalar::imaginary_unit();
let _rotated = (&value).write_result_to(NewObject).scalar_multiplication(&imaginary_unit)?;
# Ok::<(), staged_math::Error>(())
```

An operation requires a conscious result destination:

```compile_fail
use staged_math::real;
let value = real!(1.0);
let _result = value.scalar_addition(&value);
```

Mathematical domains do not change implicitly, even before representation binding:

```rust
# #[cfg(feature="cpu")] {
use staged_math::{
    ErrorKind, NewObject, WriteResultTo, execution::ExecutionContext, integer, real,
};
let count = integer!(2);
let length = real!(3.0);
let result = (&count)
    .write_result_to(NewObject)
    .scalar_addition(&length)?;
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

Initialized scalar owners cannot clone into aliases of mutable state:

```compile_fail
use staged_math::{domain::Real, scalar::ScalarState};
fn alias(owner: ScalarState) { let _alias = owner.clone(); }
```

The fixed representation has no setter:

```compile_fail
use staged_math::{domain::Real, scalar::ScalarState};
fn rebind(owner: &mut ScalarState) { owner.set_representation::<f64>(); }
```

An existing Real destination fixes the new field width for Integer metrics.
Existing Real/Complex input widths still require an explicit conversion to change.

```rust
# #[cfg(feature="cpu")] {
use staged_math::{WriteResultTo, execution::ExecutionContext, input, scalar::Scalar};
let environment = ExecutionContext::cpu()?;
let exact_count =
    Scalar::declare(Some(input::native_value(u128::MAX)))?.materialize(&environment)?;
let mut magnitude =
    Scalar::declare(Some(input::native_value(0_f64)))?.materialize(&environment)?;
(&exact_count)
    .write_result_to(&mut magnitude)
    .absolute_value()?;
assert_eq!(
    magnitude.observe()?.native_value::<f64>()?,
    u128::MAX as f64
);
# }
# Ok::<(),Box<dyn std::error::Error>>(())
```
