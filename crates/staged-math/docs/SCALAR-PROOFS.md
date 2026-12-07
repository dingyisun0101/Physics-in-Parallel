Deferred scalar definitions use the same destination grammar as native values:

```
use staged_math::{real, NewObject, MathematicalOperations};
let mut initial = staged_math::scalar::Scalar::declare()?;
initial.with_initializer(real!(0.1))?;
let mut increment = staged_math::scalar::Scalar::declare()?;
increment.with_initializer(real!(0.25))?;
let combined = (&initial).scalar_addition(&increment).write_result_to(NewObject)?;
assert!(combined.literal_descriptor().is_none());
# Ok::<(), staged_math::Error>(())
```

Explicit mathematical embeddings keep deferred field precision unresolved. The
new result can receive its own first-binding constraint before preparation. An
existing Real/Complex operand still fixes component width. Integer lifetime
bounds belong to the original owner and do not turn into Real lifetime bounds.

```
use staged_math::{integer, NewObject, MathematicalOperations, domain::Real, scalar::IntegerBounds};
let mut count = staged_math::scalar::Scalar::declare()?;
count.with_initializer(integer!(3))?;
let count = count.with_integer_bounds(IntegerBounds::inclusive(0..=10)?)?;
let mut divisor = staged_math::scalar::Scalar::declare()?;
divisor.with_initializer(integer!(2))?;
let divisor = divisor.with_integer_bounds(IntegerBounds::inclusive(1..=10)?)?;
let ratio = (&count).scalar_division(&divisor).write_result_to(NewObject.codomain::<Real>())?;
let _double_precision_ratio = ratio.with_representation::<f64>()?;
# Ok::<(), staged_math::Error>(())
```

Configuration tokens and Cartesian components also remain mathematical
definitions. Cartesian construction copies components directly when initialized,
including signed zeros; every component agrees with the selected field width.

```
use staged_math::{NewObject, MathematicalOperations, domain::{Complex, Real}, scalar::{ComplexValue, Scalar}};
let real_component = staged_math::initialization::Initializer::from_real_decimal("0.125")?;
let imaginary_component = staged_math::initialization::Initializer::from_real_decimal("-0.0")?;
let value = Scalar::from_cartesian(&real_component, &imaginary_component)?
    .with_representation::<ComplexValue<f64>>()?;
let imaginary_unit = Scalar::imaginary_unit();
let _rotated = (&value).scalar_multiplication(&imaginary_unit).write_result_to(NewObject)?;
# Ok::<(), staged_math::Error>(())
```

An operation requires a conscious result destination:

```compile_fail
use staged_math::real;
let mut value = staged_math::scalar::Scalar::declare()?;
value.with_initializer(real!(1.0))?;
let _result = value.scalar_addition(&value);
```

Mathematical domains do not change implicitly, even before representation binding:

```rust
# #[cfg(feature="cpu")] {
use staged_math::{
    ErrorKind, NewObject, MathematicalOperations, execution::ExecutionContext, integer, real,
};
let mut count = staged_math::scalar::Scalar::declare()?;
count.with_initializer(integer!(2))?;
let mut length = staged_math::scalar::Scalar::declare()?;
length.with_initializer(real!(3.0))?;
let result = (&count)
    .scalar_addition(&length)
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
use staged_math::{MathematicalOperations, execution::ExecutionContext, input, scalar::Scalar};
let environment = ExecutionContext::cpu()?;
let mut exact_count = Scalar::declare()?.with_representation::<u128>()?;
exact_count.with_initializer(u128::MAX)?;
let exact_count = exact_count.prepare(&environment)?.instantiate()?;
let mut magnitude = Scalar::declare()?.with_representation::<f64>()?;
magnitude.with_initializer(0_f64)?;
let mut magnitude = magnitude.prepare(&environment)?.instantiate()?;
(&exact_count)
    .absolute_value()
    .write_result_to(&mut magnitude)?;
assert_eq!(
    magnitude.observe()?.native_value::<f64>()?,
    u128::MAX as f64
);
# }
# Ok::<(),Box<dyn std::error::Error>>(())
```
