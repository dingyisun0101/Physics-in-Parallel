
The same native operation grammar supports all numerical widths:

```
use staged_math::{scalar::ScalarValue, NewObject, WriteResultTo};
let initial_value = ScalarValue::try_from_native(2_i16)?;
let increment = ScalarValue::try_from_native(3_i16)?;
let result = (&initial_value).write_result_to(NewObject).scalar_addition(&increment)?;
assert_eq!(result.native_value(), 5_i16);
# Ok::<(), staged_math::Error>(())
```

Each destination adapter is consumed by exactly one operation:

```compile_fail
use staged_math::{scalar::ScalarValue, NewObject, WriteResultTo};
let value = ScalarValue::try_from_native(2_f32).unwrap();
let adapter = (&value).write_result_to(NewObject);
let _first = adapter.scalar_addition(&value).unwrap();
let _second = adapter.scalar_addition(&value).unwrap();
```

Scalar implementation modules are not extension points:

```compile_fail
use staged_math::scalar::native;
```

Squared magnitude preserves the Integer/Real domain. Complex magnitude requires
an explicit Real destination so it cannot be mistaken for the complex square:

```compile_fail
use staged_math::{NewObject, WriteResultTo, scalar::{ComplexValue, ScalarValue}};
let complex_value = ScalarValue::try_from_native(ComplexValue::new(1_f32, 2.0))?;
let _ambiguous_domain = (&complex_value).write_result_to(NewObject).squared_magnitude()?;
# Ok::<(), staged_math::Error>(())
```

Validated kernel proofs are private; consumers cannot skip input checks:

```compile_fail
use staged_math::scalar::kernel::ValidatedPair;
let _proof = ValidatedPair::new(f32::NAN, 1.0);
```

Exceptional-value policies cannot change silently between operands:

```compile_fail
use staged_math::{scalar::{Ieee754Propagation, ScalarValue}, NewObject, WriteResultTo};
let finite = ScalarValue::try_from_native(2_f32).unwrap();
let ieee = ScalarValue::try_from_native_with_policy(3_f32, Ieee754Propagation).unwrap();
let _result = (&finite).write_result_to(NewObject).scalar_addition(&ieee);
```

Different bound floating representations require explicit conversion:

```compile_fail
use staged_math::{scalar::ScalarValue, NewObject, WriteResultTo};
let single = ScalarValue::try_from_native(2_f32).unwrap();
let double = ScalarValue::try_from_native(3_f64).unwrap();
let _result = (&single).write_result_to(NewObject).scalar_addition(&double);
```

Boolean arithmetic is not obtained by treating truth values as integers:

```compile_fail
use staged_math::{scalar::ScalarValue, NewObject, WriteResultTo};
let flag = ScalarValue::try_from_native(true).unwrap();
let _result = (&flag).write_result_to(NewObject).scalar_addition(&flag);
```

Integral division must request its mathematical meaning explicitly:

```compile_fail
use staged_math::{scalar::ScalarValue, NewObject, WriteResultTo};
let count = ScalarValue::try_from_native(3_i16).unwrap();
let _result = (&count).write_result_to(NewObject).scalar_division(&count);
```

In-place work requires mutable access:

```compile_fail
use staged_math::{scalar::ScalarValue, ThisObject, WriteResultTo};
let value = ScalarValue::try_from_native(2_f32).unwrap();
let _result = (&value).write_result_to(ThisObject).scalar_addition(&value);
```

A supplied real magnitude preserves an existing complex component width:

```compile_fail
use staged_math::{WriteResultTo,scalar::{ScalarValue,ComplexValue}};
let source=ScalarValue::try_from_native(ComplexValue::new(3_f32,4.)).unwrap();
let mut wrong_width=ScalarValue::try_from_native(0_f64).unwrap();
(&source).write_result_to(&mut wrong_width).absolute_value().unwrap();
```

Integer-to-Real magnitude binds directly to an existing real destination:

```rust
use staged_math::{WriteResultTo,scalar::ScalarValue};
let exact_count=ScalarValue::try_from_native(u128::MAX)?;
let mut magnitude=ScalarValue::try_from_native(0_f64)?;
(&exact_count).write_result_to(&mut magnitude).absolute_value()?;
assert_eq!(magnitude.native_value(),u128::MAX as f64);
# Ok::<(),staged_math::Error>(())
```
