An explicit codomain authorizes a mathematical inclusion. It does not authorize
changing an already bound field precision. `Integer` includes into `Real` and
`Complex`; `Real` includes into `Complex`. Same-domain inclusions are independent
copies. Complex-to-Real projection is not an inclusion: request a magnitude or
an explicit checked representation conversion with its own documented rules.

```
use staged_math::{NewObject, WriteResultTo, domain::{Complex, Real}, scalar::{ComplexValue, native::ScalarValue}};
let signed_value = ScalarValue::try_from_native(-4_i16)?;
let principal_root = (&signed_value)
    .write_result_to(NewObject.codomain::<Complex>())
    .square_root()?;
assert_eq!(principal_root.native_value(), ComplexValue::new(0_f32, 2.0));
let magnitude = (&principal_root)
    .write_result_to(NewObject.codomain::<Real>())
    .absolute_value()?;
assert_eq!(magnitude.native_value(), 2_f32);
# Ok::<(), staged_math::Error>(())
```

Native values have selected their representation already. A native Integer's new
field result therefore uses the documented f32 default. Convert it explicitly
before an immediate operation when f64 is required. Real/Complex native inputs
preserve their existing component width. Domain-changing results are new owners;
they cannot overwrite an initialized Integer owner with Real values.

```compile_fail
use staged_math::{NewObject, WriteResultTo, domain::Real, scalar::{ComplexValue, native::ScalarValue}};
let complex_value = ScalarValue::try_from_native(ComplexValue::new(1_f32, 2.0))?;
let _projection = (&complex_value).write_result_to(NewObject.codomain::<Real>()).domain_embedding()?;
# Ok::<(), staged_math::Error>(())
```

```compile_fail
use staged_math::{NewObject, WriteResultTo, domain::Complex, scalar::native::ScalarValue};
let truth_value = ScalarValue::try_from_native(true)?;
let _numerical_value = (&truth_value).write_result_to(NewObject.codomain::<Complex>()).domain_embedding()?;
# Ok::<(), staged_math::Error>(())
```
