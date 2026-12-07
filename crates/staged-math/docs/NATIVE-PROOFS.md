# Scalar kernel boundaries

The independent default layer provides checked capabilities over Rust values.
It introduces no numerical owner or alternate construction route.

```rust
use staged_math::{ErrorKind, scalar::{ScalarArithmetic, ScalarDivision}};
assert_eq!(ScalarArithmetic::addition(2_i16, 3_i16)?, 5_i16);
assert_eq!(ScalarArithmetic::addition(i8::MAX, 1_i8).unwrap_err().kind(), ErrorKind::Overflow);
assert_eq!(ScalarDivision::division(1_f32, 0_f32).unwrap_err().kind(), ErrorKind::Domain);
# Ok::<(), staged_math::Error>(())
```

There is no public native scalar wrapper or input factory:

```compile_fail
use staged_math::scalar::native::ScalarValue;
```

```compile_fail
use staged_math::input::native_value;
```

```compile_fail
use staged_math::input::native_values;
```

```compile_fail
use staged_math::input::native_entries;
```

Independent instances are created by a prepared plan, rather than a root shortcut:

```compile_fail
use staged_math::{scalar::Scalar, execution::ExecutionContext};
let definition = Scalar::declare().unwrap();
let _ = definition.instantiate(&ExecutionContext::cpu().unwrap());
```

Private test adapters retain the previous native arithmetic assertions, including
all integer widths, finite failures, complex branch cuts and exact conversion
boundaries. They do not form a runtime API. [Minimal API](MINIMAL-API.md) owns the
construction rules; [coverage](COVERAGE.md) owns qualified numerical combinations.

Checked kernel operations also compose with declared objects through ordinary
function application. For example, rounding needs no separate owner or
initialization API. The callback ABI validates the independently selected
precision; it does not select that precision. This adapter executes on CPU.

```rust
# #[cfg(feature="cpu")] {
use staged_math::{NewObject, MathematicalOperations, execution::ExecutionContext,
    scalar::{Scalar, RealRounding}};
let mut temperature = Scalar::declare()?.with_representation::<f64>()?;
temperature.with_initializer(2.5_f64)?;
let rounded = (&temperature)
    .function_application(<f64 as RealRounding>::nearest_integer)
    .write_result_to(NewObject)?;
let execution_context = ExecutionContext::cpu()?;
let rounded = rounded.prepare(&execution_context)?.instantiate()?;
assert_eq!(rounded.observe()?.native_value::<f64>()?, 2.0);
# }
# Ok::<(), staged_math::Error>(())
```

`binary_function_application` similarly composes `IntegerArithmetic` quotient
operations or `BooleanLogic` with explicit mathematical destinations. The raw
traits retain explicit IEEE operations for native kernels; declared mathematical
objects retain their finite-value contract.
