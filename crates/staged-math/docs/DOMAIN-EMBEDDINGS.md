# Explicit mathematical domain inclusions

An explicit codomain authorizes a mathematical inclusion. It does not authorize
changing an already bound field precision. Integer includes into Real and Complex;
Real includes into Complex. Complex-to-Real projection is not an inclusion: request
a magnitude or an explicit checked conversion with its documented rules.

```rust
# #[cfg(feature="cpu")] {
use staged_math::{NewObject, MathematicalOperations, domain::{Complex, Real}, execution::ExecutionContext,
    integer, scalar::{Scalar, ComplexValue}};
let execution_context = ExecutionContext::cpu()?;
let mut signed_value = Scalar::declare()?.with_representation::<i16>()?;
signed_value.with_initializer(integer!(-4))?;
let principal_root = (&signed_value).square_root().write_result_to(NewObject.codomain::<Complex>())?;
let principal_root = principal_root.prepare(&execution_context)?.instantiate()?;
assert_eq!(principal_root.observe()?.native_value::<ComplexValue<f32>>()?, ComplexValue::new(0., 2.));
let magnitude = (&principal_root).absolute_value().write_result_to(NewObject.codomain::<Real>())?;
assert_eq!(magnitude.observe()?.native_value::<f32>()?, 2.);
# }
# Ok::<(), staged_math::Error>(())
```

Domain and representation constraints resolve before filling. Inadmissible
inclusions, Boolean numerical coercion and mismatched field widths report errors.
Already represented owners preserve component precision; an Integer's newly
represented field result follows the documented f32 default unless explicitly
constrained. Domain-changing results cannot overwrite a live Integer owner.
