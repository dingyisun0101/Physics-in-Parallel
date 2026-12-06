# Mathematical handles and numerical binding

Use plain `Scalar`, `Vector`, `Matrix`, `Tensor`, `Field`, `Basis`, `LinearMap`
in declarations, model fields and function signatures.
These handles describe mathematical roles. Their `declare` constructors take
mathematical structure; `with_initializer` attaches the recipe in place. They carry no public scalar-domain
parameter. A required native width follows declaration through
`with_representation::<R>()`; typed input attaches through
`with_initializer(input::native_value(value))` and preserves its existing dtype.
Neither changes execution timing. Native `scalar::native::ScalarValue<Representation>` remains
an independent advanced interoperability tool for an already chosen numerical ABI.

`materialize(&mut self, context)` initializes that existing mathematical object
and returns `Result<()>`; observe through the same handle. Explicit `instantiate`
factories create independent numerical instances. Their specialized `*State`
result types are inferred and retain the advanced immediate numerical-owner API.
The [effect contract](EFFECTS.md) distinguishes these two ownership operations.

`real!` and `integer!` express scalar intent. Native inputs preserve their existing
domain and dtype; saved metadata supplies the same evidence when restoring data.
Zero, one and identity initializers are polymorphic. Operation constraints and
all aliases are resolved together before numerical allocation. Only a component
with no contrary requirement defaults to Real and then f32. Integer lifetime
bounds choose the smallest supported sufficient representation; an existing
native dtype is preserved.

```rust
# #[cfg(all(feature="tensor", feature="cpu"))] {
use staged_math::{
    NewObject, WriteResultTo,
    execution::ExecutionContext,
    input,
    tensor::{Axis, Vector},
};

fn squared_components(values: &Vector) -> staged_math::Result<Vector> {
    values.write_result_to(NewObject).squared_magnitude()
}

let mut velocity = Vector::declare(Axis::with_length(3)?.with_name("component")?)?;
velocity.with_initializer(input::native_values(vec![3_f64, -4., 0.]))?;
let squared_velocity = squared_components(&velocity)?;
let context = ExecutionContext::cpu()?;
assert_eq!(
    squared_velocity
        .instantiate(&context)?
        .observe()?
        .native_values::<f64>()?,
    [9., 16., 0.]
);
# }
# Ok::<(), staged_math::Error>(())
```

Declaration and initialization can be far apart. One reusable declaration can
serve independent launches with different inferred domains and dtypes. Every
initialized owner has one fixed binding for its lifetime.

```rust
# #[cfg(all(feature="tensor", feature="cpu"))] {
use staged_math::{
    execution::ExecutionContext,
    input,
    tensor::{Axis, Vector},
};
let values = Vector::declare(Axis::with_length(2)?)?;
// Other modules can build equations from this handle before input is available.
let context = ExecutionContext::cpu()?;
let integer_run = values
    .prepare_from(input::native_values(vec![3_i16, 4]), &context)?
    .instantiate()?;
let real_run = values
    .prepare_from(input::native_values(vec![3_f64, 4.]), &context)?
    .instantiate()?;
assert_eq!(integer_run.representation_name(), "i16");
assert_eq!(real_run.representation_name(), "f64");
# }
# Ok::<(), staged_math::Error>(())
```

`with_domain::<Domain>()` is an optional mathematical requirement, useful for
polymorphic constants or distributions whose result must have a specified
domain. It never converts values. `with_representation::<Representation>()`
adds a first-binding requirement. Neither method can override incompatible
source evidence. A ready owner has no corresponding setter: use an explicit
conversion to create a new owner, or clone into a new representation.

Every operation still requires `write_result_to`. Ordinary arithmetic preserves
the mathematical domain. Intentional domain inclusions use
`NewObject.codomain::<Domain>()`; they never authorize changing an existing
field precision. A supplied Real destination explicitly selects the result
domain for magnitudes, while an unconstrained destination follows an Integer
source. Integer-to-Real results bind directly to that destination's precision,
without an intermediate f32 result. Complex magnitudes preserve component width.

Domain erasure changes where some errors are diagnosed. Definitions can be
composed before their domains are known; preparation rejects incompatible domains,
unsupported operations and alias requirements before filling data. Ready methods
validate their fixed metadata before execution. Boolean arithmetic and ordering
on Complex remain errors, including for empty objects. The borrow checker still
enforces ownership and view lifetimes.

Numerical buffers remain homogeneous native arrays. Domain resolution and kernel
dispatch occur at object boundaries. Inner numerical loops retain their concrete
types; no dynamically tagged scalar is inserted into each element.
