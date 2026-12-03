# Initializers describe values before execution

An initializer is a recipe. `from_initializer` checks its mathematical signature
and records its dependencies. `prepare` selects representations, storage and
execution resources. `initialize` fills a new independent owner. Reusing a
prepared definition creates another owner; it does not share mutable values.

Tensor, Vector and Matrix expressions are also initializer recipes, owned or
borrowed. They retain the requested argument names and define independent values;
changing the initialized destination cannot mutate the source expression's owner.
Use explicit view constructors when shared numerical identity is intended.
Late declarations accept the same recipes through `initialize_from`. When you
need to inspect binding/resource requirements or reuse a preparation, use
`prepare_from(source, context)` followed by `initialize()`. Scalar, Tensor,
Vector, Matrix and Field share these optional preparation and one-call startup
forms. Source binding preserves the declaration's local axis names; ordered
index sets must agree, and native dtype changes require an explicit conversion.

Use built-in mathematical recipes when precision should remain unresolved:

| Recipe | Meaning and admissible signature |
| --- | --- |
| `zeros()` | Additive identity at every index; Boolean false. |
| `ones()` | Multiplicative identity at every index; Boolean true. |
| `constant(scalar)` | One shared scalar definition at every index; the scalar and object must agree in representation. |
| `identity_matrix()` | Unit diagonal and zero elsewhere on two identical index sets; numeric domains. |
| `arithmetic_progression().first_term(first).common_difference(difference)` | Numeric terms on one axis, using the recurrence below. |

`arithmetic_progression` uses its first term unchanged, then adds the difference
once for each subsequent term. The recurrence runs directly in the representation
selected before launch. Floating-point rounding therefore follows successive
additions, rather than evaluating `first + position * difference` independently.
There is no f64 intermediate, numerical index grid or broadcast buffer.

A one-axis object uses its sole axis. A Tensor or Matrix with more than one axis
must choose `.along_axis("name")`; every other argument repeats those terms.
Terms follow declared index order. Reversed integer labels and categorical
labels do not alter the first value or difference. An empty Cartesian product
evaluates no additions. A singleton uses only the first term. An unused term
past the end is never computed, so its hypothetical overflow cannot reject an
otherwise valid initializer.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{domain::Real, execution::ExecutionContext, initialization, real};
use staged_math::tensor::{Axis, Matrix, Vector};

let environment = ExecutionContext::cpu()?;
let component_axis = Axis::with_labels(["x", "y", "z"]).and_then(|declared_axis| declared_axis.with_name("component"))?;
let coordinates = Vector::from_initializer(
    component_axis,
    initialization::arithmetic_progression().first_term(real!(0)).common_difference(real!(0.25)),
)?.with_representation::<f64>()?;
let prepared = coordinates.prepare(&environment)?;
assert_eq!(environment.resident_bytes(), 0);
let coordinates = prepared.initialize()?;
assert_eq!(coordinates.observe()?.native_values::<f64>()?, &[0., 0.25, 0.5]);

let profiles = Matrix::from_initializer(
    Axis::with_labels(["first", "second"]).and_then(|declared_axis| declared_axis.with_name("sample"))?,
    Axis::with_index_progression(3, -2, 3).and_then(|declared_axis| declared_axis.with_name("position"))?,
    initialization::arithmetic_progression().first_term(real!(2)).common_difference(real!(-0.5)).along_axis("position"),
)?.initialize(&environment)?;
assert_eq!(profiles.observe()?.native_values::<f32>()?, &[2., 1.5, 1., 2., 1.5, 1.]);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Integer lifetime requirements apply to initializer dependencies as they do to all
other mathematical definitions. Declare bounds or a native representation once.
The progression derives an enclosing bound for every prefix from those scalar
requirements. It can therefore select a wider shared representation before
filling. Unbounded initial values alone do not declare a mutable object's lifetime.
Integer overflow and nonfinite field results report a numerical error at the
corresponding mathematical coordinate; a failed launch releases partial owners.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{domain::Integer, execution::ExecutionContext, initialization, integer};
use staged_math::scalar::IntegerBounds;
use staged_math::tensor::{Axis, Vector};

let first_term = integer!(0).with_integer_bounds(IntegerBounds::inclusive(0_u8..=0)?)?;
let difference = integer!(2).with_integer_bounds(IntegerBounds::inclusive(2_u8..=2)?)?;
let sequence = Vector::from_initializer(
    Axis::with_length(200).and_then(|declared_axis| declared_axis.with_name("term"))?,
    initialization::arithmetic_progression().first_term(first_term).common_difference(difference),
)?;
let sequence = sequence.initialize(&ExecutionContext::cpu()?)?;
assert_eq!(sequence.representation_name(), "u16");
assert_eq!(sequence.observe()?.native_values::<u16>()?[199], 398);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

For composition, implement `InitializerRecipe<Object>::define(self, axes)`.
Return an ordinary deferred expression on exactly the requested axes and names.
Define this implementation for a borrowed recipe when it should be reusable.
Its returned graph must own its runtime dependencies. Do not call `initialize`
or fill numerical arrays inside `define`.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{NewObject, Result, WriteResultTo, domain::Real, initialization, real};
use staged_math::initialization::InitializerRecipe;
use staged_math::tensor::{Axis, Tensor};
use staged_math::scalar::Scalar;

struct SquaredProfile {
    initial_coordinate: Scalar,
    coordinate_difference: Scalar,
}
impl InitializerRecipe<Tensor> for &SquaredProfile {
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        let coordinates = Tensor::from_initializer(
            axes.to_vec(),
            initialization::arithmetic_progression().first_term(self.initial_coordinate.clone()).common_difference(self.coordinate_difference.clone()),
        )?;
        (&coordinates).write_result_to(NewObject).hadamard_product(&coordinates)
    }
}
let profile = SquaredProfile {
    initial_coordinate: real!(1), coordinate_difference: real!(0.5),
};
let values = Tensor::from_initializer([Axis::with_length(3).and_then(|declared_axis| declared_axis.with_name("position"))?], &profile)?;
let values = values.initialize(&staged_math::execution::ExecutionContext::cpu()?)?;
assert_eq!(values.observe()?.native_values::<f32>()?, &[1., 2.25, 4.]);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Use `generated_native::<R, _>(callback)` for an arbitrary host function with an
explicit native ABI. The callback receives mathematical labels and returns a
validated `ScalarValue<R>`. It runs at each launch, after admission, and never
runs for an empty object. Its chosen `R` is a hard requirement, like
`input::native_values`; it cannot override a different existing representation.
Use a composed mathematical recipe when native precision should remain unresolved.
These arbitrary callbacks execute on CPU; compute handles any subsequent transfer.

Raw file inputs follow the same deferred lifecycle. `input::EncodedInput` and
`EncodedObject` retain native bytes and metadata before initialization; their
recorded source representation is required information, not an implicit cast.
See the sparse guide for compressed encoding and restoration. Filesystem paths,
atomic writes and checkpoint policy belong to the application.

## Compact canonical composition

`canonical_entries(storage, recipe)` adapts an ordinary one-axis recipe to a
compact Matrix or two-axis Tensor. `CanonicalEntries<Recipe>` retains that recipe
and storage intent; construction and preparation do not fill values. The nested
recipe receives a one-based `entry` axis with exactly the independent-entry count,
in row-then-column order. Mathematical recipes keep precision unresolved; native
inputs retain their existing representation. The outer object selects it once.

```rust
# #[cfg(all(feature="cpu",feature="tensor"))] {
use staged_math::{domain::Real, execution::ExecutionContext, initialization, real,
                  tensor::{Axis, Matrix, Storage}};
let rows = Axis::with_integer_indices(-1..=1).and_then(|declared_axis| declared_axis.with_name("row"))?;
let diagonal = Matrix::from_initializer(
    rows.clone(), rows.with_name("column")?,
    initialization::canonical_entries(Storage::Diagonal,
        initialization::arithmetic_progression().first_term(real!(1)).common_difference(real!(1))),
)?.with_representation::<f64>()?.initialize(&ExecutionContext::cpu()?)?;
assert_eq!(diagonal.observe()?.native_values::<f64>()?, &[1.,0.,0.,0.,2.,0.,0.,0.,3.]);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

The adapter rejects noncompact storage, wrong matrix shapes and wrong nested
cardinalities. Reflected values obey the [structured-storage contract](PACKED-STORAGE.md).
