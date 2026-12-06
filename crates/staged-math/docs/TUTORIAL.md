# staged-math tutorial

This guide documents the implemented test-branch surface. The
[API reduction review](../../../docs/STAGED-API-REDUCTION.md) distinguishes the
latest cleanup from proposed lifecycle changes. The
[execution record](REFACTOR-EXECUTION.md) preserves the completed earlier campaign;
qualification receipts apply to their recorded source snapshots.

See [mathematical handles and numerical binding](HANDLE-INFERENCE.md) for plain
object signatures, domain inference, distant initialization and fixed ready types.

This guide teaches the exported API on the test branch. The [readiness record](READINESS.md)
links the qualified scope and limits. Start with the scalar lesson;
add only the layers your program needs. The [coverage ledger](COVERAGE.md) and
[progress record](PROGRESS.md) distinguish implemented operations from remaining
work and link the qualification evidence. The [public API index](PUBLIC-API.md)
accounts for exported items and generated method families. Each Rust example
below is a documentation test; feature-dependent examples run when that feature
is enabled. The supporting guides contain additional executable lessons.

## 1. Contracts and features

The design uses explicit effects, immutable definitions and ownership to separate
mathematical meaning from execution. A domain says what a value means. A
representation says how an initialized object stores it. A result destination
says whether an operation creates an owner or modifies an existing one.

Follow these rules:

1. Declare mathematical objects and index sets first. Scalar definitions, native
   inputs and saved metadata supply domain evidence. Use an explicit domain
   constraint only when the mathematical model requires one. Axis names and
   other labels are optional; use meaningful labels whenever possible.
2. Apply requirements before preparation. A ready owner has one fixed
   representation and storage format. Aliases share that binding; independent
   objects may choose different bindings in the same execution.
3. Select a result destination for every mathematical operation. A borrowed
   receiver, mutable receiver and consumed receiver have different effects.
4. Request every numerical conversion explicitly. A conflicting width is an
   error, including f32/f64 conflicts. Neither a warning nor a silent cast
   satisfies the contract.
5. Use mathematical labels for element and axis access. Default labels start at
   one. Names are local argument names; equal names do not align objects.
6. Treat preparation, initialization, execution and observation as separate
   lifecycle steps. Observation returns an independent host value; compute owns
   any needed transfer. No backend handle belongs in mathematical code.
7. Handle failures. Finite arithmetic, checked integer intermediates and stated
   algorithm accuracy requirements are part of the API, not optional logging.
   Read the [numerical contract](NUMERICAL-CONTRACT.md) for its precise limits.

| Cargo feature | Adds | Does not require |
| --- | --- | --- |
| Default, no features | Native scalar values, domains and checked numerical capabilities | Compute, tensors, Serde, GPU |
| `deferred` | Scalar definitions, initialization/input and collections | Tensor API or an enabled device backend |
| `tensor` | Tensor, Vector, Matrix and mathematical indexing | CPU/GPU execution support |
| `cpu` | CPU execution for enabled definitions | Tensor API or CUDA |
| `sparse` | Indexed storage and compressed input; implies `tensor` | A new numerical dependency or worker pool |
| `serde` | Serialization of encoded metadata/bytes and index/bound descriptors | Eager numerical decoding |
| `algorithms` | Linear algebra, indexed random recipes, categorical counts and weighted selection | BLAS or a second worker pool |
| `structures` | Cartesian topology, coordinate spaces, graphs and nonperiodic cell indices | Dense linear algebra or a worker pool |
| `formulations` | Fields with topology, sharing the ordinary tensor identity | Physics laws or scheduling policy |
| `transforms` | Real half/full spectra and full complex Fourier transforms; internal RustFFT 6.4.1 | RealFFT dependency, BLAS or another pool |
| `random-streams` | Native stateful streams and seeded initialization recipes | An implicit entropy source or worker pool |
| `cuda` | CPU plus optional CUDA support for the qualified operation subset | GPU placement for every operation |

For example, use `features = ["tensor", "cpu"]` for dense CPU containers, or
`features = ["algorithms", "cpu", "sparse", "serde"]` for the CPU lessons below.
The crate is unpublished; use its repository path while working on this branch.

## 2. Scalar-only programs

Start ordinary mathematical objects with `declare`, including when a concrete
native representation is required. Scalar declarations require `deferred`;
execution requires `cpu` or an admitted backend, without enabling tensors.

```rust
# #[cfg(feature="cpu")] {
use staged_math::{execution::ExecutionContext, integer, scalar::Scalar};
let mut particle_count = Scalar::declare()?.with_representation::<u16>()?;
particle_count.with_initializer(integer!(1200))?;
let execution_context = ExecutionContext::cpu()?;
particle_count.materialize(&execution_context)?;
assert_eq!(particle_count.observe()?.native_value::<u16>()?, 1200);
# }
# Ok::<(), staged_math::Error>(())
```

Omit `with_representation` when no concrete width is required. An already typed
source uses `with_initializer(input::native_value(value))` and preserves its dtype;
it does not need another constructor or a duplicate width annotation. Representation
selection never makes deferred mathematical operations execute immediately.

### Advanced native interoperability

`scalar::native::ScalarValue<R>` is an already represented native value. Its policy parameter uses
`Finite` as the default numerical policy. It is transparent over R, stores no
runtime type tag and allocates no numerical storage. It is available independently
in the default build for an existing native ABI or custom numerical kernel.
It is not the ordinary way to request a dtype on a mathematical declaration.

```rust
use staged_math::{NewObject, ThisObject, WriteResultTo, scalar::native::ScalarValue};

let particles_per_cell = ScalarValue::try_from_native(12_u16)?;
let cell_count = ScalarValue::try_from_native(4_u16)?;
let mut total_particles = (&particles_per_cell)
    .write_result_to(NewObject)
    .scalar_multiplication(&cell_count)?;
let correction = ScalarValue::try_from_native(2_u16)?;
(&mut total_particles)
    .write_result_to(ThisObject)
    .scalar_addition(&correction)?;
assert_eq!(total_particles.native_value(), 50);

// Explicit conversion creates a new representation and consumes on success.
let compact_total = total_particles
    .try_into_representation::<i8>()
    .map_err(staged_math::Error::from)?;
assert_eq!(compact_total.native_value(), 50_i8);
# Ok::<(), staged_math::Error>(())
```

All 12 primitive integer representations, f32/f64 and `ComplexValue<f32/f64>`
have the same applicable arithmetic methods. `bool` has separate logical
methods. `ScalarValue::additive_identity`, `multiplicative_identity` and the
Complex `imaginary_unit` construct identities directly in a selected native type.
`try_from_native_with_policy` explicitly selects `Ieee754Propagation` for native
real/complex propagation. That policy does not relax integer overflow or casts.
Deferred owners currently require finite values.

| Method family | Mathematical meaning and limits |
| --- | --- |
| `scalar_addition`, `scalar_subtraction`, `scalar_multiplication` | Same domain and representation; checked integer intermediates |
| `scalar_division` | Field division; a nonzero denominator is required |
| `floor_division` | Integer quotient rounded toward negative infinity |
| `euclidean_division`, `euclidean_remainder` | Integer quotient/remainder with nonnegative remainder |
| `negation`, `conjugation` | Additive inverse and complex conjugation; unsigned nonzero negation can overflow |
| `absolute_value` | Same-domain absolute value for ordered domains |
| `square_root` | Principal real/complex square root; a negative Real needs an explicit Complex codomain |
| `squared_magnitude` | Same-domain squares for Integer/Real, or explicitly requested Real magnitude squared |
| `floor`, `ceiling`, `truncation`, `nearest_integer` | Real rounding in unchanged native storage; nearest uses ties to even |
| `logical_conjunction`, `logical_disjunction`, `logical_negation` | Boolean logic, with no numerical embedding |

`NewObject.codomain::<Real>()` or `::<Complex>()` requests a mathematically
admissible inclusion and result domain, not a license to change an existing
field width. Integer division into Real is explicit. Complex magnitude is Real.
The [domain embedding guide](DOMAIN-EMBEDDINGS.md) demonstrates these cases.
`try_clone_as`, `try_clone_exact_as`, `try_into_representation`, `conversion`
and `exact_conversion` describe numerical casts; exactness means the documented
native round-trip check. A domain inclusion and a numerical cast are different
requests. Complex-to-Real is a projection and is not a canonical inclusion.

The public native capability traits support generic numerical helpers:
`Representation`, `ScalarArithmetic`, `ScalarDivision`, `IntegerArithmetic`,
`ScalarAbsoluteValue`, `ScalarSquareRoot`, `ScalarMagnitude`, `RealRounding`,
`BooleanLogic`, `ExplicitConversion`, `ScalarEmbedding` and `DomainArithmetic`.
Their checked methods validate raw native arguments. The explicitly named
`ieee_*` methods are the propagation alternatives where admitted. These are
lower-level capabilities for already represented values; ordinary object code
declares mathematical objects and uses the shared destination grammar. The supported representation registry is
sealed. `Domain`, `NumericDomain`, `OrderedNumericDomain`, `FieldDomain` and
`EmbedsInto` are bounds, not hooks for inventing contradictory domain rules.
`ComplexValue` is the num-complex native payload re-export, with its upstream
interoperability API; use our checked destination methods for this crate's
numerical contract.

## 3. Definitions, initializers and source data

`Scalar` describes a future scalar object. `real!` and `integer!` return
initializer recipes that preserve exact decimal tokens. Runtime text uses
`Initializer::from_real_decimal` and `Initializer::from_integer_decimal`.
A literal recipe's `literal_descriptor()` returns its retained source token.
Declare a scalar identity first, then attach the recipe in place.
`ScalarOperand` accepts scalar objects and recipes in deferred scalar arguments;
it resolves signatures during graph construction, preserving existing identities
and numerical representation constraints. `Scalar::from_cartesian` composes Real
components, and `imaginary_unit` describes a derived mathematical constant.

```rust
# #[cfg(feature="cpu")] {
use staged_math::{execution::ExecutionContext, integer, real, scalar::IntegerBounds};
let context = ExecutionContext::cpu()?;
let temperature_initializer = real!(0.1);
assert_eq!(
    temperature_initializer
        .literal_descriptor()
        .unwrap()
        .token(),
    "0.1"
);
let mut temperature = staged_math::scalar::Scalar::declare()?;
temperature.with_initializer(temperature_initializer)?;
temperature.materialize(&context)?;
assert_eq!(
    temperature.observe()?.representation_name(),
    "f32"
);
let mut population = staged_math::scalar::Scalar::declare()?
    .with_integer_bounds(IntegerBounds::inclusive(0..=1_000)?)?;
population.with_initializer(integer!(7))?;
population.materialize(&context)?;
assert_eq!(
    population.observe()?.representation_name(),
    "u16"
);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

A typed native source is a hard representation requirement. Exact literals are
mathematical sources; Real defaults to f32 unless a compatible requirement needs
f64. Declare Integer lifetime bounds when automatic minimal width selection is
wanted: `inclusive`, `contains` and `representation_name` describe/check that
requirement. Initial values alone are not the future range of a mutable object.
Derived operations account for their intermediate ranges too.
For example, `axis_summation(["column"])` over three Integer entries with
lifetime bounds `100..=100` selects u16 for its connected unbound component:
the partial sums must cover `0..=300`. Summing only two such entries fits u8.
A diagonal row or column has at most one contribution, so implicit zeros do
not force a wider type. Ready objects keep their existing representation;
if the sum's proven range needs more width, explicitly clone or convert the
source before summing. The library never widens a ready source silently.

Numerical roots use `declare(structure)` across object roles, then
`with_initializer(recipe)` when input is available. The attachment method mutates
the declaration in place and returns `Result<()>`. Built-in, expression, custom
and borrowed recipes pass directly. `InitializerRecipe::define` is the custom
recipe extension contract. Tensor takes ordered axes; Vector takes one component
axis; Matrix takes row then column axes. Recipes compose through deferred
mathematical expressions, with representation and placement resolved later.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{
    NewObject, WriteResultTo,
    execution::ExecutionContext,
    initialization, real,
    tensor::{Axis, Matrix},
};
let row = Axis::with_integer_indices(-1..=1)?.with_name("site")?;
let component = Axis::with_labels(["x", "y"])?.with_name("component")?;
let mut coordinate = Matrix::declare(row, component)?;
coordinate.with_initializer(
    initialization::arithmetic_progression()
        .first_term(real!(0.25))
        .common_difference(real!(0.5))
        .along_axis("site"),
)?;
let doubled_coordinate = (&coordinate)
    .write_result_to(NewObject)
    .scalar_multiplication(&real!(2))?;
let context = ExecutionContext::cpu()?;
assert_eq!(
    doubled_coordinate
        .instantiate(&context)?
        .observe()?
        .native_values::<f32>()?,
    &[0.5, 0.5, 1.5, 1.5, 2.5, 2.5]
);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Built-in recipes are `zeros`, `ones`, `constant`, `identity_matrix` and
`arithmetic_progression`. Progressions use repeated addition in the eventual
precision along one explicitly named axis; the first term is unchanged. Read
[initialization](INITIALIZATION.md) for empty/singleton cases, integer prefix
bounds and how to implement `InitializerRecipe<Object>::define` for a custom
composed initializer. `GeneratedNative` from `generated_native::<R>` is an
explicit typed host callback that receives mathematical coordinates per launch.
It does not infer a device implementation or a representation-independent ABI.

`input::native_value` and `native_values` retain already rounded native sources.
`native_entries` takes complete mathematical coordinates and selects sparse
storage; duplicate coordinates error. `encoded_values::<R>` binds raw immutable
bytes in the package's canonical element format, validates their structural size and decodes only on launch.
Its `EncodedInput` exposes `len`/`is_empty` and explicit `convert_as` /
`convert_exact_as` recipes. Canonical file/stream endpoints are prepared by the
package; the application chooses where and when to read them. See persistence
below for self-describing objects.

## 4. Mathematical indices and borrowed views

`Axis::with_length` creates labels 1..=length. `with_integer_indices` creates an
inclusive signed interval; `with_index_progression` specifies first label,
nonzero signed step and cardinality. `with_labels` preserves the supplied order
of unique names. `name`, `index_set`, `len`, `is_empty` and `renamed` inspect or
copy axis metadata. `Index` represents integer or named coordinates; `IndexSet`
exposes their ordered definition, `len` and `is_empty`.

`Selection::new` (or `default`) composes `fix_index`, `select_range` and
`select_progression`. A fixed index removes its argument. An interval/progression
retains it in the requested/source order as specified in the
[indexing guide](INDEXING.md). No label is a public zero-based storage offset.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{
    execution::ExecutionContext,
    input,
    tensor::{Axis, Selection, Tensor},
};
let mut positions = Tensor::declare([Axis::with_integer_indices(-2..=2)?.with_name("site")?])?;
positions.with_initializer(input::native_values(vec![10_i16, 20, 30, 40, 50]))?;
let reversed_odd_sites =
    positions.view(Selection::new().select_progression("site", 1, -2, 2)?)?;
let context = ExecutionContext::cpu()?;
assert_eq!(
    reversed_odd_sites
        .instantiate(&context)?
        .observe()?
        .native_values::<i16>()?,
    &[40, 20]
);
let mut state = positions.instantiate(&context)?;
let mut regions = state.split_views_mut([
    Selection::new().select_progression("site", -2, 2, 3)?,
    Selection::new().select_progression("site", -1, 2, 2)?,
])?;
regions[0].write_native_values(&[1_i16, 2, 3])?;
regions[1].write_native_values(&[4_i16, 5])?;
drop(regions);
assert_eq!(
    state
        .observe_element([("site", 0.into())])?
        .native_value::<i16>()?,
    2
);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Definition `view`, `element_view`, `permuted_view`, `renamed_view` and
`reindexed_view` share identity and binding with the source. A cloned definition
is another definition handle, not an independent initialized numerical owner.
A ready `view` borrows its owner; `view_mut` and `split_views_mut` require exclusive
access. Splits prove mathematical disjointness before exposing capabilities.
`ReadyTensorView` / `ReadyTensorViewMut` expose selected axes, representation and
observation; explicit `try_clone` (and the read-only view's `try_clone_as`) makes
an independent owner. `write_native_values` validates the full selected write.

`axis_permutation` creates an independent result with reordered arguments;
`axis_renaming` changes local names; `axis_reindexing` replaces labels without
changing cardinality or moving ordinal-associated values. Matrix and Vector
preserve their rank through `from_tensor`, `as_tensor` and `into_tensor`.
`row_axis`, `column_axis` and `component_axis` expose role-specific signatures.
Selections can remove arguments, so general views intentionally return Tensor
view interfaces. There is no mutable general-container escape that can resize a
ranked owner. Observation `native_value_at` reads mathematical coordinates
without a cast; ready owners also expose `write_native_element`.

## 5. Preparation, environment and joint binding

Use `prepare(&context)` to inspect bindings without filling values, then
`PreparedScalar`, `PreparedTensor`, `PreparedVector` or `PreparedMatrix`'s
`instantiate()` for independent owners. `materialize(&context)` initializes the
existing mathematical object and returns `Result<()>`. Repeated instantiation
from the same prepared plan is independent; repeated in-place materialization
of one live identity is an error. See [effects and return values](EFFECTS.md).
`binding_report()` provides `objects`, `outputs` and `placements`; each
`ObjectBinding` records its domain, representation, equality component, axes,
integer requirements and storage. Dependency ordinals are report-local.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{
    execution::{CpuResources, ExecutionContext, ObjectCollection},
    initialization, real,
    tensor::{Axis, Tensor},
};
// This grant limits compute participation/payload, not total process RAM or CPU time.
let resources = CpuResources::process()?.with_memory_limit(16 * 1024 * 1024);
let context = ExecutionContext::cpu_with_resources(resources, None)?;
let mut pressure = Tensor::declare([Axis::with_length(8)?.with_name("site")?])?;
pressure.with_initializer(initialization::constant(real!(0.25)))?;
let mut reference_pressure = staged_math::scalar::Scalar::declare()?;
reference_pressure.with_initializer(real!(0.25))?;
let reference_pressure = reference_pressure.with_representation::<f64>()?;
let prepared = ObjectCollection::new()
    .include(&pressure)
    .include(&reference_pressure)
    .prepare(&context)?;
assert_eq!(prepared.representation_of(&pressure)?, "f32");
assert_eq!(prepared.representation_of(&reference_pressure)?, "f64");
assert_eq!(context.resident_bytes(), 0);
let first_run = prepared.instantiate()?;
let second_run = prepared.instantiate()?;
assert_eq!(
    first_run.observe(&pressure)?.native_values::<f32>()?,
    &[0.25; 8]
);
assert_eq!(second_run.representation_of(&pressure)?, "f32");
assert!(context.resident_bytes() > 0);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`ObjectCollection::new().include(...)` retains heterogeneous outputs. Shared
aliases bind jointly; disconnected definitions remain independent. Only included
identities can be observed or queried with `representation_of`. Membership does
not cast, widen globally or retain all intermediate results. `MathematicalObject`
is a sealed role bound with an associated `Observation`, suitable for generic
collection helpers; end users do not implement a second runtime.

`ComputeEnvironment::inspect` reports process-visible CPU/CUDA facts and
availability diagnostics; discovery is not a kernel qualification. A CPU context
never initializes CUDA. For mixed operation, use `ExecutionContext::mixed()` or
`builder().mode(ExecutionMode::Mixed).cpu_resources(...).build()`. Builder
`gpu_device(DeviceId)` uses a stable UUID; `gpu_memory_limit_bytes` sets a device
payload limit; `require_gpu` rejects missing accelerator admission. It does not
force all objects to GPU. `resource_lease` retains an externally supplied compute
admission guard, for example from an orchestration adapter. No CubeCL type is
required. A resource grant does not itself prove exclusive reservation.

`CpuResources::process`, `exclusive`, `capacity`, `memory_limit` and
`with_memory_limit` express CPU admission. The current CPU pool requires a grant
covering the full process-visible CPU set; an artificially smaller grant errors.
Restrict process affinity before creating the context when a job is admitted to
a smaller CPU set. The resource limiter used here does exactly that.
`ExecutionContext::resources`,
`report`, `gpu_capabilities`, `gpu_payload_limit`, `resident_bytes`, `verify`
and `placement_for` inspect resources, telemetry and candidate placement. Prepared controller placements and operation alternatives describe the plan;
actual launch counters describe GPU dispatch. A candidate CPU/GPU estimate is not
proof of an executed kernel. See [GPU support](GPU.md). Automatic transfer and
coherent observation remain internal. This continuation's heavy verification
jobs additionally use the repository's hard [OS resource cap](../../../docs/STAGED-MATH-RESOURCE-BUDGET.md).


`ExecutionContext::cuda_libraries()` returns `CudaLibraryStatus` for the optional
`CudaLibrary::{Blas, Solver, Fourier, Sparse}` families when a GPU is admitted.
A status reports loadability, not an operation qualification. Prepare an ordinary
mathematical recipe and inspect `binding_report().operations`: each
`OperationPlacement` gives its `object`, mathematical `operation`,
`gpu_implementation`, `gpu_available` and `reason`. These describe alternatives;
`placements` continues to describe the prepared controllers. A generalized CPU
controller can dispatch numerical work to GPU. Use the cumulative
`ExecutionReport.gpu_launches` and `transfers` around execution to observe actual
GPU callbacks and physical traffic. The report also includes accepted CPU/GPU
identity and live charged payload. Native CPU loops are not GPU callbacks.

The same recipe and result-destination grammar works in both modes:

```rust
# #[cfg(all(feature = "cpu", feature = "algorithms"))] {
use staged_math::execution::{ExecutionContext, ExecutionMode};
use staged_math::tensor::{Axis, Matrix};
use staged_math::{NewObject, WriteResultTo, input};
let execution_context = ExecutionContext::builder()
    .mode(ExecutionMode::Mixed)
    .build()?;
let mut coefficient_matrix = Matrix::declare(Axis::with_length(2)?, Axis::with_length(2)?)?;
coefficient_matrix.with_initializer(input::native_values(vec![2.0_f32, 0.0, 0.0, 3.0]))?;
let squared_operator = (&coefficient_matrix)
    .write_result_to(NewObject)
    .matrix_multiplication(&coefficient_matrix)?;
let prepared_operator = squared_operator.prepare(&execution_context)?;
for alternative in &prepared_operator.binding_report().operations {
    println!("{}: {}", alternative.operation, alternative.reason);
}
let initialized_operator = prepared_operator.instantiate()?;
let observed_operator = initialized_operator.observe()?;
assert_eq!(
    observed_operator.native_values::<f32>()?,
    &[4.0, 0.0, 0.0, 9.0]
);
println!("GPU callbacks: {}", execution_context.report().gpu_launches);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

No upload/download step is needed. Small calculations can select CPU even in
mixed mode. A native owner uploads once when needed, caches its representation,
and restores host data automatically after device edits. Whole observation and
file output can transfer data. Dense/sparse format and numerical representation
stay fixed: unsupported GPU algorithms keep the native CPU implementation.
[GPU coverage](GPU.md) lists eligible operations, ownership/fusion barriers,
provider prerequisites and numerical contracts.

## 6. Explicit ownership, destinations and errors

`write_result_to` returns a single-use `ResultWriter`, never a persistent mode.
`NewObject`, `ThisObject` and `CodomainDestination` are capabilities, not global
settings. Only mathematically meaningful combinations have methods.

| Expression | Effect |
| --- | --- |
| `(&source).write_result_to(NewObject).operation(...)` | Borrow source, produce an independent result |
| `(&mut source).write_result_to(ThisObject).operation(...)` | Update the same role, signature and binding |
| `source.write_result_to(NewObject).operation(...)` | Consume on success; preserve source in `OperationFailure` on numerical/shape failure |
| `(&source).write_result_to(&mut destination).operation(...)` | Check and write supplied compatible storage |
| `(&source).write_result_to(NewObject.codomain::<Real>()).operation(...)` | Explicitly select an admissible mathematical result domain |

A definition update is an owned `ScalarUpdate`, `TensorUpdate`, `VectorUpdate` or
`MatrixUpdate`; constructing it does not mutate values. Attach it to an
`UpdatePlan`. A ready update executes immediately. Definition updates expose
the destination/value identity or axes for inspection. Scalar-producing operations
cannot overwrite a Tensor owner. Supplied destinations must preserve their
pre-existing representation and shape. A consuming operation is a promise about
ownership, not a promise that every algorithm can reuse the original buffer.

Ready owners expose `try_clone`, `try_clone_as`, `try_clone_exact_as` and
`try_into_representation`. Tensor/ranked owners also expose
`try_clone_with_storage` / `try_into_storage`. `independent_copy`, `conversion`,
`exact_conversion`, `storage_conversion` and `domain_embedding` express the
corresponding destination-driven operations. Ready owners expose an
`execution_context` handle for further admitted work, not a backend buffer.

```rust
use staged_math::{ErrorKind, NewObject, WriteResultTo, scalar::native::ScalarValue};
let maximum = ScalarValue::try_from_native(u8::MAX)?;
let one = ScalarValue::try_from_native(1_u8)?;
let failure = maximum
    .write_result_to(NewObject)
    .scalar_addition(&one)
    .unwrap_err();
assert_eq!(failure.error().kind(), ErrorKind::Overflow);
let recovered = failure.into_source();
assert_eq!(recovered.native_value(), u8::MAX);
# Ok::<(), staged_math::Error>(())
```

`Error::kind()` provides `Domain`, `Overflow`, `NonFinite`, `Indices`,
`Representation`, `Inexact`, `Aliasing`, `Unsupported` or `Execution` without text
parsing. `Error::new` supports custom checked callbacks. `Result<T>` is this
crate's checked result alias. Inspect `OperationFailure::error` before
`into_source`; backend invalid-state rules still apply. Numerical/destination
validation failures preserve the covered initialized destination. Retained
transition failures poison the state and do not promise transaction rollback of
previously completed ordered writes.

## 7. Tensor, vector and matrix operations

All operations begin with an explicit destination. Same-domain operands must
agree in representation; compatible ordered index sets are checked by argument
position. Axis names identify the slots you explicitly select. Last arguments
vary fastest in logical observation and deterministic folds.

| Operations | Arguments and result |
| --- | --- |
| `tensor_addition`, `tensor_subtraction`, `hadamard_product`, `entrywise_division` | Corresponding entries; division requires a Field domain |
| `scalar_addition`, `scalar_multiplication`, `scalar_division` | A mathematical Scalar acting on every entry |
| `constant_assignment` | One Scalar replaces all selected entries; Boolean values are supported |
| `axis_scalar_multiplication` | One scale per vector over an explicitly named component argument |
| `negation`, `conjugation`, `absolute_value`, `square_root`, `squared_magnitude` | Entrywise admitted scalar operations; explicit codomains where needed |
| `entrywise_mapping`, `binary_entrywise_mapping` | Explicit typed host functions; finite output and fixed representation checked |
| `function_application`, `binary_function_application` | Corresponding typed Scalar host functions |
| `broadcasting(target_axes, target_arguments)` | One explicit target selector per source argument, in source order; ordered index sets must agree. Names never align arguments automatically. |
| `summation`, `axis_summation` | Scalar total or a Tensor retaining free arguments; logical-order partial sums |
| `tensor_product`, `contraction`, `batched_contraction` | Explicit paired contracted/batch arguments; free slots retain meaning |
| `bilinear_inner_product`, `hermitian_inner_product` | Scalar pairing over all corresponding Tensor or Vector entries; Hermitian conjugates the left |
| `cross_product`, `exterior_product` | Three-component oriented cross product, or antisymmetric two-slot Vector product |
| `transpose`, `hermitian_transpose` | Matrix argument swap, with conjugation for the latter |
| `matrix_multiplication`, `matrix_vector_multiplication` | Contract matrix column with right row/component argument |
| `trace` | Square Matrix with matching row/column ordered index sets |
| `euclidean_norm`, `squared_euclidean_norm`, `euclidean_normalization` | Vector or general Tensor entry norm/normalization; zero normalization errors |
| `frobenius_norm`, `squared_frobenius_norm`, `frobenius_normalization` | Matrix entry norm/normalization, using rigorous Matrix terminology |
| `axis_euclidean_norms`, `axis_squared_euclidean_norms`, `axis_euclidean_normalization` | Explicit component axis; norms remove that slot, normalization retains it |
| `maximum_absolute_magnitude` | Real scalar maximum; empty objects error |

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{
    NewObject, WriteResultTo,
    execution::ExecutionContext,
    input,
    tensor::{Axis, Matrix, Vector},
};
let equation = Axis::with_integer_indices(-1..=0)?.with_name("equation")?;
let component = Axis::with_labels(["x", "y"])?.with_name("component")?;
let mut operator = Matrix::declare(equation, component.clone())?;
operator.with_initializer(input::native_values(vec![2_f32, 1., 0., 3.]))?;
let mut displacement = Vector::declare(component)?;
displacement.with_initializer(input::native_values(vec![4_f32, 5.]))?;
let response = (&operator)
    .write_result_to(NewObject)
    .matrix_vector_multiplication(&displacement)?;
let context = ExecutionContext::cpu()?;
assert_eq!(
    response
        .instantiate(&context)?
        .observe()?
        .native_values::<f32>()?,
    &[13., 15.]
);
let magnitude_squared = (&displacement)
    .write_result_to(NewObject)
    .bilinear_inner_product(&displacement)?;
assert_eq!(
    magnitude_squared
        .instantiate(&context)?
        .observe()?
        .native_value::<f32>()?,
    41.
);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Tensor contraction pairs are `(left_axis, right_axis)`; batched contraction has
separate contracted and matched-but-unsummed pairs. Free-axis names must be
unambiguous. Rename explicitly before a product that would create two slots with
the same local name. `axis_permutation` states a desired free-argument order.
Full bilinear/Hermitian pairings avoid an intermediate product tensor; see
[inner products](INNER-PRODUCTS.md). Same-domain methods never silently convert
Integer inputs to fields. The supplied Real destination of an intrinsic metric
explicitly states its codomain and, when introducing a new field, its precision;
existing field component widths remain fixed. See
[filling and metrics](FILLING-AND-METRICS.md).

A user host callback needs an explicit R and host execution. Its errors pass
through the checked API. It is not automatically a CUDA kernel. The numerical
contract fixes ordered sums where specified; faster reassociation by an external
crate is not automatically the same finite-precision algorithm. Current
qualification and cost limits remain in [performance](PERFORMANCE.md).

General tensor contractions introduce new free arguments. A compact input matrix
keeps its storage; a new tensor result uses ordinary dense storage rather than
assuming those new arguments have the input's matrix-specific support. Sparse
inputs retain a sparse result by default. Ranked `matrix_multiplication` instead
preserves the receiver's declared matrix support and errors if the result would
violate it. Explicit result storage requirements or supplied destinations select
the intended representation without rebinding an existing source.

## 8. Dense linear algebra and reusable factorizations

Enable `algorithms` and `cpu`. Operands must use f32/f64 or the corresponding
Complex components. Integer input needs an explicit field embedding before
preparation. Sparse input needs an explicit dense conversion. Input packing
preserves mathematical labels; no nalgebra type appears in user code.

```rust
# #[cfg(all(feature="algorithms",feature="cpu"))] {
use staged_math::{
    NewObject, WriteResultTo,
    execution::{ExecutionContext, ObjectCollection},
    input,
    tensor::{Axis, Matrix, Vector},
};
let equation = Axis::with_length(2)?.with_name("equation")?;
let unknown = equation.with_name("unknown")?;
let mut stiffness = Matrix::declare(equation.clone(), unknown)?;
stiffness.with_initializer(input::native_values(vec![4_f64, 1., 1., 3.]))?;
let mut force = Vector::declare(equation)?;
force.with_initializer(input::native_values(vec![1_f64, 2.]))?;
let factors = (&stiffness).write_result_to(NewObject).lu_factorization()?;
let displacement = (&factors).write_result_to(NewObject).linear_solve(&force)?;
let upper_factor = (&factors)
    .write_result_to(NewObject)
    .upper_triangular_factor()?;

let context = ExecutionContext::cpu()?;
let results = ObjectCollection::new()
    .include(&displacement)
    .include(&upper_factor)
    .instantiate(&context)?;
for (actual, expected) in results
    .observe(&displacement)?
    .native_values::<f64>()?
    .iter()
    .zip([1. / 11., 7. / 11.])
{
    assert!((actual - expected).abs() < 1e-14);
}
// The solve and extraction shared one numerical factorization in this run.
// Ready factors are also available for immediate admitted operations.
let prepared_factors = factors.prepare(&context)?;
let ready_factors = prepared_factors.instantiate()?;
assert_eq!(ready_factors.representation_name(), "f64");
let _diagnostics = ready_factors.diagnostics()?;
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Direct `linear_solve`, `positive_definite_solve`, `lower_triangular_solve`,
`upper_triangular_solve` and `least_squares` accept Vector or Matrix right-hand
sides and preserve that result role. Their output indices are unknowns, not the
input equation slot. `LinearSystemRightHandSide` and
`InitializedLinearSystemRightHandSide` express those generic public role bounds.

| Recipe / marker | Reusable results and assumptions |
| --- | --- |
| `lu_factorization` / `PivotedLu` | Pivoted LU; `lower_triangular_factor`, `upper_triangular_factor`, `row_permutation`, `column_permutation`; reusable `linear_solve` |
| `qr_factorization` / `HouseholderQr` | Column-pivoted QR; `orthonormal_column_factor`, `upper_triangular_factor`, `column_permutation`; reusable `least_squares` |
| `cholesky_factorization` / `CholeskyFactorization` | Hermitian positive definite input; `lower_triangular_factor`; reusable `linear_solve` |
| `singular_value_decomposition` / `SingularValueDecomposition` | `left_singular_vectors`, `singular_values`, `right_singular_vectors_adjoint` |
| `hermitian_eigendecomposition` / `HermitianEigendecomposition` | `eigenvalues` and `eigenvectors` for verified symmetric/Hermitian input |
| `schur_decomposition` / `SchurDecomposition` | `schur_vectors` and `schur_form`; real quasi-triangular or complex triangular form |
| `eigendecomposition` / `GeneralEigendecomposition` | General Complex eigenvalues/eigenvectors; explicitly embed Real inputs in Complex |

Dense and Sparse operands use these same methods. For this provider's dense
factorization workspace on a non-dense operator, explicitly choose
`with_dense_workspace()` on the operation writer or factorization recipe.
`BindingReport.objects[*].working_storage` reports a
`WorkingStorageRequirement`: algorithm, format, retained/temporary byte estimates
and required/supplied permission. Missing permission is `ErrorKind::Workspace`;
preparation fills no numbers. Sparse/compact triangular substitution avoids a
full dense operator copy. Supplied Sparse results preserve their storage; new
results can request `with_storage(Storage::Sparse)`. A sparse Basis uses the same
explicit permission for its QR solver. See the runnable
[working-storage lesson](WORKING-STORAGE.md) for the complete lifecycle, canonical
reload and storage-selection guide. `DenseWorkspaceWriter` is the one-use adapter
returned by `ResultWriter::with_dense_workspace`; users normally let Rust infer it.

`Factorization<A>` is a definition, `PreparedFactorization` fixes preparation,
and `FactorizationState` retains reusable admitted factors. Definition
`with_representation` sets the first binding; `with_maximum_iterations` requires
a positive convergence limit. `materialize`/`prepare`/`binding_report` follow the
same lifecycle. A ready factor exposes `source_axes`, `representation_name` and
`diagnostics() -> FactorSummary`. It reports algorithm, source rows/columns, native representation and an
optional numerical-rank estimate. Pivot/residual/convergence checks currently
appear in operation failures and validation; they are not extra fields promised
on FactorSummary. No finite residual proves universal conditioning.
`FactorizationAlgorithm`, `LinearSystemSolver` and `LeastSquaresSolver` are sealed
capability bounds. Extraction operations use the same result destinations as
other mathematical work where implemented; consuming failures retain factors.
Deferred solves and component extraction share one factor dependency per
initialized run. Cloning a factor definition preserves that identity. Preparing
never factorizes; independent initialization calls build independent numerical
owners. A retained run keeps its factors as a snapshot of the initial operator,
including when that operator is subsequently updated. To factor an updated
operator, explicitly construct a new factorization. Checkpoint restoration
rebuilds factors from their saved operator snapshot without rerunning the
original initializer. Factor arrays remain resource-admitted until the last
run owner drops; ordinary scalar buffers have no factor cache or mutation tracking.
See [shared factorization semantics](SHARED-FACTORIZATIONS.md).
Non-unique phases/signs and degenerate
subspaces require reconstruction/subspace checks, rather than entrywise eigenvector
comparisons. Current broader accuracy/layout/performance gaps stay explicit in
the coverage ledger.

Compact matrix storage uses the same `Matrix` and two-axis `Tensor` owners.
`with_storage(Storage::Diagonal)`, `UpperTriangular`, `StrictUpperTriangular`,
`LowerTriangular`, `StrictLowerTriangular`, `Symmetric` and `Antisymmetric` select canonical support before
initialization, independently of type. The [compact-storage lesson](PACKED-STORAGE.md)
explains rectangular shapes, forced zeros, checked writes and explicit general
results, reflected-write rules, canonical recipe composition and direct compact
persistence. These formats need `tensor` and `cpu`, without `sparse`.

## 9. Observation, sparse traversal and persistence

An observation is independent host data. `observe`, selected `view(...).observe`
and `observe_element` request coherent values; `native_value` / `native_values`
check the actual representation once and never cast. `byte_len` counts owned
numerical host payload, not the resident compute grant or every metadata byte.
An explicit full native slice on a sparse or compact observation materializes a dense cache.
Use the sparse traversal methods to keep compression.

`stored_entry_count`, `for_each_stored_entry::<R>` and `stored_entries::<R>` work
on Tensor/Matrix/Vector observations. The visitor receives mathematical indices
in axis order. It may stop with an error; earlier application side effects remain.
Collected `StoredEntry<R>` exposes `indices()` and `native_value()`. Dense zeros
and compact canonical zeros are visited; implicit backgrounds are omitted, and
explicit signed zeros remain. Stored count is therefore not nonzero count. Empty and order-zero objects
follow their mathematical cardinality. See the runnable
[sparse guide](SPARSE-STORAGE.md), including billion-entry logical shapes without
dense observation expansion.

`encoded_object()` on a ready owner or observation captures values,
source representation, axes, integer requirements and raw bytes in `EncodedObject`.
Its `schema_version`, `source_representation`, `axes`,
`integer_bounds`, `encoded_bytes` and `is_sparse` access metadata without decoding.
`from_parts` / `from_sparse_parts` validate raw records. One
`ENCODED_OBJECT_SCHEMA_VERSION` identifies the canonical envelope for Dense,
Sparse and compact storage. `from_compact_parts` and `compact_storage` describe
compact support; canonical bytes remain raw until launch. Byte order is internal
and has no user-selectable setting. Older experimental envelopes are rejected
rather than silently reinterpreted. See [canonical encoding](CANONICAL-ENCODING.md).
`SourceRepresentation::domain_name` and
`element_bytes` interpret source format metadata; pointer widths are explicit.
`EncodedRepresentation` supplies native `ELEMENT_BYTES`, `encode_element` and
`decode_element` for approved source types.

With the `serde` feature, the package also owns canonical file and stream I/O.
`prepare_serialization_to(destination)` and
`prepare_deserialization_from(source)` retain endpoints; their consuming
`execute()` methods perform the requested I/O once. Paths convert directly to
endpoints. `serialization::reader` and `writer` adapt caller-owned streams.
The format contains a compact metadata header followed by native binary payloads;
there is no codec or byte-order setting.

```rust
# #[cfg(all(feature="tensor",feature="cpu",feature="serde"))] {
use staged_math::{
    execution::ExecutionContext,
    initialization::constant,
    real, serialization,
    tensor::{Axis, Vector},
};
use std::io::Cursor;
let execution_context = ExecutionContext::cpu()?;
let mut velocity_definition =
    Vector::declare(Axis::with_labels(["horizontal", "vertical"])?.with_name("component")?)?;
velocity_definition.with_initializer(constant(real!(1.5)))?;
let velocity_state = velocity_definition.instantiate(&execution_context)?;
let mut saved_velocity = Vec::new();
velocity_state
    .prepare_serialization_to(serialization::writer(&mut saved_velocity))?
    .execute()?;
// File paths use the same grammar: prepare_serialization_to("velocity.staged").
let velocity_source =
    Vector::prepare_deserialization_from(serialization::reader(Cursor::new(saved_velocity)))?;
// A declaration can receive the source directly; there is one initialization call.
let mut restored_definition = Vector::declare(velocity_state.component_axis().clone())?;
restored_definition.with_initializer(velocity_source)?;
let restored_velocity = restored_definition.instantiate(&execution_context)?;
assert_eq!(restored_velocity.representation_name(), "f32");
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Loading returns a deferred definition, or supplies a recipe through `with_initializer`;
metadata parsing precedes joint binding and numerical decoding. The saved native
dtype remains a hard source requirement. A conflicting precision request errors;
it does not cast the input. Numerical load plans support
`with_conversion_to::<T>()` or `with_exact_conversion_to::<T>()` before execution.
These configure a new owner's conversion, performed when it initializes; the
saved source remains unchanged. A plan accepts one conversion target. Exact
conversion preserves the mathematical value; unchanged-dtype persistence also
preserves native signed-zero bits.
`SerializationSource::with_maximum_bytes` bounds encoded input size, including
metadata. Dropping a prepared operation leaves its endpoint untouched. File
writes replace the destination after a complete write; a failed stream write can
leave bytes in the caller's stream. Prepared operations are consumed by execution.

The same preparation methods preserve Field topology, LinearMap coordinate-space
roles, Basis generating vectors, Factorization operator/algorithm settings,
NeighborGraph topology/weights, SpatialIndex positions/geometry,
CartesianLattice/CoordinateSpace descriptors and StateCheckpoint metadata. Basis independence is rechecked when it initializes;
recomputable factors are not stored as executable backend objects. These methods
retain the independent feature layers. Whole-model input schemas and canonical
batch files are covered in lesson 16. See [canonical encoding](CANONICAL-ENCODING.md).
For standalone factors, `Factorization::<PivotedLu>::prepare_deserialization_from`
selects the mathematical algorithm rather than a dtype. The saved native
precision remains fixed unless one explicit load conversion requests a new owner.

For low-level numerical envelopes and explicit source conversions:

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{
    execution::ExecutionContext,
    input,
    tensor::{Axis, Vector},
};
let context = ExecutionContext::cpu()?;
let mut velocity = Vector::declare(Axis::with_labels(["x", "y"])?.with_name("component")?)?;
velocity.with_initializer(input::native_values(vec![-0_f32, 1.5]))?;
let velocity = velocity.instantiate(&context)?;
let saved = velocity.encoded_object()?;
let restored_definition = saved.vector_definition()?;
// Values stay encoded until initialization.
let restored = restored_definition.instantiate(&context)?.observe()?;
assert_eq!(
    restored.native_values::<f32>()?[0].to_bits(),
    (-0_f32).to_bits()
);
assert_eq!(restored.native_values::<f32>()?[1], 1.5);
let wider = saved
    .converted_vector_definition::<f64>()?
    .instantiate(&context)?;
assert_eq!(wider.representation_name(), "f64");
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`scalar_definition`, `tensor_definition`, `vector_definition` and
`matrix_definition` restore roles with checked shape/domain. The
`converted_*_definition::<T>` and `exactly_converted_*_definition::<T>` families
request explicit launch-time conversion. Serde serializes `EncodedObject` and
validated metadata descriptors; numerical bytes still decode at initialization.
The application chooses locations, timing, model revisions and schema migration.
An encoded view restores an independent object,
not its unsaved parent alias. A saved array alone does not identify a retained program. Use the checkpoint
contract below to restore the included owners and transition count; application
callbacks and native advancing streams still require separate application state.

## 10. Retained execution and orchestration boundaries

`UpdatePlan::ordered` evaluates writes in the declared sequence, each seeing
previous writes. `simultaneous` evaluates right-hand sides from the same starting
state and rejects overlapping destinations. Attach included updates to included
objects before preparation. An update recipe is not an immediately executed
assignment. Transitive constants need not be included as observable outputs.

```rust
# #[cfg(feature="cpu")] {
use staged_math::{
    ThisObject, WriteResultTo,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    real,
};
let mut population = staged_math::scalar::Scalar::declare()?;
population.with_initializer(real!(1))?;
let mut increment = staged_math::scalar::Scalar::declare()?;
increment.with_initializer(real!(0.5))?;
let update = (&mut population)
    .write_result_to(ThisObject)
    .scalar_addition(&increment)?;
let experiment = ObjectCollection::new()
    .include(&population)
    .with_transition(UpdatePlan::ordered((update,)));
let context = ExecutionContext::cpu()?;
let prepared = experiment.prepare(&context)?;
let mut state = prepared.instantiate()?;
state.execute()?;
state.execute()?;
assert_eq!(state.completed_steps(), 2);
assert!(!state.is_failed());
assert_eq!(state.observe(&population)?.native_value::<f32>()?, 2.);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`StatefulObjectCollection` and `PreparedStatefulObjectCollection` bind initial
values and transitions jointly. A `StatefulObjectCollectionState` exposes
`execute`, `completed_steps`, `is_failed`, `observe`, `representation_of` and
`binding_report`. Successful calls count complete transitions; failure poisons
execution and observation, with no silent retry. Membership, aliasing and
permanent bounds are validated before execution wherever they can be proven.
This machinery supplies mathematical transitions, not a scientific timestep,
event law, experiment scheduler or independent worker pool. Scientific Workflow
owns dispatch and coordination; physical laws belong to physics/application
code. The application-owned `staged-math-series` consumer demonstrates real
Workflow admission and verified native-precision recording without a host mirror.

Retained `checkpoint(program_revision)` captures canonical owners once.
`PreparedStatefulObjectCollection::restore(checkpoint, program_revision)` restores
independent live state and aliases, without rerunning initializers. The revision
is application-authored and must identify equations and owner order. The
[checkpoint lesson](CHECKPOINTS.md) covers `StateCheckpoint`, header inspection,
optional Serde, fixed-binding failures and external stochastic-state obligations.


## 11. Random initialization and reproducible streams

Enable `algorithms` for indexed randomness. `ResolvedRng::new(seed, method)`
records an explicit identity; `from_entropy` is a separate fallible request.
`RngMethod` names and `encode_seed` are stable interchange metadata. Use
`ensure_supported` at an application boundary. `IndexedRng::new` rejects a
stateful-only method rather than substituting another algorithm.

A random initializer is a definition. It fills numbers only at initialization
or retained execution, in the precision selected for its component:

```rust
# #[cfg(all(feature="algorithms",feature="cpu"))] {
use staged_math::{
    algorithm::random::{
        IndexedNormal, IndexedRng, RandomCoordinates, ResolvedRng, RngMethod, domain,
    },
    execution::ExecutionContext,
    real,
    tensor::{Axis, Vector},
};
let random = IndexedRng::new(ResolvedRng::new(7182, RngMethod::IndexedSplitMix64))?;
let mut velocity =
    Vector::declare(Axis::with_labels(["x", "y", "z"])?.with_name("component")?)?;
velocity.with_initializer(
    IndexedNormal::new(
        random,
        RandomCoordinates::new(0, domain("tutorial.initial_velocity.v1")),
    )
    .mean(real!(0))
    .standard_deviation(real!(0.25)),
)?;
let prepared = velocity.prepare(&ExecutionContext::cpu()?)?;
let first = prepared.instantiate()?;
let replay = prepared.instantiate()?;
assert_eq!(
    first.observe()?.native_values::<f32>()?,
    replay.observe()?.native_values::<f32>()?
);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`IndexedUniform` accepts minimum and maximum Real definitions. It applies the
native formula `minimum + (maximum - minimum) * unit`; the unit is in [0,1),
but rounding of that affine expression can reach the maximum. An overflowing
width or nonfinite result errors. `IndexedNormal` uses native Box–Muller with
finite mean and nonnegative standard deviation. `IndexedBernoulli` accepts a
Real probability in `[0, 1]` and produces Boolean or numerical zero/one, including
Complex zero/one. Probability component precision agrees with Real/Complex output;
Integer/Boolean outcomes have an independent binding. Invalid distributions error
even when the output has zero entries.

`RandomCoordinates` records iteration, stream, first item and components per item.
Flattened ordinal `j` selects item `first_item + j/components` and component
`j%components`; this is explicit native stream metadata, distinct from mathematical
axis labels. Preserve all coordinates, not only the seed. `with_components`
rejects zero and item-coordinate overflow is checked. `with_iteration_counter`
uses an ordinary authoritative `Scalar` as the iteration coordinate.
Include that counter in the retained collection and advance it explicitly;
checkpoint restoration then resumes randomness without a hidden host mirror.
Each supplied counter replaces the fixed `iteration` coordinate and must fit u64
without a floating conversion.

`RandomReal` is a sealed native f32/f64 capability for interoperability.
`unit_as::<R>`, `standard_normal_as::<R>` and `uniform_index` use indexed
coordinates directly. One generic method serves each distribution at both native
precisions; there are no separate precision-named entry points. Integer target sampling
uses rejection, avoiding floating scaling. `domain(name)` is stable FNV-1a over
the exact UTF-8 name; it is neither cryptographic nor collision-free. Applications
own fully qualified purpose names and their reserved-domain registry.

Enable `random-streams` for six explicitly selected stateful methods. The
`seeded_uniform`, `seeded_normal`, `seeded_uniform_integer` and
`seeded_bernoulli` recipes also defer filling and endpoint precision. Integer
recipes require lifetime bounds or an explicit representation, as other Integer
objects do. Every independent initialization starts a fresh stream from its
recorded seed. Reinitializing a recipe is not continuation of a stateful stream.

For an application that already owns represented slices:

```rust
# #[cfg(feature="random-streams")] {
use staged_math::algorithm::random::{
    NativeDistribution, NativeRandomStream, RandomStreamLayout, ResolvedRng, RngMethod,
};
let mut stream = NativeRandomStream::<f32>::new(
    ResolvedRng::new(39, RngMethod::Pcg64),
    NativeDistribution::Normal {
        mean: 0.,
        standard_deviation: 1.,
    },
    RandomStreamLayout::PipVersion1,
)?;
let mut samples = [0.; 8];
stream.fill_slice(&mut samples)?;
stream.fill_slice(&mut samples)?; // advances the same owned stream
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`NativeDistribution` has explicitly represented parameters. Its Bernoulli
probability uses rand's declared f64 ABI; the mathematical Bernoulli recipe above
has a late-bound Real probability. `RandomSample` is the sealed supported sample
registry. `set_distribution` validates without advancing lanes; `distribution`,
`resolved_rng` and `layout` inspect metadata. `fill_slice` stages samples and
clones lanes so failure preserves both output and stream; include that cost when
benchmarking. `PipVersion1` uses 32 deterministic lanes, with chunking dependent
on call length, independent of worker count. Preserve method, seed, distribution,
layout version and the complete sequence of call shapes for replay. Native
stateful streams are application-owned; collection checkpoints do not serialize
their private engines. Retained mathematical stochastic programs should use an
included indexed counter.

## 12. Categorical state and exact weighted selection

A categorical tensor contains Integer category **values**. `category_counts`
requires an integer-labelled category axis and returns counts in that axis's
order. Default category labels are one through K; an explicit progression can
include negative labels or descend. Named display labels can be applied with
explicit result reindexing. A value outside the declared category set reports
its mathematical input coordinates. Empty fields produce zero counts; an empty
category set rejects every nonempty field.

```rust
# #[cfg(all(feature="algorithms",feature="cpu"))] {
use staged_math::{
    NewObject, WriteResultTo,
    execution::ExecutionContext,
    input,
    tensor::{Axis, Tensor},
};
let mut categories = Tensor::declare([Axis::with_integer_indices(-1..=2)?.with_name("site")?])?;
categories.with_initializer(input::native_values(vec![1_i16, 3, 1, 2]))?;
let counts = (&categories)
    .write_result_to(NewObject)
    .category_counts(Axis::with_length(3)?.with_name("category")?)?
    .instantiate(&ExecutionContext::cpu()?)?;
assert_eq!(counts.representation_name(), "u8");
assert_eq!(counts.observe()?.native_values::<u8>()?, [2, 1, 1]);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Label and count representations are independent. The count result derives the
lifetime bound zero through population and binds once to its minimal width,
unless a supplied destination or explicit first requirement chooses another
sufficient width. Ready, deferred, supplied, consuming and retained histogram
forms share this rule. In-place replacement of a label field with a histogram
has a different role and is not an available operation.

The native interoperability boundary uses zero-based category IDs:
`label_counts<L,C>`, `validate_label_counts<L,C>` and `replace_label<L,C>` support
all twelve native integer widths independently. `replace_label` validates the
affected balances before changing either the label or counts. It assumes the
caller established global histogram consistency once. `NativeCountedLabels<L,C>`
owns that invariant, exposes immutable `labels`/`counts`, checks `replace(site,
label)`, and returns buffers with `into_parts`. `from_labels` fixes native types
immediately; `new` is the usize interoperability convenience. Explicit
`try_clone_as` and `try_into_representation` check the entire conserved population
and category domain, not only today's nonzero counts. Failure returns the owner.
`LabelError` distinguishes category, site, overflow, underflow and mismatch.

`WeightedDistribution::from_weights(&counts)` describes exact Integer-weighted
sampling over a Vector's mathematical indices. A borrowed
`write_result_to(NewObject).weighted_sampling(&random, coordinates)` defines a
`SampledIndex`; materialize it once and `observe()` returns a mathematical `Index`,
including supplied labels. Several draws in one ObjectCollection share one
initialized cache. The distribution's own collection observation exposes exact
`weights()` and `summary()`.

A distribution captures a snapshot at initialization. Later source-vector writes
do not change it. Initialize `WeightedDistributionState` for repeated ready draws
or explicit `weight_replacement` and `weight_transfer` operations. Choose
`ThisObject`, `NewObject`, a supplied mutable owner, or consuming ownership;
replacement/transfer scalars must have the fixed weight representation. Checked
failures preserve weights and cache. Excluding an item only affects that request.
`weight_vector` and `try_clone` produce independent owners; explicit conversion
methods create new fixed Integer bindings. `with_total_bounds` declares an
additional lifetime requirement without rebinding the weight vector. Internal
summaries independently choose the smallest adequate unsigned width from proven
bounds; an unprovable full-width sum errors before initialization.

Canonical `prepare_serialization_to` / `prepare_deserialization_from` preserve
current weights, indices, storage and lifetime requirements, then rebuild the
cache on initialization. SampledIndex/State also expose these canonical methods
for a realized selection and its mathematical item set. Optional distribution
explicit/exact read conversions remain once-only.
The [weighted-distribution lesson](EXACT-SAMPLING.md) covers all facade roles,
destinations, total proofs, canonical I/O and the native interoperability boundary.
Native caches remain useful when integrating existing typed simulation kernels.

`NativeWeightedIndex<C>` is an exact Fenwick order-statistic index. The type is
selected once from native nonnegative counts; it never converts through Real.
`select(order)` addresses zero-based cumulative mass, not an item label.
`select_excluding(order, excluded)` removes an item's entire mass from that
sampling domain. Both return `None` for an invalid order. `len`, `is_empty`,
`total`, `weights` and `weight` inspect state; `set_weight` and `transfer_weight`
validate all affected counts before publication. Transfers avoid transient
shared-ancestor overflow, including a valid total at the representation maximum.
For an indexed draw, `weighted_sampling(&indexed_random, sampling_coordinates)`
combines range generation and lookup. `weighted_sampling_excluding` also takes
the excluded native ordinal. `SamplingCoordinates` names iteration, stream,
item and component; identical requests replay. Both methods return an error
for zero available mass, and exclusion leaves the owner unchanged. All twelve
native Integer widths are supported, including exact mass totals through
`u128::MAX`; 64-bit bounds preserve the existing `uniform_index` mapping.
The caller can also supply a mass order explicitly, commonly from
`IndexedRng::uniform_index`. This structure owns no stream, model or worker pool.
See [exact Integer sampling](EXACT-SAMPLING.md) for complete facade/native examples
and the range-reduction contract. Sampling currently executes on the CPU; mixed
mode uses CPU placement for this family. No GPU sampling kernel or new performance
qualification is implied.

## 13. Topologies, fields and neighborhood structures

Enable `structures` for topology and spatial definitions. `CartesianLattice`
stores mathematical axes and a periodicity flag for each axis, with checked site
cardinality. `new` supplies explicit flags; `periodic` marks every declared
lattice axis periodic. `axes`, `site_count` and `periodic_axes` inspect metadata.
`mathematical_indices(native_ordinal)` and `native_ordinal(indices)` explicitly
cross the native layout boundary. `translated_indices` applies signed ordinal
steps in declared axis order: periodic axes wrap, a nonperiodic exit returns
`None`, and an invalid starting coordinate errors. Spacing, metric and physical
boundary laws are not inferred. `field(recipe)` returns an ordinary Tensor
definition on the lattice. Optional Serde validates topology on decoding.

Enable `formulations` for `Field`: topology plus the same authoritative Tensor
identity, with no second numerical store:

```rust
# #[cfg(all(feature="formulations",feature="cpu"))] {
use staged_math::{
    execution::ExecutionContext, formulation::Field, initialization, real,
    structure::CartesianLattice, tensor::Axis,
};
let lattice =
    CartesianLattice::periodic([Axis::with_integer_indices(-2..=2)?.with_name("site")?])?;
let mut density = Field::declare(lattice, [])?;
density.with_initializer(initialization::constant(real!(1.25)))?;
let prepared = density.prepare(&ExecutionContext::cpu()?)?;
let state = prepared.instantiate()?;
assert_eq!(state.observe()?.native_values::<f32>()?, [1.25; 5]);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`Field::from_tensor` requires matching leading ordered index sets; optional local
axis names may differ. Extra trailing axes
explicitly describe vector/tensor value components. Periodicity applies only to
the topology axes. `values()` borrows the ordinary definition/state and
`topology()` borrows metadata. `with_storage` selects the underlying tensor's
storage before binding; ready `storage()` reports that fixed choice. Field
`with_initializer` attaches late values; `prepare_from` supports independent per-run
sources for inspection/reuse. `materialize(context)` fills an owner. Include a Field and its Tensor view in a collection:
they retain one identity, one binding and one checkpoint owner. `field_assignment`
requires identical ordered value index sets and fixed representation. Optional
local axis names may differ; changed index sets or shapes require an explicit
transformation before assignment. `with_representation` and Integer
`with_integer_bounds` apply before preparation. Borrowed `independent_copy`
creates a separate definition/owner. Ready `try_clone_as` and consuming
`try_into_representation` retain topology and return the original owner on error.
No field constructor chooses an evolution equation or scheduling policy.

`NeighborGraph` describes a simple undirected topology, ordered edges and
late-bound edge weights. Use `NeighborGraph::declare(node_axis, edges)`.
`with_initializer(recipe)` attaches edge weights in place later.
Optional `prepare_from` binds a per-run source without modifying the template;
preparation fills nothing and materialization builds an independent admitted cache.
An empty edge set means isolated nodes. Edge endpoints are mathematical node indices.
`from_ordinal_initializer` explicitly accepts native ordinals. The weight
recipe uses a one-based `edge` axis; loops, duplicates and invalid endpoints error.
`node_axis`, `edge_count`, preparation and binding reports inspect the definition.
Initialization compiles an immutable CPU cache; the ready state reports fixed
representation, exposes independent `weight_values`, and can explicitly copy or
convert into another owner. `try_clone_native<R>` requests an independently
represented native graph; it never borrows a mutable cache.

The result writer exposes three operations, with new, supplied, consuming and
retained forms where the result role permits them:

- `selected_neighborhood_summation`: sum incident weights whose neighbor is
  selected by a Boolean field.
- `weighted_neighborhood_summation`: sum incident weight times the neighbor's
  numerical value, in supplied edge order.
- `degree_normalized_selected_neighborhood_summation`: divide the selected-weight sum by **total degree**,
  including unselected neighbors. Isolates yield zero. This requires a field
  domain; Integer graphs require an explicit numerical conversion first.

Integer sums check intermediate range, and real/complex results must be finite.
A construction-time proof can remove repeated safe checks. Equal weights may use
cached prefixes computed by the same ordered additions; they are not replaced
by an algebraically reassociated product. `NativeNeighborGraph<W>` is the
caller-owned native counterpart, with explicit ordinal topology, immutable edge
and neighborhood inspection, reusable `*_into` buffers, and explicit conversion.
Its constructor selects W immediately because the supplied weights already have
an ABI. `GraphWeight` is the sealed native numeric capability. Native execution
creates no worker pool; failures preserve numerical output buffers.

`SpatialIndex` binds positions, minimum/maximum component vectors and cell width
jointly. Positions have axes `[point, component]`; bounds have the matching
ordered component index set and width is a Scalar. Preparing fills nothing;
initialization evaluates each input once, builds a CPU cache under admission,
and retains one authoritative input collection. `point_axis`, `component_axis`,
`representation_name`, `observe_positions` and `observe_candidate_pairs` expose
mathematical labels. Precision conflicts error. Borrowed `independent_copy` needs no new dtype choice.
Explicit copies into another
precision rebuild the spatial cache and do not rerun initialization callbacks.

Spatial candidates are unordered distinct point pairs in deterministic traversal
order. The cell search is nonperiodic, clips cell membership for outside points,
keeps original positions, and does **not** distance-filter candidates. Apply your
metric/cutoff explicitly; coordinate wrapping alone does not implement a periodic
minimum-image search. The mathematical ready index is immutable, so its positions
cannot silently become stale. `NativeSpatialIndex<R>` supports caller-owned
`rebuild`, `clear`, geometry/cell inspection, callback traversal and collecting
native-ordinal pairs. Rebuild after native positions change. Invalid geometry,
shape, capacity or nonfinite coordinates return `SpatialIndexError`; invalid
rebuild input leaves existing buckets intact. `SpatialReal` supports f32/f64.
Neither structure implies a force law or contact model.

With `serde`, both structures use the same `prepare_serialization_to` and
`prepare_deserialization_from` methods as containers. Loading retains encoded
inputs; initialization independently rebuilds adjacency or cell membership under
admission. No backend cache format is saved. A graph load conversion changes its
weights explicitly; a spatial load conversion changes all four inputs to one
Real precision. Optional labels, edge/pair traversal order, fixed storage and
unchanged-dtype native bits survive a canonical round trip.

```rust
# #[cfg(all(feature="structures",feature="cpu",feature="serde"))] {
use staged_math::{
    execution::ExecutionContext,
    initialization::ones,
    serialization::{reader, writer},
    structure::NeighborGraph,
    tensor::Axis,
};
use std::io::Cursor;
let execution_context = ExecutionContext::cpu()?;
let node_axis = Axis::with_labels(["left", "middle", "right"])?.with_name("node")?;
let mut neighbor_graph =
    NeighborGraph::declare(node_axis, [["left", "middle"], ["middle", "right"]])?;
neighbor_graph.with_initializer(ones())?;
let graph_state = neighbor_graph.instantiate(&execution_context)?;
let mut saved_graph = Vec::new();
graph_state
    .prepare_serialization_to(writer(&mut saved_graph))?
    .execute()?;
let restored_graph =
    NeighborGraph::prepare_deserialization_from(reader(Cursor::new(saved_graph)))?
        .execute()?
        .instantiate(&execution_context)?;
assert_eq!(restored_graph.edge_count(), 2);
assert_eq!(restored_graph.representation_name(), "f32");
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

## 14. Coordinate maps and numerical bases

Enable both `algorithms` and `structures`. `CoordinateSpace` is an ordered
component axis: `new`, `coordinate_axis`, `dimension` and `vector(recipe)` need
no numeric representation. Axis names are local tensor argument roles. Ordered
labels identify components; names alone do not establish physical frame identity,
orientation, units or a metric. Applications own those scientific meanings.

`LinearMap::new(source, target, coefficients)` declares a linear map:
coefficient **rows are target**, columns are source. The ordered index sets must
match those roles. An endomorphism may use the same space on both sides while
its matrix uses distinct local row/column names. `source_space`, `target_space`
and `coefficients` borrow metadata/ordinary matrices. Preparing and initializing
use the existing Matrix compiler. `linear_transformation` accepts a compatible
Vector and returns target coordinates; the result writer makes borrowing,
consumption or a supplied vector explicit.

```rust
# #[cfg(all(feature="algorithms",feature="structures",feature="cpu"))] {
use staged_math::{
    NewObject, WriteResultTo,
    algorithm::coordinates::{Basis, LinearMap},
    execution::ExecutionContext,
    initialization,
    structure::CoordinateSpace,
    tensor::{Axis, Matrix},
};
let space = CoordinateSpace::new(Axis::with_labels(["x", "y"])?.with_name("coordinate")?);
let mut identity = Matrix::declare(
    space.coordinate_axis().with_name("target")?,
    space.coordinate_axis().with_name("source")?,
)?;
identity.with_initializer(initialization::identity_matrix())?;
let map = LinearMap::new(space.clone(), space.clone(), &identity)?;
let context = ExecutionContext::cpu()?;
let basis = Basis::from_linear_map(&map)?.instantiate(&context)?;
let ambient = space
    .vector(initialization::ones())?
    .instantiate(&context)?;
let coordinates = (&basis)
    .write_result_to(NewObject)
    .coordinates_in_basis(&ambient)?;
assert_eq!(coordinates.observe()?.native_values::<f32>()?, [1., 1.]);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

A `Basis` is initially a **candidate** square generating family. Equal dimension
is checked before filling; initialization checks numerical full rank with
pivoted QR's precision- and scale-aware threshold and retains that factorization.
`generating_map` borrows vectors, and ready `diagnostics` reports algorithm,
precision and rank. `coordinates_in_basis` uses the reusable least-squares
solver; `linear_combination` maps coefficients to an ambient vector. Deferred
linear combinations also validate independence before publication. Deferred
coordinates and linear combinations share one factor identity and use the same
immutable generating-vector snapshot within a retained run. All four
real/complex field representations work; Integer requires an explicit field
domain conversion. A nearly dependent family can error in f32 and succeed in
f64. `with_representation` requests that choice before first binding.

Map/basis borrowed copies are independent; ready conversions preserve coordinate
metadata and revalidate rank in the target precision. Failed consuming operations
return the source owner. A basis or map does not expose mutable coefficients
that could invalidate cached factors. To change coefficients, define a new map
and basis explicitly. The supplied Vector destination retains its axes and
binding, and numerical validation precedes publication.

## 15. Explicit Fourier transforms

Enable `transforms` and an execution backend. Tensor, Vector and Matrix use the
same transform methods and ownership grammar. A transform replaces one selected
argument and batches over all others. Real input supports a Complex half-spectrum
with floor(N/2)+1 entries or a full Complex spectrum with N entries. Complex input
uses N full frequencies. The explicit inverse sample axis determines N.

Sample order determines DFT phase: the forward convention is
`X[k] = Σ_n x[n] exp(-2π i k n/N)` for positions n and k from zero through N-1.
The inverse uses the positive exponent and the requested normalization. These
positions follow declared order, independently of the mathematical index labels.
Default element labels remain one-based. Labels do not imply timestep, physical
origin, frequency units or an automatic frequency shift.

```rust
# #[cfg(all(feature="transforms",feature="cpu"))] {
use staged_math::{
    NewObject, WriteResultTo,
    algorithm::fourier::FourierNormalization,
    domain::{Complex, Real},
    execution::ExecutionContext,
    input,
    tensor::{Axis, Tensor},
};
let mut signal = Tensor::declare([Axis::with_length(4)?.with_name("sample")?])?;
signal.with_initializer(input::native_values(vec![1_f32, 2., 3., 4.]))?;
let spectrum = (&signal)
    .write_result_to(NewObject.codomain::<Complex>())
    .discrete_fourier_transform(
        "sample",
        Axis::with_length(3)?.with_name("frequency")?,
        FourierNormalization::Inverse,
    )?;
let restored = (&spectrum)
    .write_result_to(NewObject.codomain::<Real>())
    .inverse_discrete_fourier_transform(
        "frequency",
        Axis::with_length(4)?.with_name("sample")?,
        FourierNormalization::Inverse,
    )?
    .instantiate(&ExecutionContext::cpu()?)?;
assert_eq!(
    restored.observe()?.native_values::<f32>()?,
    [1., 2., 3., 4.]
);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`FourierNormalization` is required on every transform: `Unnormalized` scales
neither direction, so a round trip multiplies by N; `Inverse` scales only the
inverse by 1/N; `Unitary` scales both by 1/sqrt(N). Source and result component
widths agree. Real-to-Complex and half-spectrum-to-Real changes use an explicit
codomain or a supplied destination. Full Complex transforms use `NewObject`
for an independent result. Supplied destinations constrain the result domain
and precision through their existing definition or ready binding. A polymorphic
inverse destination defaults to Complex when full and half-spectrum lengths
coincide at N=1 or N=2; a Real requirement selects the checked real inverse.
Consuming failures recover the complete source owner. `ThisObject` supports full
Complex transforms with compatible fixed indices and preserves the receiver's
labels, domain and dtype.

DFTs batch over every other axis, including a transformed middle axis, preserve
those argument labels, and check finite input/output. Real inverse DC and even-N
Nyquist entries must have exactly zero imaginary component; invalid spectra
error rather than silently discard imaginary information. Empty signal axes
error. Empty Cartesian batches perform no FFT planning, stride multiplication or
workspace allocation. CPU dense/sparse/regular input follows the same logical
order; a requested output format must represent the complete result. Full real
spectra reuse real packing and exact conjugate symmetry. A physical frequency
grid, window selection and periodic physical model remain application choices.
In unshifted full spectra, positions after N/2 represent negative frequencies;
the package does not infer physical spacing or relabel them automatically.

Full Complex signals keep their domain without a repeated label:

```rust
# #[cfg(all(feature="transforms",feature="cpu"))] {
use staged_math::{
    NewObject, WriteResultTo,
    algorithm::fourier::FourierNormalization,
    execution::ExecutionContext,
    input,
    scalar::ComplexValue,
    tensor::{Axis, Vector},
};
let sample_axis = Axis::with_length(4)?.with_name("sample")?;
let mut wave = Vector::declare(sample_axis.clone())?;
wave.with_initializer(input::native_values(vec![
    ComplexValue::new(1_f32, 2.),
    ComplexValue::new(3., -1.),
    ComplexValue::new(0., 0.),
    ComplexValue::new(0., 0.),
]))?;
let spectrum = (&wave)
    .write_result_to(NewObject)
    .discrete_fourier_transform(
        "sample",
        Axis::with_length(4)?.with_name("frequency")?,
        FourierNormalization::Inverse,
    )?;
let restored = spectrum
    .write_result_to(NewObject)
    .inverse_discrete_fourier_transform(
        "frequency",
        sample_axis,
        FourierNormalization::Inverse,
    )?
    .instantiate(&ExecutionContext::cpu()?)?;
assert_eq!(
    restored.observe()?.native_values::<ComplexValue<f32>>()?,
    [
        ComplexValue::new(1., 2.),
        ComplexValue::new(3., -1.),
        ComplexValue::new(0., 0.),
        ComplexValue::new(0., 0.),
    ]
);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

For a Field, transform its value tensor and supply the target lattice explicitly
when constructing a transformed Field. The topology and physical argument domain
belong to that construction rather than the FFT's numerical storage.

Prepared mathematical transforms cache immutable native plans after the first
initialization under compute admission. Repeated launches or retained execution
reuse those plans but have independent scratch/results. Preparing alone fills
nothing. A one-shot ready call may create a plan; measure it separately from a
reused plan. No RustFFT or CubeCL handle escapes the public API.

`NativeRealFourierPlan<R>` is the explicit native interoperability option when
the application already owns reusable f32/f64 workspaces. `new(N)` fixes one
precision and positive length. Inspect `signal_length`, `spectrum_length`,
`forward_scratch_length`, `inverse_scratch_length`; obtain independent buffers
with `zeroed_signal`, `zeroed_spectrum`, `forward_scratch` and `inverse_scratch`.
Choose `real_to_complex_workspace` or `complex_to_real_workspace` to grant mutable
access to all three supplied slices, then call the correspondingly named DFT
method with explicit normalization. Shape, finite-input and Hermitian checks run
before writes. These **destructive native workspaces** may be overwritten after
an arithmetic/output failure; mathematical supplied destinations instead stage
and validate before publication. Plan clones share only immutable plan data.
`FourierReal` is the sealed f32/f64 native bound. No FFT operation creates a
worker pool; RustFFT is an optional internal implementation dependency.


## 16. Model declarations and late batch inputs

Store plain mathematical handles in a model, build its updates once, and supply
all initial conditions at task startup with
`model.instantiate(inputs, &execution_context)`.
Individual numerical declarations accept `with_initializer` in place; their
optional `prepare_from` path exposes binding diagnostics and independent run-local sources
without filling values. `MathematicalModel` supplies
the shared lifecycle; the model author associates their complete source structure
once through the advanced `Initializers` adapter. `InitializableObject` identifies
the mathematical role accepted by an object's initializer recipes.

The [model initialization lesson](MODEL-INITIALIZATION.md) gives a complete
executable example and the missing-source, alias, failure and independence rules.
Its in-memory batch contract uses no tensor or GPU dependency when only scalars
are needed. With `serde`, `ModelInputSchema` registers stable semantic keys and
`capture_from` creates an immutable `ModelInputBatch`. Canonical batches load
through `prepare_model_inputs_from(source)` into the same model startup call;
the model's Rust input-structure type is inferred. A loaded batch's `into_source`
avoids repeated I/O. `ModelInputSource` accepts ordinary input structures and
canonical sources through `From`; callers pass either directly to model startup.
It adds no adapter method to input values. Per-input conversion requests remain explicit, and schema keys are
separate from optional human names. The lesson demonstrates the complete path.

## 17. Reference and verification

The [public API index](PUBLIC-API.md) links every exported item and groups every
own numerical method by this tutorial's lessons. The index is generated from
all-feature public rustdoc output, including macro-generated overloads, and
checked against a reviewed inventory. It is a documentation coverage gate, not
an assertion that each possible representation/layout/backend combination has
been performance-qualified. The coverage ledger supplies that separate evidence.
Ordinary Rust standard trait implementations and the delegated num-complex
payload API are identified as interoperability, not a second operation grammar.

For repository verification, run commands from the repository root through the
resource limiter described in the resource-budget document. The comprehensive
CPU runner executes consumer and documentation tests, independent feature checks,
strict Clippy, dependency/layer checks, public documentation audit and frozen
asset verification. Frozen references are verified only; historical numerical
producers are never rebuilt. Real-device GPU qualification is separate and is
excluded from this continuation's capped jobs.
