# staged-math tutorial

This guide teaches the currently exported API on the test branch. It does not
claim that the planned math milestone is complete. Start with the scalar lesson;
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

1. Declare mathematical domains and index sets first. Prefer an unresolved
   definition when the representation is not yet part of the requirement.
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
| `algorithms` | Tensor API and the internal dense CPU linear-algebra provider | BLAS or a second worker pool |
| `cuda` | CPU plus optional CUDA support for the qualified operation subset | GPU placement for every operation |

For example, use `features = ["tensor", "cpu"]` for dense CPU containers, or
`features = ["algorithms", "cpu", "sparse", "serde"]` for the CPU lessons below.
The crate is unpublished; use its repository path while working on this branch.

## 2. Scalar-only programs

`ScalarValue<R>` is an already represented native value. Its policy parameter uses
`Finite` as the default numerical policy. It is transparent over R, stores no
runtime type tag and allocates no numerical storage. Use it when your program
already has a native ABI or intentionally chooses a representation immediately.

```rust
use staged_math::{NewObject, ThisObject, WriteResultTo, scalar::ScalarValue};

let particles_per_cell = ScalarValue::try_from_native(12_u16)?;
let cell_count = ScalarValue::try_from_native(4_u16)?;
let mut total_particles = (&particles_per_cell)
    .write_result_to(NewObject).scalar_multiplication(&cell_count)?;
let correction = ScalarValue::try_from_native(2_u16)?;
(&mut total_particles).write_result_to(ThisObject).scalar_addition(&correction)?;
assert_eq!(total_particles.native_value(), 50);

// Explicit conversion creates a new representation and consumes on success.
let compact_total = total_particles.try_into_representation::<i8>()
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
uses the destination grammar above. The supported representation registry is
sealed. `Domain`, `NumericDomain`, `OrderedNumericDomain`, `FieldDomain` and
`EmbedsInto` are bounds, not hooks for inventing contradictory domain rules.
`ComplexValue` is the num-complex native payload re-export, with its upstream
interoperability API; use our checked destination methods for this crate's
numerical contract.

## 3. Definitions, initializers and source data

`Scalar<D>` describes a future scalar. `real!` and `integer!` preserve their exact
tokens rather than evaluating an intermediate f64. `Scalar::from_decimal` accepts
text at runtime. `literal_descriptor()` returns `Some(Literal)` for a literal,
whose `token()` exposes the retained source text; a computed Scalar has no literal.
`Scalar::<Complex>::from_cartesian` composes Real definitions of equal component
width, and `imaginary_unit` leaves that width unresolved.

```rust
# #[cfg(feature="cpu")] {
use staged_math::{integer, real, scalar::IntegerBounds, execution::ExecutionContext};
let context = ExecutionContext::cpu()?;
let temperature = real!(0.1);
assert_eq!(temperature.literal_descriptor().unwrap().token(), "0.1");
assert_eq!(temperature.initialize(&context)?.representation_name(), "f32");
let population = integer!(7)
    .with_integer_bounds(IntegerBounds::inclusive(0..=1_000)?)?;
assert_eq!(population.initialize(&context)?.representation_name(), "u16");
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

All object roles use `from_initializer` or its synonym `define`. Tensor takes
an ordered list of axes; Vector takes one component axis; Matrix takes row then
column axes. Recipes compose by building ordinary mathematical definitions.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{domain::Real, initialization, real, tensor::{Axis, Matrix},
                  execution::ExecutionContext, NewObject, WriteResultTo};
let row = Axis::with_integer_indices("site", -1..=1)?;
let component = Axis::with_labels("component", ["x", "y"])?;
let coordinate = Matrix::<Real>::from_initializer(
    row, component,
    initialization::arithmetic_progression(real!(0.25), real!(0.5)).along_axis("site"),
)?;
let doubled_coordinate = (&coordinate).write_result_to(NewObject)
    .scalar_multiplication(&real!(2))?;
let context = ExecutionContext::cpu()?;
assert_eq!(doubled_coordinate.initialize(&context)?.observe()?.native_values::<f32>()?,
           &[0.5, 0.5, 1.5, 1.5, 2.5, 2.5]);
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
bytes and `ByteOrder`, validates their structural size and decodes only on launch.
Its `EncodedInput` exposes `len`/`is_empty` and explicit `convert_as` /
`convert_exact_as` recipes. Reading a file is application I/O; the math crate
accepts bytes. See persistence below for self-describing objects.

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
use staged_math::{input, execution::ExecutionContext, tensor::{Axis, Selection, Tensor}};
let positions = Tensor::from_initializer(
    [Axis::with_integer_indices("site", -2..=2)?],
    input::native_values(vec![10_i16, 20, 30, 40, 50]),
)?;
let reversed_odd_sites = positions.view(
    Selection::new().select_progression("site", 1, -2, 2)?,
)?;
let context = ExecutionContext::cpu()?;
assert_eq!(reversed_odd_sites.initialize(&context)?.observe()?.native_values::<i16>()?, &[40,20]);
let mut state = positions.initialize(&context)?;
let mut regions = state.split_views_mut([
    Selection::new().select_progression("site", -2, 2, 3)?,
    Selection::new().select_progression("site", -1, 2, 2)?,
])?;
regions[0].write_native_values(&[1_i16, 2, 3])?;
regions[1].write_native_values(&[4_i16, 5])?;
drop(regions);
assert_eq!(state.observe_element([("site", 0.into())])?.native_value::<i16>()?, 2);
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
`initialize()` for independent owners. `initialize(&context)` combines those
steps. Repeated initialization from the same prepared plan is independent.
`binding_report()` provides `objects`, `outputs` and `placements`; each
`ObjectBinding` records its domain, representation, equality component, axes,
integer requirements and storage. Dependency ordinals are report-local.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{execution::{CpuResources, ExecutionContext, ObjectCollection},
                  initialization, real, tensor::{Axis, Tensor}, domain::Real};
// This grant limits compute participation/payload, not total process RAM or CPU time.
let resources = CpuResources::process()?.with_memory_limit(16 * 1024 * 1024);
let context = ExecutionContext::cpu_with_resources(resources, None)?;
let pressure = Tensor::<Real>::from_initializer(
    [Axis::with_length("site", 8)?], initialization::constant(real!(0.25)),
)?;
let reference_pressure = real!(0.25).with_representation::<f64>()?;
let prepared = ObjectCollection::new().include(&pressure).include(&reference_pressure)
    .prepare(&context)?;
assert_eq!(prepared.representation_of(&pressure)?, "f32");
assert_eq!(prepared.representation_of(&reference_pressure)?, "f64");
assert_eq!(context.resident_bytes(), 0);
let first_run = prepared.initialize()?;
let second_run = prepared.initialize()?;
assert_eq!(first_run.observe(&pressure)?.native_values::<f32>()?, &[0.25; 8]);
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
and `placement_for` inspect resources, telemetry and candidate placement. Actual
preparation placements remain authoritative; a candidate CPU/GPU estimate is not
proof of an executed kernel. See [GPU support](GPU.md). Automatic transfer and
coherent observation remain internal. This continuation's heavy verification
jobs additionally use the repository's hard [OS resource cap](../../../docs/STAGED-MATH-RESOURCE-BUDGET.md).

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
use staged_math::{ErrorKind, NewObject, WriteResultTo, scalar::ScalarValue};
let maximum = ScalarValue::try_from_native(u8::MAX)?;
let one = ScalarValue::try_from_native(1_u8)?;
let failure = maximum.write_result_to(NewObject).scalar_addition(&one).unwrap_err();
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
| `broadcasting` | Explicit target axes; no changed source index set or implicit alignment |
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
use staged_math::{input, NewObject, WriteResultTo, execution::ExecutionContext,
                  tensor::{Axis, Matrix, Vector}};
let equation = Axis::with_integer_indices("equation", -1..=0)?;
let component = Axis::with_labels("component", ["x", "y"])?;
let operator = Matrix::from_initializer(equation, component.clone(),
    input::native_values(vec![2_f32, 1., 0., 3.]))?;
let displacement = Vector::from_initializer(component,
    input::native_values(vec![4_f32, 5.]))?;
let response = (&operator).write_result_to(NewObject)
    .matrix_vector_multiplication(&displacement)?;
let context = ExecutionContext::cpu()?;
assert_eq!(response.initialize(&context)?.observe()?.native_values::<f32>()?, &[13.,15.]);
let magnitude_squared = (&displacement).write_result_to(NewObject)
    .bilinear_inner_product(&displacement)?;
assert_eq!(magnitude_squared.initialize(&context)?.observe()?.native_value::<f32>()?,41.);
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

## 8. Dense linear algebra and reusable factorizations

Enable `algorithms` and `cpu`. Operands must use f32/f64 or the corresponding
Complex components. Integer input needs an explicit field embedding before
preparation. Sparse input needs an explicit dense conversion. Input packing
preserves mathematical labels; no nalgebra type appears in user code.

```rust
# #[cfg(all(feature="algorithms",feature="cpu"))] {
use staged_math::{input, NewObject, WriteResultTo, execution::ExecutionContext,
                  tensor::{Axis, Matrix, Vector}};
let equation = Axis::with_length("equation", 2)?;
let unknown = equation.renamed("unknown")?;
let stiffness = Matrix::from_initializer(equation.clone(), unknown,
    input::native_values(vec![4_f64, 1., 1., 3.]))?;
let force = Vector::from_initializer(equation, input::native_values(vec![1_f64, 2.]))?;
let factors = (&stiffness).write_result_to(NewObject).lu_factorization()?;
let context = ExecutionContext::cpu()?;
let prepared_factors = factors.prepare(&context)?;
let factors = prepared_factors.initialize()?;
let force = force.initialize(&context)?;
let displacement = (&factors).write_result_to(NewObject).linear_solve(&force)?;
for (actual, expected) in displacement.observe()?.native_values::<f64>()?
    .iter().zip([1. / 11., 7. / 11.]) {
    assert!((actual-expected).abs() < 1e-14);
}
assert_eq!(factors.representation_name(), "f64");
let _diagnostics = factors.diagnostics()?;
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

`Factorization<D, A>` is a definition, `PreparedFactorization` fixes preparation,
and `FactorizationState` retains reusable admitted factors. Definition
`with_representation` sets the first binding; `with_maximum_iterations` requires
a positive convergence limit. `initialize`/`prepare`/`binding_report` follow the
same lifecycle. A ready factor exposes `source_axes`, `representation_name` and
`diagnostics() -> FactorSummary`. It reports algorithm, source rows/columns, native representation and an
optional numerical-rank estimate. Pivot/residual/convergence checks currently
appear in operation failures and validation; they are not extra fields promised
on FactorSummary. No finite residual proves universal conditioning.
`FactorizationAlgorithm`, `LinearSystemSolver` and `LeastSquaresSolver` are sealed
capability bounds. Extraction operations use the same result destinations as
other mathematical work where implemented; consuming failures retain factors.
Repeated solves reuse the factorization. Non-unique phases/signs and degenerate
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

`encoded_object(ByteOrder)` on a ready owner or observation captures values,
source representation, axes, integer requirements and raw bytes in `EncodedObject`.
Its `schema_version`, `source_representation`, `byte_order`, `axes`,
`integer_bounds`, `encoded_bytes` and `is_sparse` access metadata without decoding.
`from_parts` / `from_sparse_parts` validate raw records; version constants identify
dense schema 1, sparse schema 2 and compact matrix schema 3.
`COMPACT_ENCODED_OBJECT_SCHEMA_VERSION`, `from_compact_parts` and
`compact_storage` describe the compact contract; canonical bytes remain raw until launch. `SourceRepresentation::domain_name` and
`element_bytes` interpret source format metadata; pointer widths are explicit.
`EncodedRepresentation` supplies native `ELEMENT_BYTES`, `encode_element` and
`decode_element` for approved source types.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{input::{self, ByteOrder}, execution::ExecutionContext,
                  tensor::{Axis, Vector}, domain::Real};
let context = ExecutionContext::cpu()?;
let velocity = Vector::from_initializer(Axis::with_labels("component",["x","y"])?,
    input::native_values(vec![-0_f32, 1.5]))?.initialize(&context)?;
let saved = velocity.encoded_object(ByteOrder::BigEndian)?;
let restored_definition = saved.vector_definition::<Real>()?;
// Values stay encoded until initialization.
let restored = restored_definition.initialize(&context)?.observe()?;
assert_eq!(restored.native_values::<f32>()?[0].to_bits(), (-0_f32).to_bits());
assert_eq!(restored.native_values::<f32>()?[1], 1.5);
let wider = saved.converted_vector_definition::<f64>()?.initialize(&context)?;
assert_eq!(wider.representation_name(), "f64");
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`scalar_definition`, `tensor_definition`, `vector_definition` and
`matrix_definition` restore roles with checked shape/domain. The
`converted_*_definition::<T>` and `exactly_converted_*_definition::<T>` families
request explicit launch-time conversion. Serde serializes `EncodedObject` and
validated metadata descriptors; numerical bytes still decode at initialization.
File paths, application schema migration and scientific checkpoints remain the
application's responsibility. An encoded view restores an independent object,
not its unsaved parent alias. A saved array is not yet a retained-program
checkpoint: restoration of transitions, stream state and Workflow integration
remains unfinished.

## 10. Retained execution and orchestration boundaries

`UpdatePlan::ordered` evaluates writes in the declared sequence, each seeing
previous writes. `simultaneous` evaluates right-hand sides from the same starting
state and rejects overlapping destinations. Attach included updates to included
objects before preparation. An update recipe is not an immediately executed
assignment. Transitive constants need not be included as observable outputs.

```rust
# #[cfg(feature="cpu")] {
use staged_math::{real, ThisObject, WriteResultTo,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan}};
let mut population = real!(1);
let increment = real!(0.5);
let update = (&mut population).write_result_to(ThisObject).scalar_addition(&increment)?;
let experiment = ObjectCollection::new().include(&population)
    .with_transition(UpdatePlan::ordered().include(update));
let context = ExecutionContext::cpu()?;
let prepared = experiment.prepare(&context)?;
let mut state = prepared.initialize()?;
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

Retained `checkpoint(program_revision, byte_order)` captures canonical owners once.
`PreparedStatefulObjectCollection::restore(checkpoint, program_revision)` restores
independent live state and aliases, without rerunning initializers. The revision
is application-authored and must identify equations and owner order. The
[checkpoint lesson](CHECKPOINTS.md) covers `StateCheckpoint`, header inspection,
optional Serde, fixed-binding failures and external stochastic-state obligations.


## 11. Reference and verification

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
