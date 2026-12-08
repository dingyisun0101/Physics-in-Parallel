# Linear geometry with explicit metrics

Enable `algorithms` and `structures`; add `cpu` for execution. The same grammar
works in CPU and mixed contexts. Backend libraries remain internal.

| Role | Mathematical responsibility |
| --- | --- |
| `CoordinateSpace` | Ordered coordinate indices and dimension; no implicit metric, units or physical frame |
| `Basis` | A square generating family, certified numerically independent at initialization; coordinates and reconstruction |
| `LinearMap` | Any finite-dimensional linear transformation, including rectangular and singular maps |
| `MetricTensor` | Explicit Real symmetric or Complex Hermitian, nondegenerate geometry on one space |

Several metrics may be associated with the same space. Every geometric operation
names its metric through its receiver or arguments. Local axis names identify
tensor arguments; ordered labels determine coordinate compatibility. Names alone
do not establish that two physical frames or units agree. Labels are optional;
meaningful labels are encouraged.

## Declare geometry and describe an operation

```rust
# #[cfg(all(feature="cpu",feature="algorithms",feature="structures"))] {
use staged_math::{MathematicalOperations,NewObject,real,
    algorithm::coordinates::MetricTensor,
    execution::ExecutionContext,structure::CoordinateSpace,tensor::Axis};
let plane=CoordinateSpace::declare(Axis::with_labels(["x","y"])?);
let mut geometry=MetricTensor::declare(plane)?;
geometry.with_initializer(real!([[4,0],[0,1]]))?;
let mut squared_length=(&geometry)
    .squared_norm(real!([1,2]))
    .write_result_to(NewObject)?;
squared_length.materialize(&ExecutionContext::cpu()?)?;
assert_eq!(squared_length.observe()?.native_value::<f32>()?,8.);
# }
# Ok::<(),staged_math::Error>(())
```

The vector recipe gets its ordered indices from the metric's space. No native
array or type label is needed. `with_representation::<f64>()` is an optional
first-binding requirement; source formats never silently select it. The result
of a squared norm is intrinsically Real, including for Complex vectors. Reading
`native_value::<f32>()` checks the existing representation and does not cast it.

Declaration, attachment, preparation, independent `instantiate`, in-place
`materialize` and observation have the shared lifecycle. Build the entire graph
before materializing it. For late model batches, bind a recipe to
`geometry.coefficients()` through `Initializers`; retain the metric operation as
an output/update dependency so its certification is part of the program. The
coefficient accessor is an ordinary Matrix declaration, not a geometry
certificate. Prepared metric owners and ready map/basis owners are immutable
snapshots per independent instance. Changing a geometry means constructing and
initializing another mathematical result. `independent_copy().write_result_to(NewObject)`
creates a separate metric with the same geometry and representation;
`try_clone_as::<R>()` explicitly converts an initialized metric and recertifies it.

`with_storage` selects coefficient storage independently of dtype. Diagonal
metrics validate in linear dimension and use the existing compact copy path.
General certification reuses pivoted LU; positive certification reuses Cholesky.
Sparse/compact sources remain in their chosen storage. If a general provider
needs dense workspace, choose `with_dense_workspace()` explicitly before
constructing operations. The binding report exposes the working-storage
estimates; missing permission errors before filling. Metric certifications are shared within an initialized graph, rather than
introducing a runtime type branch in vector entries. Existing basis coordinate
solvers retain their immutable factors.

## Pairings, norms, distances and angles

For column coordinates, this crate uses the physics convention that the first
argument is conjugated:

- `metric.metric_pairing(left,right)` represents $u^H G v$. It remains meaningful for indefinite metrics.
- `metric.squared_norm(vector)` represents $v^H G v$ and requires the whole metric to be positive definite.
- `metric.norm(vector)` is the nonnegative square root of that squared norm.
- `squared_distance(left,right)` and `distance(left,right)` apply the corresponding norm to the difference.
- `angle(left,right)` is the Real positive-definite angle in radians, $\arccos(\langle u,v\rangle/(\|u\|\|v\|))$.

Finish each operation with an explicit destination. Borrow the metric for a new
Scalar or supplied mutable Scalar. Passing ownership supports consuming results
with ownership-preserving errors. A scalar-valued operation cannot overwrite a
metric through `ThisObject`. Ready metric operations accept ready vectors and
retain their environment/representation checks.

A zero vector has norm zero; its angle is undefined and errors. Complex angles
have several conventions, so this interface errors rather than choose one.
Nonfinite coefficients, non-Hermitian input, numerical degeneracy, invalid
positive-definiteness claims, incompatible indices and insufficient resources
report contextual errors. There is no implicit identity metric, regularization,
pseudoinverse, domain embedding or dtype cast. Rank decisions use the existing
precision- and scale-aware provider thresholds. A Hermitian quadratic form's
imaginary roundoff is bounded by `16 * max(dimension, 1) * epsilon * abs(real_part)`,
where epsilon is the selected Real component precision. Diagonal rank checks use
`dimension * epsilon * largest_diagonal_magnitude`; the existing LU provider
owns the general rank threshold. Excess residue, a negative squared norm or an unresolved angle errors.

## Maps and changes of basis

For `left.composition(right)`, the right map is applied first. Its target indices
must match the left map's source indices. Rectangular and singular maps remain
valid linear maps. Only a Basis needs equal dimensions and numerical full rank.

`source_basis.basis_transformation(&target_basis)` describes the coordinate map
$B_{\rm target}^{-1}B_{\rm source}$. Both bases refer to the same ambient ordered
space. The implementation uses the retained coordinate solver and validates both
families; it does not construct an inverse matrix.

`map.basis_transformation((&source_basis,&target_basis))` reexpresses the map as
$B_{\rm target}^{-1} A B_{\rm source}$. The tuple explicitly orders the two roles.
`metric.basis_transformation(&basis)` transforms its components as $B^H G B$.
Derived congruences check symmetry residue against
`16 * max(dimension, 1) * epsilon * largest_coefficient_magnitude`, then publish one consistently
rounded triangle and its conjugate; arbitrary input metrics are never silently
repaired. Local coefficient argument names are normalized independently of the
space descriptors to permit endomorphisms and named frames without collisions.
Ready named coefficients use the existing explicit reindex/copy machinery;
ordinary positional ready coefficients keep their borrowed path.

Map operations return independent maps by default. Consuming forms recover their
source on failure. A supplied or in-place map destination must retain both space
signatures, its dtype and storage; changing the signatures requires a new map.
All destinations are selected after the mathematical operation.

## Metric adjoints

`map.adjoint(&source_metric,&target_metric)` is the geometric adjoint. Given
$A:V\to W$, $G$ on $V$ and $H$ on $W$, its coefficients satisfy
$G A^{\ast}=A^H H$. Thus $A^{\ast}=G^{-1}A^H H$, implemented by a checked solve
rather than an explicit inverse. It maps from the old target space to the old
source space. Both metrics are explicit and may be indefinite but nondegenerate.

`matrix.hermitian_transpose()` retains its ordinary meaning: conjugate transpose
of the coefficient matrix. It does not look up geometry and does not acquire a
hidden metric-dependent meaning.

## Persistence and backend scope

Metric definitions and ready owners prepare canonical saves with
`prepare_serialization_to`; prepared writes execute explicitly. The canonical
record contains the CoordinateSpace descriptor and one coefficient payload in
its exact dtype/storage. Recomputable certificates and backend factors are not
serialized. `prepare_deserialization_from` retains a source; executing the read
restores descriptors/raw encoded numerical data, and initialization recertifies
geometry. Explicit conversion/exact-conversion methods retain the ordinary
conversion rules. Dense-workspace permission is supplied again for a new launch.
No byte-order or codec selection is exposed.

Metric certification uses a CPU implementation. Matrix applications, products,
factors and solves retain their individual admitted backend alternatives. Mixed
mode may combine them and handles transfers internally. Inspect actual launch
and transfer counters; mixed configuration alone does not prove GPU execution.
These are finite-dimensional linear objects. Position-dependent geometry and
physical laws remain separate formulations.
