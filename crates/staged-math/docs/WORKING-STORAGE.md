# Source storage and algorithm workspace

A source object's dtype, axes and storage are immutable after initialization.
Algorithm workspace is a separate, temporary or factor-owned allocation. Selecting
workspace never converts the source object. The same operation and destination
methods accept dense and sparse operands.

Triangular substitution uses sparse/compact reads without a full dense operator
copy. The current full-pivot LU, column-pivot QR, Cholesky, SVD and spectral
provider uses dense working arrays. With non-dense coefficients, explicitly permit
those arrays on the pending operation or factorization recipe:

```rust
# #[cfg(all(feature = "cpu", feature = "algorithms", feature = "sparse"))] {
use staged_math::{
    NewObject, MathematicalOperations,
    execution::ExecutionContext,
    initialization, input,
    tensor::{Axis, Matrix, Storage, Vector},
};
let equations = Axis::with_length(3)?.with_name("equation")?;
let unknowns = equations.clone().with_name("unknown")?;
let mut operator = Matrix::declare(equations.clone(), unknowns)?;
operator.with_initializer(initialization::identity_matrix())?;
let operator = operator.with_storage(Storage::Sparse)?;
let mut right_hand_side = Vector::declare(equations)?;
right_hand_side.with_initializer(vec![1_f32, 0., 3.])?;
let factorization = (&operator)
    .lu_factorization()
    .with_dense_workspace()
    .write_result_to(NewObject)?;
let environment = ExecutionContext::cpu()?;
let prepared = factorization.prepare(&environment)?;
let requirement = prepared
    .binding_report()
    .objects
    .iter()
    .find_map(|object| object.working_storage.as_ref())
    .unwrap();
assert_eq!(requirement.storage, "dense");
assert!(requirement.explicit_choice_required);
assert!(requirement.explicit_choice_supplied);
assert_eq!(environment.resident_bytes(), 0);
let solution = (&factorization)
    .linear_solve(&right_hand_side)
    .write_result_to(NewObject)?
    .prepare(&environment)?.instantiate()?;
assert_eq!(solution.observe()?.native_values::<f32>()?, &[1., 0., 3.]);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

For a direct solve, select the same one-use permission before choosing its destination:
`operator.linear_solve(&right_hand_side).with_dense_workspace().write_result_to(NewObject)`.
This also works with supplied destinations and consuming sources. A numerical
failure returns the original consuming owner; supplied destinations keep their
binding and previous values. New factor components and solutions are dense by
default; an explicit `with_storage(Storage::Sparse)` result or compatible sparse
destination stores the computed result sparsely. Sparse input does not guarantee
a sparse inverse, factor or eigenvector matrix.

`WorkingStorageRequirement` reports the actual algorithm, internal format,
retained bytes, extra temporary bytes and whether explicit permission is needed
and supplied. Checked shape/dtype estimates are available before filling. A
missing choice returns `ErrorKind::Workspace`, naming the algorithm and byte
estimate. Initialization reserves the reported factor arrays and temporary
workspace through compute before allocating them; resource rejection releases
partial owners. The reservation is a conservative algorithm-payload bound, not
an allocator or whole-process RSS guarantee. Ordinary input/result buffers are
charged separately. Factors retain the canonical source copy for residual checks
and canonical restoration.

A sparse `Basis` also needs `with_dense_workspace()` for its pivoted-QR rank and
coordinate solver. Its generating map stays sparse. Runtime workspace permission
is execution policy: canonical files save the sparse source and mathematical
algorithm, and a new launch explicitly supplies permission again. Backend factor
arrays and executable state are never saved.

Prefer dense storage for small or mostly filled operators and full spectral
results. Sparse storage is useful for large stencil/network operators and repeated
sparse products or triangular solves. Consider nonzero arrangement, factor
fill-in, retained memory and measured workload cost; no fixed density cutoff is
implied. Dense-workspace factorization is reported honestly as a dense algorithm,
not a native sparse factorization provider. Additional sparse providers remain a
separate internal algorithm choice and may not alter the full-pivot/column-pivot
mathematical contracts silently.
