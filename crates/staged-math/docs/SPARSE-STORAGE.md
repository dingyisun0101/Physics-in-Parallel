# Dense and sparse storage

Enable `sparse` for indexed storage. This implies `tensor`, but does not add a
runtime, worker pool or numerical dependency. Add `cpu` to initialize objects.
Scalar-only users keep the default feature set.

Precision and physical storage are independent bindings. `with_representation`
constrains the native numerical type; `with_storage` constrains physical storage.
Both apply before initialization. An initialized owner has no setters for either.
Views share their owner's storage, so conflicting alias requirements are errors.
Independent operands can use different storage while sharing one numerical type.

```rust
# #[cfg(all(feature="sparse",feature="cpu"))] {
use staged_math::{NewObject, WriteResultTo, input};
use staged_math::execution::ExecutionContext;
use staged_math::tensor::{Axis, Storage, Tensor};

let environment = ExecutionContext::cpu()?;
let displacement = Tensor::from_initializer(
    [Axis::with_integer_indices("site", -2..=2)?],
    input::native_entries(vec![(vec![(-1).into()], 3_f32), (vec![2.into()], -0_f32)]),
)?;
let mut displacement_state = displacement.initialize(&environment)?;
assert_eq!(displacement_state.storage(), Storage::Sparse);

displacement_state.write_native_element([("site", 0.into())], 4_f32)?;
let dense_copy = displacement_state.try_clone_with_storage(Storage::Dense)?;
assert_eq!(dense_copy.storage(), Storage::Dense);
assert_eq!(dense_copy.observe()?.native_values::<f32>()?, &[0., 3., 4., 0., -0.]);

let dense_definition = (&displacement)
    .write_result_to(NewObject)
    .storage_conversion(Storage::Dense)?;
assert_eq!(dense_definition.initialize(&environment)?.storage(), Storage::Dense);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`native_entries` uses coordinates in the object's declared axis order. Integer
labels, including negative labels, and named component labels retain their
mathematical meaning. Duplicate, missing, unknown and out-of-range coordinates
are errors. Typed values retain their original precision and integer width;
finite-value validation occurs during initialization.

Other initializers can select sparse storage explicitly with
`.with_storage(Storage::Sparse)`. Omitted entries mean positive zero or false.
Negative floating zero, including a negative complex component zero, remains an
explicit entry. For example, negating positive real zeros or conjugating positive
complex zeros may require storing every logical entry. The library preserves
these bits and applies the memory budget; it never switches storage by density.

New array results normally preserve receiver storage. Scalar reductions use a
single dense value. Supplied and in-place destinations preserve their existing
storage. `try_clone_with_storage` and `try_into_storage` explicitly create another
owner; they preserve precision, index labels and integer lifetime bounds. A
failed consuming conversion returns `OperationFailure` with the original owner.

Sparse entrywise arithmetic, scalar actions, reductions, products, metrics,
mapping, selected writes and retained updates use the shared mathematical API.
Strided, reversed and permuted views retain the same sparse allocation. Numerical
checks include implicit entries: division by an implicit zero is an error.
Host callbacks execute once per logical entry, including implicit zeros, in
logical order. Failed ready writes preserve all previous numerical values.

The current sparse execution target is CPU. Sparse work in mixed mode is reported
as CPU execution; an unrelated GPU-capable dependency group keeps its independent
placement. The dense LU/QR/Cholesky/eigen/SVD providers and their system solves
require explicit dense operands. Use `try_clone_with_storage(Storage::Dense)`
when that conversion suits the application. Sparse factorizations are not
implemented by this provider.

## Observation and serialization

Sparse observation copies indexed native entries, including signed zeros.
`native_values::<R>()` explicitly asks for a full logical native slice and lazily
materializes an independent dense host cache. `byte_len()` includes that cache
after access. Observation data is separate from resident storage.

Encoding a sparse observation uses its indexed entries directly. No dense cache
is created. Dense encoded objects retain schema 1; compressed objects use schema
2. Each compressed record contains an eight-byte unsigned logical ordinal and
one native encoded value in the declared byte order. These internal ordinals do
not replace mathematical indexing in the public object API. Header validation
checks record widths, ordering, uniqueness, indices, dtype and lifetime bounds.
Numerical bytes remain raw until initialization. Canonical zero/false records and
invalid native values are rejected during initialization. Optional Serde retains
this compressed form; files, atomic saves and checkpoint policy remain external.

```rust
# #[cfg(all(feature="sparse",feature="cpu"))] {
use staged_math::{input, domain::Real};
use staged_math::execution::ExecutionContext;
use staged_math::tensor::{Axis, Storage, Tensor};

let environment = ExecutionContext::cpu()?;
let temperature = Tensor::from_initializer(
    [Axis::with_length("site", 1_000_000)?],
    input::native_entries(vec![(vec![750_000.into()], 2_f32)]),
)?;
let state = temperature.initialize(&environment)?;
let encoded = state.encoded_object(input::ByteOrder::LittleEndian)?;
assert_eq!(encoded.encoded_bytes().len(), 12);
let restored = encoded.tensor_definition::<Real>()?.initialize(&environment)?;
assert_eq!(restored.storage(), Storage::Sparse);
assert_eq!(restored.observe_element([("site", 750_000.into())])?.native_value::<f32>()?, 2.);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Resident sparse accounting covers reserved native index/value capacity, including
tuple padding. Growth admits replacement capacity while the previous reservation
is still held; selected writes build and validate their replacement before
commit. Allocator metadata, immutable user input, encoded source bytes and
independent host observations are outside the resident payload budget. It is not
a process-RSS limit.

The current ordered-entry implementation prioritizes correctness and bounded
storage. Some operations still traverse all logical entries, and insertion can
move existing entries. Functional support does not establish sparse performance
parity. Those costs, optimized nonzero traversal and representative comparisons
remain in the qualification ledger.
