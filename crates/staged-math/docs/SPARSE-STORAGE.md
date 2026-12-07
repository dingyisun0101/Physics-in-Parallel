# Dense and sparse storage

Enable `sparse` for indexed storage. This implies `tensor`, but does not add a
runtime, worker pool or numerical dependency. Add `cpu` to materialize objects.
Scalar-only users keep the default feature set.

Precision and physical storage are independent bindings. `with_representation`
constrains the native numerical type; `with_storage` constrains physical storage.
Both apply before initialization. An initialized owner has no setters for either.
Views share their owner's storage, so conflicting alias requirements are errors.
Independent operands can use different storage while sharing one numerical type.

```rust
# #[cfg(all(feature="sparse",feature="cpu"))] {
use staged_math::execution::ExecutionContext;
use staged_math::tensor::{Axis, Storage, Tensor};
use staged_math::{NewObject, MathematicalOperations, input};

let environment = ExecutionContext::cpu()?;
let mut displacement =
    Tensor::declare([Axis::with_integer_indices(-2..=2)?.with_name("site")?])?;
displacement.with_initializer(vec![
    (vec![(-1).into()], 3_f32),
    (vec![2.into()], -0_f32),
])?;
let mut displacement_state = displacement.prepare(&environment)?.instantiate()?;
assert_eq!(displacement_state.storage(), Storage::Sparse);

displacement_state.write_native_element([("site", 0.into())], 4_f32)?;
let dense_copy = displacement_state.try_clone_with_storage(Storage::Dense)?;
assert_eq!(dense_copy.storage(), Storage::Dense);
assert_eq!(
    dense_copy.observe()?.native_values::<f32>()?,
    &[0., 3., 4., 0., -0.]
);

let dense_definition = (&displacement)
    .storage_conversion(Storage::Dense)
    .write_result_to(NewObject)?;
assert_eq!(
    dense_definition.prepare(&environment)?.instantiate()?.storage(),
    Storage::Dense
);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Indexed-entry recipes use coordinates in the object's declared axis order. Integer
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

Sparse placement depends on the operation, representation and admitted backend.
Inspect the operation alternatives and actual launch/transfer reports described
in [GPU support](GPU.md); unsupported combinations retain their native CPU path.
The current LU/QR/Cholesky/eigen/SVD provider uses dense algorithm workspace.
Sparse sources remain sparse: grant `with_dense_workspace()` explicitly when
that working storage is required. Missing permission reports `ErrorKind::Workspace`
before filling, with byte estimates. This provider is not a native sparse
factorization algorithm; see [working storage](WORKING-STORAGE.md).

## Observation and serialization

Sparse observation copies indexed native entries, including signed zeros.
`native_values::<R>()` explicitly asks for a full logical native slice and lazily
materializes an independent dense host cache. `byte_len()` includes that cache
after access. Observation data is separate from resident storage.

Encoding a sparse observation uses its indexed entries directly. No dense cache
is created. Dense and compressed objects share the canonical envelope version; storage
metadata distinguishes their payloads. Each compressed record contains an eight-byte unsigned logical ordinal and
one native encoded value in the package-owned canonical format. These internal ordinals do
not replace mathematical indexing in the public object API. Header validation
checks record widths, ordering, uniqueness, indices, dtype and lifetime bounds.
Numerical bytes remain raw until initialization. Canonical zero/false records and
invalid native values are rejected during initialization. Optional Serde retains
this compressed form; files, atomic saves and checkpoint policy remain external.

```rust
# #[cfg(all(feature="sparse",feature="cpu"))] {
use staged_math::execution::ExecutionContext;
use staged_math::input;
use staged_math::tensor::{Axis, Storage, Tensor};

let environment = ExecutionContext::cpu()?;
let mut temperature = Tensor::declare([Axis::with_length(1_000_000)?.with_name("site")?])?;
temperature.with_initializer(vec![(vec![750_000.into()], 2_f32)])?;
let state = temperature.prepare(&environment)?.instantiate()?;
let encoded = state.encoded_object()?;
assert_eq!(encoded.encoded_bytes().len(), 12);
let mut restored = Tensor::declare(encoded.axes().to_vec())?;
restored.with_initializer(&encoded)?;
let restored = restored.prepare(&environment)?.instantiate()?;
assert_eq!(restored.storage(), Storage::Sparse);
assert_eq!(
    restored
        .observe_element([("site", 750_000.into())])?
        .native_value::<f32>()?,
    2.
);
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

## Inspect stored entries without dense materialization

Observe once to obtain an independent coherent host snapshot. Then use
`stored_entry_count`, `for_each_stored_entry` or `stored_entries` on Tensor,
Matrix or Vector observations. Native access checks the fixed representation;
it never casts. The visitor uses a reusable coordinate slice in declared axis
order. The collecting form returns `StoredEntry` records with `indices()` and
`native_value()` accessors. Both follow logical order, including reversed and
permuted views, rather than exposing allocation offsets.

```rust
# #[cfg(all(feature="sparse",feature="cpu"))] {
use staged_math::{
    execution::ExecutionContext,
    input,
    tensor::{Axis, Index, Tensor},
};

let context = ExecutionContext::cpu()?;
let mut charge = Tensor::declare([Axis::with_length(1_000_000_000)?.with_name("site")?])?;
charge.with_initializer(vec![(
    vec![999_999_999.into()],
    4_f32,
)])?;
let charge = charge.prepare(&context)?.instantiate()?;
let observed_charge = charge.observe()?;
let compressed_bytes = observed_charge.byte_len();
assert_eq!(observed_charge.stored_entry_count(), 1);
assert_eq!(
    observed_charge.native_value_at::<f32>([("site", 1.into())])?,
    0.
);
observed_charge.for_each_stored_entry::<f32>(|indices, charge| {
    assert_eq!(indices, &[Index::Integer(999_999_999)]);
    assert_eq!(charge, 4.);
    Ok(())
})?;
let entries = observed_charge.stored_entries::<f32>()?;
assert_eq!(entries[0].native_value(), 4.);
assert_eq!(observed_charge.byte_len(), compressed_bytes);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Dense traversal includes every value, including zeros. Sparse traversal omits
implicit positive zero/false, but includes explicit signed-zero components.
Consequently a stored count is not a mathematical nonzero count. A prior explicit
`native_values` expansion does not change stored counts or traversal. Point reads
on sparse observations use binary search and do not expand a dense cache.

A type mismatch fails before the first visitor callback, even for an empty
observation. A callback may return an application error to stop traversal; earlier
callback side effects remain. Traversal never mutates resident or observed values.
An empty object invokes no callbacks; an order-zero Tensor has one coordinate
with an empty index slice. Snapshot construction and a requested GPU readback
remain separate from traversal cost. No per-entry numerical allocation is made
by the visitor; its scratch is proportional to tensor order. The collecting form
explicitly allocates records and their coordinates.
