# Compact diagonal and triangular matrices

Enable `tensor` for definitions and `cpu` for execution. Compact formats need no
`sparse` feature, additional dependency or worker pool. Select storage with
`with_storage` before initialization, independently of precision. The same
`Matrix<D>` or two-axis `Tensor<D>` API applies to every supported representation.

| Storage | Canonical entries |
| --- | --- |
| `Storage::Diagonal` | Equal row/column positions; index sets must agree |
| `Storage::UpperTriangular` | Row position ≤ column position |
| `Storage::StrictUpperTriangular` | Row position < column position |
| `Storage::LowerTriangular` | Row position ≥ column position |
| `Storage::StrictLowerTriangular` | Row position > column position |

Positions refer to the declared mathematical order. Signed or categorical labels
are never compared as allocation offsets. Triangular matrices may be rectangular;
empty and singleton index sets are valid. Diagonal matrices require the same row
and column index sets, with independent local axis names.

Only canonical values occupy the contiguous native payload. Canonical zeros
occupy entries too; this is distinct from sparse occupancy. The background outside
the support is canonical positive zero (both components for Complex) or false.
A nonzero value or signed floating zero outside support is an error. Within the
support, signed zeros retain their exact bits. No input is silently projected
onto a structure.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{domain::Real, execution::ExecutionContext, initialization,
                  input, tensor::{Axis, Storage, Tensor}};
let context = ExecutionContext::cpu()?;
let sites = Axis::with_integer_indices("row", -1..=1)?;
let definition = Tensor::<Real>::from_initializer(
    [sites.clone(), sites.renamed("column")?], initialization::identity_matrix(),
)?.with_storage(Storage::Diagonal)?.with_representation::<f64>()?;
let prepared = definition.prepare(&context)?;
assert_eq!(context.resident_bytes(), 0);
let mut matrix = prepared.initialize()?;
assert_eq!(context.resident_bytes(), 3 * std::mem::size_of::<f64>());
let observed = matrix.observe()?;
assert_eq!(observed.stored_entry_count(), 3);
assert_eq!(observed.stored_entries::<f64>()?[0].native_value(), 1.);
// A structural error leaves the entire destination unchanged.
assert!(matrix.write_native_values(&[2_f64, 0., 0., 0., 3., 7., 0., 0., 4.]).is_err());
assert_eq!(matrix.observe()?.native_values::<f64>()?, &[1.,0.,0.,0.,1.,0.,0.,0.,1.]);
// Changing storage creates an independent owner; it never rebinds matrix.
let general = matrix.try_clone_with_storage(Storage::Dense)?;
assert_eq!(general.storage(), Storage::Dense);
assert_eq!(matrix.storage(), Storage::Diagonal);
// Direct compact persistence is pending; an explicit conversion makes the saved format clear.
let saved = general.encoded_object(input::ByteOrder::LittleEndian)?;
let restored = saved.tensor_definition::<Real>()?
    .with_storage(Storage::Diagonal)?.initialize(&context)?;
assert_eq!(restored.storage(), Storage::Diagonal);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`zeros` and `identity_matrix` initialize compact payloads without visiting the
implicit background. Full-owner integer lifetime checks validate canonical entries
and one witness for the constant background, preserving the first failing
mathematical coordinate. A million-entry diagonal with bounds `0..=7` therefore
uses u8 and one million payload bytes, without scanning a trillion zeros.
Native logical-order inputs and generated initializers
validate every supplied logical entry; a canonical-entry initializer remains
pending. An unchanged full-owner `try_clone` copies only canonical values. Casts,
most arithmetic and general copies of selected/permuted objects currently visit
the logical entries, even though their outputs remain compact. Do not infer sparse
or diagonal algorithmic complexity from compact allocation alone.

Views preserve the original owner's support through selection and permutation.
A selected write checks the complete input before committing and preserves every
unselected entry. No implicit mirror write occurs. `permuted_view` creates an
alias; `axis_permutation` creates an independent result. A copied transpose of an
upper-triangular matrix cannot retain upper-triangular support unless its values
also satisfy that support.

Allocating operations preserve the receiver's selected storage for two-axis
results. Independent scalar, vector and higher-order results use general dense
storage when the inherited matrix format does not apply; their source aliases
keep the original owner's format. An explicit incompatible compact request
still errors. An operation
whose result violates that structure reports the offending mathematical entry.
Choose a general result explicitly: on a deferred result use
`with_storage(Storage::Dense)`; for ready operands use
`try_clone_with_storage(Storage::Dense)` before the operation. Supplied and
in-place destinations retain their own fixed support and reject invalid writes.
A shape-changing result needs storage valid for its new role. Matrix products
that preserve triangular support execute through the existing named grammar;
optimized compact products, solves and broader qualification remain pending.

`stored_entry_count`, `stored_entries` and `for_each_stored_entry` report selected
canonical entries in the observation's logical order, including zeros. Point
observation does not expand the background. A full `native_values` slice explicitly
creates an independent dense host cache, whose bytes are included in `byte_len`.
Snapshots never alias resident mutable values. Direct compact encoding reports
`Unsupported`; conversion to an existing dense/sparse wire format is explicit.

Symmetric and antisymmetric storage is not implemented in this checkpoint.
Reflected entries require additional alias and write rules before those formats
can share this machinery safely. This guide does not claim complete structured
algebra, persistence, CUDA execution or performance parity.
