# Compact structured matrices

Enable `tensor` for definitions and `cpu` for execution. Compact formats need no
`sparse` feature, additional dependency or worker pool. Select storage with
`with_storage` before initialization, independently of precision. The same
`Matrix` or two-axis `Tensor` API applies to every supported representation.

| Storage | Canonical entries |
| --- | --- |
| `Storage::Diagonal` | Equal row/column positions; index sets must agree |
| `Storage::UpperTriangular` | Row position ≤ column position |
| `Storage::StrictUpperTriangular` | Row position < column position |
| `Storage::LowerTriangular` | Row position ≥ column position |
| `Storage::StrictLowerTriangular` | Row position > column position |
| `Storage::Symmetric` | Upper triangle; transposed entries are equal, without conjugation |
| `Storage::Antisymmetric` | Strict upper triangle; transposed entries are checked additive inverses |

Positions refer to the declared mathematical order. Signed or categorical labels
are never compared as allocation offsets. Triangular matrices may be rectangular;
empty and singleton index sets are valid. Diagonal and reflected matrices require the same row
and column index sets, with independent local axis names.

Only canonical values occupy the contiguous native payload. Canonical zeros
occupy entries too; this is distinct from sparse occupancy. The background outside
the support is canonical positive zero (both components for Complex) or false.
A nonzero value or signed floating zero outside support is an error. Within the
support, signed zeros retain their exact bits. No input is silently projected
onto a structure.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{
    execution::ExecutionContext,
    initialization, input,
    tensor::{Axis, Storage, Tensor},
};
let context = ExecutionContext::cpu()?;
let sites = Axis::with_integer_indices(-1..=1)?.with_name("row")?;
let mut definition = Tensor::declare([sites.clone(), sites.with_name("column")?])?;
definition.with_initializer(initialization::identity_matrix())?;
let definition = definition
    .with_storage(Storage::Diagonal)?
    .with_representation::<f64>()?;
let prepared = definition.prepare(&context)?;
assert_eq!(context.resident_bytes(), 0);
let mut matrix = prepared.instantiate()?;
assert_eq!(context.resident_bytes(), 3 * std::mem::size_of::<f64>());
let observed = matrix.observe()?;
assert_eq!(observed.stored_entry_count(), 3);
assert_eq!(observed.stored_entries::<f64>()?[0].native_value(), 1.);
// A structural error leaves the entire destination unchanged.
assert!(
    matrix
        .write_native_values(&[2_f64, 0., 0., 0., 3., 7., 0., 0., 4.])
        .is_err()
);
assert_eq!(
    matrix.observe()?.native_values::<f64>()?,
    &[1., 0., 0., 0., 1., 0., 0., 0., 1.]
);
// Changing storage creates an independent owner; it never rebinds matrix.
let general = matrix.try_clone_with_storage(Storage::Dense)?;
assert_eq!(general.storage(), Storage::Dense);
assert_eq!(matrix.storage(), Storage::Diagonal);
// Schema three retains the structure and canonical values directly.
let saved = matrix.encoded_object()?;
assert_eq!(saved.compact_storage(), Some(Storage::Diagonal));
let mut restored = Tensor::declare(saved.axes().to_vec())?.with_representation::<f64>()?;
restored.with_initializer(&saved)?;
let restored = restored.prepare(&context)?.instantiate()?;
assert_eq!(restored.storage(), Storage::Diagonal);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`zeros` and `identity_matrix` materialize compact payloads without visiting the
implicit background. Full-owner integer lifetime checks validate canonical entries
and one witness for the constant background, preserving the first failing
mathematical coordinate. A million-entry diagonal with bounds `0..=7` therefore
uses u8 and one million payload bytes, without scanning a trillion zeros.
Native logical-order inputs and generated initializers validate every supplied
logical entry. Use `initialization::canonical_entries(storage, recipe)` to compose
an ordinary deferred recipe over only the independent entries. Its nested recipe
receives one one-based axis named `entry`, in canonical row-then-column order.
For example, `canonical_entries(Storage::Diagonal,
initialization::arithmetic_progression().first_term(real!(1)).common_difference(real!(1)))` describes a diagonal
without fixing precision or constructing the implicit background. The adapter
selects storage, so another `with_storage` call is unnecessary. It accepts the
same built-ins, native/encoded inputs and custom mathematical recipes as Tensor.
Wrong cardinalities or noncompact storage are errors. An unchanged full-owner `try_clone` copies only canonical values. Full unchanged diagonal/triangular owners cast and apply zero-preserving unary
operations over canonical entries only. Implicit structural zeros remain canonical
zeros, including under negation or complex conjugation; explicit signed zeros in
stored entries retain the operation's native result. Other arithmetic and general
copies of selected/permuted objects currently visit
the logical entries, even though their outputs remain compact. Do not infer sparse
or diagonal algorithmic complexity from compact allocation alone.

Views preserve the original owner's support through selection and permutation.
A selected write checks the complete input before committing and preserves every
unselected entry. For reflected formats, a changed off-diagonal value requires
both reflected positions in the selection. A single-position or row write may
change its diagonal or leave existing reflected values unchanged; it cannot
silently mutate the opposite row. Full writes must supply consistent pairs.
Symmetric Complex values are reflected without conjugation: Hermitian symmetry
is a different mathematical condition. Antisymmetric values must admit an exact
additive inverse in their fixed representation. Signed integer minima, nonzero
unsigned integers and nonzero Booleans fail with a numerical error. Diagonals
are canonical positive zero; stored and reflected component zeros preserve their
signs. Native full inputs must supply those exact reflected bits. `permuted_view` creates an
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
Full identity-order diagonal/triangular products and matrix-vector actions bound
the contracted interval by structural support. Products with a proven compact
result fill only its canonical positions; a diagonal-by-diagonal product uses
O(n) work and payload. Other mappings retain the general logical kernel.
Integer matrix products and matrix-vector actions use a diagonal operand's
at-most-one-contribution proof during first binding. For example, coefficients
and inputs with lifetime bounds `0..=7` need `0..=49` for a diagonal action,
independently of matrix order; they can share u8 rather than widening for
implicit zero terms. Ready operands retain that same fixed-width proof. This
does not apply to complete tensor inner products, which sum multiple entries.
Triangular solves accept compact/sparse operands through native logical reads,
with no dense coefficient copy. Full diagonal operators use O(n times RHS count)
substitution and a rowwise scaled backward-error check. Independent solutions
are dense; supplied destinations retain their own fixed support. General
factorizations still require an explicit dense source. Broader storage/layout
and representative performance qualification remains in progress.

`stored_entry_count`, `stored_entries` and `for_each_stored_entry` report selected
canonical entries in the observation's logical order, including zeros. Point
observation does not expand the background. A full `native_values` slice explicitly
creates an independent dense host cache, whose bytes are included in `byte_len`.
Snapshots never alias resident mutable values. Reflected-format observations
currently capture both selected sides as independent indexed values; their
stored-entry counts and byte sizes describe that observation. This explicit
observation cost differs from the compact resident payload; kernels continue to
read the canonical allocation directly. Point observations capture only the
requested entry.

`EncodedObject` with canonical compact-storage metadata stores the exact native canonical values and a stable
compact-format name. `ENCODED_OBJECT_SCHEMA_VERSION`,
`from_compact_parts` and `compact_storage` describe this contract. Constructors
and Serde validate structure, labels, version and byte count without decoding
numerical values. The recorded dtype is a hard source requirement; explicit
conversion is available through the ordinary converted-definition methods.
Each initialization creates an independent ready owner. Malformed numerical
bytes fail at initialization and release partial allocations. Encoding selected
or permuted values validates their declared resulting structure; incompatible
views require an explicit compatible storage conversion. Dense, indexed Sparse and compact records share one canonical envelope version,
with distinct storage metadata. Files, atomic replacement
and checkpoint lifecycle remain application policy.

This guide does not claim complete structured algebra, CUDA execution or
performance parity. The coverage and qualification reports retain those limits.

## Ordered sums and pairings

Complete sums of full, unpermuted diagonal and triangular owners visit canonical
entries in their original logical order. They start at positive zero and omit
only the implicit positive-zero background; stored signed zeros remain terms.
Full diagonal row or column sums visit each stored coefficient once. General
views and reflected sums use the logical fold, including both reflected entries.
A full diagonal sum or axis sum therefore takes O(n) work and no dense matrix
expansion. See [inner products](INNER-PRODUCTS.md) for mixed-support pairings.

Integer full sums and pairings use the diagonal's at-most-n-contributions proof
before first binding. For 5,000 entries bounded by `0..=7`, a full sum needs u16
and a self-pairing needs u32. A ready u8 object keeps u8 and reports an error;
explicitly clone it into a wider representation before that reduction. Errors
retain the first original mathematical coordinate, and failed supplied writes
preserve their destination.
