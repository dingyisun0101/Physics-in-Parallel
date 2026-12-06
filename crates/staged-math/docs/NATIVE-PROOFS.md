
The same native operation grammar supports all numerical widths:

```
use staged_math::{scalar::native::ScalarValue, NewObject, WriteResultTo};
let initial_value = ScalarValue::try_from_native(2_i16)?;
let increment = ScalarValue::try_from_native(3_i16)?;
let result = (&initial_value).write_result_to(NewObject).scalar_addition(&increment)?;
assert_eq!(result.native_value(), 5_i16);
# Ok::<(), staged_math::Error>(())
```

Each destination adapter is consumed by exactly one operation:

```compile_fail
use staged_math::{scalar::native::ScalarValue, NewObject, WriteResultTo};
let value = ScalarValue::try_from_native(2_f32).unwrap();
let adapter = (&value).write_result_to(NewObject);
let _first = adapter.scalar_addition(&value).unwrap();
let _second = adapter.scalar_addition(&value).unwrap();
```

The ordinary scalar namespace has no parallel native construction route:

```compile_fail
use staged_math::scalar::ScalarValue;
```

The explicit native API keeps its implementation private:

```compile_fail
use staged_math::scalar::native::value;
```

Squared magnitude preserves the Integer/Real domain. Complex magnitude requires
an explicit Real destination so it cannot be mistaken for the complex square:

```compile_fail
use staged_math::{NewObject, WriteResultTo, scalar::{ComplexValue, native::ScalarValue}};
let complex_value = ScalarValue::try_from_native(ComplexValue::new(1_f32, 2.0))?;
let _ambiguous_domain = (&complex_value).write_result_to(NewObject).squared_magnitude()?;
# Ok::<(), staged_math::Error>(())
```

Validated kernel proofs are private; consumers cannot skip input checks:

```compile_fail
use staged_math::scalar::kernel::ValidatedPair;
let _proof = ValidatedPair::new(f32::NAN, 1.0);
```

Exceptional-value policies cannot change silently between operands:

```compile_fail
use staged_math::{scalar::{Ieee754Propagation, native::ScalarValue}, NewObject, WriteResultTo};
let finite = ScalarValue::try_from_native(2_f32).unwrap();
let ieee = ScalarValue::try_from_native_with_policy(3_f32, Ieee754Propagation).unwrap();
let _result = (&finite).write_result_to(NewObject).scalar_addition(&ieee);
```

Different bound floating representations require explicit conversion:

```compile_fail
use staged_math::{scalar::native::ScalarValue, NewObject, WriteResultTo};
let single = ScalarValue::try_from_native(2_f32).unwrap();
let double = ScalarValue::try_from_native(3_f64).unwrap();
let _result = (&single).write_result_to(NewObject).scalar_addition(&double);
```

Boolean arithmetic is not obtained by treating truth values as integers:

```compile_fail
use staged_math::{scalar::native::ScalarValue, NewObject, WriteResultTo};
let flag = ScalarValue::try_from_native(true).unwrap();
let _result = (&flag).write_result_to(NewObject).scalar_addition(&flag);
```

Integral division must request its mathematical meaning explicitly:

```compile_fail
use staged_math::{scalar::native::ScalarValue, NewObject, WriteResultTo};
let count = ScalarValue::try_from_native(3_i16).unwrap();
let _result = (&count).write_result_to(NewObject).scalar_division(&count);
```

In-place work requires mutable access:

```compile_fail
use staged_math::{scalar::native::ScalarValue, ThisObject, WriteResultTo};
let value = ScalarValue::try_from_native(2_f32).unwrap();
let _result = (&value).write_result_to(ThisObject).scalar_addition(&value);
```

A supplied real magnitude preserves an existing complex component width:

```compile_fail
use staged_math::{WriteResultTo,scalar::{native::ScalarValue,ComplexValue}};
let source=ScalarValue::try_from_native(ComplexValue::new(3_f32,4.)).unwrap();
let mut wrong_width=ScalarValue::try_from_native(0_f64).unwrap();
(&source).write_result_to(&mut wrong_width).absolute_value().unwrap();
```

Integer-to-Real magnitude binds directly to an existing real destination:

```rust
use staged_math::{WriteResultTo,scalar::native::ScalarValue};
let exact_count=ScalarValue::try_from_native(u128::MAX)?;
let mut magnitude=ScalarValue::try_from_native(0_f64)?;
(&exact_count).write_result_to(&mut magnitude).absolute_value()?;
assert_eq!(magnitude.native_value(),u128::MAX as f64);
# Ok::<(),staged_math::Error>(())
```

## Qualified preparation optimizations

Qualified CPU kernels retain the same fixed native representation and explicit
storage binding. Real negation, conjugation, absolute value and rounding are
closed over finite sources; bounded scalar factors/divisors establish the same
proof before output allocation. Other batches validate every candidate and replay
only a failure for its original mathematical index. Exponent-bit classification
is equivalent to IEEE finiteness for both registered component widths.

Multiplication by an exactly represented power-of-two reciprocal replaces division
only when their exact real operations and final IEEE rounding agree. Other real
divisors retain division. Norms qualify a balanced same-precision square sum only when
all nonzero components have normal squares and the final sum is normal; other
scales retain the scaled recurrence. This prevents many individually underflowing
terms from disappearing behind a normal term. See the numerical contract for
algorithm-dependent rounding; no precision is widened.

Compiled CPU additions may recycle a complete unpublished native owner only at
its precomputed last use and with a unique allocation reference. Included roots
and live aliases prevent recycling. The output receives its own metadata and
fresh range facts; failure drops the entire unpublished launch. Independent
launches always start from immutable source recipes.

Canonical sparse copies preserve existing ordered, unique, finite nondefault
records. Transpose maps that bijection, sorts records, and preserves signed-zero
records. A complex conjugation whose implicit background becomes nondefault
visits that background explicitly. Sparse products use admitted row pointers and
an accumulator with sorted touched columns, retaining increasing contracted-index
order and publishing only actual nondefault results.

Canonical-zero constant initialization reserves its full native payload before
using a fallible zero-filled allocation. The private allocator admits only the
explicit seventeen-type zero-valid registry, checks `Layout::array`, rejects a
null allocation, and transfers unique global-allocator ownership into a Vec with
matching length/capacity/layout. The two local unsafe blocks document these
proofs. New representations require a separate validity review. This preserves
concrete Dense/compact storage, +0/false bits and byte accounting while allowing
ordinary operating-system zero-page backing. It does not canonicalize -0 or
reuse another initialized owner's data. All seventeen representations and
independent owner mutation are exercised by `kernel_regressions.rs`.

CPU f32/f64 dense batches select AVX2 only after runtime feature detection, with
unaligned native loads/stores and a portable fallback for other architectures
and short slices. Each lane performs the scalar IEEE operation; no FMA,
approximate reciprocal, widened component or reduction reassociation is used.
Finite classification is fused with the store. Output capacity, exact source
length and unique output access are proved before entering the private unsafe
kernel; all elements, including tails, are initialized before Vec length is set.
An invalid batch stays private and replays the first failing scalar diagnostic.
Tests compare signed-zero/subnormal bits and late-chunk/tail failures for both
precisions, including unchanged explicit destinations.

Compact canonical-zero constructors retain a conservative private proof of their
exact bits. Independent copies may recreate those bits through a new fully
admitted zero-filled owner. Every successful write, including selected aliases,
invalidates the proof before commit; failed validation changes neither data nor
proof. This optimization shares no numeric allocation and never scans an owner
to guess its contents. Nonzero and signed-zero sources use ordinary copying.
Sparse matrix products may request a bounded optional capacity hint. Failed
hints preserve ordinary streaming admission and never rerun numerical callbacks.

Contiguous tensor products, consecutive-block broadcasting, leading/trailing
selected-axis sums and row metrics select typed native slice kernels before
numerical work. Ordered sums retain their +0 prefix and per-vector input order;
field failures replay the original first failing vector and coordinate. SIMD
product appends include the same +0 addition, so signed-zero bits are preserved.
Interleaved/structured inputs retain canonical addressing and support checks.
Two-argument permutations reuse the existing native transpose for Dense/Sparse
owners, without creating an alias plus a second copy operation.

Small sparse products may use a fixed 64-axis stack workspace only after its
complete numeric capacity is admitted. Denied inline capacity falls back to the
smaller exact-size heap workspace. Both paths call the same CSR accumulator and
publish canonical entries. A 512-byte-budget regression exercises that fallback.

All exceptional-scale norm recurrences now use blocks of at most 256 magnitudes
and a binary merge tree. A block stores `(scale, squares)` representing a sum as
`scale² * squares`; combining blocks rescales by the larger scale before adding.
This avoids both intermediate range loss and long f32 accumulation stagnation.
The fixed stack bookkeeping grows with native index bit width, never source
length. Long contiguous axis norms also use bounded positive sums. A regression
with 2²⁴ + 2¹⁶ tiny f32 entries checks full/axis norms and normalization against an
independent binary64 analytic oracle; native ordered summation stays unchanged.

Factor diagnostics share those concrete f32/f64 scaled-norm bridges. Vector
packing/publication use bulk native order; single-right-hand-side residuals use
the native GEMV operation and retain all residual checks. Real Hermitian inputs
skip transpose packing only after exact bitwise symmetry validation. Numeric
symmetry with unequal zero signs uses the ordinary pack, preserving the exact
original serialized operator. Complex Hermitian operators retain ordinary
packing. No nalgebra value crosses the internal backend boundary.

CPU owners retain fixed-size, private numerical facts under their data read/write
protocol. Normal-square qualification and diagnostic Frobenius norms are cached
only for the same unchanged owner. Full writes, selected writes, committed result
copies and transient recycling invalidate facts while holding the exclusive data
guard. Sparse replacement creates fresh facts; single-entry and compact writes
invalidate before commit. No cache field is serialized or changes dtype/storage.
Frobenius cache bits are decoded in the already selected real component precision;
binary32 arithmetic is never widened. A read guard spans cache calculation and
publication, so a writer cannot make a new cache value stale before it is stored.

Qualified contiguous row norms perform the native ordered row calculation and
validate the complete candidate before publication. Exceptional scales take the
bounded LASSQ path. Factor-only construction keeps diagnostic norms lazy; one-shot
solves and right-hand sides reuse source norms while retaining the same residual
criterion. Single-column systems use the native vector solver, with an owned
reshape preserving the mathematical result role. Generic matrix-shaped preparation
avoids unnecessary Cartesian stride allocations. Scalar-only builds retain no
numerical-fact machinery or execution dependency.

Complete square-owner structure and exact real symmetry use the same guarded
invalidation protocol as norms. Triangular native borrows check structure once,
then solve directly into an admitted unpublished result; canonical sparse rows
use ordered stored entries for substitution and their existing rowwise residual
check. Dense triangular results retain the global scaled-residual criterion.
Indexed writes that invalidate triangularity, diagonal invertibility or symmetry
are exercised after warming the cache in every field precision and Dense/Sparse
storage. Single-column systems borrow RHS inputs and keep native vector shapes;
square pivoted QR uses the provider's retained solve without reconstructing R.
Short diagnostic norms retain the same bounded-lane arithmetic without setting
up a long-vector merge tree. Full complex Fourier plans retain only the requested
direction. None of these caches or provider values cross the public API.

Grouped tensor contractions flatten consecutive arguments only for addressing;
they keep each component's +0 prefix, source precision and declared term order.
Short component counts select typed kernels before the loop. Other layouts keep
the general contraction path. Regular permutations copy maximal contiguous
trailing blocks with an outer carry cursor, preserving exact values and labels.
Consecutive middle-axis sums update independent suffix components in source
order and replay failures in mathematical output order. A complete candidate is
validated before publication in every optimized path.

Square-owner profiles retain index-only lower/upper bandwidth and structural
flags, published together under the existing read guard. A conservative work
comparison selects narrow-band substitution or residual kernels only when they
skip at least three quarters of dense coefficient visits. They skip proved
mathematical zeros and retain the owner's storage. Cached mathematical
Hermiticity is independent of bitwise real symmetry, so signed-zero source
packing remains exact. Every data write invalidates these qualifications.
Banded substitution/residual tests cover all four fields and Dense/Sparse sources.
Single-RHS least-squares stationarity uses borrowed adjoint GEMV; multiple RHSs
use an admitted native destination without constructing an adjoint matrix.
All residual/stationarity thresholds remain unchanged. Common short permutation
blocks use exact constant-length copies and direct outer loops; other regular
layouts retain carry traversal. Grouped-contraction regressions compare exact
f32/f64 signed-zero/subnormal fold bits and verify cleanup after a late overflow.

General contractions, separated-axis sums and interleaved broadcasts use one
prepared coalesced index plan. Source strides are checked independently; the
implementation never forms an output-count times term-count ordinal. Carry
coordinates grow only with argument count, and adjacent contracted arguments
coalesce into a strided inner block. Dense readers are selected outside loops;
other storage keeps its logical lookup and format. Real failed contractions and
field failed sums replay the checked fold before returning an error. The selected
precision, +0 prefix and declared term order remain unchanged. Independent
references exercise separated arguments and permuted broadcasting in all sixteen
numeric representations and Dense/Sparse storage. No Cartesian-sized index map,
new execution pool or numerical buffer is introduced by preparation.

A single outer contracted argument selects direct stride increments before sum
loops; it needs no heap coordinate state. Multi-argument cases retain the same
carry cursor and all failures keep checked replay. Dense native transpose writes
each admitted output exactly once instead of first filling zeros. Conjugation
uses the immutable finite-owner proof: it changes only a finite imaginary sign,
so all registered representations remain finite and signed-zero bits are exact.
Sparse implicit complex backgrounds retain their explicit conjugated zero signs.

The native transpose producer admits the complete payload before nalgebra allocates
and initializes its independent vector. Moving that vector into the owner avoids
an unused preallocation and a zero-fill pass. Complex conjugation retains the
validated finite-owner proof and preserves signed zeros. No uninitialized storage
or backend type enters the public API. Numerical-fact invalidation checks a guarded
populated flag; every cache publication sets it while holding the data read guard
(or before initial publication). The exclusive writer therefore skips reset stores
only when no claim exists. Separated unit-stride sums borrow each complete inner
slice, fold in the original order, validate before publication and replay exceptional
prefixes with their original source coordinates.

The unit-stride summation loop is isolated from output publication and diagnostic
replay, keeping its accumulator local to a small compiled function. It retains
the same sequential additions and bounds-checked native slices; no reassociation,
widening, alternate zero or approximate arithmetic is introduced.

Canonical sparse matrix multiplication obtains each left row from its first
ordinal, then compares subsequent ordinals with that row's validated end. The
contracted index is the difference from the left-row origin; right-column indices
are differences from the known CSR right-row origin. Sorted, in-bounds canonical
entries prove these differences equal the former quotient/remainder operations.
Checked input cardinalities bound both row origins and ends. Empty dimensions
have no corresponding entries. Only index arithmetic changes: increasing
contracted-index accumulation, signed zeros, final validation and publication
order remain unchanged.
