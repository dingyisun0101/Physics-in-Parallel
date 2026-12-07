# Exact Integer weighted distributions

`WeightedDistribution` describes a distribution over one ordered mathematical
item set. It is non-generic. The supplied Vector describes exact nonnegative
Integer weights; no numerical array or sampling cache is created during
construction. Preparation fixes the input representation and independently
proves the internal summary capacity. Initialization captures an independent
weight snapshot and builds one cache per initialized graph. Later writes to the
source vector leave that captured distribution unchanged. Independent launches
never share mutable selection state.

```rust
# #[cfg(all(feature="algorithms",feature="cpu"))] {
use staged_math::{
    NewObject, MathematicalOperations,
    algorithm::{
        random::{IndexedRng, ResolvedRng, RngMethod, domain},
        sampling::{SamplingCoordinates, WeightedDistribution},
    },
    execution::ExecutionContext,
    input,
    tensor::{Axis, Vector},
};
let categories = Axis::with_labels(["west", "east", "north"])?.with_name("category")?;
// Source format validates the representation selected once on the object.
let mut category_counts = Vector::declare(categories)?.with_representation::<u8>()?;
category_counts.with_initializer(vec![2_u8, 1, 1])?;
let mut distribution = WeightedDistribution::declare(category_counts.component_axis().clone())?;
distribution.with_initializer(&category_counts)?;
let indexed_random = IndexedRng::new(ResolvedRng::new(731, RngMethod::IndexedSplitMix64))?;
let selection_coordinates = SamplingCoordinates {
    iteration: 0,
    stream: domain("example.population.selection.v1"),
    item: 0,
    component: 0,
};
let selected_category = (&distribution)
    .weighted_sampling(&indexed_random, selection_coordinates)
    .write_result_to(NewObject)?;
let execution_context = ExecutionContext::cpu()?;
let selected_category_state = selected_category.prepare(&execution_context)?.instantiate()?;
let category_index = selected_category_state.observe()?;
let known_categories = ["west", "east", "north"].map(staged_math::domain::Index::from);
assert!(known_categories.contains(&category_index));
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`SampledIndex` is a structural mathematical result. `prepare` resolves its
sampling dependency; `PreparedSampledIndex::instantiate` creates an independent
result, and `SampledIndexState::observe` returns `Index`, including a supplied
string label or signed index. Its numerical ordinal carrier stays private.
`item_axis` explains its possible values. A joint `ObjectCollection` can include
several sampled results and the distribution itself: shared draws build one
cache, and a `DistributionObservation` exposes independent `weights()` and
`summary()`. Late vector initializers use the existing collection/model input
contract. Ordinary unnamed axes use mathematical indices starting at one.
Labels remain optional; use descriptive names when they help identify the model.

A `WeightedDistributionState` retains a reusable ready cache. Call
`weighted_sampling` with a different explicit coordinate request to draw again;
identical requests replay. `weighted_sampling_excluding(..., item)` omits that
item's entire mass for this request, without editing the distribution. It accepts
mathematical item indices, never native storage ordinals. A draw returns the item
with probability w_i / sum(w), using exact Integer mass throughout.

## Explicit checked weight changes

Ready replacements and transfers require a ready Scalar with the same fixed
weight representation. A mismatch errors; it never silently casts the Scalar.
The result destination selects independent, in-place, consuming or supplied
ownership. In-place replacement and transfer perform logarithmic Fenwick work
without allocating another weight vector. Independent results copy the cache;
supplied destinations preserve their own labels, storage and lifetime bounds.
A consuming failure returns the original owner in `OperationFailure`.

```rust
# #[cfg(all(feature="algorithms",feature="cpu"))] {
use staged_math::{
    NewObject, ThisObject, MathematicalOperations,
    algorithm::sampling::WeightedDistribution,
    execution::ExecutionContext,
    input,
    scalar::Scalar,
    tensor::{Axis, Vector},
};
let execution_context = ExecutionContext::cpu()?;
let mut weights = Vector::declare(Axis::with_labels(["west", "east", "north"])?)?.with_representation::<u8>()?;
weights.with_initializer(vec![2_u8, 1, 1])?;
let mut distribution = WeightedDistribution::declare(weights.component_axis().clone())?;
distribution.with_initializer(&weights)?;
let mut distribution_state = distribution.prepare(&execution_context)?.instantiate()?;
let mut unit_weight = Scalar::declare()?.with_representation::<u8>()?;
unit_weight.with_initializer(1_u8)?;
let unit_weight = unit_weight.prepare(&execution_context)?.instantiate()?;
(&mut distribution_state)
    .weight_transfer("west", "north", &unit_weight)
    .write_result_to(ThisObject)?;
let independent_distribution = (&distribution_state)
    .weight_replacement("east", &unit_weight)
    .write_result_to(NewObject)?;
assert_eq!(distribution_state.observe()?.total_weight, 4);
assert_eq!(independent_distribution.observe()?.total_weight, 4);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Replacement checks nonnegativity, the weight bounds, a positive new total and
the total bounds before the first mutation. Transfers additionally check source
balance and recipient capacity, and preserve total even at the summary type's
maximum. Zero total, zero remaining mass, negative weights, unknown items,
insufficient capacity and incompatible representations report errors. Failed
numerical checks preserve the complete cache and weights. Retained graph
snapshots remain immutable; explicit ready-owner changes do not alter other
runs or an original source vector. Generic numerical assignments cannot edit a
sampling cache.

`weight_vector()` creates an independent Vector of current weights, preserving
the source storage choice. `try_clone` copies a ready cache independently;
`try_clone_as`, `try_clone_exact_as` and `try_into_representation` explicitly bind
new Integer weight owners. Deferred `conversion` and `exact_conversion` use the
same `write_result_to(NewObject)` grammar. No conversion rebinds the source.

## Lifetime capacity and canonical persistence

Weights retain their original homogeneous native array. Partial sums use one
separately selected unsigned Integer width. For example, two `u8` weights of
200 retain `u8` weights and require `u16` summaries. A proven lifetime bound
0..=4 on each of three `u128` inputs permits `u8` summaries while leaving those
inputs `u128`. There is no per-element numerical enum or dynamic callback in
Fenwick traversals. The current cache has one dense weight slot per item and
one summary slot per Fenwick node, including when the source Vector uses sparse
storage. Its two array payloads require n * sizeof(weight) + (n + 1) * sizeof(summary)
bytes, excluding the total scalar and object/lock metadata; compute admits this allocation before building it. Sparse source storage
does not imply a cache proportional only to nonzero weights.

By default, summary planning encloses the nonnegative part of each weight's
lifetime range multiplied by the item count. `with_total_bounds` supplies an
additional explicit total requirement, for example a conserved population. It
can tighten the summary or resolve a full-width source whose unconstrained sum
would exceed `u128`. Unprovable full-width capacity errors before filling;
initial values alone are not a lifetime proof. Total bounds are enforced on all
updates. `DistributionSummary` reports item count, fixed weight/summary names
and exact total as wide host metadata; `total_bounds` borrows the ready proof.

Canonical I/O stores authoritative current weights, their item indices, storage,
weight lifetime requirements and an optional explicit total requirement. It
never stores the Fenwick cache, an RNG or backend executable. Reading binds raw
payloads to a deferred definition; initialization rebuilds the cache and checks
its positive mass. Retained checkpoints preserve the captured distribution even
if the original source vector has changed. Explicit conversions preserve a
user-declared total requirement and otherwise replan summary capacity from the
new weight binding.

```rust
# #[cfg(all(feature="algorithms",feature="cpu",feature="serde"))] {
use staged_math::{
    algorithm::sampling::WeightedDistribution,
    execution::ExecutionContext,
    input,
    serialization::{reader, writer},
    tensor::{Axis, Vector},
};
use std::io::Cursor;
let execution_context = ExecutionContext::cpu()?;
let mut weights = Vector::declare(Axis::with_length(2)?)?.with_representation::<u8>()?;
weights.with_initializer(vec![2_u8, 1])?;
let mut distribution = WeightedDistribution::declare(weights.component_axis().clone())?;
distribution.with_initializer(&weights)?;
let distribution_state = distribution.prepare(&execution_context)?.instantiate()?;
let mut canonical_bytes = Vec::new();
distribution_state
    .prepare_serialization_to(writer(&mut canonical_bytes))?
    .execute()?;
let restored_definition =
    WeightedDistribution::prepare_deserialization_from(reader(Cursor::new(canonical_bytes)))?
        .with_exact_conversion_to::<u16>()?
        .execute()?;
let restored_state = restored_definition.prepare(&execution_context)?.instantiate()?;
assert_eq!(restored_state.observe()?.weight_representation, "u16");
assert_eq!(restored_state.observe()?.total_weight, 3);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`SampledIndexState::prepare_serialization_to` saves a realized selection and
its mathematical item set through the same canonical protocol.
`SampledIndex::prepare_deserialization_from` validates the saved selection
against that item set before initialization. Its private ordinal is rebound
minimally; the record carries no user-selectable numeric dtype or advancing RNG.

The distribution read supports at most one `with_conversion_to` or
`with_exact_conversion_to` request; no byte-order choice is exposed. Numerical
filling and conversion remain deferred until initialization.

## Native interoperability and range reduction

`NativeWeightedIndex<C>` is the optional native interoperability owner for
nonnegative Integer weights already represented in caller-owned code. It fixes
C once, builds its Fenwick cache in linear time, and supports logarithmic
selection, replacement and mass transfer. Every update checks before publication;
transfers preserve total even at C's maximum. This native owner is distinct from
the non-generic mathematical `WeightedDistribution` facade.

`weighted_sampling(&indexed_random, coordinates)` returns a native item ordinal.
`weighted_sampling_excluding(&indexed_random, coordinates, excluded)` removes
that item's entire mass from this request without editing weights or cache.
Zero total, zero remaining mass and unknown excluded ordinals produce errors.
Zero-weight items are never selected. These methods own no RNG, worker pool or
model counter. Existing `select` and `select_excluding` also accept an exact
order supplied by the caller and retain their `Option` result contract.

```rust
# #[cfg(feature="algorithms")] {
use staged_math::algorithm::{
    random::{IndexedRng, ResolvedRng, RngMethod, domain},
    sampling::{NativeWeightedIndex, SamplingCoordinates},
};
let population_weights = [2_u8, 1, 1];
let native_sampling_index = NativeWeightedIndex::new(&population_weights)?;
let indexed_random = IndexedRng::new(ResolvedRng::new(731, RngMethod::IndexedSplitMix64))?;
let selection_coordinates = SamplingCoordinates {
    iteration: 0,
    stream: domain("example.population.selection.v1"),
    item: 0,
    component: 0,
};
let selected_item_ordinal = native_sampling_index.weighted_sampling_excluding(
    &indexed_random,
    selection_coordinates,
    0,
)?;
assert!(selected_item_ordinal == 1 || selected_item_ordinal == 2);
assert_eq!(native_sampling_index.weights(), &population_weights);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Coordinates are explicit sequence metadata. Equal seed, method and coordinates
replay the same request; changing iteration or item deliberately requests another
draw. A descriptive purpose name is optional and maps through the existing
`random::domain` convention. Numerical weights never pass through floating
normalization, pointer-width counts or a dynamic numerical element type.

The random module owns bounded-integer generation. Bounds up through `u64::MAX`
preserve the established multiply/reject mapping used by `uniform_index`.
Larger mass totals, through `u128::MAX`, combine consecutive high/low 64-bit
words and reject the short residue prefix before taking a remainder. Draw
coordinates are checked rather than wrapped. Accepted ranges have an exact
multiple of the bound's cardinality, so range reduction adds no bias when its
input words are uniform. Pseudorandom-word quality and finite seed space remain
properties of the explicitly selected generator; exact Integer arithmetic is
not a claim of ideal randomness. The 64-bit method follows
[Lemire, 2019, Fast Random Integer Generation in an Interval](https://doi.org/10.1145/3230636).
