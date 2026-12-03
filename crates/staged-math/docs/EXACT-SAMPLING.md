# Exact Integer sampling

`NativeWeightedIndex<C>` is the optional native interoperability owner for
nonnegative Integer weights already represented in caller-owned code. It fixes
C once, builds its Fenwick cache in linear time, and supports logarithmic
selection, replacement and mass transfer. Every update checks before publication;
transfers preserve total even at C's maximum. This native owner is distinct from
the pending non-generic deferred `WeightedDistribution` facade.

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
    &indexed_random, selection_coordinates, 0,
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

Mathematical-object observations can now use their definition's index/role
context. Their private observation adapter returns the corresponding
mathematical result; it need not expose a numerical buffer. Scalar, Tensor,
Vector, Matrix and Field keep static numerical adapters, including the existing
single-update function pointer. No context closure, numerical per-element
wrapper or new field is added to ordinary buffers. Unit proofs exercise
categorical/signed index observations and retained updates. A public deferred
sampling result is not exported yet.

The deferred facade's ownership decision remains open: an independently owned
weight snapshot with explicit updates, or an index synchronized with later
writes to the original vector. These have different model semantics and cache
invalidation obligations. The independent native and observation machinery
above implements neither choice implicitly. The complete facade, canonical
distribution persistence and performance qualification remain pending.
