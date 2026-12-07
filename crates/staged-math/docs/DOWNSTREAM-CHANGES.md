# Downstream changes in the staged-math round

These are current migration-test branches. They reuse the mathematical crate's
public native interoperability API while their physical state/laws remain with
PiP and their applications. They do not yet replace every physical object with a
new staged-physics model. The exact archived candidates, full application suites
and performance interpretation are linked by [readiness](READINESS.md).

## Completed category-review refactor

Mathematical operations now use `source.operation(arguments).write_result_to(destination)`.
The local Workflow fixture and all staged-math consumer examples use that grammar.
Existing mathematical operands retain their identity; inline recipes can inherit
unambiguous indices, so graph and metric operations accept `real!([ ... ])`
without auxiliary declarations. The [linear-geometry guide](LINEAR-GEOMETRY.md)
shows the distinct space, basis, general-map and explicit-metric roles.

The three application test branches below currently use the native RNG, weighted
sampling, Fourier, graph and spatial APIs. Those interfaces are unchanged in this
round; they need no artificial edits to adopt the new expression grammar. Their
scientific state and laws remain application-owned. Current frozen comparisons
and previous performance measurements are recorded separately in readiness.

## DSES: count width reaches the sampler and event loop

Previously the sampler expanded conserved counts to usize:

```rust,ignore
let weighted_taxa = NativeWeightedIndex::new(&abundance.to_vec())?;
```

Now workspace construction visits the count object's already selected native
representation and builds that same concrete index:

```rust,ignore
impl UnsignedPairReduction for BuildIndex {
    type Output = Result<Box<dyn Any + Send + Sync>, staged_math::Error>;
    fn run<L: Scalar + PrimInt + Unsigned, C: Scalar + PrimInt + Unsigned>(
        &self, counts: &[L], _: &[C],
    ) -> Self::Output {
        Ok(Box::new(NativeWeightedIndex::new(counts)?))
    }
}
```

The event batch selects its cache once before the loop:

```rust,ignore
let mut weighted_taxa = workspace.weighted_taxa.as_deref_mut().map(|index| {
    index.downcast_mut::<NativeWeightedIndex<C>>()
        .expect("weighted index retains the conserved count representation")
});
for pair in 0..batch.num_pairs() {
    // Exact categorical transfer and weighted selection stay concrete in L and C.
}
```

L is the label width and C the independent count width; a small taxon domain can
keep u8 labels while population bounds require u16 or u32 counts. The sampler
retains C too. The opaque holder permits independent ecosystems to use different
widths; it does not introduce a per-event type branch. Counts, event order,
exclusion, accepted transitions and random coordinates remain exact.

Each weighted draw supplies its coordinates explicitly; the count representation
already belongs to the cache:

```rust,ignore
let coordinates = SamplingCoordinates {
    iteration: sweep,
    stream: DOMAIN_EFFECTIVE_TARGET,
    item: pair as u64,
    component: 0,
};
weighted_taxa.weighted_sampling_excluding(&self.rng, coordinates, source)
```

Ring statistics also remove their direct RealFFT dependency. Reused native plans
and workspaces now belong to our public API:

```rust,ignore
self.forward
    .real_to_complex_workspace(&mut signal, &mut spectrum, &mut scratch)
    .discrete_fourier_transform(FourierNormalization::Unnormalized)?;
```

The actual implementation retains its existing unnormalized transforms and
application scaling, rather than changing observables during backend migration.
f32/f64 FFT buffers bind from the ring's existing numerical requirement. The
12-digit default observable requirement still selects f64; six digits selects
native f32. No numerical array is routed through f64 merely to use the backend.

Sources: [DSES commit bafa159](https://github.com/dingyisun0101/DSES-simulator/commit/bafa1599fa9801239adf428a349605f2ff8b80f4), especially `src/replacement.rs`, `src/ring.rs` and `src/numerics.rs`.

## OmniFluid: one native real component across physics and mathematical randomness

The application component trait registers both owners' numerical capabilities:

```rust,ignore
pub trait ModelReal:
    physics_in_parallel::math::scalar::RealScalar
    + staged_math::algorithm::random::RandomReal
{}
impl ModelReal for f32 {}
impl ModelReal for f64 {}
```

The procedural mask sampler now names the mathematical random coordinates and
samples directly in the model's selected type:

```rust,ignore
NoiseDistributionConfig::Uniform { minimum, maximum } => {
    *minimum + (*maximum - *minimum)
        * random.unit_as::<F>(iteration, stream, sample_identity, 0, 0)
}
NoiseDistributionConfig::Normal { mean, standard_deviation } => {
    *mean + *standard_deviation
        * random.standard_normal_as::<F>(iteration, stream, sample_identity, 0)
}
```

The same pattern covers initialization, archive draws and procedural masks.
A narrow adapter preserves the serialized physical RNG identity and validates
method support. Type selection stays at preparation; the loops have no dtype tag
or f64 sampling hub. Purpose domains, item/component coordinates, native formulas,
physical force/integrator order and persistent thermostat state are unchanged.

Sources: [OmniFluid commit 73511d0](https://github.com/dingyisun0101/OmniFluid/commit/73511d0b1f85d928d1b0cfc551e9b41b6b11a322), especially `src/numerics.rs`, `src/physics.rs` and `src/mask/modulation.rs`.

## Fandong: graph and cell machinery move behind the mathematical boundary

Previously the graph used PiP's prepared neighborhood and neighbor-list tools.
The application now imports the mathematical owners:

```rust,ignore
use staged_math::structure::{NativeNeighborGraph, NativeSpatialIndex};

let mut candidates =
    NativeSpatialIndex::new(&domain.min(), &domain.max(), rule.maximum_range)?;
candidates.rebuild(values, count)?;
```

The model's scientific update remains short and unchanged:

```rust,ignore
self.graph.neighborhoods()
    .mean_selected_into(&self.states, &mut self.influences, |state| {
        *state == Microstate::Excited
    })
    .expect("fixed graph and validated state have matching node counts");
```

`SpatialGraph<F>` and `System<F>` retain one f32/f64 component type. Mathematical
caches use that same type; graph reductions preserve ordered weights, total-degree
normalization and zero isolates. The new equal-weight prefix cache preserves the
same additions exactly. Nonperiodic cell candidates still undergo application
geometry/edge-law filtering. Strict thresholds, simultaneous commits, stable node
IDs and the separate exact integer Ising engine remain application science.

Sources: [fandong commit ff6f54d](https://github.com/dingyisun0101/fandong/commit/ff6f54d9507f442fa94df857de3045141d43ec37), especially `core/src/graph.rs`, `core/src/system.rs` and `core/src/lib.rs`.

## Reproducibility boundary

All three retain their public scientific configuration and stored reference
payloads. Local staged-math paths and current-source PiP overrides are approved
exceptions on these test branches, not published-dependency instructions for
production. The mathematical backend creates no additional worker pool.
Controller historical time ratios and matched kernel comparisons have different
affinity/provenance and remain separately reported. No full physics migration or
universal GPU/performance claim follows from these changes.
