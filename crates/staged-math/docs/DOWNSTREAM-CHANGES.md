# Downstream changes in the staged-math round

These are current migration-test branches. They reuse the mathematical crate's
public native interoperability API while their physical state/laws remain with
PiP and their applications. They do not yet replace every physical object with a
new staged-physics model. The exact archived candidates, full application suites
and performance interpretation are linked by [readiness](READINESS.md).

## DSES: count width reaches the sampler and event loop

Previously the sampler expanded conserved counts to usize:

```rust,ignore
let weighted_taxa = DynamicWeightedIndex::new(&abundance.to_vec())?;
```

Now workspace construction visits the count object's already selected native
representation and builds that same concrete index:

```rust,ignore
impl UnsignedPairReduction for BuildIndex {
    type Output = Result<Box<dyn Any + Send + Sync>, staged_math::Error>;
    fn run<L: Scalar + PrimInt + Unsigned, C: Scalar + PrimInt + Unsigned>(
        &self, counts: &[L], _: &[C],
    ) -> Self::Output {
        Ok(Box::new(DynamicWeightedIndex::new(counts)?))
    }
}
```

The event batch selects its cache once before the loop:

```rust,ignore
let mut weighted_taxa = workspace.weighted_taxa.as_deref_mut().map(|index| {
    index.downcast_mut::<DynamicWeightedIndex<C>>()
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

Sources: sibling `DSES-simulator/src/replacement.rs`, `src/ring.rs`,
`src/numerics.rs` and `PIP-MIGRATION.md`.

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

Previously these sites called the physical owner's indexed RNG helpers. They now
use the mathematical sampler directly in the model's already selected type:

```rust,ignore
NoiseDistributionConfig::Uniform { minimum, maximum } => {
    *minimum + (*maximum - *minimum)
        * rng.unit_as::<F>(step, domain, item, 0, 0)
}
NoiseDistributionConfig::Normal { mean, standard_deviation } => {
    *mean + *standard_deviation
        * rng.standard_normal_as::<F>(step, domain, item, 0)
}
```

The same pattern covers initialization, archive draws and procedural masks.
A narrow adapter preserves the serialized physical RNG identity and validates
method support. Type selection stays at preparation; the loops have no dtype tag
or f64 sampling hub. Purpose domains, item/component coordinates, native formulas,
physical force/integrator order and persistent thermostat state are unchanged.

Sources: sibling `OmniFluid/src/numerics.rs`, `src/physics.rs`,
`src/mask/modulation.rs` and `PIP-REPRESENTATION-MIGRATION.md`.

## Fandong: graph and cell machinery move behind the mathematical boundary

Previously the graph used PiP's prepared neighborhood and neighbor-list tools.
The application now imports the mathematical owners:

```rust,ignore
use staged_math::structure::NativeNeighborGraph as NeighborGraph;

let mut candidates = staged_math::structure::NativeSpatialIndex::new(
    &minimum, &maximum, cell_width,
)?;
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

Sources: sibling `fandong/core/src/graph.rs`, `src/system.rs`, `src/lib.rs` and
`PIP-MIGRATION.md`.

## Reproducibility boundary

All three retain their public scientific configuration and stored reference
payloads. Local staged-math paths and current-source PiP overrides are approved
exceptions on these test branches, not published-dependency instructions for
production. The mathematical backend creates no additional worker pool.
Controller historical time ratios and matched kernel comparisons have different
affinity/provenance and remain separately reported. No full physics migration or
universal GPU/performance claim follows from these changes.
