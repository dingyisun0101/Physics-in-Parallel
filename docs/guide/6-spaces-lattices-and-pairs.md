# 6. Spaces, lattices, and pairs

**Outcome:** choose lattice, coordinate-boundary, and pair-generation tools
without confusing their geometric contracts.

## Build a lattice and generate pairs

This complete program constructs a periodic lattice and a separate indexed pair
stream. Pair generation does not evolve the lattice:

```rust
use physics_in_parallel::prelude::basic::{
    BoundaryCondition, PairGenerator, PairingMethod, ResolvedRng, RngMethod,
    SquareLattice, SquareLatticeGeometry, SquareLatticeInitMethod,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rng = ResolvedRng::new(17, RngMethod::IndexedSplitMix64);
    let geometry = SquareLatticeGeometry::new(&[2, 3], BoundaryCondition::Periodic, Some(&[0.5, 2.0]))?;
    let lattice = SquareLattice::new(geometry, SquareLatticeInitMethod::ShuffledValues {
        values: (0_i32..6).collect(), rng,
    })?;
    assert_eq!(lattice.initialization_resolved_rng(), Some(rng));
    let mut pairs = PairGenerator::new(&[2, 3], PairingMethod::IndependentUniform, 8, rng)?;
    pairs.refresh_at(9);
    assert_eq!(pairs.generated_sweep(), Some(9));
    assert_eq!(pairs.sources().shape(), [8, 2]);
    Ok(())
}
```

The geometry's shape counts sites; spacing is a separate geometric quantity.
The shuffled values fill six sites. The pair generator retains reusable buffers,
and `refresh_at(9)` identifies an explicit sweep. Retain the sweep coordinate if
replay matters. A pair buffer is not a list of every physical neighbor.

## Radial laws and direct pair access

Radii measure lattice sites. Rank one truncates components; higher ranks round
to nearest integer and redraw zero displacements when the lower bound is at
least one site. The realized lattice distribution differs from the continuous
radius density. This changes higher-dimensional results from 4.1.1-alpha.

Use `PairSampler::with_geometry` for on-demand flat pairs, or
`PairGenerator::with_geometry` for cached flat targets with explicit boundaries.
`PairingMethod::Mixture` combines complete pairing rules. Generic exact-count
placement is available through `sampling::fill_with_counts`.

Read [pairing contracts and examples](../PAIRING.md) before choosing a radial
law, mixture, geometry cutoff, or exact-composition initial ensemble.

## Choose boundaries deliberately

`PeriodicBox`, `ReflectBox`, and `ClampBox` operate on continuous coordinates.
Reflection can update velocities as well as positions. Use the combined method
when a physical wall should reverse the relevant velocity component. Merely
clamping a position is a different physical rule.

Geometry construction rejects invalid dimensions and unrepresentable spans.
Do not defer bad geometry until a numerical update silently produces nonfinite
positions. Lattice boundary conditions, continuous boundaries, and particle
neighbor distances are separate contracts.

## Pairing versus neighbor search

Pairing methods define sampled source/target choices and may use a spatial
kernel. Particle neighbor lists enumerate candidates from particle positions.
Use `ParticleNeighborList` for ordinary particle work and the advanced generic
engine only for a model requiring its representation.

Particle neighbor queries use nonperiodic Euclidean distance. Wrapping positions
does not create minimum-image periodic distances. Rebuild after position changes;
separate queries cannot detect arbitrary edits. Prefer `rebuild_and_collect_into`
when you need current candidates and a reusable pair buffer.

High-dimensional cell stencils can be expensive even when few cells are occupied.
See [neighbor costs](../PERFORMANCE.md#neighbor-and-force-engines) and
[spatial rustdoc](https://docs.rs/physics_in_parallel/4.2.0-alpha/physics_in_parallel/space/index.html).

---

**Previous:** [5. Randomness and sampling](5-randomness-and-sampling.md) · **Guide index:** [Documentation](../README.md)

**Next:** [7. Particle state](7-particle-state.md)
