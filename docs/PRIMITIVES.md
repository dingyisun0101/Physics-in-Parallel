# Numerical primitives extracted from downstream models

These test-branch CPU APIs are directly usable without `Model`. They are not in
the published 4.2.0-alpha package yet. The downstream test branches use a
temporary Cargo override to exercise the candidate.

## Particle access

```rust
use physics_in_parallel::models::{create_template, ParticleSelection};
let mut particles = create_template(3, 100)?;
particles.set_position(0, &[1.0, 2.0, 3.0])?;
particles.clear_acceleration()?;
let positions = particles.positions()?;
let selected = particles.selection_flags(ParticleSelection::AliveAndMovable)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Named accessors borrow positions, velocities, accelerations, masses, inverse
masses and flags. Dense selection flags borrow masks and return an iterator.
Selection requires its canonical flag columns; missing or malformed masks fail
before iteration rather than being treated as an active population.
Clearing acceleration clears every slot. Use `set_mass` to update mass and its
reciprocal consistently; advanced custom attributes remain available.

Ordinary accessors retain canonical f64 state. `particle_columns::<f32>()` borrows
existing f32 columns without conversion; it rejects f64 columns. Native `Integrator<f32>`, `LangevinThermostat<f32>`, spring networks, boundaries
and sampling now use those columns directly. `create_template_with::<f32>`
creates canonical single-precision state; old concrete constructors remain f64.

`AliveOnly` retains its previous behavior. `AliveAndMovable` excludes rigid
particles as well. Selection flags and kinetic observations honor the new variant;
forces and thermostats retain their existing rigidity exclusions. Downstream
exhaustive matches on this enum need the new variant, if present.

## Exact categorical state

```rust
use physics_in_parallel::math::CountedLabels;
let labels = CountedLabels::new(vec![0, 1, 1, 2], 3)?;
let mut labels = labels.try_cast::<u8, u32>()?;
labels.replace(0, 2)?;
assert_eq!(labels.counts(), &[0, 2, 2]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Defaults use usize; `try_cast` selects independent label/count representations
later, exactly or with an error. `from_labels` accepts explicitly typed buffers.
All unsigned primitive widths through u128 are supported. `replace` validates
local indices and arithmetic before changing a label and its two counts. Errors
leave both unchanged; identical labels return no change.

Existing stores can use `label_counts`, `validate_label_counts` and `replace_label`
on their own buffers. Full validation belongs at construction/restoration. Local
replacement does not scan the field or allocate. Event order, acceptance rules
and any associated weighted sampling index remain application-owned.

An application that samples from changing integer counts can retain a
`sampling::DynamicWeightedIndex`. Its `transfer_weight(from, to, amount)` moves
weight exactly while conserving the total. It validates both indices and the
source balance before mutation, including at `usize::MAX` total weight. DSES
uses one transfer after an accepted replacement instead of rereading compact
counts for two independent `set_weight` calls. Sampling decisions and RNG
coordinates remain in DSES.

## Graph neighborhoods

```rust
use physics_in_parallel::space::NeighborGraph;
let graph = NeighborGraph::new(4, [([0, 1], 0.5), ([1, 2], 1.0)])?;
let mut influence = [0.0; 4];
graph.mean_selected_into(&[true, false, true, true], &mut influence, |s| *s)?;
assert_eq!(influence, [0.0, 0.75, 0.0, 0.0]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Construction validates a simple undirected graph. Existing interaction tables
can provide the edge iterator. Weights use `Scalar`, including real, integer and
complex representations. No spatial embedding is required.

`sum_selected_into` sums selected incident weights; `mean_selected_into` divides
by total degree, producing zero for isolates. `weighted_sum_into` applies weights
to a numerical field. Integer normalization retains integer division. A divisor
that cannot fit the selected scalar is rejected before normalized output changes;
unnormalized sums remain usable. Predicates must be pure.

Each node retains input edge addition order. Serial execution uses contiguous
edges; parallel execution uses neighborhood rows, with no atomics or regrouping
of a node's sum. The caller owns the pool; PiP's participation cap is honored.
Both layouts are cached to avoid serial regressions. On a 64-bit machine, f64
logical buffer payload is approximately `56 * edges + 16 * nodes + 8` bytes,
excluding metadata, spare capacity and construction temporaries. Stepping reuses
output and allocates nothing. Preparation time and memory are separate costs.

[Actual downstream diffs](PRIMITIVE-MIGRATION-REVIEW.md) and
[qualification](PRIMITIVE-QUALIFICATION.md) cover adoption and correctness.
Prepared particle dynamics, ordered-event formulation and GPU execution remain
separate migration work.

Automatic bounded storage is available through `UnsignedValues`,
`ConservedCounts` and `CategoricalLattice`. Width follows the full category domain
and total conserved population, including future states. Advanced paired-slice
visitors dispatch once per operation before running concrete primitive loops.
[Representation contracts](REPRESENTATIONS.md) cover selection and casts.
