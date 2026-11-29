# Actual downstream changes from the primitive extraction

These are implemented source changes on `codex/pip-primitives-test` in each
consumer. PiP numerical implementation: `beff260` on
`codex/scalar-preparation-test`. The test-branch APIs are not published yet.
[Qualification](PRIMITIVE-QUALIFICATION.md) records the checked source revisions.

| Repository | Original source | Migrated numerical source |
| --- | --- | --- |
| OmniFluid | `d9f0ebee0a42fcef140ac64fe0f4eff1b9a52b84` | `0902c42` |
| DSES-simulator | `c43f87cda5aae3f00cfbffdf450ffcf794ca3e38` | `b6bd30c` |
| fandong | `81148f48dbaf4bbe5d2150b182db5e3779b3ed80` | `85349e1` |

## 1. OmniFluid: named operations and selections

Before:
```rust
particles.attribute_mut::<f64>(ATTR_A)?.fill(0.0);
```

After:
```rust
particles.clear_acceleration()?;
```

The repeated mask-selection block also changes. Before:
```rust
let alive = particles.attribute::<u8>(ATTR_ALIVE)?.values();
let rigid = particles.attribute::<u8>(ATTR_RIGID)?.values();
let selected = alive
    .zip(rigid)
    .map(|(a, r)| a != 0 && r == 0)
    .collect::<Vec<_>>();
```

After:
```rust
let selected = particles
    .selection_flags(ParticleSelection::AliveAndMovable)?
    .collect::<Vec<_>>();
```

The stepping path and archive dynamics also use `positions`, `velocities`,
`accelerations`, `inverse_masses` and flag accessors. Position/velocity setters
use semantic names. Custom mass-pair initialization retains its previous domain
and error behavior. Masks, topology changes, forces, integrator, boundaries,
thermostat and observation keep their original order.

## 2. DSES simulator: count-preserving replacement

Before:
```rust
space.set_flat(target_site as isize, source);
abundance[source] += 1;
abundance[target] -= 1;
```

After:
```rust
replace_label(space.get_flat_mut(target_site as isize), source, abundance).expect(
    "validated labels and conserved population make replacement infallible",
);
```

Canonical-state validation also uses PiP `label_counts`. The adapter retains
DSES's existing error details. Labels and abundance keep their original payload
types and wire data. There is no shadow field or per-sweep histogram scan.

DSES still chooses the source/target, computes the acceptance probability,
preserves indexed RNG coordinates and applies events sequentially. Its optional
weighted index updates immediately after each replacement. PiP owns the local
numerical operation, independent of the ecological rule.

For new applications, PiP's owned `CountedLabels` maintains both buffers directly;
DSES uses the buffer-level adapter to preserve its established persistence API.

## 3. Fandong base model: graph neighborhood reduction

Before:
```rust
fn refresh_influences(&mut self) {
    self.influences.fill(0.0);
    for ([i, j], edge) in self.graph.edges() {
        if self.states[j] == Microstate::Excited {
            self.influences[i] += edge.weight();
        }
        if self.states[i] == Microstate::Excited {
            self.influences[j] += edge.weight();
        }
    }
    for (influence, &degree) in self.influences.iter_mut().zip(self.graph.degrees()) {
        if degree > 0 {
            *influence /= degree as f64;
        }
    }
}
```

After:
```rust
fn refresh_influences(&mut self) {
    self.graph
        .neighborhoods()
        .mean_selected_into(&self.states, &mut self.influences, |state| {
            *state == Microstate::Excited
        })
        .expect("fixed graph and validated state have matching node counts");
}
```

The immutable graph prepares its numerical cache once:
```rust
let neighborhoods = NeighborGraph::new(
    count,
    edges
        .iter()
        .map(|(_, nodes, edge)| ([nodes.nodes[0], nodes.nodes[1]], edge.weight())),
)?;
```

The base model retains strict threshold decisions, simultaneous commit, stable
node IDs and changed-node collection. PiP preserves each node's original edge
addition order, divides by total degree and gives isolates zero influence. The
integer Ising engine keeps its separate traversal and exact energy arithmetic.

## Availability and cost

The new facilities are direct CPU APIs and do not require `Model`. Graph weights
and counted labels use the common scalar foundation. Canonical particle access
keeps the current f64 dynamics contract; a typed f32 column view does not convert
an entire particle model to f32. Full prepared particle/event models and GPU
execution remain future work.

Construction and representation conversion allocate outside the numerical loop.
Tested dense stepping/reductions reuse buffers without allocation. Graphs cache
both serial edges and parallel neighborhoods; the extra prepared storage is
explicitly documented in [the API guide](PRIMITIVES.md).
