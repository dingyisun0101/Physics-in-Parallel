# Declare first, supply a recipe when available, materialize at execution

Every numerical declaration uses `declare(structure, optional_initializer)`.
Scalar has no structural arguments. Vector/Matrix/Tensor declare ordered axes,
Field declares topology and trailing component axes, and NeighborGraph declares
nodes and ordered mathematical edges. LinearMap/Basis declare coordinate spaces;
WeightedDistribution declares items, SpatialIndex declares point/component axes
and geometry, and Factorization declares operator axes plus its mathematical
algorithm. Derived expressions still use their mathematical operation methods.
Coordinate spaces retain their own display names. When source and target spaces
share an axis name, the map's local coefficient arguments use positional slots;
their ordered index sets are unchanged.

`None` means that no initialization recipe has been supplied. `Some(recipe)`
records a recipe. Neither option fills a numerical owner, chooses an execution
device or silently selects a native source dtype. Default mathematical Real
components bind to f32 at preparation unless compatible evidence requires another
representation. Native inputs retain their existing dtype as a hard constraint.

```rust
# #[cfg(feature="cpu")] {
use staged_math::{execution::ExecutionContext, real, scalar::Scalar};
let temperature = Scalar::declare(Some(real!(273.15).into()))?;
let mut pressure = Scalar::declare(None)?;
// Equations may already refer to pressure here, in another module.
pressure.set_initializer(Scalar::from_real_decimal("101325")?)?;
let execution_context = ExecutionContext::cpu()?;
let temperature_state = temperature.materialize(&execution_context)?;
let pressure_state = pressure.materialize(&execution_context)?;
assert_eq!(temperature_state.representation_name(), "f32");
assert_eq!(pressure_state.observe()?.native_value::<f32>()?, 101325.);
# }
# Ok::<(), staged_math::Error>(())
```

## One source boundary, no dtype annotations for None

The optional parameter has the concrete type `Option<initialization::Initializer>`.
This is why ordinary `None` needs no `None::<SomeType>` annotation. Built-in
`zeros`, `ones`, `constant`, `identity_matrix` and native-value sources already
return this canonical type. Other built-in recipes and Scalar/Tensor/Vector/Matrix
expressions convert with `.into()`. That conversion only wraps a recipe; it does
not evaluate values, cast precision or broadcast a scalar implicitly.

Use `set_initializer(recipe)` directly for arbitrary custom recipes, one-shot
recipes and borrowed configuration. The recipe's `define` consumes configuration
while constructing a graph that owns its runtime dependencies. It must not fill
numerical buffers. There is no new Clone or static-lifetime requirement on the
InitializerRecipe extension contract. Saved scalar/container file and stream
plans can attach through the same method; metadata reads precede type binding
and numerical decoding. Compound objects retain their role-specific topology
and value recipes; canonical whole-model batches validate both together.
Source I/O and arbitrary application callbacks retain their documented external
effects and cannot be rolled back by a numerical error.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::{
    domain::Axis,
    initialization, input,
    tensor::{Matrix, Vector},
};
let component_axis = Axis::with_labels(["x", "y", "z"])?.with_name("component")?;
let mut velocity = Vector::declare(component_axis.clone(), None)?;
velocity.set_initializer(input::native_values(vec![1_f32, 2., 3.]))?;
let identity = Matrix::declare(
    component_axis.clone().with_name("row")?,
    component_axis.with_name("column")?,
    Some(initialization::identity_matrix()),
)?;
# let _ = identity;
# }
# Ok::<(), staged_math::Error>(())
```

## Identity, failure and concurrency

- Attaching a recipe modifies the existing declaration in place and returns
  Result<()>; previously constructed aliases and equations see the attachment.
- A declaration accepts one initializer. Duplicate attachment and attachment to
  an already defined expression report an error, without replacing its source.
- Invalid signatures and mathematical dependency cycles report an error before
  the source is published. Concurrent mutually dependent attachments cannot
  publish a strong graph cycle.
- Preparation snapshots all required sources consistently. A prepared plan's
  representation and instructions cannot be changed by later configuration.
  The short configuration lock is released before numerical lowering/execution;
  it is never acquired inside an element loop or while filling numerical state.
- Materializing an unbound declaration reports its missing initialization source.
  Every successful materialization returns independent mutable numerical storage.
  There is no initializer setter on ready owners and no silent rebinding.

Initializers supplied at declaration lower directly to their graph, preserving
the former built-in initialization path. Late source attachment uses the existing
independent-source copying semantics. Canonical recipe adapters are erased during
graph construction; numerical arrays and element kernels remain concretely typed.
These structural properties are not a new universal performance claim.

## Complete inputs at model startup

A reusable model can leave all input declarations unbound and supply a complete
input structure for each independent run with `model.materialize(inputs, context)`.
The model's `initializers_from` associates that structure once with its declared
inputs. Source association is local to that run and does not call setters on the
shared model. Different runs can bind different permitted precisions.

Advanced callers can inspect or reuse per-run plans through
`prepare_from(source_or_batch, context)` then `materialize()`. A stored initializer
and a run-local source for the same identity are a duplicate-source error.
NeighborGraph participates directly in Initializers and canonical model schemas:
its numerical input is the ordered edge-weight tensor and its schema validates
the declared node indices and topology. Collection observations of a graph return
weights in edge order; topology remains available on the graph definition.

See [initialization](INITIALIZATION.md), [whole-model inputs](MODEL-INITIALIZATION.md)
and the [tutorial](TUTORIAL.md). Native interoperability owners such as
ScalarValue and NativeNeighborGraph retain their immediate, explicitly typed APIs.
