# Declare an object, attach its recipe, materialize at execution

Every numerical root uses `declare(structure)`. Scalar has no structural
arguments; Vector/Matrix/Tensor specify ordered mathematical axes. Field specifies
a topology and trailing component axes; NeighborGraph specifies nodes and ordered
edges. LinearMap/Basis specify coordinate spaces, Factorization its operator axes
and mathematical algorithm, WeightedDistribution its items, and SpatialIndex its
point/component axes and geometry. Derived mathematical expressions use operation
methods. Representation is a follow-up requirement, never a different ordinary
constructor. Raw Rust kernel capability traits remain independently available; there is no public native scalar wrapper or alternate numerical-root constructor.

`with_initializer(recipe)` attaches a recipe to an existing declaration **in
place** and returns `Result<()>`. It accepts built-in, custom, one-shot and
borrowed `InitializerRecipe<Object>` values directly. Declaration and attachment
can happen in different modules, long before execution. No Option wrapper,
representation annotation or `.into()` is needed at this boundary.

```rust
# #[cfg(feature="cpu")] {
use staged_math::prelude::*;
let mut temperature = Scalar::declare()?;
temperature.with_initializer(real!(273.15))?;
let execution_context = ExecutionContext::cpu()?;
temperature.materialize(&execution_context)?;
assert_eq!(temperature.observe()?.representation_name(), "f32");
# }
# Ok::<(), staged_math::Error>(())
```

## Select a representation only when required

The same declaration can carry an explicit native representation requirement:

```rust
# #[cfg(feature="cpu")] {
use staged_math::prelude::*;
let mut particle_count = Scalar::declare()?.with_representation::<u16>()?;
particle_count.with_initializer(integer!(1200))?;
assert!(particle_count.observe().is_err());
let execution_context = ExecutionContext::cpu()?;
particle_count.materialize(&execution_context)?;
assert_eq!(particle_count.observe()?.native_value::<u16>()?, 1200);
# }
# Ok::<(), staged_math::Error>(())
```

`with_representation::<R>()` consumes the configuration handle and returns its
replacement. It preserves mathematical identity, records a hard first-binding
requirement, and neither fills numbers nor changes execution timing. It is not a
cast. Requirements cannot rebind a materialized owner; use an explicit independent
conversion for an existing numerical value.

Canonical saved objects already record a fixed binding. Restoring one retains
that representation automatically; repeating its width is unnecessary and an
explicit conflicting requirement errors. This preserves an existing object's
binding rather than choosing a new width from a raw callback or source ABI.

Already typed input supplies values through the same attachment method. Its Rust
type describes the input format and validates the selected object representation;
it never makes that selection. Choose the object width once when the source format
requires it:

```rust
# #[cfg(feature="cpu")] {
use staged_math::prelude::*;
let mut temperature = Scalar::declare()?.with_representation::<f64>()?;
temperature.with_initializer(-0_f64)?;
let execution_context = ExecutionContext::cpu()?;
temperature.materialize(&execution_context)?;
assert_eq!(temperature.observe()?.native_value::<f64>()?.to_bits(), (-0_f64).to_bits());
# }
# Ok::<(), staged_math::Error>(())
```

Conflicting typed input is an error, not a request to convert it:

```rust
# #[cfg(feature="cpu")] {
use staged_math::prelude::*;
let mut temperature = Scalar::declare()?.with_representation::<f32>()?;
temperature.with_initializer(273.15_f64)?;
let execution_context = ExecutionContext::cpu()?;
assert_eq!(temperature.materialize(&execution_context).unwrap_err().kind(), ErrorKind::Representation);
assert!(temperature.observe().is_err());
# }
# Ok::<(), staged_math::Error>(())
```

Vector, Matrix and Tensor use the same follow-up requirement after their
structure-bearing declaration. Compound objects resolve their constituent
requirements jointly; their role-specific constraints remain in force.

The [minimal API rule](MINIMAL-API.md) applies to every category: compose
independent primitives instead of adding convenience constructors or setters.
Only `with_initializer` attaches initial values; only `with_representation`
explicitly selects an initial representation. Source format and callback ABI
metadata validate that choice. Explicit mathematical conversions create new
values and never rebind an existing owner.

Scalar, Vector, Matrix and Tensor use one private declaration function and one
atomic recipe-attachment path. These validate exact axes/names, preserve identity,
reject duplicate/cyclic sources and recheck live claims at publication. Compound
roles delegate to their authoritative scalar/container object. No public builder
or alternate native constructor is needed beside the ordinary declaration API.

## Literal recipes and mathematical operands

`real!` and `integer!` return `Initializer` recipes, preserving their exact decimal
tokens without evaluating a native intermediate. Runtime text uses
`Initializer::from_real_decimal` or `Initializer::from_integer_decimal`.
`literal_descriptor().map(|literal| literal.token())` inspects a literal recipe's
source. A declaration retains its own identity, independently of that recipe.

Scalar literal forms such as `real!(273.15)` describe one value. Rectangular
array forms such as `real!([[1, 2], [3, 4]])` and `integer!([2, 1, 1])` describe
exact entries in declared axis order, retaining decimal text until launch. Their
shape must match the declaration; ragged arrays are errors. Repeating one scalar
over an array instead requires `constant(...)`; attaching a bare scalar literal
to an array is a signature error. Zero, one and identity-matrix recipes already
describe their own fills.

```rust
# #[cfg(all(feature="tensor",feature="cpu"))] {
use staged_math::prelude::*;
let component_axis = Axis::with_labels(["x", "y", "z"])?.with_name("component")?;
let mut velocity = Vector::declare(component_axis)?;
velocity.with_initializer(initialization::constant(real!(0)))?;
# }
# Ok::<(), staged_math::Error>(())
```

Deferred scalar arguments also accept literal recipes directly:

```rust
# #[cfg(feature="cpu")] {
use staged_math::prelude::*;
let mut temperature = Scalar::declare()?;
let increased_temperature = (&temperature)
    .scalar_addition(real!(2))
    .write_result_to(NewObject)?;
temperature.with_initializer(real!(273.15))?;
# let _ = increased_temperature;
# }
# Ok::<(), staged_math::Error>(())
```

The sealed `ScalarOperand` protocol accepts existing Scalar expressions and
Initializer recipes, owned or borrowed. It resolves the scalar signature during
graph construction. Existing objects keep identity; this path does not request an
independent numerical copy, bind precision or cast values. Invalid recipe shapes
report an error. Recipe builders such as arithmetic progressions and distribution
parameters retain scalar recipes until the enclosing recipe is attached or
defined, then validate their signatures without substituting a value. Reusing a
literal or composed recipe creates fresh graph nodes for each use, so independent
objects can select different permitted precisions. Existing Scalar parameters
retain their shared identity and binding constraints. Ready owners keep their fixed represented
operand contracts. Custom recipes attach through `with_initializer`, without a
new Clone or static-lifetime requirement on the extension trait.

A literal recipe has no numerical owner to materialize directly:

```compile_fail
use staged_math::prelude::*;
let context = ExecutionContext::cpu().unwrap();
real!(1).prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
```

## Identity, errors, concurrency and representation

- Attaching a recipe preserves aliases and equations built before attachment.
- Attachment is write-once. Duplicate sources and attachment to an already
  defined expression report an error without replacing the source.
- Changed signatures and direct or indirect dependency cycles error before
  publication. Concurrent mutually dependent attachments cannot publish a cycle.
- Preparation snapshots required sources consistently. A prepared plan's
  representation and instructions remain fixed after later configuration. The
  configuration lock is released before numerical lowering and execution.
- Materializing a declaration without a source reports a missing-source error.
  Materialization changes the existing object in place and returns `Result<()>`.
  Ready owners cannot receive another initialization recipe or silently rebind.

Fresh, unshared recipe results with compatible requirements are constructed directly in the declared owner's
slot, preserving their domain, representation, storage and range requirements.
Existing objects and aliases keep an independent copying boundary. This avoids
an extra numerical buffer merely because attachment is a separate method.

Preparation resolves domain, representation, storage and placement constraints.
Real components default to f32 unless compatible evidence requires another
representation. Native input formats never choose the object dtype; incompatible widths error. Representation requirements can be placed
on the declared object before preparation. Numerical filling happens only at
materialization. Recipe adaptation stays outside numerical element loops.

Saved scalar/container file and stream plans use the same attachment method.
Metadata reads precede binding and numerical decoding. Compound objects retain
role-specific topology and value recipes; canonical model batches validate both.
Application I/O and callbacks retain their documented external effects.

## Complete model inputs at startup

Reusable models can leave input declarations unbound and supply one complete
structure per run through `model.prepare_from(inputs, context).and_then(|prepared| prepared.instantiate())`. Their
`initializers_from` method associates that structure with declared inputs.
Association remains local to the run, so independent runs can select different
permitted precisions without mutating shared model declarations.

Advanced per-run preparation remains `prepare_from(source_or_batch, context)`
followed by `instantiate()`. Combining a stored initializer and a run-local source
for one identity is a duplicate-source error. NeighborGraph participates directly
in initialization batches and canonical schemas: edge weights use declared edge
order, while node indices and topology are validated as structural metadata.

Coordinate-space names have separate scopes. When source and target axes share
a name, a map's coefficient arguments use positional slots with unchanged ordered
index sets. The coordinate-space descriptors keep their names.

See [initialization](INITIALIZATION.md), [model inputs](MODEL-INITIALIZATION.md)
and the [tutorial](TUTORIAL.md). Historical lifecycle proposals and earlier
qualification results remain in the review history and saved evidence.

`materialize(&mut self, context)` changes this existing identity and returns
`Result<()>`. Observe it through the same mathematical object. Use `instantiate`
only when deliberately creating another independent numerical owner from a
reusable recipe/plan. See [effects and returned values](EFFECTS.md) for batch
publication, staged-program boundaries and the crate-wide return contracts.
