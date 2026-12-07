# Declare a model, supply its inputs at startup

A model can store declarations and build its update program long before input
data arrives. Implement `MathematicalModel` once to associate a complete source
structure with those declarations. Ordinary startup is one call:
`model.prepare_from(inputs, &context).and_then(|prepared| prepared.instantiate())`.

```rust
# #[cfg(feature="cpu")] {
use staged_math::{Result, ThisObject, MathematicalOperations, real,
    initialization::Initializer, scalar::Scalar,
    execution::{ExecutionContext, Initializers, MathematicalModel, UpdatePlan}};
# #[cfg(feature="serde")]
use staged_math::execution::{ModelInputSchema, prepare_model_inputs_from};

struct Accumulation {
    total: Scalar,
    increment: Scalar,
    computation: UpdatePlan,
}
struct InitialValues {
    total: Initializer,
    increment: Initializer,
}
impl Accumulation {
    fn declare() -> Result<Self> {
        let mut total = Scalar::declare()?.with_representation::<f64>()?;
        let increment = Scalar::declare()?.with_representation::<f64>()?;
        let update = (&mut total).scalar_addition(&increment).write_result_to(ThisObject)?;
        Ok(Self { total, increment, computation: UpdatePlan::ordered((update,)) })
    }
}
impl MathematicalModel for Accumulation {
    type Inputs = InitialValues;
    fn computation(&self) -> &UpdatePlan { &self.computation }
    fn initializers_from(&self, inputs: InitialValues) -> Result<Initializers> {
        Initializers::new()
            .with_initializer(&self.total, inputs.total)?
            .with_initializer(&self.increment, inputs.increment)
    }
    // Semantic keys are registered once, independently of optional display labels.
    # #[cfg(feature="serde")]
    fn input_schema(&self) -> Result<ModelInputSchema> {
        ModelInputSchema::new("accumulation-inputs:v1")?
            .with_input("total", &self.total)?
            .with_input("increment", &self.increment)
    }
}

let model = Accumulation::declare()?;
// The declarations and equations can live in another module or reusable model.
let context = ExecutionContext::cpu()?;
let initial_values = InitialValues {
    total: real!(2.0),
    increment: real!(0.5),
};
let mut run = model.prepare_from(initial_values, &context)?.instantiate()?;
# #[cfg(feature="serde")]
let saved_inputs = model.input_schema()?.capture_from(&run)?;
run.execute()?;
assert_eq!(run.observe(&model.total)?.native_value::<f64>()?, 2.5);
# #[cfg(feature="serde")] {
use staged_math::serialization;
use std::io::Cursor;
let mut encoded_inputs = Vec::new();
saved_inputs.prepare_serialization_to(serialization::writer(&mut encoded_inputs))?.execute()?;
let reconstructed_model = Accumulation::declare()?;
let input_source = prepare_model_inputs_from(
    serialization::reader(Cursor::new(encoded_inputs))
)?;
let mut independent_run = reconstructed_model.prepare_from(input_source, &context)?.instantiate()?;
independent_run.execute()?;
assert_eq!(independent_run.observe(&reconstructed_model.total)?.native_value::<f64>()?, 2.5);
# }
# }
# Ok::<(), staged_math::Error>(())
```

`Inputs` is the model author's ordinary Rust structure. Its fields may contain
built-in initializer recipes, encoded sources or other application source types.
The adapter composes recipes using `Initializers::with_initializer`; recipe
construction and source association perform no numerical filling. Initializer
authors keep using `InitializerRecipe<Object>`. `InitializableObject::InitialValues`
selects the recipe's mathematical role: Scalar and ranked containers accept
their own role, while Field and NeighborGraph accept ordinary Tensor recipes for
their values and ordered edge weights respectively.

`prepare_from` exposes joint binding diagnostics and a reusable prepared model.
Each `instantiate` on that preparation creates an independent run. Initialization
fills each supplied input once. Read-only inputs remain authoritative values
through subsequent transitions; derived updates read those initialized values.
Declaring the model, binding sources, and dropping an unexecuted update never
apply a transition.

The complete graph is checked before numerical filling. Missing sources, cycles,
duplicate aliases, changed arguments, incompatible domains and conflicting
widths are errors. An early initializer cannot be silently replaced by a late
source. Independent components retain independent dtypes. Supplying the same
immutable source recipe for two declarations creates independent mutable owners.

A failed initialization publishes no run and releases partial numerical owners.
External callback and filesystem effects retain their own semantics. Model
declarations remain unchanged, so another task can supply a fresh source set.

`Initializers` is also an advanced facility for `ObjectCollection`,
`StatefulObjectCollection` and `UpdatePlan`; each provides `prepare_from` followed
by `instantiate()`. These calls retain supplied inputs alongside requested
outputs. Labels remain optional, and meaningful mathematical labels are encouraged.

`ModelInputSource<'source, Inputs>` is one source value for ordinary Rust input
structures and canonical batches. `From` conversions let callers pass either
directly to the existing model startup method; no wrapping call is needed.
The source alternative is resolved before numerical execution and adds no
per-entry type wrapper. Input association is internal to model preparation,
rather than a public `initializers_for` method inherited by every Rust value.
Generic startup methods require a sized model; describing methods remain
available through a model trait object.

With `serde`, register a `ModelInputSchema` through `input_schema` when canonical
input persistence is needed. A schema revision and semantic field keys establish
portable associations; allocation addresses and matching shapes never identify
fields. These keys are structural identities, like Rust structure field names,
independent of optional human labels and mathematical axis names. Change the
schema revision when field meaning changes. `input_keys` and `revision` inspect
the contract. Unknown/missing keys, repeated aliases, initialized expressions,
wrong roles, incompatible ordered indices and Field periodicity are errors.
Optional axis names can differ without changing positional mathematical agreement.

`capture_from` snapshots current registered values as a `ModelInputBatch` for a
future launch. Capture before transitions when the original initial values are
needed. A batch preserves every input's own dtype and raw bytes; executable
initializers are not serialized. Its canonical preparation methods read/write
the complete batch. `prepare_model_inputs_from(path)` retains one endpoint for
`model.prepare_from(source, context).and_then(|prepared| prepared.instantiate())`; metadata loading and complete schema
validation precede numerical filling. The Rust input-structure type is inferred
by the model call. A previously read batch can use `into_source()` for another
launch without repeating I/O. Cloned raw batches materialize independent owners.

An explicit `with_conversion_for::<T>("field")` or
`with_exact_conversion_for::<T>("field")` on the prepared model source applies
only to that semantic input. Choose a conversion target once per input; other
domains and widths remain independent. All connected requirements still agree
before filling, so converting only one member of an equality group can error.
Exact conversion errors occur at initialization when values are checked.

The schema's `initializers_from(&batch)` is an advanced adapter for callers
composing collections directly. `ModelInputBatch::prepare_deserialization_from`
returns a separately executable raw-batch read when inspection or reuse is needed.
The ordinary model source path requires one initialization call. Shape-defining
metadata must still be available during preparation; symbolic extents remain a
separate proposed capability.
