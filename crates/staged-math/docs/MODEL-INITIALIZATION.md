# Declare a model, supply its inputs at startup

A model can store declarations and build its update program long before input
data arrives. Implement `MathematicalModel` once to associate a complete source
structure with those declarations. Ordinary startup is one call:
`model.initialize_from(inputs, &context)`.

```rust
# #[cfg(feature="cpu")] {
use staged_math::{Result, ThisObject, WriteResultTo, input,
    initialization::Initializer, scalar::Scalar,
    execution::{ExecutionContext, Initializers, MathematicalModel, UpdatePlan}};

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
        let mut total = Scalar::declare()?;
        let increment = Scalar::declare()?;
        let update = (&mut total).write_result_to(ThisObject).scalar_addition(&increment)?;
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
}

let model = Accumulation::declare()?;
// The declarations and equations can live in another module or reusable model.
let context = ExecutionContext::cpu()?;
let initial_values = InitialValues {
    total: input::native_value(2_f64),
    increment: input::native_value(0.5_f64),
};
let mut run = model.initialize_from(initial_values, &context)?;
run.execute()?;
assert_eq!(run.observe(&model.total)?.native_value::<f64>()?, 2.5);
# }
# Ok::<(), staged_math::Error>(())
```

`Inputs` is the model author's ordinary Rust structure. Its fields may contain
built-in initializer recipes, encoded sources or other application source types.
The adapter composes recipes using `Initializers::with_initializer`; recipe
construction and source association perform no numerical filling. Initializer
authors keep using `InitializerRecipe<Object>`. `InitializableObject::InitialValues`
selects the recipe's mathematical role: Scalar and ranked containers accept
their own role, while Field accepts ordinary Tensor recipes for its values.

`prepare_from` exposes joint binding diagnostics and a reusable prepared model.
Each `initialize` on that preparation creates an independent run. Initialization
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
`StatefulObjectCollection` and `UpdatePlan`; each provides `prepare_from` and
`initialize_from`. These calls retain the supplied inputs alongside requested
outputs. Labels remain optional, and meaningful mathematical labels are encouraged.

This checkpoint supports in-memory source batches. Stable input schemas and
canonical whole-batch persistence remain pending in the accepted refactor.
