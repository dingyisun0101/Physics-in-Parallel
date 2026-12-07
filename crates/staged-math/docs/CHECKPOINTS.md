# Retained checkpoint restoration

A `StateCheckpoint` contains raw encoded canonical owners and the completed
transition count. Aliases are represented by the prepared program and are not
saved as independent numerical owners. Constructing or deserializing a checkpoint
validates its header and encoded sources; numbers are filled only during restore.

The application supplies a nonempty program revision that identifies equations,
constants, update order, owner inclusion order and stochastic conventions. Change
that revision whenever these meanings change. Matching shapes alone cannot prove
that two programs are equivalent. The library validates the supplied revision,
owner count and exact axes, representation, storage and lifetime bounds before
loading values. It never casts a checkpoint to make it fit a prepared program.

```rust
# #[cfg(all(feature="cpu",feature="deferred"))] {
use staged_math::{
    ThisObject, MathematicalOperations,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    input,
    scalar::Scalar,
};
let context = ExecutionContext::cpu()?;
let mut count = Scalar::declare()?.with_representation::<u16>()?;
count.with_initializer(1_u16)?;
let mut increment = Scalar::declare()?.with_representation::<u16>()?;
increment.with_initializer(2_u16)?;
let update = (&mut count)
    .scalar_addition(&increment)
    .write_result_to(ThisObject)?;
let prepared = ObjectCollection::new()
    .include(&count)
    .with_transition(UpdatePlan::ordered((update,)))
    .prepare(&context)?;
let mut original = prepared.instantiate()?;
original.execute()?;
let saved = original.checkpoint("count-model:v1")?;
assert_eq!(saved.completed_steps(), 1);
let mut restored = prepared.instantiate_from_checkpoint(&saved, "count-model:v1")?;
restored.execute()?;
assert_eq!(restored.completed_steps(), 2);
assert_eq!(restored.observe(&count)?.native_value::<u16>()?, 5);
assert_eq!(original.observe(&count)?.native_value::<u16>()?, 3);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Restoration creates independent owners, reconstructs selected/permuted aliases
and continues the original transition count. It does not rerun initializers,
execute transitions to catch up, or mutate the original live state. A failed or
poisoned state cannot produce a checkpoint. Malformed numerical data fails during
restore and releases partial owners. The original checkpoint remains unchanged.

`STATE_CHECKPOINT_SCHEMA_VERSION` identifies this header, independently of the
numerical schemas of its `EncodedObject`s. `StateCheckpoint::from_parts` accepts
that version, the program revision, completed count and encoded owners.
`schema_version`, `program_revision`, `completed_steps` and `owner_objects` inspect
those fields without numerical decoding. Optional `serde` uses the same validated
constructor and rejects unknown fields.

All authoritative mutable numerical and stochastic state must be included in the
retained collection. Host callback interiors, external RNG objects, filesystem
paths and scientific clocks are not automatically captured. Put the necessary
counters/seeds in retained objects or retain them explicitly in the application's
checkpoint envelope. Mathematical transitions do not impose a physical timestep.
The application/Workflow owns files, atomic replacement, receipts, scientific
schema migration and checkpoint selection. No scheduler or persistence service
is added to the math crate.
