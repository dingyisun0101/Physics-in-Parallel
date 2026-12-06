# Effects, ownership and returned values

An operation's effect and its return value answer different questions. The effect
says which existing object changes. The return value supplies a new object,
description, observation, capability or useful receipt. Returning a value does
not necessarily allocate numerical storage.

## Ordinary objects materialize in place

`materialize(&mut self, context) -> Result<()>` initializes the existing
mathematical identity. It preserves the public Scalar, Vector, Matrix, Tensor,
Field, LinearMap, Basis, Factorization, WeightedDistribution, NeighborGraph or
SpatialIndex role. Structural sampled indices use the same transition.

```rust
# #[cfg(feature = "cpu")] {
use staged_math::{execution::ExecutionContext, real, scalar::Scalar};
let mut temperature = Scalar::declare()?;
temperature.with_initializer(real!(273.15))?;
let execution_context = ExecutionContext::cpu()?;
temperature.materialize(&execution_context)?;
let temperature_value = temperature.observe()?.native_value::<f32>()?;
assert_eq!(temperature_value, 273.15_f32);
# }
# Ok::<(), staged_math::Error>(())
```

The rules are:

- A mathematical identity receives one live owner and one fixed binding.
- Cloned handles and compatible role wrappers share that identity and owner.
  Their observations see the same numerical values. Conflicting alias
  requirements report an error; observation never casts them into agreement.
- Observing or executing an unmaterialized object reports an error.
- Materializing a live identity again reports an error. It neither resets values
  nor creates an undisclosed independent run.
- Initialization failure publishes no partially initialized owner. A failed batch
  releases its partial numerical storage and its reservations. Its initialization
  recipes remain configured, so a corrected external source can be retried.
- User callbacks and filesystem operations can have external effects. Numerical
  rollback does not reverse those external effects.
- Initialization sources and binding requirements cannot change after binding
  starts. Explicit conversions create separate numerical owners.
- Conflicting concurrent or reentrant access reports an execution error instead
  of exposing a second mutable owner. Synchronize access to a shared live run.

Declarations and mathematical operation descriptions form a staged program.
Construct that complete program before materializing it. In-place materialization
reserves its graph before initialization; a graph containing an already live
identity is rejected. It never silently reconstructs that identity from its old
initializer. Continue a retained program through `execute`, or explicitly
instantiate another independent run from its immutable definitions.

## Batches and retained updates affect their existing owners

Collection and update-plan `materialize` methods also return `Result<()>`.
Materialization initializes their starting values; `execute` applies a retained
transition. Constructing or dropping an update never changes numerical values.

```rust
# #[cfg(feature = "cpu")] {
use staged_math::{
    ThisObject, WriteResultTo,
    execution::{ExecutionContext, UpdatePlan},
    real, scalar::Scalar,
};
let mut population = Scalar::declare()?;
let increment = (&mut population)
    .write_result_to(ThisObject)
    .scalar_addition(real!(1))?;
let mut evolution = UpdatePlan::ordered((increment,));
population.with_initializer(real!(10))?;
let execution_context = ExecutionContext::cpu()?;
evolution.materialize(&execution_context)?;
assert_eq!(population.observe()?.native_value::<f32>()?, 10.);
evolution.execute()?;
assert_eq!(population.observe()?.native_value::<f32>()?, 11.);
# }
# Ok::<(), staged_math::Error>(())
```

Selected roots of an in-place collection or retained program observe that same
run through their original mathematical handles. Only selected/retained roots
acquire public live owners; temporary dependencies remain compiler-managed.
Batch publication becomes observable only when all selected roots are ready.
A failed retained transition preserves the existing documented poisoned-run
contract; it is not automatically retried.

## Independent factories must return new values

`instantiate` explicitly creates an independent numerical owner. A prepared plan
is reusable immutable work, not the mutable object being initialized, so its
factory must return the new owner. Root convenience factories and reusable model
definitions use the same spelling. The returned specialized owner type is
inferred; an ordinary in-place materialization does not return such a type.

```rust
# #[cfg(feature = "cpu")] {
use staged_math::{execution::ExecutionContext, real, scalar::Scalar};
let mut temperature = Scalar::declare()?;
temperature.with_initializer(real!(273.15))?;
let execution_context = ExecutionContext::cpu()?;
let prepared_temperature = temperature.prepare(&execution_context)?;
let mut first_run = prepared_temperature.instantiate()?;
let second_run = prepared_temperature.instantiate()?;
first_run.write_native_value(300_f32)?;
assert_eq!(second_run.observe()?.native_value::<f32>()?, 273.15_f32);
# }
# Ok::<(), staged_math::Error>(())
```

These factories evaluate the captured immutable initialization recipes for the
new run. They do not read or reset another run's later numerical state.
`instantiate_from_checkpoint` similarly returns a new owner restored from a
validated checkpoint. Preparing, instantiating or restoring an independent run
does not materialize or alter the reusable declaration itself.

## Return contracts across the crate

| API family | Effect | Required result |
| --- | --- | --- |
| `declare`, advanced native constructors, input/initializer constructors | Create a new identity, represented value or deferred recipe | New value |
| Object `with_initializer(&mut self, recipe)` | Attach one recipe to the existing identity now | `Result<()>` |
| `materialize(&mut self, context)` | Initialize the existing object or program once | `Result<()>` |
| `execute`, native writes, cache setters | Change an existing numerical owner | Unit/status; a meaningful change receipt is allowed |
| Consuming configuration, recipe and request builders | Produce a revised descriptor/request from the consumed value | Returned descriptor/request; keep it |
| `prepare`, `prepare_from` | Capture a fixed execution plan without filling numerical values | New prepared plan |
| `instantiate`, `instantiate_from_checkpoint` | Create independent numerical storage/run state | New owner |
| Borrowed `write_result_to(NewObject)` | Preserve operands and describe/create an independent result | New mathematical result |
| Consuming `write_result_to(NewObject)` | Transfer source ownership on success | New result; documented failures return the original source |
| Deferred `ThisObject` or supplied-destination operation | Describe a future write; construction does not mutate numbers | New update command |
| Represented-owner `ThisObject` or supplied-destination operation | Execute the explicit write to that existing owner | `Result<()>` or useful receipt |
| Domain inclusion, cast, independent copy, clone into another representation/storage | Create a separately bound result | New owner/definition; never a silent rebind |
| `view`, `view_mut`, `split_views_mut` | Establish shared/exclusive access or a metadata mapping | New borrowed capability/description, not an independent numerical copy |
| Metadata queries | Inspect an existing descriptor or fixed binding | Borrowed metadata or small copied value |
| `observe`, `checkpoint`, canonical encoding | Capture independent values/records without changing the owner | New observation/record |
| Prepared file/stream write `execute` | Write to its explicit external destination | Status/receipt; source object stays unchanged |

Consuming builders are value transformations, not discarded setter calls. Their
signatures take `self` and return a replacement descriptor/request. This includes
axis naming/selection, resource/environment builders, initializer composition,
per-handle domain/representation/storage/lifetime requirements, and operation
requests such as dense-workspace selection. They do not cast numerical values or
reconfigure a live owner. Some construct a new mathematical definition, so a
blanket conversion to `&mut self -> ()` would change existing expression identity
and invalidate earlier equations.

Ordinary construction always starts with the role's `declare(...)` method.
`with_representation::<R>()` is an optional follow-up first-binding requirement,
not a cast or an immediate-execution switch. Typed native input supplies dtype
evidence through the ordinary initializer attachment boundary. Direct native
constructors remain advanced interoperability APIs.

An in-place operation may legitimately return a receipt: categorical replacement
returns the old/new labels, and an RNG step returns its sampled value while
advancing the stream. Such results are not replacement mathematical owners.
Boolean status, byte counts and iteration counts are also meaningful results.

The [crate-wide effect audit](EFFECT-AUDIT.md) records the reviewed families and
the complete generated signature ledger. The [declaration contract](DECLARATION.md)
owns initializer identity and numerical binding rules; the numerical and
ownership guides retain the operation-specific failure guarantees.
