# staged-math: agreed design and remaining contracts

Status: approved architectural direction with planned API sketches. The compute
foundation exists on the test branch; `staged-math` has not been implemented or
published. The sketches below specify the intended user experience. Detailed
public signatures still need the contract decisions recorded at the end.

The [design philosophy](DESIGN-PHILOSOPHY.md) governs naming and documentation.
The [target architecture](TARGET-ARCHITECTURE.md) records the wider staged family,
Workflow ownership and numerical acceptance contract.

## Internal mathematical layers

Use one math crate with focused features. Dependencies between mathematical
layers point downward; an algorithm can use only the lower layers it needs.
Every layer remains directly usable without physics or Workflow.

| Layer | Owns |
| --- | --- |
| Scalars | Integer, Real, Complex and Boolean semantics; literals; narrowly scoped arithmetic capabilities and conversions. |
| Containers | Tensors, matrices, vectors, views, shapes, indexing, elementwise operations and basic reductions. |
| Mathematical structures | Geometry, lattices, meshes, graphs and topology. |
| Algorithms | Linear algebra, differential operators, transforms, statistics, sampling, spatial and graph algorithms. |
| Formulations | Fields, equations, coupled systems and explicitly ordered or simultaneous mathematical updates. |

Representation requirements, initialization recipes, input decoding and backend
lowering support these layers. They do not form additional mathematical layers.
Scalar-only use can omit deferred execution, tensors, persistence and GPU support.
Native scalar arithmetic needs no execution graph or worker pool.

Implementation modules stay private, using narrow visibility where sharing is
necessary. A public mathematical layer exposes deliberate entry points rather
than implementation paths. Dependency checks must enforce the layer direction;
`pub(crate)` alone does not enforce it.

## Definitions and one-time representation binding

Ordinary definitions express mathematical quantities, shapes and constraints.
Users select a machine representation when required, without propagating width
parameters through every model declaration. F32 is the default real requirement;
f64 remains available. Integer/count widths are independent of real precision and
must satisfy bounds over the object's lifetime.

Changing a supported integer or floating representation uses the same public
mathematical API. Widths do not introduce separate operation families. Each
operation's backend capability report must distinguish full native scalar support
from the representations actually supported by its parallel kernels.

```text
Definitions and explicit requirements
                  |
     Prepare: resolve, validate and specialize
                  |
     Initialize: allocate, decode and fill
                  |
       Ready objects with fixed representations
```

The ordinary initialization call can encompass preparation. Math supplies domain,
shape, conversion and representation rules. Compute coordinates generic binding,
preparation, resource management and execution. All connected objects must be
compatible for their operations; they need not share one global representation.

The current compute binding machinery resolves typed policy equality. The
math-specific per-object representation resolver and relational compatibility
rules are future implementation work. Runtime binding selects supported compiled
specializations or backend kernels; it does not create new Rust types at runtime.
Type selection and mode dispatch remain outside numerical element loops.

An imported ready object retains its saved binding. Incompatible ready objects
require an explicit conversion. Consuming casts and independent converted copies
create newly bound objects; ready objects have no representation setter.

Initialization recipes compose and custom initialization remains supported.
Definitions are reusable, shared dependencies are initialized once per launch,
and independent launches share no mutable state. Encoded inputs retain source
metadata and bytes; decoding validates actual contents before ready state is
exposed. Checkpoint restoration preserves authoritative values and retained state.

## Explicit mathematical methods and result destinations

The operation API uses rigorous mathematical method names. Every operation
requires `write_result_to` with an explicit destination selection:

```rust
let resulting_values = (&input_values)
    .write_result_to(NewObject)
    .tensor_addition(&increments)?;

(&mut state_values)
    .write_result_to(ThisObject)
    .tensor_addition(&increments)?;

(&input_values)
    .write_result_to(&mut destination_values)
    .tensor_addition(&increments)?;

let quotient = (&integer_numerator)
    .write_result_to(NewObject.codomain::<Real>())
    .scalar_division(&integer_denominator)?;
```

Raw mathematical objects expose arithmetic through a single-use typed adapter.
An operation consumes the adapter, requiring another conscious destination choice
for the next operation. Ordinary ownership and borrowing are enforced while
building operations. Preparation handles compatibility checks requiring runtime
metadata; input decoding performs content-dependent validation.

Domain-changing results require an explicit codomain constraint. Representation
conversion remains separate. An in-place update preserves the object's binding;
writing into a supplied destination must satisfy its binding and shape constraints.
For a deferred definition these expressions declare future work. The exact update
attachment and lifetime signatures are a remaining contract below.

## Execution and numerical acceptance

Math owns numerical lowerings. Compute supplies CPU/mixed execution, capability
reports, resident storage and required transfers through our public facade.
Automatic native CPU paths and the existing CubeCL CPU worker pool remain the
execution foundation. No additional worker pool is introduced.

Backend coverage must be stated for each operation and representation. A direct
native scalar capability does not establish that a GPU implements that width.
CPU/mixed placement follows the compute contract and actual capability reports.
An explicitly required unsupported backend reports the incompatibility.

Core algorithms use specialized numerical loops. Qualification measures the
initialization, dispatch, conversion and observation costs users actually incur
as well as steady-state kernels. There is no per-element dynamic dtype selection.

The accepted floating-point contract is scientifically appropriate accuracy for
the operation and observable. Discrete rules, prescribed update order, RNG
identity, saved data and declared replay requirements keep their own contracts.
Immutable [stored baselines](../tests/migration/baselines/README.md) remain
references; historical implementations need not be rerun to obtain them.

## Remaining public-contract decisions

The architectural layers, default real precision, method grammar, result
destination selector and one-time binding principle are settled. The following
details still need concrete contract proposals before implementation:

| Contract | What remains to decide | Established constraints |
| --- | --- | --- |
| Deferred updates and aliasing | How a result-directed call becomes a reusable initialization or transition operation; its return type, attachment syntax and lifetimes for existing destinations and views. | Definitions are reusable; construction does not fill values; shared definitions do not acquire hidden mutable state; ordered and simultaneous updates remain distinct. |
| Numerical policies | Complete rules for mixed-domain operations, representation constraint propagation, narrowing/rounding, integer overflow and IEEE special values; reduction accumulation defaults. | Domain changes are explicit; ready objects are not silently rebound; integer widths need lifetime-safe bounds; scientific acceptance is operation-specific. Existing concrete native behavior is a separate contract. |
| Shapes, axes and broadcasting | Exact default shape compatibility, whether broadcasting is implicit, and how contraction/reduction axes and view overlap are expressed. | Matrix, Hadamard and tensor products remain distinct; shape changes and destination compatibility are validated. |
| Custom initialization and operation extensions | Math-facing trait signatures, ordinary composition functions, supported native/backend lowerings and diagnostics for host-only custom work. | Reuse compute's lifecycle; math owns numerical meaning; GPU support is capability-based; ordinary users access our API. |

Recommended directions for review are explicit ordered update declarations,
exact-shape elementwise operations with explicit broadcasting, and initialization
functions that compose existing definitions before a user needs a custom primitive.
These are recommendations, not additional approved contracts.

The per-object resolver algorithm, private module layout and kernel implementation
are engineering work within the agreed boundaries. Operation coverage and
accuracy/performance criteria must be recorded before qualification; successful
compilation alone does not establish downstream scientific support.
