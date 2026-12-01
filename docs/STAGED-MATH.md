# staged-math: agreed design and remaining contracts

Status: approved architectural direction with planned API sketches. The compute
foundation and a substantial unpublished math implementation exist on the test
branch. Use the [current executable tutorial](../crates/staged-math/docs/TUTORIAL.md),
[public API index](../crates/staged-math/docs/PUBLIC-API.md) and
[coverage ledger](../crates/staged-math/docs/COVERAGE.md) for available behavior.
The sketches below specify the wider intended user experience; they are not the
current user manual. Material departures from agreed contracts require review;
routine API choices follow the design philosophy.

The [design philosophy](DESIGN-PHILOSOPHY.md) governs naming and documentation.
The [target architecture](TARGET-ARCHITECTURE.md) records the wider staged family,
Workflow ownership and numerical acceptance contract.
The [concrete API draft](STAGED-MATH-API.md) and
[phased implementation plan](STAGED-MATH-IMPLEMENTATION.md) specify the next work;
they do not claim that the whole target API is implemented or compile-checked.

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

Compute resolves generic policy equality and owns execution resources/lifecycle.
Math now resolves per-object equality components for its implemented operations,
including jointly included heterogeneous roots. All alias requirements contribute
before selection, and independent components can bind differently. General
domain-changing/conversion relations remain later coverage. Runtime binding
selects supported compiled specializations or backend kernels; it does not create
new Rust types at runtime. Type selection and mode dispatch remain outside
numerical element loops.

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
For a deferred definition these expressions declare future work under the update
contract below.

## Deferred updates and aliasing

Agreed contract: definitions remain immutable and reusable. Result-directed
operations produce explicit value definitions or update recipes. Construction
describes work; initialization and execution perform it.

| Destination | Produced description |
| --- | --- |
| `NewObject` | A definition of an independent result. |
| `ThisObject` | An update to the receiver. |
| An explicit destination object | An update to that destination. |

Rust infers these return types. Update recipes use `#[must_use]` so discarding
declared work produces a compiler warning. A retained transition explicitly
attaches an update to the initialized state. Proposed grammar:

```rust
let increment_update = (&mut state_values)
    .write_result_to(ThisObject)
    .tensor_addition(&increments)?;

let computation_definition =
    initial_state.with_transition(increment_update);

let mut computation_state =
    computation_definition.initialize(&execution_context)?;

computation_state.execute()?;
```

Initialization resolves requirements for both the initial values and retained
updates before creating independent state. Repeated execution uses those fixed
bindings. Composite updates explicitly choose their relationship:

```rust
UpdatePlan::ordered([position_update, velocity_update])

UpdatePlan::simultaneous([position_update, velocity_update])
```

In an ordered plan, later updates read the results of earlier updates. In a
simultaneous plan, all updates read the group's beginning state and their results
define the next state together. Conflicting writes are rejected. Simultaneous
semantics specify which state is read; failure recovery follows the existing
compute contract, which does not promise rollback of arbitrary failed kernels.

Rust enforces ordinary borrowing during construction. Preparation checks object
identity and view overlap where references alone cannot establish independence.
An in-place implementation preserves the destination object and its binding,
declaring any temporary storage it needs. Unsafe overlap is rejected unless the
selected implementation explicitly supports it. Independent initialization creates
independent mutable state, even when launches reuse the same definition.

These rules are approved; the examples remain planned math signatures requiring
implementation and compile-time/lifetime verification.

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

## Numerical policies: integer overflow

Agreed contract for the new mathematical API: integer arithmetic preserves exact
integer meaning within its selected representation, and overflow reports an error
by default. A ready object retains its binding after an overflow; execution never
silently widens it. Failed retained updates follow compute's existing failed-state
contract rather than promising rollback.

Preparation chooses the smallest supported integer representation justified by
lifetime bounds. Initial observed values alone do not establish those bounds.
Built-in algorithms supply bounds for stored values and intermediate calculations;
for example, a conserved total population bounds each category count. Arithmetic
intermediates must also be safe in their selected representations.

Checks can be removed where initialization validation and the operation's bounds
establish safety. A caller's bound declaration alone does not prove that arbitrary
updates preserve it. Proven-safe operations lower to specialized native kernels
without overflow checks. Arithmetic whose safety remains unproven uses checked
kernels and reports overflow as an execution error.

Modular arithmetic and saturation require distinctly named operations with their
own documented semantics. They are explicit choices rather than default overflow
behavior. Existing concrete PiP primitive arithmetic retains its separate contract.

Necessary runtime checks can cost time. Core algorithms must establish their
bounds and qualify check-free paths against PiP. Remaining checked paths require
measurement; they are not covered by an unsupported claim of zero checking cost.

## Numerical policies: mixed representations

Agreed contract: resolve compatible requirements automatically before binding.
Converting incompatible objects that already have representations requires an
explicit conversion request.

| Situation | Required behavior |
| --- | --- |
| Both definitions are unbound | Resolve their operation constraints together, then bind each object once. |
| An unbound Real definition meets a hard f64 requirement | Bind it to f64 if its other hard requirements permit it. The f32 default is a preference. |
| Explicit requirements conflict | Identify the incompatible objects and requirements before initialization. |
| Ready f32 and f64 arrays participate in ordinary addition | Require an explicit representation conversion. |
| An operation writes into an existing destination | Respect its fixed representation and reject incompatible arithmetic. |

Compatibility is operation-specific. Integer indices, Boolean masks and real
values can coexist without sharing one storage type. Separate subcomputations can
retain different precision requirements, with explicit conversions where their
arithmetic connects. Proposed conversion grammar:

```rust
let double_precision_copy =
    single_precision_values.try_clone_as::<f64>()?;

let combined_values = (&double_precision_copy)
    .write_result_to(NewObject)
    .tensor_addition(&double_precision_values)?;
```

The source remains f32; the independent copy binds to f64. Widening preserves the
values already rounded during the original computation. Ordinary definitions
resolve together, so explicit casts mainly arise when combining independently
initialized objects or imported data.

## Explicit conversion rules and diagnostics

User requirement: numerical casts must never be silent. The following rules apply
to the planned math API, initialization and input decoding as well as arithmetic:

| Situation | Rule users can follow |
| --- | --- |
| First binding of an unbound mathematical definition | Resolve its declared requirements and report the selected representation. Floating-point rounding follows the agreed conversion policy below. |
| A ready object needs another representation | Request a consuming cast or independent converted copy explicitly. |
| Encoded input has a different source representation | Request conversion explicitly through the input or initialization policy. Deferring decoding does not erase the source dtype. |
| An explicit conversion may round or discard numerical information | Follow the agreed precision and rounding policy below; accepting an explicit cast does not authorize unrelated conversions. |
| Data moves between CPU and GPU | Preserve its bound numerical representation. A transfer is not permission to cast to a more convenient backend dtype. |

Agreed diagnostic policy: every attempted implicit conversion is an error,
including lossless widening. Statically known incompatibilities are compile-time
errors; dynamic metadata incompatibilities fail preparation or input validation.
Content-dependent conversion failures are reported when decoding or executing the
explicit conversion, before its result is exposed as successful state.

A successfully requested explicit conversion needs no additional warning merely
for performing that conversion. Its documented numerical policy still applies,
and invalid conversions return errors. First binding of an unbound mathematical
definition is distinct from casting. Known source dtypes, including encoded f64
arrays, require explicit conversion when a different target is requested.

For example, a diagnostic should identify the operation, conflicting operand
representations and corrective action:

```text
tensor_addition requires compatible real representations.
Left operand: f32. Right operand: f64.
Request an explicit representation conversion, or bind the definitions
compatibly before initialization.
```

Warnings alone would allow a program to continue without an explicit conversion
choice. The agreed error policy makes that choice enforceable. Conversion
checks belong at the earliest applicable lifecycle stage; value-dependent checks
retain their real execution cost.

## Numerical policies: explicit conversions and rounding

Agreed conversion rules for finite integer and real values:

| Conversion | Default behavior |
| --- | --- |
| Integer to integer | Preserve the value exactly, or return an error if it does not fit. |
| Real to real | Preserve exactly when possible; otherwise round to nearest, with ties to even. |
| Integer to real | Preserve exactly when possible; otherwise use the same documented floating-point rounding rule. |
| Real to integer | Require an integral value that fits. Fractional values return an error. |

Conversion overflow returns an error. A finite value does not become infinity as
a side effect of conversion. Underflow follows the rounding rule, including a
subnormal result or zero where required. Other rounding choices are explicit:
floor, ceiling, truncation toward zero or nearest-integer rounding. An optional
exact-value requirement rejects any conversion that changes the numerical value.
Retained domain and lifetime-bound constraints must also remain valid.

The explicit conversion request authorizes its documented rounding behavior;
successful conversions need no additional warning. First-time representation
binding uses the same documented floating-point rounding rule. Known source
dtypes still require an explicit conversion request when the target differs.

These rules apply to conversion boundaries. They do not require bitwise equality
between arbitrary algorithms or backends, or prescribe one floating reduction
tree. Scientific acceptance remains operation-specific. Non-finite inputs and
mixed-domain operations follow their respective policies below.

The new math API deliberately tightens the older
[PiP cast contract](REPRESENTATIONS.md#explicit-casts), which truncates fractional
float-to-integer conversions. The new API requires users to choose truncation or
another rounding operation explicitly. This is a planned contract change, not a
change to existing numerical implementations or frozen evidence.

## Numerical policies: NaN and infinity

Agreed default: Real quantities and both components of Complex quantities contain
finite values. Exceptional floating-point values require an explicit policy.

| Situation | Default behavior |
| --- | --- |
| Input contains NaN or infinity | Validation error. |
| An operation leaves its mathematical domain, such as a negative real square root | Domain error. |
| Finite arithmetic overflows to infinity | Numerical overflow error. |
| Subnormal values or signed zero | Valid; preserve their floating-point behavior. |
| A conversion requests an integer from NaN or infinity | Conversion error. |

A negative real square root can produce a complex result when the user explicitly
selects the Complex codomain and the operation supports it. The domain never
changes silently to accommodate an input.

Calculations intentionally using NaN or infinity select an explicit IEEE 754
propagation policy before preparation. Each operation documents the behavior it
supports under that policy. This choice does not authorize implicit casts or
relax integer-conversion rules. Finite conversion overflow still errors under the
separately agreed conversion contract.

Validation happens at the earliest applicable stage. Where bounds establish
safety, preparation can eliminate checks. Otherwise checks are incorporated into
numerical kernels and their actual cost enters performance qualification. A failed
retained update follows the existing failed-instance contract. Backend lowering
and compiler settings must honor the selected numerical policy.

These are planned math contracts. This documentation change does not alter
existing PiP kernels, compute behavior or frozen numerical evidence.

## Numerical policies: reductions and accumulation

Agreed contract for arithmetic reductions: use the input representation for the
accumulator and result by default. Wider accumulation requires an explicit request.

| Input | Default accumulator and result |
| --- | --- |
| f32 | f32. |
| f64 | f64. |
| Complex with f32 components | Complex with f32 components. |
| Integer | The same integer representation, with the agreed overflow checks. |

Proposed grammar for summing f32 real values with f64 accumulation:

```rust
let total_value = (&sample_values)
    .write_result_to(NewObject.accumulate_as::<f64>())
    .summation()?;
```

The request explicitly authorizes conversion into the f64 accumulator. It leaves
the source object's representation unchanged and produces an f64 result without
implicitly narrowing afterwards. A lowering can convert values while loading
them into the accumulator; a complete converted input array is not required by
the public contract. Existing destinations retain their binding and need an
explicit conversion if it differs from the reduction result.

The accumulation policy binds during preparation and applies to repeated
execution. Integer bounds must cover intermediate partial sums as well as the
final result. Wider integer accumulation requires the same explicit choice;
overflow never silently widens an accumulator.

For inner products, multiplication precision and accumulation precision are
separate. Wider accumulation alone does not change the precision of multiplication.
Any representation changes required by a higher-precision product also need
explicit permission.

Parallel reduction trees can differ across backends under the operation's
scientific accuracy contract. Stricter reproducibility requirements specify their
ordering guarantees. Preparation rejects an implementation that cannot satisfy
them. No cross-backend bitwise guarantee follows from selecting one accumulator
representation.

These are approved semantics with planned math signatures. Numerical lowerings
and qualification are future work.

## Numerical policies: operations across mathematical domains

Agreed contract: explicitly select the codomain whenever mathematical domains
are combined or changed. Required domain selection is an error when omitted,
statically where possible and otherwise during preparation.

| Operation | Rule |
| --- | --- |
| Integer plus Integer | Integer result. |
| Integer plus Real | Explicit Real codomain. |
| Real plus Complex | Explicit Complex codomain. |
| Mathematical division of integers | Explicit Real codomain; integer division uses a separately named operation. |
| Complex-to-Real conversion | Require a zero imaginary component; otherwise request an explicit mathematical projection such as `real_part`. |
| Boolean values in arithmetic | Require an explicit conversion or named counting operation. |

Proposed grammar:

```rust
let adjusted_value = (&integer_count)
    .write_result_to(NewObject.codomain::<Real>())
    .scalar_addition(&real_adjustment)?;
```

The Real codomain explicitly authorizes the Integer-to-Real mathematical embedding
needed by this operation, under the agreed conversion rules. The source integer
object retains its domain and representation. This permission does not authorize
unrelated f32/f64 conversions between already-bound objects, discard an imaginary
component or relax domain constraints and overflow rules.

Domains remain independent of current values. A Real containing `3.0` remains
Real; a Complex value with zero imaginary component remains Complex. Explicit
conversion is required to change either. Operation signatures determine valid
input domains and the required codomain before numerical execution.

These are approved semantics with planned math signatures, not changes to
existing PiP implementations or stored numerical evidence.

## Shapes: compatibility and explicit broadcasting

Agreed contract: elementwise operations require exact shapes. Broadcasting is an
explicitly requested operation rather than an implicit compatibility rule.

| Operation | Shape rule |
| --- | --- |
| `tensor_addition` | Same rank and dimension lengths. |
| `hadamard_product` | Same rank and dimension lengths. |
| `matrix_product` | Left column count equals right row count. |
| `scalar_multiplication` | A scalar acts on the tensor directly. |
| Writing into an existing destination | Destination matches the result shape; no automatic resizing. |

There is no implicit broadcasting, reshaping, singleton-axis removal or axis
permutation. Adding component offsets to samples declares a broadcast explicitly:

```text
component_offsets: [components]
sample_values:     [samples, components]

Map the source component axis to the destination component axis.
Repeat along the destination sample axis.
```

The resulting operands have matching shapes for `tensor_addition`. Broadcasting
uses a named operation through the same `write_result_to` grammar. A lowering can
fuse it into a consumer without allocating an expanded array. Materializing an
independent result still follows the ordinary allocation and ownership contract.

Scalar multiplication remains directly available because its mathematical
signature defines the scalar's role. Adding a scalar to every tensor entry
requires an explicit broadcast.

Known incompatibilities are rejected during preparation. Data-dependent shapes
are validated before the affected operation executes. Broadcasting does not
authorize numerical casts or overlapping writes; destination access still follows
the agreed aliasing contract. Axis selection follows the mathematical conventions
below. View selection and access follow the contract direction recorded below.

These are approved semantics with planned math signatures. Existing PiP
implementations and frozen evidence are unchanged.

## Axes: explicit selection and mathematical order

Agreed contract: axes describe ordered mathematical index slots, independently
of memory strides, CPU traversal order or GPU thread coordinates. Public element
indexing must express mathematical and physical conventions rather than storage
addresses. Matrix indices are ordered as row, then column. A backend layout must
not reverse a declared spatial order or reinterpret a matrix's indices.

| Operation | Axis rule |
| --- | --- |
| `summation` | Reduce all axes to a scalar. |
| `summation_over_axes` | Explicitly select axes to remove; retain remaining axes in their original order. |
| `tensor_contraction` | Explicitly pair left and right axes; retain uncontracted left axes followed by uncontracted right axes. |
| `tensor_product` | Retain all left axes followed by all right axes. |
| `hermitian_transpose` | For a matrix, conjugate entries and interchange row and column axes. |

Keeping reduced dimensions as singleton axes requires an explicit option.
Unselected singleton axes remain. Other rearrangements require an explicit
permutation. Axis names must resolve uniquely within each operand and never
authorize automatic alignment or reordering. Unknown or ambiguous selections,
duplicate selections and incompatible contracted dimensions are errors.

Axis selection and mappings are resolved during preparation when metadata is
available, before numerical element loops. Storage order remains a backend
implementation choice within the numerical and ownership contracts. Conjugation,
permutation and contraction do not silently insert a metric, change a basis or
raise or lower tensor indices.

### Logical index sets

Agreed contract: the public indexing conventions are mathematical and physical.
These are approved semantics for the planned math API, not implemented signatures:

- Prefer descriptive axis names. When selecting an axis by its ordinal position,
  count mathematical index slots from one.
- Default element index sets are the integers from one through the dimension
  length, inclusive. Declare another index set when the mathematical object needs
  it, for example spacetime components zero through three or lattice sites minus
  a radius through plus that radius. Index bounds are independent of storage
  offsets and numerical value representation.
- A three-component vector has one component axis; `x`, `y` and `z` can identify
  its components. A scalar field sampled on a three-dimensional grid has three
  spatial sampling axes. A vector field has those sampling axes plus its component
  axis. Coordinate names must not confuse component labels with sampling axes.
- Physical coordinates, such as a distance along a grid, are not element indices.
  A declared geometry maps sites to coordinates; sampling between sites requires
  a specified interpolation operation. Physics owns physical units and laws.
- Index-set compatibility must be checked separately from dimension length.
  Equal lengths do not by themselves authorize relabelling, basis changes or
  coordinate alignment. Such transformations must be explicit. The compatibility
  contract below governs matching; constructor signatures remain planned.
- Resolve names, index origins and mappings before core numerical loops. Lower
  supported regular index sets to specialized offset/stride calculations rather
  than repeated dynamic lookups. Validate external indices at the access boundary;
  do not promise that arbitrary user-supplied index maps are free.

For example, an ordinary matrix entry is mathematically `A(1, 2)`, while a
spacetime tensor can declare `T(0, 3)`. Neither expression exposes a flat buffer
offset. Import/export adapters must distinguish logical index metadata from the
source file or host array's layout. Existing published PiP zero-based accessors
retain their documented behavior; these conventions concern the new math design.

## Logical index compatibility

Agreed contract: logical indices, their declared ordering and any declared
mathematical spaces determine compatibility. Equal dimension lengths alone do
not establish it. Physical memory layout does not determine logical compatibility.

| Operation | Required compatibility |
| --- | --- |
| Tensor addition or Hadamard product | Corresponding axes have identical logical index sets and declared ordering, with compatible declared spaces and bases. |
| Matrix product | Left column indices match right row indices, including any declared spaces and bases required by composition. |
| Tensor contraction | Explicitly paired axes have compatible index sets; declared spaces and bases must support the pairing. |
| Writing into an existing destination | Destination matches the result's logical indices and axis order, alongside domain and representation requirements. |
| Tensor product | No matching between operands is required; retain left axes followed by right axes. |

Index sets one through three and zero through two have equal lengths but do not
match; explicit reindexing is required. Component order `(x, y, z)` does not match
`(z, y, x)` without explicit permutation. Different physical sampling grids need
an explicit coordinate transformation or resampling operation rather than an
implicit elementwise alignment.

Axis names select slots and never trigger automatic alignment. Matching names
alone cannot establish mathematical space or basis compatibility. Physically
typed contractions must respect dual spaces; inserting a metric is explicit.
Plain arrays may omit space and basis annotations. They still obey logical
index-set matching without claiming physical tensor compatibility.

The owning mathematical structure validates geometry and space/basis information;
container compatibility must not introduce a dependency on physics or on a higher
mathematical layer. Detailed metadata interfaces must preserve that boundary.
Preparation resolves available compatibility checks and mappings before numerical
loops. Unknown data-dependent metadata is checked before affected execution under
the existing validation contract. Different physical storage layouts remain
compatible when they represent the same logical indices.

## Views, copies and storage

Agreed direction: creating a view explicitly borrows selected elements without
copying their numerical storage. A read-only view allows reads; a mutable view
requires exclusive access to its selected region. An independent copy preserves
values, logical indices, domain and representation, with independent subsequent
mutation. Selection preserves logical indices; reindexing, removing an axis and
permuting axes are explicit. A view inherits its source's binding and cannot cast
or rebind values. Mathematical value operations keep `write_result_to`; view
creation declares access and does not require a result destination.

Packing, temporary storage and backend transfers can be automatic when permitted.
Preparation accounts for their resource requirements. They must preserve logical
indices, representation and aliasing semantics.

### Detailed view and copy semantics

Agreed contract: the following details govern views and copies in the planned
math API. Public signatures still require implementation and lifetime verification.

**Identity and selection.** A view consists of a source object identity and an
index mapping. It has no independent numerical state. At a logical read, its
value is the corresponding source value, under the existing ordered/simultaneous
update rules. It is not a frozen snapshot. View construction can allocate small
metadata, but does not allocate or fill an element buffer, execute a numerical
operation or initiate a device transfer.

Range selection preserves the selected labels and the relative order of retained
axes. A strided selection preserves its actual selected index set rather than
replacing it with consecutive labels. A one-element range retains its axis;
explicitly fixing an index removes that argument. Fixing all indices yields a
borrowed scalar element. Reindexing or permuting a view requires an explicit
request and changes only the declared mapping, not the source's metadata.
Selections must belong to the source's index sets; invalid indices error rather
than clipping or wrapping. Explicit empty selections contain no elements. These
rules do not imply support for arbitrary gather/index-array views; supported
selector and lowering coverage must be stated separately.

```text
source: rows {1, 2, 3, 4}, columns {1, 2, 3, 4, 5}
view:   rows {2, 3},       columns {3, 4, 5}

view(2, 4) aliases source(2, 4).
The view is not automatically relabelled to rows {1, 2}, columns {1, 2, 3}.
```

**Access and lifetime.** Ready views cannot outlive their owner's initialized
state. Read-only access can coexist with other reads. Mutable access is exclusive
over its region for the access interval; it excludes overlapping reads and writes
through other aliases. The parent cannot be replaced, resized or otherwise
invalidated while borrowed. Constructing multiple mutable views requires a
checked splitting operation proving their regions disjoint; uncertain overlap
does not count as proof. A writable mapping must also be injective: distinct view
entries cannot refer to the same source element. Repeated-index or broadcast
mappings therefore cannot supply ordinary mutable views.

Successful writes through a mutable view update the corresponding source
elements, leaving unselected elements unchanged. A single operation may read and
write its own destination only under the agreed in-place/overlap contract.
Backend packing must not silently introduce snapshot semantics for such an
operation or make conflicting simultaneous writes legal.

**Deferred definitions.** A view definition retains a reference to the source
definition and its selection; it has no ready numerical borrow or host pointer.
Within one initialization it resolves to the same source instance. Separate
initializations resolve to independent mutable state. Graph accesses declare
read/write regions, and preparation verifies their ordering and overlap. Rust
borrowing applies to actual ready access; graph planning must not mistake cloning
an immutable definition handle for proof of independent storage. A logical view
on GPU storage does not by itself expose a Rust reference to host memory.

**Independent copies.** An explicit copy reads at its scheduled logical execution
point, not when its recipe is constructed. A copy used in initialization captures
the values at that initialization step; a copy scheduled in a retained transition
captures that transition's read state. The resulting object has independent
mutation and lifetime. Copying preserves element bit patterns and logical index
metadata without rounding or representation selection. It does not redraw an
initializer or generate another random stream. Cloning a definition handle merely
reuses its node and does not request this independent value copy.

Independent value semantics do not require immediate physical duplication if an
optimization preserves lifetime and mutation independence. A later source write
must not change a copied result, and vice versa. Internal storage reuse or sharing
must satisfy this rule without changing user-visible access or failure semantics.
Any deferred duplication must remain included in resource admission.

**Lowering and failure.** Preparation resolves view mappings and selects supported
strided or packed implementations. Required packing, writeback, scratch and
synchronization are part of the plan and its resource admission. Packed writes
become coherent with the owner before dependent reads or observations. A view
cannot acquire a different numerical representation or independent logical
placement that bypasses source coherence. Unsupported required layouts or budgets
error at preparation when knowable; automatic handling cannot override an
explicit caller constraint. Regular view mappings lower to specialized addressing
without per-element name lookup. No zero-cost claim is made for arbitrary index
maps, packing or transfers.

Runtime failures follow compute's failed-state contract; views and packing do not
promise rollback of partially executed numerical updates. The API must not expose
an invalidated or incoherent view as successfully ready state.

## Initialization composition and extension direction

The following implementation rules follow from the agreed deferred lifecycle,
intention-revealing interfaces, capability checks and independent-layer design.
They do not introduce a second execution or initialization protocol.

- Ordinary custom initialization is a function composing existing mathematical
  definitions. Returning a definition describes work; it must not fill an array
  or select an intermediate machine representation merely to compose recipes.
- The object's `initialize` method remains the ordinary terminal convenience for
  preparation and creating ready state. Reusable recipes and the initialized
  object have distinct responsibilities; composition does not require every user
  function to implement a new trait.
- Built-in initializers and numerical operations compose through the same
  dependency graph; operations retain their result-destination rules. Reusing a
  definition preserves its identity; it does not request another random draw.
  Random recipes retain explicit method, seed and stream identity.
- A genuinely new primitive uses the existing compute operation lifecycle behind
  a math-facing extension interface. Reuse that contract; do not add a duplicate
  `Initializer` lifecycle trait without a demonstrated missing capability.
  Numerical meaning, representations and supported lowerings remain math-owned.
- Arbitrary Rust callbacks are CPU implementations unless a supported device
  lowering is supplied. Capability reports must state that limitation, and a
  required unsupported target errors. Composing supported definitions preserves
  their capability constraints rather than pretending to compile arbitrary Rust
  functions for the GPU. Ordinary users continue to use our public API.
- Scalar-only arithmetic remains directly usable without deferred execution,
  tensor storage, serialization or a worker pool. Optional extension machinery
  must not become an unconditional dependency of the scalar layer.

Exact public signatures and initial built-in coverage belong to implementation
specification and compile checks. Reconsideration is needed only if those checks
expose a material conflict with the agreed semantics or performance requirements.

## Remaining implementation specification

The architectural layers, default real precision, method grammar, result
destination selector, deferred-update model, integer overflow policy,
mixed-representation compatibility, errors for implicit casts, finite-value
conversion and rounding, NaN/infinity handling, reduction accumulation policy,
mixed-domain rules, shape compatibility, explicit broadcasting, explicit axis
selection and result ordering, mathematical/physical logical index sets and
default index origins, logical index compatibility, detailed view/copy semantics,
and one-time binding are settled.

Routine API choices that follow these contracts and the design philosophy are
engineering decisions, not additional approval rounds. Complete the following
specification and verification work; bring back actual mathematical, scientific,
ownership, architectural or performance tradeoffs if they require a material
change to the agreed direction.

| Area | Remaining specification or verification | Established constraints |
| --- | --- | --- |
| Mathematical construction and access | Write public signatures and compile-check representative standalone scalar, tensor and structured-object use. | Logical compatibility follows the approved rules; default indices start at one; declared alternatives are supported; physical coordinates and storage offsets remain distinct. |
| View selectors and layout coverage | Public selector/access signatures, checked splitting interfaces and supported layout lowerings. | Detailed view/copy semantics above are approved; views explicitly borrow without copying values; copies have independent mutation; logical indices and binding are preserved; unsafe overlapping writes are rejected; backend transfers preserve numerical representation. |
| Custom initialization and operation extensions | Specify the math-facing facade, supported lowerings and diagnostics for host-only custom work. | Functions compose existing definitions; reuse compute's operation lifecycle for primitives; math owns numerical meaning; GPU support is capability-based; ordinary users access our API. |
| Qualification scope | Record phase coverage, precision/accuracy requirements, baseline comparisons and representative end-to-end performance cases before qualification. | Frozen evidence is retained; successful compilation alone does not establish scientific support or performance parity; existing test-stage approval gates remain applicable. |

The per-object resolver algorithm, private module layout and kernel implementation
are engineering work within the agreed boundaries. Operation coverage and
accuracy/performance criteria must be recorded before qualification; successful
compilation alone does not establish downstream scientific support.
