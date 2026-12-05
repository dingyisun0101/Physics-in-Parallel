# staged-math: concrete public API draft

Status: historical API draft. Later domain inference and the approved
[uniform declaration contract](../crates/staged-math/docs/DECLARATION.md)
supersede its domain-parameterized handles and construction/lifecycle spellings.
It preserves the original design discussion; current usage belongs in the
[current executable tutorial](../crates/staged-math/docs/TUTORIAL.md) and
[public API index](../crates/staged-math/docs/PUBLIC-API.md) for available APIs. The
[implemented subset](../crates/staged-math/README.md) has its own coverage and
compiler/consumer checks; the entire draft is not an available or compile-checked
API. The [agreed contracts](STAGED-MATH.md) govern this draft. The
[implementation plan](STAGED-MATH-IMPLEMENTATION.md) starts by proving these
signatures, lifetimes and feature boundaries before implementing numerical
coverage. Routine signature adjustments preserve the contracts; a material
semantic or performance conflict needs review.

## Public entry points and ownership

| Entry point | Public responsibility |
| --- | --- |
| `domain` | `Integer`, `Real`, `Complex`, `Boolean` and their mathematical relationships. |
| `scalar` | Native `ScalarValue<Representation>`, scalar capability traits and, with deferred support, `Scalar<Domain>` definitions. |
| `tensor` | `Tensor<Domain>`, `Matrix<Domain>`, `Vector<Domain>`, axes, index sets, selections and views. |
| `structure` | Mathematical spaces, bases, coordinate maps, lattices, meshes and graphs. |
| `algorithm` | Linear algebra, transforms, statistics, sampling and spatial/graph algorithms. |
| `formulation` | Fields, equations and explicitly ordered or simultaneous update definitions. |
| `initialization` | Built-in numerical recipes and their composition. |
| `input` | Typed numerical inputs, encoded numerical sources and optional persistence adapters. |
| `execution` | Our compute lifecycle types and math binding/diagnostic facades. No CubeCL types are required in ordinary programs. |
| `extension` | Narrow math-owned primitive metadata, capability and lowering interfaces, reusing compute's operation lifecycle. |

Destination markers and `write_result_to` are shared across the mathematical
entry points. Importing the scalar API must not pull in tensors or an execution
runtime. Internal implementation modules remain private. A dependency check must
enforce the five-layer direction; `pub(crate)` is only a visibility ceiling.

`Scalar<D>` and the container types describe values and work, not filled buffers.
Users normally name mathematical domains, not machine widths. `ScalarValue<R>`
is the direct native route when execution is immediate and a representation is
already known. It uses the same operation names and destination grammar without
an execution graph, allocation or worker pool. Native value validation and
arithmetic checks still follow the numerical policy; they are not declared free.

For example, direct native scalar use selects representation because execution
starts immediately:

```rust
let initial_temperature = ScalarValue::try_from_native(293.15_f32)?;
let temperature_change = ScalarValue::try_from_native(0.5_f32)?;
let updated_temperature = (&initial_temperature)
    .write_result_to(NewObject)
    .scalar_addition(&temperature_change)?;
```

The same operation grammar on scalar definitions constructs deferred work. The
type's lifecycle role makes this distinction explicit; there is no mutable
immediate/deferred mode flag on a mathematical object.

An initialized container is a `TensorState<D>` or its matrix/vector counterpart.
Its representation is fixed. A public state handle need not expose that width as
a Rust type parameter. Preparation selects a compiled specialization; a
representation tag must not be examined inside an element loop. Native scalar
values and kernel authors can use statically typed representations directly.

## Literal definitions and already typed inputs

The `integer!` and `real!` macros accept numerical literal tokens, not arbitrary
Rust expressions. They retain exact integer or decimal descriptors until binding.
For example, `real!(0.125)` does not first evaluate an f64. This does not promise
arbitrary exact real arithmetic: numerical operations use the bound policy.

`Scalar::from_initializer(input::native_value(value))` and `input::native_values(values)` retain the actual
source type and already-rounded values. Feeding an f64 buffer to an f32 object
requires explicit conversion. The initializer or input wrapper cannot erase that
requirement. Native scalar construction uses
`ScalarValue::try_from_native(value)` to validate its already selected
representation, without casting.

Lengths and logical index bounds are metadata, not floating-point input values.
Taking a Rust `usize` dimension does not bind the array's numerical representation.

## Axes, definitions and initialization

The following constructor names distinguish length, integer indices and labels:

```rust
let sample_axis = Axis::with_length("sample", sample_count)?;
let site_axis = Axis::with_integer_indices("site", -radius..=radius)?;
let component_axis = Axis::with_labels("component", ["x", "y", "z"])?;
```

`with_length` gives the default index set one through length. Integer ranges are
inclusive. Axis names resolve locally and uniquely; they do not establish space
or basis equivalence. Component labels remain elements of one axis. Empty index
sets and invalid ranges must be distinguished explicitly in the constructor
contract; no range constructor silently clips to another object's domain.

Container constructors return definitions and validate known metadata:

```rust
let sample_values = Tensor::<Real>::from_initializer(
    [sample_axis.clone(), component_axis.clone()],
    initializers::constant(real!(0.25)),
)?;

let component_offsets = Tensor::<Real>::from_initializer(
    [component_axis.clone()],
    initializers::constant(real!(0.5)),
)?;
```

`Matrix::from_initializer(row_axis, column_axis, recipe)` requires two axes.
`Vector::from_initializer(component_axis, recipe)` requires one. Tensor order
and algebraic matrix rank remain distinct concepts. Matrix and vector wrappers
preserve their invariants and share the container implementation rather than
copying data through adapters.

The implemented wrappers use `tensor_addition` for compatible entrywise addition
and preserve Vector/Matrix result types. `summation` returns Scalar. Each has
its own prepared, ready-state and observation type. `as_tensor()` borrows the
general interface; `into_tensor()` moves the same owner without copying its
payload. `from_tensor(&definition)` checks order and shares definition identity.
General selections can remove axes and therefore return the tensor view interface.
No mutable tensor escape can replace a ranked object's shape.

The initial recipe family comprises `zeros`, `ones`, `constant`, identity-matrix
initialization, typed/encoded input, declared coordinate values and explicit
random distributions. Distribution parameters are mathematical definitions;
random sources carry method, seed and stream identity. Coverage is staged in the
implementation plan, not promised by the existence of this list.

An ordinary initializer function returns a definition composed from existing
operations. It need not implement a trait:

```rust
fn shifted_values(
    sample_values: &Tensor<Real>,
    matching_offsets: &Tensor<Real>,
) -> Result<Tensor<Real>> {
    sample_values
        .write_result_to(NewObject)
        .tensor_addition(matching_offsets)
}
```

This function constructs a recipe. It does not loop over elements, bind a width
or launch work. New numerical primitives use the extension contract. A host
callback is not automatically a GPU implementation or a portable serialized
definition.

## Operations, explicit mapping and result destinations

Every numerical operation consumes one destination adapter. Definitions return
new definitions or must-use update recipes; construction does not execute them.

```rust
let repeated_offsets = (&component_offsets)
    .write_result_to(NewObject)
    .broadcast_to(
        [sample_axis, component_axis],
        AxisMapping::new()
            .pair("component", "component")
            .repeat("sample"),
    )?;

let shifted_sample_values = (&sample_values)
    .write_result_to(NewObject)
    .tensor_addition(&repeated_offsets)?;
```

`pair` identifies source and destination slots; `repeat` identifies an explicit
new repeated slot. Preparation validates the whole mapping. There is no implicit
positional broadcasting or numerical cast. A fused consumer can avoid allocating
the repeated array while preserving its declared value semantics.

| Planned method | Mathematical result |
| --- | --- |
| `scalar_addition`, `scalar_subtraction`, `scalar_multiplication`, `scalar_division` | Scalar arithmetic, with explicit codomain changes. Scalar multiplication also supplies the scalar action on a container. |
| `tensor_addition`, `tensor_subtraction`, `hadamard_product` | Entrywise operations on compatible logical indices. |
| `matrix_product` | Matrix composition with compatible inner indices/spaces. |
| `tensor_product` | All left axes followed by all right axes. |
| `tensor_contraction` | Explicit axis pairs; remaining left axes then remaining right axes. |
| `summation`, `summation_over_axes` | Full or explicitly selected reduction. |
| `hermitian_transpose` | Matrix conjugate transpose. |
| `broadcast_to`, `permute_axes`, `reindex` | Explicit repetition or index transformation with a declared mapping. |

Scalar/tensor method families do not obtain different meanings at different
machine widths. Integral division, rounding, modular arithmetic and saturation
use their separately named mathematical operations, not a representation-driven
change to these signatures.

Existing policies compose with the destination:

```rust
let total_value = (&sample_values)
    .write_result_to(NewObject.accumulate_as::<f64>())
    .summation()?;

let quotient = (&integer_numerator)
    .write_result_to(NewObject.codomain::<Real>())
    .scalar_division(&integer_denominator)?;
```

`ThisObject` and a borrowed explicit destination produce update recipes. Attach
them to `UpdatePlan::ordered` or `UpdatePlan::simultaneous` and then to the root
definition's retained transition. A dropped update must not silently become an
executed update. Existing destination indices, shape, domain and representation
must match; no resizing or implicit casts occur.

## Views and direct access

`view(selection)` declares shared access. `view_mut(selection)` declares mutable
access. Neither copies elements or uses `write_result_to`. Definition views retain
source identity and mapping; ready views carry a borrow of initialized state.

Selectors use `select_range(axis, inclusive_range)` to retain an axis,
`select_strided_range(axis, inclusive_range, nonzero_step)` for regular strides,
`fix_index(axis, index)` to remove that argument explicitly, and `permute_axes`
or `reindex` to request those transformations. Unmentioned axes are retained.
Selection composition validates each step against the preceding logical domain.

`split_views_mut(selections)` is the single checked route for simultaneous
mutable regions. It proves disjointness and injective mappings before exposing
the views. Uncertain overlap errors. Basic ranges, regular strides, fixed indices
and permutations are initial coverage; indirect gather views are not implied.

`element(indices)` uses logical indices in declared order. A ready GPU view does
not yield a host reference through this spelling. Host value access uses an
explicit observation; host mutable access, if provided, requires a synchronized
write guard with exclusive access and tracked writeback. No unchecked host-slice
shortcut may bypass backend coherence.

All ready-state APIs accepting operands must preserve their fixed binding and
encode the required borrow or ownership. Phase 0 proves the Rust lifetime
encoding for ready operands and owned deferred update recipes; it must not
assume compute's `'static` callback can retain an ordinary borrowed view.

## Binding, preparation and ready state

`execution::ObjectCollection::new().include(&definition)` constructs a joint set
of retained outputs. It accepts scalar and enabled container definitions; the
collection itself does not require the tensor feature. `prepare(&context)`
collects every alias constraint before solving disconnected equality components.
Independent objects can select different representations. Connected typed inputs
must agree without casts. `binding_report()` names components and retained output
ordinals; `representation_of(&definition)` checks one included root directly.

`initialize()` returns one `ObjectCollectionState` owner. Its
`observe(&definition)` returns the existing scalar/vector/matrix/tensor observation
type, preserving the frontend role. Only explicitly included roots are selectable;
the original definition identifies them. Duplicated identities are retained once,
shared views keep the same allocation, and repeated launches are independent.
Failed initialization publishes no collection and releases every partial output.
Foreign roots and lookup requirements conflicting with a fixed representation or
integer lifetime bound error. Collection membership never creates a global width.
General codomain/conversion relations and retained collection updates remain later
coverage.

`with_representation::<R>()` on a definition adds a hard first-binding constraint;
it is not a cast. `with_integer_bounds(bounds)` supplies lifetime requirements
for integer storage. A declared bound is not proof that arbitrary updates are
safe. Shared identity means shared constraints within one initialization.

```rust
let execution_context = ExecutionContext::cpu()?;
let prepared_calculation = shifted_sample_values.prepare(&execution_context)?;
let binding_report = prepared_calculation.binding_report();
let calculation_state = prepared_calculation.initialize()?;
let host_observation = calculation_state.observe()?;
```

The convenience `definition.initialize(&execution_context)` performs preparation
and initialization. A prepared plan can initialize multiple independent states.
The implemented binding report identifies each object's domain, representation,
index signature, equality component and integer requirements, plus the retained
output ordinals. `placements[component]` records actual prepared target, reason,
estimates and provenance. Selected kernel details and scratch reporting remain
planned extensions. Math owns the current equality resolver; compute owns resource
admission and execution. General codomain/conversion relationships remain planned.

Real defaults to f32; hard requirements can resolve compatible unbound definitions
differently. Integer selection uses supported widths justified by lifetime bounds.
Automatic selection is per object, not one dtype for the graph. Existing native
or encoded values preserve their known source dtype; a hard constraint alone
cannot authorize their conversion.

Initialized states expose fixed-binding inspection, observation, ready views and
explicit conversion. A retained computation also exposes `execute`. Typed host
access to an observation verifies its actual representation and never casts it.
Ordinary observation and persistence retain dtype/index metadata without asking
the user to manually move arrays between CPU and GPU.

`try_clone_as::<R>()` returns an independent converted object.
`try_into_representation::<R>()` consumes the source on success and returns a new
binding, not a changed binding on the old object. Its failure result retains the
source handle and states whether it is ready or failed. Data-validation or
numerical-conversion failure must not write source values; backend failure follows
the existing failed-state contract rather than promising a usable source. Do not
expose a partially converted target. Phase 3 verifies these recovery semantics.
Complex-to-real conversion still requires zero imaginary components; rounding,
overflow and exact-value requirements follow the agreed conversion policy.

## Structures, algorithms and formulations

Structures compose index sets and mathematical spaces with numerical definitions.
Lower layers use minimal compatibility descriptors; they cannot depend upward on
geometry implementations or physics units. Algorithms state required spaces,
domains, precision capabilities and result destinations. Output shape alone does
not prove an operator is mathematically admissible.

Formulations compose named fields and update recipes; they do not own experiment
sweeps or file policy. Ordered and simultaneous transitions remain explicit.
Physical forces, ecological acceptance laws and state-transition science stay in
physics/application owners. Downstream coverage is established by executing the
phase-specific adapters and scientific checks, not by matching type names.

## Feature and capability contract

The proposed feature dependencies are:

| Feature | Enables |
| --- | --- |
| Default: none | Native scalar domains, values and capability traits. |
| `deferred` | Scalar definitions and compute's dependency-free definition machinery. |
| `tensor` | `deferred`, container definitions, axes and views. |
| `structures` | `tensor` and mathematical structures. |
| `algorithms` | `tensor` and algorithms using those containers; structure-specific algorithms additionally require `structures`. |
| `formulations` | `structures`, `algorithms` and coupled mathematical definitions. |
| `cpu` | `deferred` and the existing compute CPU backend. |
| `cuda` | `cpu` and the existing compute CUDA backend. |
| `serde` | Serialization on enabled owning types, without enabling other mathematical layers. |

Native scalar use has no mandatory compute, tensor, persistence or parallel
dependency. `serde` belongs to owning types rather than numeric traits. Optional
features add capabilities without changing an existing type's numerical meaning.

An operation/representation/backend matrix records native, CPU and CUDA coverage.
CPU scalar support for an integer width does not imply a matching GPU kernel.
Unsupported required execution errors before launching when metadata suffices.
Mixed placement follows compute's existing admission and placement contract;
there is no new pool, implicit numerical conversion or automatic performance
claim in this API draft.
