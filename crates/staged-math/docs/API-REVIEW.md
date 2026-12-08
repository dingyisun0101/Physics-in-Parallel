> Current contract: [minimal API through composition](MINIMAL-API.md). The later
> user correction cancels both the advanced native constructor exception and
> typed-source representation inference recorded below. Earlier examples and
> approvals are historical review evidence, not current API instructions.

# User-facing module API review

Started 2026-12-02 against the qualified staged-math test branch.

The user requested core usage examples, one module at a time, with a pause for
comments after each module. Record suggestions here and discuss the collected
feedback at the end. A review comment is not automatically an instruction to
change the implementation. Preserve the distinction between suggestions and
accepted decisions.

Historical module-by-module review completed: the user accepted the final Field proposal.
The consolidated decisions at the end of this file supersede earlier rejected
or corrected snippets. These are API requirements/proposals, not implemented
changes or new correctness/performance qualification. Later accepted implementation
and the twelve-example review are tracked in [connected review changes](CONNECTED-REVIEW.md);
use the [tutorial](TUTORIAL.md) for current executable grammar.

## Review sequence

Start with scalar, then cover domain, initialization, input, execution, tensor,
structure, algorithm and formulation. Split large modules into coherent public
API sections when needed. Review shared result destinations and errors alongside
the operations that use them. Cover each public algorithm/structure submodule
before closing the review. This list records the review scope, not approval of
an implementation change.

Cross-cutting accepted requirement: all user-supplied labels/names are optional.
Provide complete mathematical positional/indexed forms and encourage meaningful
labels in documentation. See the labels section below; earlier named examples
illustrate the recommended labelled form, not a requirement to label objects.

Cross-cutting accepted terminology requirement: use established mathematical
and physical terms for public types, operations, indices and documentation.
State convention differences explicitly instead of inventing terms or silently
assuming one disciplinary convention. See the terminology section below.

## 1. Scalar

Status: user requested the next module. No suggestions recorded; advancing does
not imply approval of every API detail.

### Define numbers before choosing their representation

Requires `features = ["deferred", "cpu"]`; no tensor feature.

```rust
use staged_math::{
    real, NewObject, WriteResultTo,
    execution::ExecutionContext,
};

let initial_amplitude = real!(20);
let amplitude_increment = real!(2.5);
let final_amplitude = (&initial_amplitude)
    .write_result_to(NewObject)
    .scalar_addition(&amplitude_increment)?;

let execution_context = ExecutionContext::cpu()?;
let prepared_amplitude = final_amplitude.prepare(&execution_context)?;
let amplitude_state = prepared_amplitude.initialize()?;

let observation = amplitude_state.observe()?;
assert_eq!(observation.native_value::<f32>()?, 22.5);
```

Definitions retain mathematical literals. Preparation fixes the representation
(f32 by default for Real); initialization computes the values. Typed native
observation checks the existing representation and does not select or cast it.
An optional `with_representation::<f64>()?` on the definition before preparation
requests f64 explicitly.

### Use scalar arithmetic independently of execution

The default feature set supports already represented native inputs:

```rust
use staged_math::{ThisObject, WriteResultTo, scalar::ScalarValue};

let mut particle_count = ScalarValue::try_from_native(12_u16)?;
let arriving_particles = ScalarValue::try_from_native(3_u16)?;

(&mut particle_count)
    .write_result_to(ThisObject)
    .scalar_addition(&arriving_particles)?;

let compact_copy = particle_count.try_clone_as::<u8>()?;
assert_eq!(compact_copy.native_value(), 15_u8);
```

The native constructor deliberately binds representation immediately. In-place
arithmetic preserves that representation; explicit conversion creates a new
owner and validates representability. Native scalar-only arithmetic requires
neither compute nor tensors.

### User suggestions

None received yet.

### Decisions

No new decisions in this review yet.

## 2. Domain

Status: user requested the next module. No suggestions recorded; advancing does
not imply approval of every API detail.

The module declares mathematical value domains and logical index sets. Neither
chooses numerical storage or a device. Boolean has logical rather than numerical
operations; Integer, Real and Complex admit their applicable arithmetic.

### Explicit mathematical result domains

Requires `deferred`; defining these expressions needs no execution backend.

```rust
use staged_math::{
    real, NewObject, WriteResultTo,
    domain::{Complex, Real},
    scalar::Scalar,
};

let negative_value: Scalar<Real> = real!(-4);

let principal_root: Scalar<Complex> = (&negative_value)
    .write_result_to(NewObject.codomain::<Complex>())
    .square_root()?;

let root_magnitude: Scalar<Real> = (&principal_root)
    .write_result_to(NewObject.codomain::<Real>())
    .absolute_value()?;
```

Initialization yields the principal root 2i and magnitude 2. An unchanged Real
codomain cannot represent the square root of a negative value and reports an
error when validated/evaluated. A mathematical codomain request does not permit
an implicit change to an already bound precision. Complex magnitude explicitly
has Real codomain; arbitrary Complex-to-Real inclusion is rejected.

### Mathematical axes and labels

Requires `deferred`; `Selection` additionally requires `tensor` and will be
reviewed with tensor views.

```rust
use staged_math::domain::Axis;

let particle_axis = Axis::with_length("particle", 3)?; // Labels: 1, 2, 3.
let component_axis = Axis::with_labels("component", ["x", "y", "z"])?;
let mode_axis = Axis::with_integer_indices("mode", -2..=2)?;
```

Axis order is significant. Names describe local argument roles, not physical
coordinate frames or automatic alignment rules. Integer and named labels remain
distinct index kinds.

### User suggestions

None received yet.

### Decisions

No new decisions in this review yet.

## 3. Initialization

Status: user confirmed that the alternative reads much better. Preferred
direction recorded; user requested the next module. Implementation deferred
until the collected review discussion.

Initializers describe values without filling numerical storage. Built-in
mathematical recipes retain unresolved precision; preparation binds it and
initialization fills an independent owner. The examples require `tensor` and
`cpu` features.

### Built-in recipes and ordinary composition

```rust
use staged_math::{
    real, NewObject, WriteResultTo,
    domain::{Axis, Real},
    execution::ExecutionContext,
    initialization,
    tensor::Vector,
};

let coordinates = Vector::<Real>::from_initializer(
    Axis::with_length("position", 3)?,
    initialization::arithmetic_progression(real!(1), real!(0.5)),
)?;

let scaled_coordinates = (&coordinates)
    .write_result_to(NewObject)
    .scalar_multiplication(&real!(2))?;

let execution_context = ExecutionContext::cpu()?;
let prepared_coordinates = scaled_coordinates.prepare(&execution_context)?;
let coordinate_state = prepared_coordinates.initialize()?;
assert_eq!(coordinate_state.observe()?.native_values::<f32>()?, &[2., 3., 4.]);
```

Other built-ins are `zeros`, `ones`, `constant`, and `identity_matrix`.
`arithmetic_progression` performs successive additions in the eventual precision;
multi-axis objects must explicitly name its varying axis with `along_axis`.

### Reusable custom mathematical recipes

The following custom recipe supports one-axis tensors. Its `define` method
composes deferred mathematics rather than executing or filling a numerical array.

```rust
use staged_math::{Result, initialization::InitializerRecipe};
use staged_math::{scalar::Scalar, tensor::Tensor};

struct SquaredProfile {
    first_coordinate: Scalar<Real>,
    coordinate_increment: Scalar<Real>,
}

impl InitializerRecipe<Tensor<Real>> for &SquaredProfile {
    fn define(self, axes: &[Axis]) -> Result<Tensor<Real>> {
        let coordinates = Tensor::<Real>::from_initializer(
            axes.to_vec(),
            initialization::arithmetic_progression(
                self.first_coordinate.clone(),
                self.coordinate_increment.clone(),
            ),
        )?;
        (&coordinates)
            .write_result_to(NewObject)
            .hadamard_product(&coordinates)
    }
}

let squared_profile = SquaredProfile {
    first_coordinate: real!(1),
    coordinate_increment: real!(0.5),
};
let squared_coordinates = Tensor::<Real>::from_initializer(
    [Axis::with_length("position", 3)?],
    &squared_profile,
)?;
```

The initialized values are `[1, 2.25, 4]`. Cloning the Scalar definitions here
clones graph handles, not filled numerical owners. Each launch from a prepared
definition creates independent mutable state. `generated_native::<R, _>` is the
explicitly typed CPU callback alternative; unlike a mathematical composition,
its native ABI fixes representation immediately. `canonical_entries` will be
shown with compact matrix storage. Random recipes will be shown with randomness.

### User suggestions

User: "This part reads unnatural. Suggest alternative api"

User, after seeing the alternative below: "This reads much better"

### Decisions

Preferred review direction:

- Declare mathematical axes using `on_axis` / `on_axes`.
- Attach deferred recipes with `with_initializer`; reserve `initialize` for
  filling numerical storage.
- Give progression parameters the mathematical names `first_term` and
  `common_difference`.
- Teach ordinary functions returning deferred objects for simple composition;
  keep `InitializerRecipe` as an optional extension point.

The user endorsed readability of this direction. Detailed implementation and
cross-module consistency remain for the collected review discussion.

### Preferred alternative (not implemented)

Use an object builder to state axes, then attach a recipe with `with_initializer`.
Give progression parameters explicit mathematical names. Reserve `initialize`
for actually filling numerical storage. The incomplete builder is not a
mathematical object and cannot be prepared or executed before a recipe is given.

```rust
let position_axis = Axis::with_length("position", 3)?;

let coordinate_progression = arithmetic_progression()
    .first_term(real!(1))
    .common_difference(real!(0.5));

let coordinates = Vector::<Real>::on_axis(position_axis)
    .with_initializer(coordinate_progression)?;

let coordinate_state = coordinates.initialize(&execution_context)?;
```

Construction above the last line is deferred. `with_initializer` validates the
definition, but does not fill numbers or select representation. A multi-axis
Tensor/Matrix would use `on_axes(...)`; progression along one of multiple axes
still requires an explicit varying-axis selection. Keep zero/one/constant/identity
recipes attachable through the same `with_initializer` entry point.

For user-defined compositions, teach ordinary functions returning mathematical
definitions as the default. Keep `InitializerRecipe` as an optional extension
point for integrations that need reusable recipe types. Avoid requiring a struct,
trait implementation, raw axis slice, and definition-handle cloning merely to
compose a profile.

```rust
fn squared_profile(coordinates: &Vector<Real>) -> Result<Vector<Real>> {
    coordinates
        .write_result_to(NewObject)
        .hadamard_product(coordinates)
}

let squared_coordinates = squared_profile(&coordinates)?;
let squared_state = squared_coordinates.initialize(&execution_context)?;
```

These spellings record the preferred direction. Domain/representation separation, explicit
result destinations, checked errors, preparation, independent initialization,
and the existing numerical kernels remain the intended underlying contracts.

## 4. Input

Status: user requires package-owned canonical serialization/deserialization.
Review decision recorded below; implementation deferred until the collected
review discussion. Byte-order choices in the original examples are superseded.

The source APIs in these examples exist. `on_axis` and `with_initializer` use
the preferred, unimplemented initialization grammar from module 3. The examples
use `tensor` and `cpu`; Serde support additionally requires `serde`.

### Already represented native values

```rust
use staged_math::{
    domain::{Axis, Real},
    input::{self, ByteOrder},
    tensor::Vector,
};

let component_axis = Axis::with_labels("component", ["x", "y", "z"])?;
let initial_velocity = input::native_values(vec![1_f32, 0., -1.]);

let velocity = Vector::<Real>::on_axis(component_axis)
    .with_initializer(initial_velocity)?;
```

Native inputs retain their source type and rounded values. They do not create a
ready numerical owner. Scalar input uses `native_value`.

### Encoded bytes with explicit conversion

Given `encoded_bytes` supplied by the application, containing three
little-endian f64 components:

```rust
let velocity_source = input::encoded_values::<f64>(
    encoded_bytes,
    ByteOrder::LittleEndian,
)?;

let velocity = Vector::<Real>::on_axis(
    Axis::with_labels("component", ["x", "y", "z"])?
).with_initializer(velocity_source.convert_as::<f32>())?;

let velocity_state = velocity.initialize(&execution_context)?;
```

The f64 parameter declares the source byte format. `convert_as::<f32>` explicitly
requests the target representation for this new object; it does not rebind an
initialized owner. Decode/conversion occur at initialization. Omitting the
conversion preserves the source type; `convert_exact_as` additionally rejects
changes under the documented numerical round-trip check. File I/O belongs to
the application. Byte alignment/shape checks happen before value decoding;
value, finite-policy and conversion failures can occur at initialization.

### Self-describing saved objects

The following uses current methods only and continues with the state above:

```rust
let saved_velocity = velocity_state.encoded_object(ByteOrder::LittleEndian)?;

let restored_velocity = saved_velocity.vector_definition::<Real>()?;
let restored_state = restored_velocity.initialize(&execution_context)?;

let wider_velocity = saved_velocity.converted_vector_definition::<f64>()?;
```

EncodedObject retains axes, source representation, storage metadata, integer
requirements when present, and raw bytes. Restored definitions decode at
initialization. Explicitly converted definitions produce independent new owners
when initialized. Serde can serialize/deserialize this envelope without filling
the numerical object; numerical decoding remains deferred. Encoding current
state itself observes values, so it is not deferred and can require readback.

Sparse `native_entries` and compact/compressed encoded forms will be shown with
tensor storage. Compute owns transfers needed for admitted backend placement;
these APIs do not expose backend handles or require user-written transfer calls.

### User suggestions

User: "serde and deserde is completely handled by this pacakge so there is only
one canonical format for every type using every dtype. there is not need to
expose byte order selection to users"

User then confirmed the canonical-format contract with "ok".

Further user feedback: "also .serialize implies the process is done but not
deferred. need better term"

### Decisions

- The package owns serialization and deserialization of supported mathematical
  object kinds across all supported dtypes. Ordinary users do not choose a
  serializer, numerical byte layout, or byte order.
- Use one versioned, self-describing canonical wire format with defined records
  for each object kind and dtype. It carries the metadata needed to restore
  domain, dtype, axes, storage and applicable integer lifetime requirements.
  A canonical format does not force all values into one numerical dtype.
- Byte order is a fixed internal format rule. Public byte-order choices and raw
  wire-construction controls in the original presentation are superseded by
  package-owned persistence.
- Deserialization retains encoded numerical data until initialization, with
  structural/schema validation on input and numerical validation before values
  become usable. It preserves the recorded dtype. Conversion remains explicit.
- Encoding an initialized object captures its current values and can require
  observation/readback. File paths, filesystem I/O and atomic-save policy remain
  application responsibilities unless separately changed.

### Original proposed surface (superseded naming; not implemented)

```rust
let serialized_velocity = velocity_state.serialize()?;

let velocity = Vector::<Real>::deserialize(&serialized_velocity)?;
let velocity_state = velocity.initialize(&execution_context)?;
```

The `Real` parameter checks the mathematical domain, not the stored width.
Object-kind/domain mismatches and unsupported schemas report errors. Exact method
names remain review proposals; the package-owned canonical format and removal
of user-facing byte-order selection are the user's explicit requirements.

### Deferred persistence terminology (first alternative; superseded naming)

Recommend `serialization_plan()` to describe deferred encoding, with `execute()`
as the explicit action producing canonical bytes. Plan construction performs no
numerical observation, device readback or encoding; execution captures the
source values and produces bytes. These are proposed semantics, not a claim
about the existing eager `encoded_object` API.

Recommend `from_serialized` for reconstructing a deferred mathematical definition:
it validates the envelope and retains the numerical bytes. `initialize` performs
numerical materialization under the existing fixed-dtype/no-silent-cast contract.

```rust
let serialization_plan = velocity_state.serialization_plan();
let serialized_velocity = serialization_plan.execute()?;

let velocity_definition = Vector::<Real>::from_serialized(&serialized_velocity)?;
let restored_velocity = velocity_definition.initialize(&execution_context)?;
```

Execution module review remains pending while persistence naming is discussed.

### Shorter deferred-operation name (superseded by explicit preparation naming)

User rejected the preceding proposal/presentation as "too verbose. think again".
Recommend the noun `serialization()` for the deferred operation, keeping
`execute()` as the action that captures values and produces canonical bytes.
This removes the `plan` suffix. It is a proposal, not an implementation change
or a rule that every noun-named method throughout the existing API is lazy.

```rust
let velocity_serialization = velocity_state.serialization();
let serialized_velocity = velocity_serialization.execute()?;
```

### Explicit preparation and source/destination naming (accepted direction)

User first suggested "from_serde_file and to_serde_file", then refined this to
"prepare_to_serde_from() and prepare_to_deserde_to()?". These are user proposals,
not approval of the previous shorter noun spelling.

Recommend standard serialization/deserialization terminology and name the
external endpoint relative to the object method:

```rust
let velocity_save = velocity_state.prepare_serialization_to(destination)?;
let velocity_load = Vector::<Real>::prepare_deserialization_from(source)?;
```

Both methods would return prepared operations; `execute()` would perform the
requested work. Serialization writes to the destination; deserialization reads
from the source. Restored mathematical values would still materialize under the
deferred initialization contract. These names are proposals and are not present
in the implementation.

The preceding file-method suggestion introduces package-managed file/stream I/O
as a possible change to the earlier application-owned I/O boundary. Exact
source/destination types and I/O ownership remain to be settled in review; no
filesystem behavior has been implemented. Canonical-format and internal-byte-
order requirements remain unchanged.

User accepted the naming direction with "ok" before raising the cross-cutting
domain-labeling requirement below. The `::<Real>` receiver annotation in that
proposal is now superseded by the requested annotation-free container API.

## Cross-cutting review: infer domains above scalar

Status: user accepted the architectural conclusion after the crate comparison.
Implementation remains deferred until the collected review discussion.

User: "All our math objects above scalar should not need manual type labeling.
Pure math does not care what field a tensor is on. How to achieve this and what
does it look like"

### Requirement

Container, higher mathematical object and model constructors should not require
users to repeat `::<Real>`, `::<Integer>` or other scalar-domain annotations.
Scalar definitions remain the place to express numerical intent. Domain and
representation remain distinct; eliminating annotations must preserve checked
mathematical admissibility, fixed initialized types, explicit conversions and
the native-kernel performance contract.

### Recommended architecture (not implemented)

- Make public container definitions and ready owner handles non-generic in their
  scalar domain: `Vector`, `Matrix`, `Tensor` and their states. Apply the same
  propagation contract to higher mathematical structures and future models.
- Each deferred numerical component has a domain variable and constraints.
  Scalar definitions supply domain evidence; native inputs and serialized
  metadata provide known domain/representation requirements. Operations add
  equal-domain, admissibility and explicit codomain relationships.
- Zero/one/identity recipes remain domain-polymorphic until constraints resolve
  them. Propose Real as the preparation-time default for an otherwise
  unconstrained numeric component, followed by the existing f32 default when
  precision is also unconstrained. An explicit initial binding is not a cast.
- Preparation solves domains and representation requirements jointly for shared
  identities; independent components can bind differently. Reject conflicts
  and inadmissible operations rather than silently embedding or converting.
  A ready owner keeps its resolved domain and dtype for its lifetime.
- Keep numerical payloads as homogeneous native buffers. Preparation selects
  specialized typed kernels; never replace each element with a dynamic scalar
  object. Dispatch/validation belongs outside numerical element loops.
- Removing public domain generics moves some failures from Rust compile-time
  trait checking to definition/preparation diagnostics. Validate as early as the
  available information allows; value-dependent failures retain their numerical
  execution diagnostics. Do not claim compile-time domain checking is unchanged.

This goes beyond ordinary Rust inference: a file's domain is runtime metadata,
and identities can stay unresolved across separately built definitions. Keep
generic arithmetic inside the implementation rather than requiring the caller
to select a generic domain when restoring unknown data.

### Proposed usage

```rust
let coordinate_progression = arithmetic_progression()
    .first_term(real!(1))
    .common_difference(real!(0.5));

let coordinates = Vector::on_axis(position_axis)
    .with_initializer(coordinate_progression)?;

let displacement = Vector::on_axis(component_axis)
    .with_initializer(zeros())?;

let velocity_load = Vector::prepare_deserialization_from(source)?;
```

Reusable container algorithms can use concrete public handle names:

```rust
fn squared_profile(coordinates: &Vector) -> Result<Vector> {
    coordinates
        .write_result_to(NewObject)
        .hadamard_product(coordinates)
}
```

Domains still affect mathematical validity (for example, ordering is not defined
for Complex). The proposal infers and validates that information without
requiring it as a container annotation. No implementation change has been made.

### Comparison with related crates

User: "compare explicit and implicit domain label. read related crates and form
a conclusion"

Read primary nalgebra, ndarray, faer, Burn, Candle and Polars documentation/source;
recorded the evidence and distinctions in
[DOMAIN-INFERENCE-REVIEW.md](DOMAIN-INFERENCE-REVIEW.md).

The recommendation distinguishes explicit static labeling, inferred static
domains, and deferred graph inference. Removing a constructor annotation alone
does not justify type erasure; some current qualified examples already infer
their domains. For the broader goal of plain container handles in definitions,
model fields, reusable function signatures and runtime-file inputs, retain the
proposal for non-generic public handles, explicit internal domain constraints,
preparation-time validation, and specialized typed kernels. This interprets the
user's all-layers requirement as covering signatures/model fields as well as
constructor expressions. Optional explicit mathematical requirements remain
available. User response to this conclusion: "Agreed".

Accepted direction: infer domains in ordinary user code; use non-generic deferred
handles for the broader all-layers API; retain explicit internal domain contracts
and typed numerical kernels. Some failures move from compilation to preparation.
Domain changes and casts remain explicit. Performance parity remains an
implementation gate, not a result established by the comparison.

No code, dependency or performance result was changed by this research. The
comparison supplies design evidence, not a benchmark proving zero overhead.

## 5. Execution

Status: user accepted the directly runnable update alternative with "ok".
Implementation remains deferred until the collected review discussion.
The original example below uses the current execution API and scalar definitions,
so it does not depend on the unimplemented container/persistence spelling
changes. Requires `cpu`. The proposed replacement follows the feedback below.

### Environment, preparation and independent retained runs

```rust
use staged_math::{
    real, ThisObject, WriteResultTo,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
};

let execution_context = ExecutionContext::cpu()?;

let mut amplitude = real!(1);
let amplitude_increment = real!(0.5);
let amplitude_update = (&mut amplitude)
    .write_result_to(ThisObject)
    .scalar_addition(&amplitude_increment)?;

let amplitude_program = ObjectCollection::new()
    .include(&amplitude)
    .with_transition(UpdatePlan::ordered().include(amplitude_update));

let prepared_program = amplitude_program.prepare(&execution_context)?;
assert_eq!(prepared_program.representation_of(&amplitude)?, "f32");

let mut first_run = prepared_program.initialize()?;
let second_run = prepared_program.initialize()?;

first_run.execute()?;
first_run.execute()?;

assert_eq!(first_run.observe(&amplitude)?.native_value::<f32>()?, 2.);
assert_eq!(second_run.observe(&amplitude)?.native_value::<f32>()?, 1.);
```

Constructing an update records a recipe; it does not modify numerical values.
Preparation validates the initial values and transitions together and fixes
representation before filling. The example's domain is already known from its
Real scalar sources. Each initialization creates independent mutable state.
Each execute call performs one transition; an observation is an independent
host value, and its native type argument checks the existing ABI rather than
selecting representation again.

`ComputeEnvironment::inspect()` reports hardware/build discovery without running
scientific kernels. `ExecutionContext::mixed()` requests automatic CPU/GPU
placement with CPU fallback, subject to built backends, admitted resources and
supported operations. Compute manages transfers; no backend handle appears.
Resource admission remains governed by the existing compute/Workflow contract.

`UpdatePlan::ordered` makes later assignments see earlier writes. `simultaneous`
makes all assignments read the same initial state and rejects overlapping
destinations. A failed transition invalidates further execution/observation of
that run; it is not automatically retried. Workflow owns scheduling and physical
models define what a transition means scientifically.

Checkpoint encoding must follow the accepted canonical-format/internal-byte-
order decision. Do not present the old public byte-order parameter as the
preferred API. Detailed checkpoint and resource-configuration examples remain
available for review after the core lifecycle example.

### User suggestions

User asked why `first_run.execute()?` was called twice. Explained that each call
performs one transition (1 -> 1.5 -> 2); repetition demonstrates retained state
but is unnecessary when only one update is intended.

User: "the whole things looks extremely cumbersome. propose alternative"

### Decisions

User subsequently accepted the alternative below with "ok". Preferred direction:
directly runnable definitions/updates, automatic dependency and written-owner
capture, optional explicit preparation, and directly grouped ordered/simultaneous
updates. The explicit result-destination and fixed-type contracts remain.

### Accepted alternative: directly runnable definitions and updates

An expression or an update already describes a computation. Give both the same
`prepare` / `initialize` lifecycle. A single update should capture its written
owner and transitive read dependencies automatically; no separate collection
membership or one-element transition plan is needed.

```rust
let mut amplitude = real!(1);

let amplitude_update = (&mut amplitude)
    .write_result_to(ThisObject)
    .scalar_addition(&real!(0.5))?;

let mut amplitude_run = amplitude_update.initialize(&execution_context)?;
amplitude_run.execute()?;

let observed_amplitude = amplitude_run.observe()?; // 1.5
```

The explicit destination grammar remains. `initialize` prepares and fills one
independent run's initial state; it does not apply the retained update.
`execute` applies that update once. For one written destination, argument-free
`observe` observes that destination. It returns an independent observation, not
an implicitly cast native number.

Explicit `prepare` remains available for binding inspection and repeated
independent initialization. Preparation derives the graph and selects kernels;
execution reuses the prepared work rather than rebuilding it every iteration.

For multiple heterogeneous updates, accept a tuple directly:

```rust
let simulation_step = UpdatePlan::ordered((position_update, velocity_update));
let mut simulation_run = simulation_step.initialize(&execution_context)?;
simulation_run.execute()?;
```

`UpdatePlan::simultaneous((...))` selects the alternate read-state semantics.
Tuple elements are individually convertible to the common internal Update node,
avoiding a homogeneous-array requirement or caller-written `.into()` for each
different update kind. Array/iterator support can still serve homogeneous or
programmatically assembled lists. This is construction-time adaptation, not
per-element numerical dispatch.

Written owners are retained automatically, aliases are deduplicated, and read
dependencies are captured transitively. Group observations identify a written
object explicitly, e.g. `simulation_run.observe(&positions)`; additional read-only
outputs need an explicit retention mechanism when requested. Joint binding,
overlap checks, fixed initialized types, resource admission and failure-state
semantics remain mandatory. Workflow still owns orchestration.

This accepted direction is not an implemented capability of the current
ScalarUpdate or UpdatePlan. Implementation remains for the collected review
discussion.

## 6. Tensor

### 6a. Containers and mathematical indexing

Status: user responded "ok" and review proceeds to operations. No additional
indexing suggestions recorded. Constructors and domain inference use the agreed
proposal; view and element-observation spellings already exist.
Imports are from `domain::{Axis, Selection}`, `initialization::constant`,
`tensor::Tensor` and the `real` macro. The application supplies an execution
context. A complete executable version needs the pending constructor refactor;
this review does not claim those changes have been implemented.

The roles remain Vector (one component axis), Matrix (row then column), and
Tensor (any ordered list of axes). Construction grammar is `Vector::on_axis`,
`Matrix::on_axes(row_axis, column_axis)` and `Tensor::on_axes([axes...])`, each
followed by `with_initializer`. Domain labels are inferred from scalar sources.

```rust
let point_axis = Axis::with_length("point", 4)?;
let component_axis = Axis::with_labels("component", ["x", "y", "z"])?;

let positions = Tensor::on_axes([point_axis, component_axis])
    .with_initializer(constant(real!(0)))?;

let position_state = positions.initialize(&execution_context)?;

let second_point = position_state.view(
    Selection::new().fix_index("point", 2)?,
)?;

let second_point_y = position_state.observe_element([
    ("point", 2.into()),
    ("component", "y".into()),
])?;
```

Default point labels are 1..=4; named component labels are x/y/z in that order.
Fixing point=2 removes that argument, leaving the component axis. A ready view
borrows its owner's data. Element observation returns an independent scalar
observation, with any readback handled internally. Invalid labels, unknown axes
and incomplete element coordinates report errors. Axis names do not imply a
physical coordinate frame or automatic cross-object alignment.

### User suggestions

None received for tensor yet.

### Decisions

No new tensor decisions yet. Arithmetic/result destinations, mutable/disjoint
views, contractions and storage remain to be shown before concluding the tensor
review. Ranked matrix/vector algebra will be reviewed with the relevant tools.

### 6b. Arithmetic and result ownership

Status: user responded "agreed". Core arithmetic and explicit ownership grammar
are accepted; no additional changes requested. The operation names and destination
forms exist in the current API. The examples describe deferred mathematical
definitions, with non-generic container spelling following the agreed refactor.

Given compatible definitions `positions` and `position_corrections`:

```rust
let translated_positions = (&positions)
    .write_result_to(NewObject)
    .tensor_addition(&position_corrections)?;
```

Other core calls use the same selected destination:

| Operation | Meaning |
| --- | --- |
| `tensor_subtraction(&other)` | Subtract corresponding entries |
| `hadamard_product(&other)` | Multiply corresponding entries |
| `scalar_multiplication(&real!(2))` | Multiply every entry by a Scalar |
| `axis_summation(["point"])` | Sum the point argument and retain the other axes |
| `contraction(&other, [("component", "row")])` | Multiply and sum over the explicitly paired arguments |
| `tensor_product(&other)` | Form all pairwise products, retaining left axes followed by right axes |

Paired axes must have compatible ordered index sets. Local names alone do not
align/reorder values, and entrywise operations do not silently broadcast. Tensor
product free-axis names must be distinct; callers explicitly rename colliding
local roles. Domain/representation compatibility and result signatures are
checked, with early errors wherever the graph provides enough information.

| Operation prefix | Ownership/effect |
| --- | --- |
| `(&positions).write_result_to(NewObject)` | Borrow the definition and create an independent result definition |
| `positions.write_result_to(NewObject)` | Consume the definition on success |
| `(&mut positions).write_result_to(ThisObject)` | Describe a retained update to the same owner |
| `(&positions).write_result_to(&mut destination)` | Describe an update into a supplied compatible owner |

Each prefix is followed by the named mathematical operation. Mutable examples
require mutable destination definitions. Under the accepted execution refactor,
the resulting update is directly initializable/runnable. Existing ready-owner
destinations keep shape, role, storage and dtype; operations neither resize nor
implicitly convert them. Consuming expresses ownership transfer, while actual
buffer reuse depends on the algorithm. Intentional codomain changes and casts
remain explicit under the already recorded scalar/domain contracts.

### User suggestions on operations

User: "agreed". Retain named mathematical operations and the explicit result-
destination grammar, including borrowed, consuming and supplied-owner forms.

### Remaining tensor review

Mutable/disjoint views and dense, compact and sparse storage remain. Ranked
matrix/vector algebra and advanced algorithms will follow in their relevant
review portions; the table above is a core grammar sample, not the complete API.

### 6c. Mutable views and storage

Status: user responded "agreed". Mutable-view and storage grammar is accepted.
The view and storage operations exist;
the Matrix constructor uses the agreed, not-yet-implemented builder grammar.
Examples are deferred definitions except the explicitly initialized storage copy.

With a mutable `positions` definition:

```rust
let mut second_point = positions.view_mut(
    Selection::new().fix_index("point", 2)?,
)?;

let second_point_update = (&mut second_point)
    .write_result_to(ThisObject)
    .constant_assignment(&real!(1))?;
```

The update sets all retained component entries of point 2 to one when executed.
Construction does not mutate values. Under the accepted execution refactor it
is directly runnable. The view shares its source identity and cannot rebind
shape, dtype or storage. Existing ready owners provide `view_mut` for exclusive
selected access and `split_views_mut` for multiple regions after proving they
are disjoint; overlaps or unprovable disjointness return errors. Raw native
writes remain explicit dtype-checked interoperability, not a requirement for
this deferred mathematical assignment.

For matching row and column index sets:

```rust
let diagonal_operator = Matrix::on_axes(row_axis, column_axis)
    .with_initializer(identity_matrix())?
    .with_storage(Storage::Diagonal)?;

let diagonal_state = diagonal_operator.initialize(&execution_context)?;
let dense_copy = diagonal_state.try_clone_with_storage(Storage::Dense)?;
```

The copy preserves domain, dtype and mathematical values, while changing storage
in a new owner. `try_into_storage` is the consuming alternative. Storage is
selected independently of dtype before initialization and remains fixed for a
ready owner. Ordinary dense storage is the default; sparse and compact matrix
formats are explicit choices.

Core formats: Dense, Sparse, Diagonal, upper/lower triangular and their strict
variants, Symmetric and Antisymmetric. Compact storage carries checked structural
invariants: incompatible values/writes error rather than silently projecting,
resizing or switching storage. Symmetric Complex storage reflects without
conjugation and does not imply Hermitian symmetry. Reflected writes validate
their coupled entries under the documented selected-write contract.

Stored-entry traversal avoids full logical expansion; requesting a complete
native slice from a sparse/compact observation materializes an independent dense
cache. Sparse/compact allocation is not a promise that every supported operation
traverses only stored entries. CPU support and per-operation algorithm limits
remain in the existing coverage/qualification documents. Canonical persistence
must retain storage metadata internally with no byte-order option.

### User suggestions on views/storage

User: "agreed". No requested changes to the presented view/storage grammar.

## Cross-cutting review: separate declaration from batch initialization

Status: requirement recorded; user found the first batch interface cumbersome
and requested a simpler proposal. Ordinary module review pauses for this
initialization requirement. No implementation changes.

User: "One thing: initialization needs to be able to be far away from declaration,
and in batch. This is because for science model, we often need to load all params
or data in one go right before task starts. How to handle this"

### Requirement and adjustment to the earlier builder proposal

Declarations must be usable in equations/updates before initializer recipes or
data are supplied. Initializer binding can occur in another function/module at
task startup. The complete model's inputs can be loaded and initialized as a
batch. Declarations must not allocate numerical storage or require fake initial
zeros. Domain/dtype selection remains deferred according to the accepted rules.

Add `declare()` to finish a validated mathematical signature as an uninitialized
input slot. Keep `on_axis` / `on_axes` as builders, and keep `with_initializer`
as the shorthand that declares an object and supplies its initializer together.
This preserves the previous builder spelling while adding a first-class
uninitialized declaration. It revises the earlier assumption that every usable
definition must already carry an initializer.

### Proposed usage

Model declaration, potentially long before task inputs are loaded:

```rust
let positions = Tensor::on_axes(position_axes).declare()?;
let velocities = Tensor::on_axes(velocity_axes).declare()?;
// Store these handles in the model and build equations/updates referencing them.
```

At task startup, after obtaining input sources:

```rust
let initializers = Initializers::new()
    .with_initializer(&positions, position_source)?
    .with_initializer(&velocities, zeros())?;

let mut simulation_run = simulation_step
    .with_initializers(initializers)?
    .initialize(&execution_context)?;
```

`simulation_step` denotes the model's already-built update program. Sources can
be immutable encoded data, native data or mathematical recipes. Scalar parameter
declarations participate in the same batch mechanism. These methods/types are
proposals, not capabilities of the current implementation.

### Binding, preparation and initialization semantics

- A declaration is an immutable input identity with mathematical signature and
  requirements. A per-task Initializers set maps that identity to a recipe;
  binding does not mutate the shared model or fill numerical values.
- A declaration can carry an early initializer through the convenience form.
  Late batches supply otherwise uninitialized input slots; duplicate/conflicting
  bindings, including conflicting alias assignments, are errors. Any future
  replacement of an early initializer needs explicit semantics, not silent
  override.
- Only required input leaves need bindings. Derived expressions obtain their
  values through their dependencies. Detect missing bindings and initializer
  dependency cycles before numerical initialization.
- Resolve the complete input graph jointly before allocation/filling. Validate
  signatures, domain/dtype requirements, storage and aliases; independent groups
  remain independently typed. Loading a batch does not cast every object to one
  global dtype. Source dtype is preserved unless conversion is explicit.
- Initialization returns a usable run only after all required owners initialize
  successfully. Release partial numerical owners on failure; do not expose a
  partially initialized model. External callback or filesystem side effects are
  not covered by this numerical-state guarantee.
- Keep explicit `prepare` available on the bound computation for diagnostics and
  repeated launches. Once sources/requirements are bound, prepare does not fill
  numerical state. Immutable source data can be shared while each initialized
  run has independent mutable owners.
- Equations are built once. Per-task binding and kernel selection occur outside
  numerical element loops, preserving the intended kernel performance contract.

### Whole-batch loading and structural metadata

The batch itself should support the accepted canonical persistence surface:
`prepare_serialization_to` / `prepare_deserialization_from`. One input file can
carry all named model inputs and parameter sources. Bind persisted entries by a
stable model input schema/name, never an address or transient in-process object
ID. Schema/name association belongs at the model input boundary; exact registration
spelling remains to be reviewed. Do not assume matching shapes identify fields:
positions and velocities can have identical shapes and different meanings.

Loading retains encoded data and validates metadata; numerical decoding/filling
can wait until initialization. The application/Workflow chooses task timing and
source location; the package owns canonical encoding/decoding and admitted
materialization. A file batch is an alternative source for the initializer set,
not a second mathematical execution system.

Dimensions must be known before storage allocation. If shape-defining parameters
are also unavailable at declaration, permit symbolic extents in the mathematical
signature and resolve them from input metadata/structural parameters during
preparation. This is an additional proposed capability, not an existing Axis
method. Numerical state must not be silently executed during preparation merely
to discover a data-dependent shape; genuinely data-dependent allocation needs an
explicit execution boundary.

### Simpler model-level interface (accepted direction)

User: "A bit cumbersome. Rethink of a simpler interface"

Recommend making the model/computation the initialization unit and accepting a
complete named source directly:

```rust
let mut simulation_run = model.initialize_from(input_source, &execution_context)?;
```

The model holds declarations, equations/updates and its input schema, with no
filled numerical state. `input_source` may be a canonical file source, a named
in-memory input structure or a composed initialization recipe. The model schema
establishes field/name associations once; the package matches and validates
those associations, resolves domain/dtype and structural metadata, and fills the
required owners in one admitted initialization. A file source is read as one
whole-model batch rather than requiring a caller loop over per-object bindings.

Use the same method for an individual declared object:

```rust
let position_state = positions.initialize_from(position_source, &execution_context)?;
```

`initialize_from` performs actual loading/preparation/materialization and returns
ready state. It is not a deferred operation constructor. Retain a separately
preparable form for callers needing diagnostics or reuse, but do not require it
in the ordinary task-start path; its exact spelling remains to be reviewed.
The accepted `prepare_deserialization_from` remains the explicit deferred I/O
operation when callers want to load a canonical source separately.

The explicit Initializers map from the previous proposal becomes implementation
machinery or an optional advanced facility rather than the normal model startup
grammar. The underlying first-class uninitialized input slots are still needed;
their declarations can live inside the model. There is no promise to infer model
field names from ordinary Rust local variable names: a declared model input
schema supplies that information.

Each call creates independent initialized owners without changing the shared
model definition. Existing no-silent-cast, fixed-ready-type, alias consistency,
missing/conflicting-input checks, and cleanup-on-initialization-failure contracts
remain. Early `with_initializer` remains the local convenience for already known
recipes. No new public type, method or I/O behavior has been implemented.

User response: "Ok". Accept the simplified model-level `initialize_from` entry
point and the same method on individual declared objects. The prior public
Initializers-builder startup example is superseded for ordinary use. Keep the
underlying validation, independent-state and explicit-work semantics above.
Implementation remains deferred until this API review is complete.

## 6. Tensor (continued)

### 6d. Matrix and vector algebra (accepted direction)

Assume `linear_operator`, `second_operator` and `displacement` were defined
earlier with compatible mathematical index sets and sources. These operation
names exist today; the surrounding inferred-domain constructors and simplified
initialization interfaces remain accepted refactor proposals.

```rust
let response = (&linear_operator)
    .write_result_to(NewObject)
    .matrix_vector_multiplication(&displacement)?;

let composed_operator = (&linear_operator)
    .write_result_to(NewObject)
    .matrix_multiplication(&second_operator)?;

let adjoint_operator = (&linear_operator)
    .write_result_to(NewObject)
    .hermitian_transpose()?;

let displacement_magnitude = (&displacement)
    .write_result_to(NewObject)
    .euclidean_norm()?;
```

Matrix-vector multiplication contracts the matrix column argument with the
vector component argument; matrix multiplication contracts left column with
right row. Ordered index sets must match, independently of local axis names;
remaining result-axis names must remain unambiguous. No implicit alignment or
conversion is introduced.

`transpose` swaps arguments without conjugation; `hermitian_transpose` also
conjugates. `bilinear_inner_product` conjugates neither operand;
`hermitian_inner_product` conjugates the left. Euclidean norms are Real for Real
and Complex vectors; that is the operation's mathematical codomain, not silent
casting. `euclidean_normalization` returns a vector and errors for a zero norm.
All examples borrow operands and request independent results. Deferred
definitions do not perform numerical work until initialization/execution;
equivalent operations on initialized states perform admitted work immediately.
Existing compact-matrix multiplication support/invariant restrictions still
apply: result support is checked, not silently densified.

User response: "Ok". Accept this matrix/vector usage direction; no additional
changes requested. Implementation of the accumulated refactor remains deferred.

## 7. Structure

### 7a. Cartesian lattices (accepted direction)

The structure layer provides topology and geometry without physical laws,
scientific state evolution or experiment scheduling. Start with a Cartesian
product of mathematical axes:

```rust
use staged_math::{domain::Axis, structure::CartesianLattice};

let lattice = CartesianLattice::periodic([
    Axis::with_integer_indices("horizontal", 1..=4)?,
    Axis::with_integer_indices("vertical", 1..=3)?,
])?;

let boundary_site = [4.into(), 3.into()];
let neighboring_site = lattice.translated_indices(&boundary_site, &[1, 0])?;

assert_eq!(neighboring_site, Some(vec![1.into(), 3.into()]));
assert_eq!(lattice.site_count(), 12);
```

`periodic` marks every axis periodic. Translation steps follow the declared axis
order and count index positions, not physical distances. Thus the example moves
one horizontal site and wraps from label 4 to label 1. Mixed periodicity is
available through the existing `new(axes, periodic_flags)` constructor. Exiting a
nonperiodic axis returns `None`; invalid starting indices or wrong arity error.
No spacing, metric or physical boundary force is inferred.

`axes`, `site_count` and `periodic_axes` inspect structural metadata.
`native_ordinal` / `mathematical_indices` explicitly cross the storage-layout
boundary when interoperability requires it; normal lattice operations use
mathematical labels. The topology does not fill numerical fields or select a
numeric representation, backend or pool. Field definitions/initialization will
be reviewed with formulation rather than duplicated here. All methods in this
lattice example already exist; no new lattice API has been implemented.

User response: "ok". Accept the lattice usage direction; no additional changes
requested.

### 7b. Coordinate spaces (accepted direction)

Using the accepted inferred-domain refactor, the ordinary surface omits the
current explicit `.vector::<Real>(...)` annotation:

```rust
use staged_math::{
    domain::Axis, initialization::zeros, structure::CoordinateSpace,
};

let coordinate_space = CoordinateSpace::new(
    Axis::with_labels("coordinate", ["x", "y", "z"])?,
);

let displacement = coordinate_space.vector(zeros())?;
assert_eq!(coordinate_space.dimension(), 3);

// Later, when numerical state is needed:
let displacement_state = displacement.initialize(&execution_context)?;
```

`CoordinateSpace` describes an ordered component axis, including its labels and
dimension. `coordinate_axis` borrows that axis; `vector(recipe)` constructs an
ordinary deferred Vector with those components and the shared initializer
contract. There is no additional numerical owner or numerical execution system.
The attached zeros recipe is an early-source convenience; declarations whose
inputs arrive later retain the accepted `initialize_from` path.

Coordinate labels do not by themselves establish physical frame identity,
orthogonality, a metric or units. Equal axes are not proof of physical frame
compatibility. `zeros()` does not fix native precision; domain constraints and
representation requirements resolve before materialization. Coordinate maps
and numerical bases are reviewed under algorithm rather than hidden in this
descriptor. Existing methods are shown with the accepted non-generic deferred
surface; that cross-cutting refactor remains unimplemented.

User response: "OK". Accept the coordinate-space usage direction; no additional
changes requested.

### 7c. Neighbor graphs (accepted direction, with optional labels)

Propose the same declaration/initializer builder separation already accepted for
Tensor/Vector/Matrix, with no public domain annotation. `on_nodes` and
`with_edges` are proposed convenience spellings, not existing methods; current
construction is `NeighborGraph::from_initializer(nodes, edges, recipe)`.
`node_values` below is an earlier deferred one-axis Tensor on the compatible
ordered node index set, with values 1, 2, 3 in this example.

```rust
let node_axis = Axis::with_labels("node", ["left", "middle", "right"])?;

let neighbor_graph = NeighborGraph::on_nodes(node_axis)
    .with_edges([["left", "middle"], ["middle", "right"]])?
    .with_initializer(ones())?;

let neighborhood_totals = (&neighbor_graph)
    .write_result_to(NewObject)
    .weighted_neighborhood_summation(&node_values)?;
```

The undirected chain with unit edge weights maps node values (1, 2, 3) to
neighborhood totals (2, 4, 2). Endpoints are mathematical node labels, not native
ordinals. Self-loops, duplicate undirected edges and unknown nodes error;
supplied edge order is retained for numerical sums. Weights remain deferred and
representation unresolved until preparation. Graph and numerical source must
agree in their connected domain/representation; no implicit widening is added.

`selected_neighborhood_summation` accepts a Boolean selection and sums incident
weights only where the neighbor is selected. Isolated nodes yield zero.
The current `selected_neighborhood_mean` divides by total degree, including
unselected neighbors, and is therefore easy to misread as a mean over selected
neighbors. Propose the explicit name
`degree_normalized_selected_neighborhood_summation`, preserving its present
formula and zero-isolate rule. This is a proposed ergonomic correction, not a
change to the scientific operation or an implemented rename. It requires a
field domain; Integer inputs require explicit embedding before this operation.

Ready graph caches are immutable; repeated operations reuse adjacency. Explicit
clone/representation conversion creates an independent owner. Native ordinal
interoperability remains separate; no graph-owned worker pool is introduced.

User response: "Ok. Make sure that all labels are optional, but docs encourage
using labels whenever possible". Accept the graph usage direction and apply the
optional-label requirement across all public layers, not just graphs.

## Cross-cutting review: all labels are optional

### Accepted rule

Axis/argument names and custom element, component or node labels are optional.
Ordinary mathematical operations, declaration, late batch initialization,
observation and canonical persistence must remain fully usable without manual
labels. Documentation should encourage meaningful labels for readability and
error context and show the unlabeled alternative. Names never imply automatic
axis alignment, unit compatibility or physical-frame identity.

### Consistent construction proposal (not implemented)

Make the axis name an optional builder step instead of a required constructor
argument. Retain explicit custom-index/label constructors:

```rust
let node_axis = Axis::with_length(3)?;

let neighbor_graph = NeighborGraph::on_nodes(node_axis)
    .with_edges([[1, 2], [2, 3]])?
    .with_initializer(ones())?;

// Recommended when names communicate the model's meaning:
let named_node_axis = Axis::with_labels(["left", "middle", "right"])?
    .with_name("node")?;
```

Default mathematical element indices are 1 through n. An unnamed axis is
addressable by its one-based argument position; optional axis names are another
explicit selector, not an alternate alignment algorithm. Exact selector type
spelling remains to be reviewed. Native zero-based ordinals stay behind the
existing explicitly native boundary. Integer custom-index constructors likewise
must not require an axis name. Existing constructor signatures currently do
require names, so the snippet is the proposed breaking refactor, not runnable
current API documentation.

### Invariants and scope

- Names and custom labels may be supplied independently; named axes may still
  use default integer indices, and custom-index axes may be unnamed. Permit
  mixed named/unnamed axes in the same object.
- Optional names must be represented as optional metadata, not fabricated
  user-visible names or required empty-string placeholders. Duplicate explicit
  names within a scope that needs unique lookup still error; multiple unnamed
  axes are valid and distinguished by argument position.
- Axis selection, view construction, contraction, reductions, transforms,
  graph/space construction, destinations and observation need complete
  positional forms. Required arity/index/domain checks remain unchanged.
- Object/declaration identity, alias tracking, type consistency and late input
  binding do not depend on human labels. Unnamed persisted/batched inputs need
  schema-defined structural identities/positions; validate the schema rather
  than guessing by shape or process-local addresses. Optional names improve
  clarity but are not mandatory binding keys. Reordering unnamed structural
  fields is a schema change, not silently interchangeable input.
- Canonical persistence preserves the distinction between absent names, default
  integer indices and explicit labels. Missing names must not alter numerical
  results, representation selection or kernel performance.
- Error messages identify optional names when present and unambiguous
  mathematical argument/index positions when absent.

This records the user's requirement and a construction proposal only. Source
changes and end-to-end checks remain deferred until the module review finishes.

User response: "Next". Proceed with this optional-label rule as the review
requirement. The exact positional selector spelling remains to be reviewed.

## 7. Structure (continued)

### 7d. Spatial indexing (reviewed; no additional suggestions)

Assume `positions`, `lower_bounds`, `upper_bounds` and `cell_width` are deferred
objects defined earlier with attached sources. Labels are optional. The existing
spatial entry point needs neither public dtype parameters nor backend types:

```rust
let spatial_index = SpatialIndex::new(
    &positions,
    &lower_bounds,
    &upper_bounds,
    &cell_width,
)?;

let spatial_index_state = spatial_index.initialize(&execution_context)?;
let candidate_pairs = spatial_index_state.observe_candidate_pairs()?;
```

Positions have two ordered arguments: point then coordinate component. Bounds
are component vectors and width is a Real Scalar. These are structural roles,
not required literal axis names. Inputs bind jointly to one supported Real
precision (currently f32 or f64); incompatible native precision requirements
error rather than cast. Construction validates available signatures, preparation
resolves requirements without filling numbers, and initialization evaluates
inputs and compiles the cell cache under admission. The accepted late-source
model initialization route also applies when inputs arrive at task start.

Candidate pairs are unique unordered pairs of distinct points from the same or
adjacent cells, emitted in deterministic traversal order. Endpoints retain the
point axis's mathematical indices/labels; default unlabeled indices are
one-based. This is not a distance-filtered radius query: the caller applies its
metric/cutoff and must choose a cell neighborhood appropriate for that query.

The current implementation is nonperiodic. Coordinate wrapping alone does not
give a periodic minimum-image search. Outside coordinates are retained but their
bucket membership is clipped to the nearest boundary cell. Invalid bounds,
nonpositive/nonfinite width, malformed shapes, nonfinite coordinates and
unrepresentable capacities produce errors. Mathematical ready indices are
immutable snapshots of authoritative input owners; moving positions require an
explicitly updated/rebuilt index. A caller-owned native counterpart supports
reusable `rebuild` buffers and preserves buckets on invalid rebuild input.

`observe_positions` returns authoritative position observations. Explicit
representation copies rebuild memberships in the target precision without
rerunning initializer callbacks. Cache building/query execution is currently
CPU-only; no independent worker pool or physical interaction law is added.
This snippet uses existing method spellings; optional-label/inferred-domain
changes elsewhere remain pending. No implementation or new tests in this review.

User asked how many sections remained and then replied "Ok" after the count.
Continue to algorithm; no additional spatial-index suggestions were received.
This progression is not a separate approval of every implementation detail.

## 8. Algorithm

### 8a. Linear algebra (accepted direction; dense/sparse requirement added)

Require reusable factorization definitions to become shared numerical
dependencies of solves and deferred factor-component extraction. Correction
after inspecting the complete implementation: deferred `linear_solve` and
`least_squares` already exist at the end of definition.rs; the earlier chat
incorrectly said they require ready factors. The following solve grammar already
exists. Its current lowering captures the source Matrix and RHS in a separate
SolvePrimitive for each solve; shared numerical-factor identity/reuse within a
run remains the refactor requirement, rather than adding the solve spelling:

```rust
let stiffness_factorization = (&stiffness_matrix)
    .write_result_to(NewObject)
    .lu_factorization()?;

let displacement = (&stiffness_factorization)
    .write_result_to(NewObject)
    .linear_solve(&force_vector)?;

let displacement_state = displacement.initialize(&execution_context)?;
```

All definitions and inputs may be declared far earlier; the accepted model-level
late source binding applies. Initializing a root initializes its factor
dependencies once within that run; multiple solves in one run sharing one
factor identity reuse the numerical factors. Separate initialization calls
create independent runs and do not silently share mutable numerical state.
Ready objects retain the existing immediate/admitted operation grammar.
Changing an operator means explicitly constructing new factors for that updated
operator; retained factors remain a snapshot, not a hidden mutable cache.

For one-off solves the existing Matrix `linear_solve` operation remains the
shorter route, with the same destination prefix. Vector and Matrix right-hand
sides produce Vector and Matrix solutions; equation/unknown roles and ordered
index sets are checked independently of optional labels.

Core solve choices:

- `linear_solve`: square solve using full-pivot LU; singular systems error.
- `positive_definite_solve`: checked Hermitian positive-definite Cholesky solve.
- `lower_triangular_solve` / `upper_triangular_solve`: checked forward/backward
  substitution, including required triangular support and nonzero diagonal.
- `least_squares`: rank-thresholded minimum-norm solution through thin SVD.

Reusable decomposition methods and results:

| Method | Mathematical result/use |
| --- | --- |
| `lu_factorization` | Full-pivot LU, lower/upper factors, row/column permutations, repeated square solves |
| `qr_factorization` | Column-pivoted Householder QR, orthonormal column factor, upper factor, permutation, least squares under its rank contract |
| `cholesky_factorization` | Hermitian positive-definite lower factor and repeated square solves |
| `singular_value_decomposition` | Left singular vectors, descending singular values, right singular vectors adjoint; rank-thresholded least squares |
| `hermitian_eigendecomposition` | Verified symmetric/Hermitian input, Real eigenvalues and corresponding eigenvectors |
| `schur_decomposition` | Schur vectors and real quasi-triangular or Complex triangular form |
| `eigendecomposition` | General Complex eigenvalues/eigenvectors; Real inputs require explicit Complex embedding |

The same result-destination contract applies to supported factor extraction and
solves. Factors keep one fixed representation; Integer embedding, Complex
embedding, sparse-to-dense conversion and precision changes must be explicit.
Current qualified factorization algorithms are dense CPU f32/f64 and matching
Complex components. Convergence limits, assumptions, rank/pivot failures and
finite-result/residual validation produce contextual errors. Rank decisions
remain precision/scale dependent; no silent precision escalation is proposed.
Diagnostics report algorithm, dimensions, representation and optional estimated
rank, not a universal condition-number or residual certificate.

This section requires shared deferred-factor reuse and consistent component
extraction. The initial review overlooked the existing deferred solve methods;
the source correction was disclosed during the coordinate-map review. No
implementation changes, benchmarks or new tests were performed here.

User response: "ok". Accept the deferred-factor composition direction. Before
the next random-generation example was presented, user added: "make sure all
linalge ops work on dense or sparse representation. Educate users about which
to pick in docs".

### Cross-cutting addition: complete dense/sparse linear algebra support

This is a required target for the accumulated refactor, not a description of
current support. The current dense-only factorization restriction above remains
an implementation gap and must not be presented as completion of this request.

- Every public linear-algebra operation must accept both Dense and Sparse
  operands through the same operation names and result-destination grammar.
  Cover direct solves, reusable factorizations, decompositions, factor
  extraction, metrics and products; support mathematical mixed-input cases
  without implicit representation or domain conversion.
- Support compatible dense and sparse result destinations as well. Validate
  their structural/storage contracts before publication; the output's actual
  sparsity is not assumed from the input's storage. Inapplicable domains,
  invalid dimensions, singular square systems, convergence failures and
  resource limits still return specific errors.
- Select suitable internal algorithms for declared storage. Sparse input alone
  must not cause an Unsupported error or force the caller to clone the entire
  input into Dense before invoking the operation. Merely accepting sparse input
  and automatically allocating a full dense matrix does not meet this target.
- Preserve the no-silent-densification rule. Explicit result storage and declared
  working-storage requirements distinguish an inherently dense factor/result
  from an unwanted conversion of a sparse owner. If dense workspace is needed,
  expose its requirement and memory estimate during preparation, require an
  explicit dense-workspace choice, and enforce resource admission. Do not add a
  hidden dense fallback, change an existing owner or misrepresent dense
  workspace execution as a native sparse algorithm. Exact requirement-option
  spelling and algorithm/dependency choices remain for the consolidated plan.
- Sparse factorization may create fill-in, and full eigenvector/singular-vector
  results can be dense. Document those costs and do not promise sparse output,
  subquadratic memory or speed solely from sparse input. Preserve explicit
  choices and report unsupported scientific requests accurately while closing
  the representation-coverage gaps.

Documentation must include a practical selection guide and both representations
in examples. Dense is often appropriate for small/mostly filled matrices, full
decompositions and locality-friendly contiguous computations. Sparse is often
appropriate for large low-occupancy stencil/network operators and repeated
sparse products/solves, subject to fill-in and ordering. These are selection
guidelines, not universal thresholds or performance claims. Teach users to
consider dimensions, nonzero distribution, factor fill-in, workload/reuse and
measured runtime/peak memory; benchmark representative workloads instead of
prescribing one fixed density cutoff.

The later implementation gate must exercise every public operation with Dense
and Sparse inputs/destinations, compatible mixed storage, mathematical reference
comparisons, precision/domain rules, invalid requests and resource failure.
Compare scientifically justified numerical tolerances rather than assuming
different finite-precision algorithms have identical rounding. Do not mark
this added requirement complete while any representation/operation case is
untested or only has an implicit dense conversion.

User clarification: "Specific policies and algorithms will be picked by
performance later". Keep representation coverage, clear mathematical semantics,
explicit conversion/storage choices and correctness/error contracts as the
requirements now. Defer concrete dispatch policies, thresholds, pivot/reordering
strategies, backend implementations, workspace strategies and performance
recommendations until representative runtime/peak-memory measurements justify
them. The named mathematical decomposition requests (LU, QR, SVD, etc.) retain
their mathematical meaning; this clarification does not authorize substituting
a different requested operation, changing precision silently or silently
densifying an existing owner. Earlier selection-guide examples are provisional
intuition, not adopted dispatch rules or benchmark conclusions. Do not prescribe
a universal dense/sparse cutoff or commit to an internal sparse algorithm in
this API review. Final documentation should ground specific recommendations in
the later performance evidence.

No source changes or numerical tests were performed in recording this addition.
The random-generation module review is next and has not yet been shown.

User response: "Next". Resume the module review with randomness; implementation
algorithms and performance policies remain deferred as clarified above.

### 8b. Random generation and reproducible streams (accepted direction)

Use named distribution-parameter builders to match the earlier accepted
initializer grammar. The following is a proposed change to the current
`seeded_normal(identity, mean, standard_deviation)` function, not existing
compilable API. `experiment_seed` and `random_method` are explicitly supplied
application configuration; this example assumes a supported stateful method.
`component_axis` may be named/labeled or unlabeled.

```rust
let random_identity = ResolvedRng::new(experiment_seed, random_method);

let initial_velocity = Vector::on_axis(component_axis)
    .with_initializer(
        seeded_normal(random_identity)
            .mean(real!(0))
            .standard_deviation(real!(0.25)),
    )?;

// Later:
let velocity_state = initial_velocity.initialize(&execution_context)?;
```

Distribution parameters remain ordinary deferred mathematical Scalars. No sample
is drawn and no native precision selected at declaration. Required builder
parameters must be present before successful preparation/initialization;
invalid distributions are errors, including for empty output. Seed and method
are explicit reproducibility inputs; missing seed/method never trigger entropy
or an algorithm substitution. Entropy is an explicit fallible request.

Apply the named-parameter approach consistently to uniform, normal, exact
inclusive uniform-integer and Bernoulli recipes. Infer mathematical domains
without public per-object generic labels. Real probability remains Real even
for Boolean/Integer Bernoulli outcomes; mathematical codomain choices and source
representation constraints retain the accepted no-silent-conversion contract.
Document each distribution's finite-precision endpoint behavior; current indexed
affine uniform sampling can round to its upper endpoint and must not be
advertised as an exact half-open floating result interval.

Three distinct uses remain explicit:

- Seeded initialization: independent initialization replays from recorded seed,
  method, distribution, precision and layout; reinitializing is not continuation.
- Indexed stochastic evolution: `IndexedRng`, distribution recipes and explicit
  iteration/stream/item/component coordinates produce schedule-independent
  draws under the declared generator mapping. An ordinary authoritative Integer
  model counter can supply iteration through `with_iteration_counter`; advance
  it explicitly and include it in the run/checkpoint. No hidden host step mirror
  or automatic consumption order becomes scientific state.
- Already represented native buffers: a caller-owned NativeRandomStream keeps
  engines across `fill_slice` calls, which advance that stream. Current native
  methods/layout/distributions are explicit; failures preserve stream and output.
  This is optional interoperability, not required for mathematical objects.

Stream purpose labels are optional: explicit numeric identities are also
available. Documentation should encourage descriptive names while distinguishing
sequence-defining stream identity from cosmetic axis names. Same indexed seed,
method and coordinates intentionally identify the same draws; independent
purposes need distinct stream identities. Current purpose hashing is stable,
not collision-free; do not promise independent streams from arbitrary labels
without checking their actual identities. No automatic per-worker seed or
thread-schedule-based stream assignment is introduced.

Replay provenance includes generator method/version, seed, distribution,
precision, stream/layout mapping and indexed counters/coordinates or stateful
call shapes as appropriate. Do not promise cross-precision/cross-platform exact
floating samples solely from an equal seed. Canonical serialization remains
package-owned; native private stream engines are not currently serialized by
mathematical collection checkpoints. Preserve that current limitation until an
explicitly designed complete stream-state checkpoint contract exists.

Current NativeRandomStream APIs/recipes were read for these contracts, but no
new implementation, algorithms, performance tests or source changes were made.

User response: "Ok". Accept this random-initialization builder and explicit
replay/continuation direction; no further changes requested.

### 8c. Categorical state and histograms (accepted direction)

Assume `site_categories` is a deferred Integer-valued Tensor whose four site
values are 1, 3, 1, 2. No domain/representation generic is required in the
accepted surface. Axis name construction reflects the accepted optional-label
proposal; the `category_counts` operation itself exists today.

```rust
let category_axis = Axis::with_length(3)?
    .with_name("category")?;

let category_counts = (&site_categories)
    .write_result_to(NewObject)
    .category_counts(category_axis)?;

let count_state = category_counts.initialize(&execution_context)?;
assert_eq!(count_state.observe()?.native_values::<u8>()?, &[2, 1, 1]);
```

The declared category set is 1, 2, 3; the result holds exact counts in that
order. `with_name` is optional. Explicit integer index sets may also use signed,
non-one-based or descending category IDs. Current mathematical categorical
values are Integer; named category display labels need an explicit association
or result reindexing, not silent coercion of Integer values to strings.

Counts derive a lifetime bound 0 through the total population and select a
sufficient minimal Integer width once (u8 for population four). Their width is
independent of the input category-value width. The explicit `native_values<u8>`
observation above checks the manifested representation; it does not choose it
or cast it. A supplied destination may choose another sufficient fixed Integer
width; insufficient population capacity errors before publication.

Out-of-domain category values produce errors including mathematical source
coordinates. Empty input yields zero counts for declared categories; an empty
category domain rejects nonempty input. No floating-point counting or silent
promotion is introduced. Borrowed/new, supplied, consuming and retained forms
exist; in-place replacing the category field with a histogram is not an
admissible same-role operation.

Current `CountedLabels<L,C>` is a native interoperability owner: it validates
labels and counts once, then `replace` transfers one exact count locally without
rescanning the field. Updates prevalidate both balances and fail without
partial mutation. Its category IDs and site offsets are explicitly zero-based
native ordinals, not the mathematical convention above. Propose renaming this
type `NativeCountedLabels` so its role is unmistakable and public mathematical
objects need no native generic parameters. The native helper functions
`label_counts`, `validate_label_counts` and `replace_label` remain optional ABI
tools with the same exact-integer/error contracts, not prerequisites for the
ordinary Tensor histogram API. No new high-level counted-owner type or implicit
count-cache synchronization mechanism is proposed in this example.

These source methods and existing docs were inspected; no implementation or
numerical tests were changed during this review.

User response: "ok". Accept the categorical/histogram usage direction and
explicit native-boundary naming proposal; no further changes requested.

### 8d. Exact integer-weighted sampling (accepted direction)

Current sampling is the native `DynamicWeightedIndex<C>` helper. Propose a
non-generic deferred `WeightedDistribution` facade, matching the agreed
mathematical-object lifecycle and result-destination grammar:

```rust
let weighted_distribution =
    WeightedDistribution::from_weights(&category_counts)?;

let sampled_category = (&weighted_distribution)
    .write_result_to(NewObject)
    .weighted_sampling(&indexed_random, sample_coordinates)?;

let sampled_category_state = sampled_category.initialize(&execution_context)?;
let selected_category = sampled_category_state.observe()?;
```

All facade names and the sampling method above are proposals, not existing API.
`category_counts` is the earlier deferred vector of exact counts (2, 1, 1),
with category indices 1, 2, 3 or optional explicitly associated labels.
`indexed_random` is the earlier explicit IndexedRng. `sample_coordinates`
identifies iteration/stream/item/component for the draw; it may use a numeric
stream identity or a descriptive purpose name. It is explicit sequence metadata,
not a label requirement. Identical requests replay the draw; an iteration or
item coordinate must deliberately change to request a new indexed draw.

The mathematical selection probability is w_i / sum(w), hence 1/2, 1/4, 1/4
for this example. Sampling remains exact in integer mass; it does not normalize
through floating values, round fractional weights or silently cast types. This
section does not introduce a fractional-weight distribution contract.
Returned results are mathematical item indices, including custom labels when
present, rather than exposing zero-based storage ordinals. Selected-index
results are structural indices; do not force a string label into a numerical
Scalar or a native per-element dynamic numeric wrapper.

Weights are nonnegative Integers; zero-weight items are never selected. A zero
total cannot define a sampling distribution and produces a contextual error.
Negative weights, invalid requests, unsupported random methods and insufficient
fixed arithmetic capacity error rather than wrapping, floating conversion or
silent rebinding. Resolve lifetime requirements for totals/index summaries
before materialization, including proof of an adequate fixed total capacity.
Internal summary storage does not change the input weight owner's binding.

Retained distributions should support explicit checked weight replacement and
weight transfers, preserving total on transfers and preserving state on failure.
Excluding an item removes its entire weight from that particular sampling
request without silently mutating the distribution. These changes use the
agreed result/ownership contract; precise facade update/exclusion method
signatures remain part of the consolidated design. Validate cached structures
against the same authoritative weights; no unrestricted mutation may silently
make a sampling cache stale. Deferred dependencies initialize once per run;
independent runs do not accidentally share mutable selection state.

The native implementation currently provides linear-time construction and
logarithmic lookup/updates through a Fenwick index, exact selection and
exclusion, checked transfers at the native type maximum and no owned RNG/pool.
Keep those capabilities as optional native interoperability; propose the name
`NativeWeightedIndex` to make its ordinal/fixed-ABI boundary explicit. Ordinary
users should not need that helper or manually select native C. Internal
algorithm/policy choices for the new facade remain subject to later performance
evidence; this review does not promise a particular new implementation or
benchmark result.

Existing native source and qualification tests were inspected only. No new
source implementation, algorithm selection, numerical tests or benchmarks were
performed during this review.

User response: "OK". Accept the proposed deferred weighted-distribution facade
and explicit mathematical/native boundary; no further changes requested.

The subsequent ownership decision is accepted: each initialized distribution owns
an independent snapshot of its supplied weights. Later writes to the source
vector do not synchronize the cache. Ready distributions support explicit checked
replacement/transfer using the result-destination grammar; independent runs do
not share mutable state. Initialization, observations and canonical records
preserve this distinction. The source review above remains the record of the
original proposal, rather than a statement that the facade is still unimplemented.

### 8e. Coordinate maps and bases (accepted direction; LinearMap naming)

Map orientation is explicit without native type labels or compulsory axis names.
Assume source/target CoordinateSpaces and the ordinary coefficient Matrix were
declared earlier:

```rust
let coordinate_map = CoordinateMap::new(
    source_space,
    target_space,
    &transformation_matrix,
)?;

let target_coordinates = (&coordinate_map)
    .write_result_to(NewObject)
    .coordinate_transformation(&source_coordinates)?;
```

Coefficient rows are target coordinates and columns are source coordinates;
the map need not be square, invertible or orthogonal. Compatible ordered index
sets are checked by role, with no automatic name-based alignment. Map
metadata/coefficients use existing ordinary Matrix owners and binding machinery.
Physical frame identity, units, orientation and metric are not inferred from
labels. Same-space endomorphisms are allowed; optional labels never become
mandatory just to distinguish row/column positions.

For a square candidate generating map, its columns are candidate basis vectors
in the ambient/target space:

```rust
let basis = Basis::from_coordinate_map(&generating_map)?;

let basis_coordinates = (&basis)
    .write_result_to(NewObject)
    .coordinates_in_basis(&ambient_vector)?;

let reconstructed_vector = (&basis)
    .write_result_to(NewObject)
    .linear_combination(&basis_coordinates)?;
```

The two basis operations respectively solve for coordinates and form their
linear combination. They are already available on definitions as well as ready
states; no intermediate manual initialization is needed to declare them.
Numerical independence is checked at initialization in the selected precision
before publishing a valid basis/result; equal dimensions alone do not certify a
basis. Dependent or numerically unresolved candidate bases produce contextual
errors, not an implicit pseudoinverse or silent precision escalation. General
bases are supported without assuming orthonormality. Integer data require
explicit field embedding for basis solves, unlike a general Integer linear map.

Existing constructors/operation names are shown with the accepted inferred
domain surface. Dense/sparse linear-algebra support is inherited as a required
target, not a new claim that current basis factorization supports sparse input.
Reusable basis factors must share the same per-run numerical identity as other
deferred factor dependencies. Current basis initialization uses pivoted QR;
concrete future policy remains performance-driven as clarified by the user.

Ready maps/bases expose immutable coefficients so cached factorizations cannot
silently become stale. New coefficients require an explicitly new map/basis;
copies and consuming representation conversion preserve mathematical metadata,
and target-precision conversions revalidate rank. Diagnostics disclose the
actual rank decision and representation. These checks do not prove physical
meaning or an exact, representation-independent conditioning guarantee.

Source inspection also corrected the earlier blanket claim that deferred factor
solves do not exist (see 8a); the user was informed in commentary. No source
changes, numerical tests or benchmarks were performed here.

User asked: "What does coordinate map do". Explained that it is a Matrix with
declared source/target coordinate spaces, applying y = M x, and demonstrated
basis vectors (1, 0), (1, 1) mapping coefficients (2, 3) to ambient coordinates
(5, 3). A general map can be rectangular/noninvertible; an actual change of
coordinates is an invertible special case describing the same vector in two
bases. Proposed the more rigorous name `LinearMap` for the general object.
User response: "Ok". Record LinearMap as the preferred naming direction and
carry that meaning through constructors/docs in the consolidated refactor.
Earlier CoordinateMap spellings remain historical examples of the current API.
No new specialized physical-frame or coordinate-change type is approved by this
naming decision alone.

### 8f. Fourier transforms (accepted direction; terminology requirement added)

Show a Real signal's Complex half-spectrum and its inverse. `sample_axis` is the
original signal axis; `frequency_axis` has floor(N/2)+1 entries for positive
signal length N. Both may be unnamed; the example uses optional descriptive
names already attached to the signal/spectrum axes. Explicit codomain requests
state the mathematical Real/Complex change, not a native precision selection.

```rust
let spectrum = (&signal)
    .write_result_to(NewObject.codomain::<Complex>())
    .discrete_fourier_transform(
        "sample",
        frequency_axis,
        FourierNormalization::InverseByLength,
    )?;

let reconstructed_signal = (&spectrum)
    .write_result_to(NewObject.codomain::<Real>())
    .inverse_discrete_fourier_transform(
        "frequency",
        sample_axis,
        FourierNormalization::InverseByLength,
    )?;
```

Propose `InverseByLength` as a clearer name for current `FourierNormalization::Inverse`.
It divides only the inverse by N. `Unnormalized` scales neither direction, so
round-trip scale is N; `Unitary` scales each direction by 1/sqrt(N). Choice is
explicit on every transform and defines mathematical behavior, not a
performance policy. This enum spelling is proposed, not implemented. Existing
named-axis methods must gain the agreed one-based positional selector form;
exact selector spelling is still pending, so no invented positional call is
presented as current API.

Definitions remain deferred and follow the accepted standalone/model batch
initialization lifecycle. DFT phase follows ordered sample positions; index
labels do not imply a timestep, physical origin or frequency grid. Other axes
are batched and preserved, including when transforming a middle argument. The
explicit inverse sample axis preserves the intended sample count and avoids
ambiguity between odd and even original lengths.

Preserve component precision through the Real/Complex change. Shapes, empty
transform axes, finite inputs/results and inverse-real spectral constraints are
validated. DC and even-N Nyquist entries require exactly zero imaginary
components under the present contract; invalid spectra error rather than being
silently projected to Real. Supplied mathematical destinations publish only
after a complete checked result and retain their fixed representation/storage.
No in-place rebinding between Real and Complex owners is introduced.

Prepared transforms currently cache immutable CPU plans after first admitted
initialization, with separate scratch/results for independent runs. Backend
plan handles do not escape the public facade. Source Dense/Sparse/compact
logical values are accepted; explicit result storage must represent the full
result. Compact storage does not guarantee sparse work or a sparse spectrum.
Concrete performance policies remain for later measurements.

Current scope is real-to-complex half-spectrum and its inverse; the public
wrapper does not yet support a full complex-to-complex transform. Do not imply
otherwise merely from the generic DFT method name. No new full-complex transform,
physical frequency helper or windowing policy was implemented in this review.

`NativeRealFourierPlan<R>` and its forward/inverse workspace helpers remain
optional already-represented interoperability. Unlike transactional mathematical
destinations, explicitly destructive native workspaces may be overwritten after
an arithmetic/output failure. Documentation must preserve that distinction and
describe lengths, required scratch, normalization and immutable shared-plan
cloning. Source/guide inspection only; no new tests or benchmarks were run.

User response: "Ok. Make sure you use math and physics convention for terms".
Accept the Fourier usage direction and apply the terminology requirement
throughout the public API/docs. Earlier suggested normalization enum spellings
remain subject to this terminology audit; user acceptance is not a requirement
to retain an invented term where an established unambiguous term exists.

## Cross-cutting review: mathematical and physical terminology

Use established mathematical/physical terms for public mathematical objects and
operations. Prefer `LinearMap` for a general linear map; reserve change of
basis/coordinates for the corresponding invertible same-vector interpretation.
Distinguish transpose from Hermitian adjoint, inner products from elementwise
products and tensor products, and exact category counts from normalized
probabilities. Qualify terms whose convention varies; do not invent terminology
solely to shorten a name. Preserve the user's clarity-over-concision rule.

Fourier documentation must state the actual DFT pair, exponent signs and
normalization factors. Discrete frequency-bin index k conventionally begins at
zero; that mathematical index is distinct from the agreed one-based positional
axis/element addressing default. Permit explicit frequency indices 0 through
floor(N/2) for a real half-spectrum. This is a mathematical-index choice, not an
implicit switch to native storage ordinals.

Distinguish ordinary frequency f from angular frequency omega = 2 pi f and state
their units. A physical frequency grid requires an explicit sample interval;
axis names alone supply no sampling rate, units, origin or physical model.
Likewise document the DC/zero-frequency and Nyquist cases rather than assuming
all spectrum entries have identical constraints. Where phase, orientation,
normalization or sign conventions differ across disciplines, provide formulas
and explicit choices rather than treating one convention as universal.

This is a naming/documentation contract. It does not choose new numerical
algorithms or performance policies. Audit earlier proposals during consolidation;
no source rename, convention change or new numerical test was performed here.

User response: "Next". Continue to the last public module, formulation/fields,
before consolidating the collected review comments.

## 9. Formulation

### Fields on a lattice (accepted direction)

A field associates scalar/vector/tensor values with sites of a Cartesian
lattice. Keep the familiar builder and result-destination grammar, with direct
pointwise operations that preserve the declared lattice:

```rust
let density = Field::on_lattice(lattice)
    .with_initializer(constant(real!(1.25)))?;

let scaled_density = (&density)
    .write_result_to(NewObject)
    .scalar_multiplication(&density_scale)?;

// Later:
let scaled_density_state = scaled_density.initialize(&execution_context)?;
```

The builder and direct Field arithmetic are proposed ergonomic additions.
Current constructors are `Field::from_initializer` and `Field::from_tensor`;
current pointwise arithmetic is performed through `values()` and written back
with `field_assignment`, rather than directly on Field result writers. Current
Field generic domain arguments are subject to the accepted inferred-domain
refactor. Do not present the example as already implemented.

The pointwise scaled result retains the same lattice and has independent result
identity under `NewObject`. Extend appropriate pointwise mathematical methods
through the common Tensor implementation rather than adding a second set of
kernels or requiring repeated manual unwrap/rewrap. Multi-field pointwise
operations must check compatible lattices, including periodicity, complete value
axes and bound representation; names alone do not establish compatibility.
Retain explicit mathematical domain-change and ownership/destination contracts.

`values()` borrows the ordinary Tensor definition/state sharing the field's
single numerical identity; `topology()` borrows the lattice. There is no second
field buffer, separate dtype binding or independent execution system. Tensor
views and field aliases share the same owner and checkpoint slot in one run.
Direct field operations must forward to specialized underlying kernels with
metadata checks outside element loops, and later qualification must measure the
claimed overhead rather than assume zero cost from the facade alone.

Scalar fields have only the leading lattice axes; vector/tensor-valued fields
have extra trailing component axes. `Field::from_tensor` remains an explicit
association path that validates leading topology axes and preserves identity.
Names/custom labels remain optional under the cross-cutting indexing decision.
The new builder must support declaring those component axes without a native
type annotation; exact convenience spelling is for consolidation. Current
implementation topology is Cartesian only; do not imply arbitrary manifolds or
continuous geometry from the general mathematical word field.

The same Field builder should support `declare()` for no early source and the
accepted `initialize_from` path for later data, including one model-level batch
initialization far from declaration. No dummy numerical values/zeros are needed
for declarations. Early `with_initializer` remains the convenience when the
recipe is already known. Type/shape/storage/alias validation and independent
run ownership use the shared contract.

Pointwise value arithmetic preserves the base lattice. Operations that remove
or transform lattice arguments must explicitly describe the resulting base
domain/result role rather than accidentally retaining invalid Field metadata.
Periodicity describes lattice adjacency; units, spacing, metric, boundary
conditions and evolution laws are not inferred. Physical fields' equations and
experiment scheduling remain in physics/application/Workflow respectively.
Use mathematical field-on-a-domain terminology while distinguishing it from an
algebraic scalar field (Real/Complex) wherever the word could be ambiguous.

Checked `field_assignment` retains destination topology, axes, storage and dtype;
invalid updates fail before ready-state publication. Explicit copies or
representation conversions retain topology and never silently rebind aliases.
Keep persistence on the canonical package-owned format, preserving both topology
and the authoritative Tensor identity. No source changes, numerical tests,
benchmarks or new artifacts were produced during this module review.

This is the final planned module example. Wait for user feedback before the
requested consolidated discussion of all collected suggestions.

User response: "agreed". Accept the Field builder, direct lattice-preserving
pointwise operations and shared Tensor ownership direction. The planned
module-by-module review is complete; proceed to the requested consolidated
discussion before implementation.

## Consolidated review decisions

This section is the current review outcome. Historical snippets above preserve
the discussion; do not treat rejected alternatives or the corrected deferred
factor-solve claim as the final contract.

### Accepted direction

1. **Numbers and objects.** Ordinary Vector, Matrix, Tensor, structure and model
   handles require no public scalar-domain generics. Infer domains from scalar
   intent, sources and graph constraints. Resolve representation once per ready
   owner, consistently across aliases. Otherwise unconstrained numeric
   components default to Real/f32 under the discussed contract. Native ABI
   sources retain their existing domain/precision. Integer bounds describe the
   lifetime requirement, not merely values seen during initialization.
2. **Kernel independence.** Native homogeneous buffers and specialized kernels
   remain the numerical representation. Solve graph constraints and dispatch
   outside element loops. Do not introduce per-element dynamic numeric wrappers
   or claim performance equivalence without measurements. Scalar-only use stays
   independent of tensor, algorithms and compute-backend requirements where it
   is today; higher mathematical layers use the shared compute contract.
3. **Declaration and initialization.** Builders declare mathematical signatures;
   `.declare()` finishes an input without dummy values. `.with_initializer`
   supplies an optional early recipe. Named progression/distribution parameters
   and ordinary functions make recipe composition readable; InitializerRecipe
   remains an optional reusable extension. Declaration may be far from launch.
4. **Late batch startup.** Prefer one
   `model.initialize_from(input_source, &execution_context)` call; the same
   method serves individual declared objects. Model schema handles input
   association and complete validation, independently of optional human names.
   A usable run is published only after successful numerical initialization.
   Independent calls create independent state. Explicit prepare remains for
   diagnostics/reuse, not mandatory ceremony in ordinary startup.
5. **Execution and effects.** Expressions/updates capture dependencies and
   written owners. Updates initialize directly; ordered/simultaneous tuples
   assemble steps without separate one-item collections/conversions. Initialize
   fills starting state; execute applies a retained step. Borrowing, consuming,
   supplied destinations and in-place results remain conscious choices through
   `write_result_to`; domain/storage changes are explicit. Preserve documented
   transactional ready writes and retained multi-step failure semantics.
6. **Indices and names.** All human-supplied labels are optional. Default
   mathematical indices/axis positions are one-based; explicit signed, zero-based
   mathematical bin indices or custom index sets remain available when the
   mathematics calls for them. Names/custom labels are independent optional
   choices. Every operation has a positional/indexed route. Names never cause
   implicit alignment or establish a metric, units or physical frame identity.
7. **Canonical persistence.** The package owns one versioned canonical format
   per supported object/dtype, with storage/topology/index metadata and checked
   restoration. Hide byte order. Use `prepare_serialization_to` and
   `prepare_deserialization_from` for explicit deferred I/O preparation.
   Application/Workflow chooses locations and timing; actual initialization
   binds values. Preserve native dtype unless conversion is requested.
8. **Representation coverage.** All linear-algebra operations must support
   Dense/Sparse operands and compatible destinations through the same API,
   including applicable mixed inputs. Preserve explicit conversions and resource
   admission. Concrete algorithms, dispatch/workspace policies and recommendations
   follow representative runtime/peak-memory evidence later. Sparse fill-in and
   inherently dense results must be taught accurately.
9. **Reusable mathematical work.** Deferred factor/basis dependencies should
   share one computed numerical factorization per identity/run. Deferred solves
   already exist; source inspection corrected the earlier contrary claim.
   `LinearMap` is the preferred general-map name, with source/target roles and
   no automatic physical interpretation. Numerical basis independence is checked
   at the selected precision.
10. **Randomness and selection.** Use named distribution parameters and explicit
    seed/method provenance. Distinguish seeded replay, indexed evolution and
    native advancing streams. Propose WeightedDistribution for deferred exact
    Integer-weighted sampling with explicit random coordinates and mathematical
    item indices; keep native weighted/count helpers visibly native. Maintain
    transactional count/weight changes without hidden stale caches.
11. **Fields.** Add Field builders and direct pointwise operations that preserve
    the lattice. Field and Tensor share one authoritative numerical identity;
    no second field buffer/type decision/execution system. Preserve explicit
    result roles for operations that change lattice arguments. Physical laws
    and experiment orchestration remain outside mathematical fields.
12. **Terminology and documentation.** Use established mathematical/physical
    names; explain differing sign, normalization, orientation and indexing
    conventions with formulas. For Fourier work distinguish frequency-bin index,
    ordinary frequency, angular frequency, sampling interval and units. Prefer
    meaningful optional labels in tutorials and show unlabeled equivalents.

### Concrete contracts to finish during consolidation

- Finalize one uniform axis-selector spelling for names and one-based positions,
  including duplicate-name/unnamed-axis diagnostics and all view/transform APIs.
- Specify source/destination and model-input schema types for canonical files,
  in-memory sources and recipes. Preserve unnamed structural identity and
  distinguish reading metadata, retaining encoded data and filling numbers.
- Finish deferred-factor identity/ownership and mutable count/weight-cache
  contracts so public facades share the same graph/runtime machinery.
- Audit all proposed operation/enum names against established terminology;
  normalization names must expose precise formulas. Rename dependent LinearMap
  constructors/docs consistently. These routine spellings do not reopen agreed
  mathematical/storage/ownership contracts.

### Known coverage gaps and implementation gate

Current dense-only factorization is an explicit required gap under the user's
new Dense/Sparse requirement. The current Fourier wrapper also lacks full
Complex-to-Complex transforms; that remains a disclosed coverage gap and is not
silently completed by renaming the real half-spectrum API. New facade examples
throughout this review are not proof of current implementation support.

Implement on the existing test branch only after the collected-review
discussion. Reuse frozen baseline results and provenance rather than rerunning
old baseline work. Validate new examples and independent feature layers, domain
inference, alias consistency, fixed-ready types, explicit conversions, canonical
round trips, late batch failure behavior, mathematical-index conventions and
contextual invalid-operation diagnostics. Exercise all linear-algebra
Dense/Sparse cases against appropriate references and scientific tolerances.
Measure initialization/dispatch cost separately from numerical throughput and
peak memory before selecting algorithms or claiming the zero-cost target.

Standing system-resource cap is 20%; preserve baseline assets and periodically
remove disposable artifacts. No source implementation or new numerical/
performance testing occurred in this review. The two review documents are the
only working-tree additions at this checkpoint.

## 2026-12-05: scalar walkthrough and automatic API reduction review

The walkthrough restarted from the qualified `114c9b4` surface. The first
numbered examples covered deferred Real literals, Integer lifetime bounds,
late Scalar inputs and native `ScalarValue`. The user accepted the first three
examples, then returned to the distinction between early and late initialization.
The original 379-entry count was exports plus operations, not independent API
concepts. Preserve these comments when rebuilding the remaining sequence.

Recorded decisions:

- Use the same declaration for early and late source attachment. The time a
  recipe becomes available does not determine when numerical execution happens.
- Attaching a recipe should mutate the existing declaration in place and return
  `Result<()>`. Do not require reassignment of a replacement handle. Preserve
  identity already referenced by equations.
- The accepted concise spelling is `set_initializer(...)`.
- Replace separate stored-source and supplied-source materialization methods
  with one `materialize(execution_context, optional_initializer)` method.
  `None` uses the stored recipe; `Some` supplies this run's recipe. Missing or
  duplicate sources error. A supplied recipe does not mutate the declaration.
- Keep preparation available for diagnostics and reuse. Initialization source
  selection must use a concrete boundary that keeps an ordinary unannotated
  `None` usable in Rust; do not require representation labels to fix inference.
- An early recipe is still deferred. Native `ScalarValue<R>` has a distinct
  already-represented, allocation-free contract that a uniform grammar must
  preserve.
- Before continuing manual examples, perform an automatic ergonomics pass to
  reduce the public API using merging, removal and composition. The resource
  ceiling is now the user-authorized 30%, superseding the earlier review's 20%.

The [automatic review](../../../docs/STAGED-API-REDUCTION.md) separates implemented
small reductions from larger consolidation proposals. It also records an error
in the earlier scalar snippet: the old implementation did not accept Scalar
expressions as initializer recipes. The correction now gives owned and borrowed
Scalar expressions the same independent-owner recipe semantics as tensors,
without changing existing numerical kernels. `set_initializer` and `materialize`
are recorded design decisions, not yet current library exports.

The user subsequently requested a fresh audit. The
[second audit](../../../docs/STAGED-API-AUDIT.md) supersedes the first pass's
remaining-merger recommendations. It prioritizes the unfinished accepted
lifecycle, incomplete conversion effects and exposed backend types; it rejects
removal counts as a success criterion. Its source and usage findings are review
recommendations, not additional user approvals. The manual walkthrough remains
paused at the scalar initialization discussion, with all comments preserved.

## 2026-12-05: approved uniform declaration and implementation

The user resumed the one-by-one examples at scalar initialization, then proposed
that every numerical object use `declare` with an optional initializer. None
leaves the recipe unbound; Some records it immediately; an unbound declaration
can receive its recipe later. After discussion the user instructed "Do it".

This supersedes the earlier materialize(context, optional_initializer) proposal:

- `declare(structure, Option<Initializer>)` is the common numerical declaration
  contract; Scalar has no structural arguments. Both forms defer filling.
- `set_initializer(recipe)` attaches once in place, preserving identity and
  accepting ordinary custom, one-shot and borrowed InitializerRecipe values.
- `materialize(context)` creates an independent owner. Prepared plans use
  argument-free materialize; models use materialize(inputs, context) for one
  complete run-local batch without mutating reusable declarations.
- The concrete optional source makes bare None inferable. Canonical built-ins
  pass directly; expression and other built-in recipes use .into() inside Some.
  This wraps their description and does not cast numbers. The Rust inference
  constraint and this spelling were explained before implementation.
- Declarations reject duplicate attachment, changed signatures and mathematical
  dependency cycles; preparation snapshots configuration before execution.
- Root numerical roles include Scalar, Vector, Matrix, Tensor, Field,
  NeighborGraph, LinearMap, Basis, Factorization, WeightedDistribution and
  SpatialIndex. Derived expressions keep their mathematical operation methods;
  native interoperability owners retain immediate explicitly typed contracts.
- The old public builders, on_axis/on_axes/on_lattice/on_nodes entry points,
  from_initializer shortcuts and initialize/initialize_from lifecycle spellings
  are removed. Existing-object role adapters keep deliberate identity sharing.
  Explicit per-run prepare_from remains available for diagnostics and reuse.

The [declaration contract](DECLARATION.md) is authoritative for the implemented
grammar. The manual review remains at entry 3 until the user advances; its
comments are retained for discussion at the end. Source/catalog qualification
records the actual verification separately from historical performance evidence.

## 2026-12-05: approved separate declaration and literal recipes

The user restarted the walkthrough from its first entry and questioned the
`.into()` in ordinary scalar initialization. After the explanation of the
concrete optional source boundary, the user proposed always declaring an object,
then calling `with_initializer`, with literal macros returning recipes. The
assistant presented that grammar, its in-place semantics and inline-constant
support. The user instructed "do it".

This approved revision supersedes the optional-initializer declaration above:

- Every numerical root uses `declare(structure)` with no optional source.
- `with_initializer(&mut self, recipe) -> Result<()>` attaches once in place.
  It preserves existing references and accepts built-in, custom and borrowed
  recipes directly, without `Some`, `None` or `.into()` at the boundary.
- `real!` and `integer!` return Initializer recipes. Runtime decimal constructors
  and literal-source descriptors belong to Initializer. A scalar recipe has an
  order-zero signature; `constant(...)` supplies an explicit array fill.
- Deferred scalar arguments accept Scalar objects or recipes, owned or borrowed.
  Existing objects retain identity, and adaptation performs no numerical copy,
  cast, precision selection or element-loop dispatch. Invalid shapes error.
- Initializer composition retains scalar recipes until graph construction, so
  reusable recipes can initialize independent f32/f64 objects. Existing Scalar
  parameters retain their own shared identity and constraints. Invalid parameter
  signatures error when the containing recipe is defined or attached.
- Fresh, unshared initializer results with compatible requirements use the
  declared owner's allocation slot;
  existing objects and aliases preserve independent copying. The original
  two-array identity/admission test guards against an extra initialization owner.
- Materialization, fixed ready-owner representations, configuration snapshots,
  duplicate/cycle errors and complete per-run model inputs retain their contracts.

The [current declaration contract](DECLARATION.md) and executable tutorial teach
this grammar. The manual walkthrough remains at entry 1; the earlier comments
and the new proposal are retained for discussion at the end. The
[verification record](qualification/recipe-grammar/20261205T235253602586Z/README.md) separates this API migration from earlier
performance and device campaigns.

## 2026-12-06: in-place materialization and effect audit

At walkthrough entry 4 the user asked whether materialize could take effect on
the same object instead of returning another type, then agreed and instructed:
"Fix this and do a whole crate audit: what should take effect in place, and what
have to return a new value". This authorizes the lifecycle implementation and
whole-crate review; the walkthrough stays paused at **4 / 373**.

- Ordinary object/program materialize now takes `&mut self` and returns
  `Result<()>`. Observation and retained execution remain on the same public role.
- Aliases observe one shared owner, fixed representation and later retained
  writes. Duplicate/reentrant initialization and conflicting bindings error.
  Failed initialization publishes no partial batch; corrected sources can retry.
- Independent-run factories are explicitly named instantiate; prepared checkpoint
  restoration is instantiate_from_checkpoint. These return new owners and retain
  advanced specialized State types. They neither reset nor snapshot a live run.
- Initializer attachment remains in place. Consuming builders, independent math
  results, deferred commands, preparation, views and snapshots retain intentional
  returned values. Explicit ready destinations mutate the selected owner.
- Complete staged graphs precede in-place materialization. A new in-place graph
  containing a live identity errors instead of silently replaying its recipe;
  retained execute continues the original run.

The [effect contract](EFFECTS.md), [source review](EFFECT-AUDIT.md) and complete
signature ledger record the decisions. All preceding user comments remain
collected for discussion at the end; this change does not advance the review.

## 2026-12-05: representative categories and declaration-first representation

After implementation of in-place materialization, the user requested one
representative per shared API grammar rather than a literal review of every
export. The sequence became 24 categories; declaration/materialization was
already covered, and the native arithmetic example represented category 2.
The user's "ok" is retained with that presentation. At category 3, the user
proposed: "::declare should be the universal entry point. native representation
needs to be a follow up method." The proposed grammar was accepted with "agreed".

Ordinary mathematical roots use declare, optional with_representation, in-place
with_initializer and in-place materialize. Typed input attaches through the same
boundary and retains its dtype; representation selection does not select eager
execution. Existing ScalarValue constructors remain advanced ABI/kernel
interoperability. The object layer already implements these contracts; this update
makes the ordinary/advanced distinction explicit in current examples and docs.

The user then instructed "settle the rest of categoried unaffected by this
change". [API-CATEGORIES](API-CATEGORIES.md) records categories 3–24 as settled
under their existing approved contracts, without claiming individual presentation
of every remaining example. All previous comments and historical presentations
are preserved. No further walkthrough of unchanged overloads is required.

## 2026-12-05: construction refactor implemented

The user's "ok. refactor" authorizes implementation of the settled construction
contracts. Scalar/Vector/Matrix/Tensor now share a closed declaration function and
an exact-signature, lifecycle-checked atomic attachment path. The obsolete private
ObjectBuilder and frontend attachment duplication are removed. Compound roles
continue to delegate to their authoritative numerical objects.

Advanced direct native values move to the explicit `scalar::native::ScalarValue`
boundary. The ordinary `scalar` namespace no longer exports that alternate
construction type; no compatibility export is retained. Payload layout, native
arithmetic, representation policy and independent scalar-only availability remain.
Current examples/consumers are migrated. The Workflow math consumer also replaces
stale pre-declaration construction and initialize calls while keeping its recorded
series model, precision and independent-run semantics.

The settled contracts in categories 3–24 remain unchanged. Qualification records
static/default-feature checks, existing CPU regressions, frozen verification and
the repeated Workflow fixture separately from historical GPU/performance work.

## 2026-12-05: minimal API correction and category restart

At category 2 the user challenged the remaining try_from_native example, required
one initializer attachment method and one representation-selection method, and
stated: “we aim for minimal api, in exchange for needing composition”. The user
then authorized automatic review/correction followed by restarting category 1.
This supersedes the earlier advanced native exception.

The public native owner, native input factories, redundant compound construction
helpers, per-rank encoded-source factories and direct root/model launch shortcuts
are removed. Ordinary raw values, buffers, indexed entries and encoded frames
attach through with_initializer; their format validates the independently selected
representation. Prepared plans retain independent-instance construction. Raw checked
kernel traits and all mathematical operation families remain available.

[Qualification](qualification/minimal-api/20261206T054534042390Z/README.md) records the corrected surface and checks.
The revised manual sequence is **1 / 24**, awaiting the user’s comment. Every
preceding comment remains retained for discussion after the representative review.


## Completed representative review: 2026-12-06

The user accepted all 24 categories in the final review round and explicitly
requested implementation. The accepted changes supersede historical snippets
above; the historical record is preserved without rewriting earlier proposals.

1. Describe each mathematical operation first, then finish with `write_result_to`.
   Keep mandatory explicit destinations and defer codomain-dependent checks until
   completion. Pending descriptions cannot execute, initialize or observe.
2. Accept existing identities or deferred recipes where operand axes are
   unambiguous. Add exact-token rectangular `real!`/`integer!` arrays. Preserve
   existing objects instead of using the copying initializer adapter. Reject
   ragged shapes, ambiguous free indices, implicit broadcasting and silent casts.
3. Keep CoordinateSpace, Basis, LinearMap and MetricTensor independent. Add map
   composition, basis transformations, explicit metric geometry and adjoints.
   Nondegenerate indefinite metrics permit pairings; ordinary norms require
   positive definiteness. Conjugate transpose retains its ordinary matrix meaning.

The core contract remains one declaration route, one initializer attachment and
one explicit representation selector. Initialization can remain far from the
model declaration and arrive in a batch. Labels remain optional and recommended.
Workflow owns orchestration; users see no backend library types or transfers.

The category-14 explanation was corrected during review: sparse/compact sources
can stay sparse/compact. The existing dense factorization provider requires
explicit dense *working storage*, not mandatory source conversion. Its permission
and byte estimates are documented in WORKING-STORAGE.md. Stale lifecycle names,
removed helpers and the canonical schema description are corrected with this round.

Current grammar and semantics live in [the minimal API contract](MINIMAL-API.md),
[effects](EFFECTS.md), [the tutorial](TUTORIAL.md) and
[linear geometry](LINEAR-GEOMETRY.md). Qualification for this implementation is
recorded separately from the earlier review/benchmark evidence.

Completed implementation and verification: [category-review qualification](qualification/category-review/20261207T051404000707Z/README.md).
