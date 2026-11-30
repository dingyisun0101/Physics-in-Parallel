# Design philosophy: intention-revealing interfaces

Our APIs prioritize clarity at the point of use. Prefer a name with one precise
meaning over a shorter name that requires the reader to guess. This applies to
methods, types, arguments, variables, examples, errors and documentation.

This is the principle of **intention-revealing interfaces**: public names explain
purpose and observable effects without requiring knowledge of implementation.
Domain-Driven Design calls the vocabulary shared by users, code and documentation
a **ubiquitous language**. We adopt these principles for the staged stack.
[Eric Evans's DDD reference](https://www.domainlanguage.com/wp-content/uploads/2016/05/DDD_Reference_2015-03.pdf#page=27)
describes both principles.

The [Swift API Design Guidelines](https://www.swift.org/documentation/api-design-guidelines/)
express our naming priority directly: "Clarity is more important than brevity."
Established mathematical terminology and Rust ownership conventions supply the
technical vocabulary. Additional words should remove ambiguity or communicate
meaning; length alone does not make a name clear.

This document records the naming principles for the staged family. The
[math design](STAGED-MATH.md) distinguishes agreed contracts, planned API sketches
and remaining implementation specification. Existing published PiP signatures and
implemented `staged-compute` APIs retain their documented behavior.

## Name the mathematical operation precisely

Use a mathematical term in its accepted meaning. For example:

| Operation | Mathematical name |
| --- | --- |
| Addition of scalar quantities | `scalar_addition` |
| Addition of tensors with compatible shapes | `tensor_addition` |
| Entrywise multiplication | `hadamard_product` |
| Matrix composition | `matrix_product` |
| Tensor product | `tensor_product` |
| Contraction over specified tensor axes | `tensor_contraction` |
| Complex conjugation followed by transposition | `hermitian_transpose` |

Document axes, conjugation conventions and admissible domains when the name
alone cannot determine them. Use recognized terms such as `sine` and `eigenvalue`;
invented explanatory phrases can make familiar mathematics harder to recognize.
The planned math API uses named methods for arithmetic and algebra.

## State where a result belongs

Every mathematical operation in the planned API requires an explicit result
destination. The agreed selector is `write_result_to`:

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
```

These are planned API sketches; `staged-math` is not implemented yet. `NewObject`
declares an independent result, `ThisObject` declares an in-place update, and an
explicit destination declares writing into that object. For deferred objects,
these calls describe work to perform later. Binding and numerical execution
remain separate lifecycle events.

The selector produces a single-use typed adapter. A mathematical operation
consumes that adapter; the next operation requires another destination choice.
The choice is encoded by types and borrowing rather than a persistent mutable
mode flag. Numerical loops remain specialized.

Use **out-of-place operation**, **in-place operation**, and **destination-passing
style** when discussing these implementation patterns. Ownership and borrowing
describe access to inputs and destinations. In-place operations also borrow,
so `Borrowed` does not clearly mean an independent result. Destination-passing
style is established compiler terminology; see
[MLIR's bufferization documentation](https://mlir.llvm.org/docs/Bufferization/#destination-passing-style).

## Keep domain, representation and destination distinct

| Term | Meaning in the staged stack |
| --- | --- |
| Mathematical domain | The kind of values, such as Integer, Real, Complex or Boolean. |
| Codomain | The mathematical domain of an operation's result. |
| Numerical representation | A machine representation such as `i16`, `f32` or `f64`. |
| Accumulation representation | The representation used to combine reduction contributions; distinct from source storage and multiplication precision. |
| Representation binding | Resolving an object's representation once for its initialized instance. |
| Definition | A reusable description of values, dependencies and operations. |
| Initialization recipe | A description of how initial values will be produced. |
| Preparation | Resolving requirements, checking available metadata and selecting implementations before filling numerical state. |
| Initialization | Creating ready state, including allocation, decoding and filling as required. The ordinary initialization call can include preparation. |
| Execution | Performing prepared numerical operations. |
| Result destination | The object that receives an operation's result. |
| Shape | Ordered dimension lengths, independent of numerical representation and device placement. |
| Tensor axis | One mathematical index slot, in declared order; distinct from a vector component label or a memory stride. |
| Logical element index | A member of an object's declared index set; distinct from a flat storage offset. |
| Physical coordinate | A position in a declared geometry; obtaining a value between sampled sites requires a specified sampling operation. |
| Broadcasting | Explicit repetition across specified axes; it does not authorize numerical casts or overlapping writes. |
| Storage layout | The organization of elements, such as dense or sparse storage. |
| Device placement | The CPU or GPU assigned to supported work and its data. |
| Observation | Obtaining selected results, with required synchronization and readback managed by the backend. |

Codomain constraints compose with destination selection:

```rust
let quotient = (&integer_numerator)
    .write_result_to(NewObject.codomain::<Real>())
    .scalar_division(&integer_denominator)?;
```

This requests a Real result. It does not select `f32` or `f64`. An in-place update
must preserve the receiver's bound domain and representation; a supplied
destination must satisfy its own binding. Separate objects may use different
representations when the operations connecting them permit it.

Prefer **representation binding** and **initialization** when explaining these
specific events. When discussing materialization, say what is materialized: ready
state, an encoded input or a host observation. The broad word *manifestation*
alone does not identify which event is intended.

Public tensor indexing describes the mathematics and physics. It must not expose
row-major or column-major storage as a mathematical convention. Matrices use
row/column order; tensors preserve their declared index order across backends.
Logical index sets, physical coordinate maps and storage offsets are separate
concepts. The [axis contract](STAGED-MATH.md#axes-explicit-selection-and-mathematical-order)
records the approved semantics, including one-based defaults and explicitly
declared alternative index sets.

## Preserve Rust's ownership vocabulary

Name shared access as a **view** and independent values as a **copy**. Creating a
view declares borrowing rather than a numerical result, so it does not use
`write_result_to`. A view preserves logical indices and representation; selection
does not silently reindex. The [view/copy contract](STAGED-MATH.md#views-copies-and-storage)
records the approved identity, selection, lifetime, deferred-access and independent
copy semantics. Public signatures remain planned.

Follow the [Rust API naming guidelines](https://rust-lang.github.io/api-guidelines/naming.html)
for casing and conversion names. In particular, `into_` conveys consumption of
ownership. Writing into a supplied object uses `write_result_to`; consuming a
source during representation conversion is a different operation.

Keep consuming conversion and independent converted copies explicit. A conversion
creates a newly bound object, preserving the current values according to its
conversion policy. A ready object has no mutable representation setter.

Numerical casts must never be silent. State explicitly when conversion is
required, which source and target representations participate, and what numerical
information the conversion may change. Encoded inputs retain source dtype;
automatic backend transfers preserve representation. The
[conversion rules](STAGED-MATH.md#explicit-conversion-rules-and-diagnostics)
distinguish first binding from conversion. Implicit casts, including lossless
widening, are errors; successful explicitly requested conversions follow their
documented policy without an additional warning merely for converting.

## Review the complete use case

Resolve routine API choices directly from the agreed philosophy and contracts.
Do not turn each obvious naming, composition or validation choice into a separate
approval round. Document the resulting rules for users. Escalate decisions with a
real mathematical, scientific, ownership, architectural or performance tradeoff,
or a material departure from an agreed contract. Verification may reveal such a
tradeoff; a routine signature choice by itself does not.

Examples use descriptive names such as `integer_numerator`, `state_values` and
`destination_values`. Conventional mathematical symbols remain useful in
equations; application examples should reveal the role of each value.

Review names in complete expressions and realistic initialization, execution and
observation examples. A reader should be able to determine the mathematical
operation, affected objects, permitted domain changes and lifecycle event without
reading internal code. Errors should identify the incompatible objects or
constraints and the stage at which they were detected.

Public mathematical and physical APIs expose our vocabulary. Backend implementation
names, worker-pool machinery and transport details belong in backend documentation
unless a user needs them to make an execution decision. Users choose meaningful
requirements; the backend handles the required data movement.
