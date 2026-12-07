# Minimal API through composition

The user-approved rule is a small set of orthogonal public primitives. A convenience method is justified only by a distinct capability or a correctness invariant; abbreviations belong in examples. This supersedes the previous advanced native constructor exception.

Numerical roots declare their mathematical structure. Only `with_representation::<R>()` imposes an explicit initial representation requirement, and only `with_initializer(recipe)` attaches a numerical source. Recipes may be composed, reused and attached far from declaration. Real defaults remain f32; integer lifetime bounds may supply the established minimal-width policy. Source encoding and callback ABI metadata validate the selected width and never choose it. Mismatches report errors before numerical publication.

`materialize` changes the declared object in place. Independent runs compose `prepare` with the prepared plan's `instantiate`; model runs compose `prepare_from` with that same factory. Mathematical operations retain explicit destinations and their existing numerical rules.

## Corrections

- Remove public ScalarValue/native construction, rather than moving an exception into another namespace. Keep raw checked capability traits independently usable. Preserve the old kernel assertions as private tests.
- Replace native scalar/buffer/indexed-entry input factories with recipes accepted directly by the one attachment method. From conversions only erase recipe construction types for heterogeneous batches.
- Stop typed source, sparse-source and host-callback metadata from imposing a target representation. Keep exact source dtype validation and contextual numerical diagnostics.
- Remove direct object instantiate conveniences and the model-level prepare-and-instantiate abbreviation.
- Replace redundant weighted-distribution, coordinate-map, basis, spatial-index and ordinal-graph construction conveniences with declare + initializer composition. Keep private validation helpers narrow.
- Encoded data implements the common recipe contract; remove per-rank source-to-object factories and share source conversion recipes.
- Remove CoordinateSpace.vector, another combined declaration/attachment shortcut.
- Preserve live mutation, independent conversion, ordered/simultaneous execution, borrowed role views, storage capabilities and canonical structural persistence where their effects differ. No numerical algorithm, cast policy, reduction order or frozen baseline producer changes.

## Category audit

1. Declaration: one entry/representation/attachment grammar, independent of attachment time.
2. Scalar operations: public native owner removed; mathematical operations keep explicit destinations. Raw checked traits are a runtime-free kernel boundary.
3. Deferred operations: construction describes work; initialization and update execution remain separate effects.
4. Conversion: lossy/exact and borrowed/consuming requests have distinct failure/ownership contracts.
5. Indices: keep mathematical labels and one-based defaults; named/progression/length index sets have distinct storage and validation needs.
6. Views: preserve shared identity and checked exclusive/disjoint capabilities.
7. Initializers: compose mathematical recipes; typed ABI/encoding facts validate independently selected representations.
8. Extensions: one InitializerRecipe protocol; callback return values are ordinary Rust values checked before publication.
9. Batch inputs: associate sources only through with_initializer; preserve whole-batch completeness and alias checks.
10. Preparation: one factory on prepared plans; no duplicated direct object factory.
11. Retained updates: preserve ordered versus simultaneous reads and transactional writes.
12. Observation: snapshots and stored/logical traversal have distinct effects and cardinality.
13. Persistence: retain canonical structural restoration and explicit external-I/O effects; loaded definitions still require ordinary binding/materialization.
14. Storage: keep dense/sparse/compact mathematical capabilities and explicit workspace requirements.
15. Algebra: retain distinct mathematical methods, rank/axis validation and explicit destinations.
16. Factors: preserve reusable factors, failure diagnostics and solver conditions.
17. Fourier: preserve sign, normalization and workspace/borrow semantics.
18. Randomness: preserve explicit seed/method/counters and retained stream state.
19. Categorical/weighted tools: preserve exact histogram/transfer invariants and distinct change receipts.
20. Graphs/spatial tools: new numerical roots use declare + initializer; plans and mutable cache interfaces retain distinct workspace, rebuild and counter contracts. They are algorithm capabilities rather than numerical-root declaration shortcuts.
21. Fields: preserve topology and one authoritative tensor identity, including borrowed role adapters.
22. Coordinates: new maps/bases declare spaces and attach coefficients through recipes.
23. Models: complete input preparation plus prepared-plan instantiation.
24. Environment: keep hardware discovery, resource admission and CPU/mixed placement separate from mathematical value initialization.

## Previous verification

The [qualification record](qualification/minimal-api/20261206T054534042390Z/README.md) records 464 CPU library/consumer tests,
91 doctests, 4 README examples, strict all-feature library/consumer/Workflow checks,
10 independent feature configurations and the repeated f32/f64 Workflow fixture.
The inventory contracts from 217 to 209 exports and 4,566 to 4,377 signatures and
associated items. All ResultWriter mathematical method families remain present;
checked scalar capabilities also compose through function application.

The default scalar layer exposes checked native capabilities without deferred
execution adapters. Those adapters are enabled with the deferred object layer.
Frozen baseline assets remain unchanged and are verified, not regenerated.
GPU execution and performance reports retain their earlier source scope; this
round checks CUDA compilation and changes no numerical algorithm or fold order.

The subsequent manual review accepted all 24 categories. Its three collected
changes are implemented below. Earlier comments and superseded presentations
remain historical evidence in [the review record](API-REVIEW.md).


## Describe the operation, then select its destination

Import `MathematicalOperations`. Borrow a source for an independent/supplied
result, borrow it exclusively for `ThisObject`, or pass ownership for a consuming
operation. Finish every operation with `write_result_to(destination)`:

```rust
# #[cfg(feature="cpu")] {
use staged_math::{MathematicalOperations,NewObject,real,scalar::Scalar,execution::ExecutionContext};
let mut temperature=Scalar::declare()?;
temperature.with_initializer(real!(273.15))?;
let mut heated_temperature=(&temperature)
    .scalar_addition(real!(2))
    .write_result_to(NewObject)?;
heated_temperature.materialize(&ExecutionContext::cpu()?)?;
assert_eq!(heated_temperature.observe()?.native_value::<f32>()?,275.15_f32);
# }
# Ok::<(),staged_math::Error>(())
```

The operation creates a typed `PendingOperation`. It owns only its source access
and arguments; it performs no numerical work, binding or allocation. It cannot
be initialized, observed or executed. Destination selection completes validation,
including a requested codomain, and returns the existing deferred expression,
owned update command or checked ready result. The old destination-first adapter
is private implementation machinery and has no public constructor or trait.
Completing ready operations retains their transactional failure rules. These
adapters use static dispatch; they add no per-entry type or destination branch.

## Infer operands where the mathematical signature is determined

Deferred operations accept an existing object or initializer recipe where the
receiver and explicit arguments determine the complete operand index signature.
This covers pointwise tensor/vector/matrix arithmetic and inner products, graph
neighborhood values, per-vector scalar multiplication, matrix-vector application, coordinate
maps and field values. Existing objects keep their identity; custom recipes use
`InitializerRecipe` and normally need no operand-specific implementation. Fields
also validate existing operands' topology and periodicity; fresh recipes inherit
the receiver's topology. For `axis_scalar_multiplication`, the scalar recipe
has all indices remaining after removing the selected vector-component axis;
it supplies one scalar per vector, rather than one weight per component. Ready operations retain explicit initialized operands.

`real!([1,2])`, `integer!([1,2])` and rectangular nested forms are exact-token
recipes. They never select a native dtype. Entries follow declared index order;
rows are the first argument of a matrix. Reject ragged arrays, changed index
lengths and scalar-to-array broadcasting. Use `constant(...)` for an intentional
fill. Empty arrays have exactly their written shape. Matrix products and tensor
contractions still require explicitly declared operands when free indices cannot
be determined unambiguously. Explicit domain embedding and representation
conversion remain separate mathematical operations.

## Explicit linear geometry

[Linear geometry](LINEAR-GEOMETRY.md) assigns distinct roles to CoordinateSpace,
Basis, LinearMap and MetricTensor. Metrics are chosen explicitly; no space has a
hidden default geometry. Basis transformations, map composition and adjoints use
the same operation-first grammar and common manifestation machinery.

Completed implementation and verification: [category-review qualification](qualification/category-review/20261207T051404000707Z/README.md).
