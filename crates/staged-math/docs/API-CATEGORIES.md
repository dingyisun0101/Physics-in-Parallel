# Settled API categories

The user requested representative examples for shared grammar rather than a
literal export-by-export walkthrough, then accepted declaration-first native
representation selection and instructed us to settle the unaffected categories.
The table records that disposition. It does not claim that every category's
example was individually presented or that a new numerical campaign was run.
Earlier comments remain in [API-REVIEW](API-REVIEW.md).

## Declaration-first construction

Categories 1–2 share the [declaration contract](DECLARATION.md): ordinary numerical
roots start with the mathematical role's `declare(...)`. A required width follows
through `with_representation::<R>()`; an already typed source retains its dtype
through `with_initializer(input::native_value/values(...))`. Initializer attachment
and materialization act in place. Representation selection never selects eager
execution. `scalar::native::ScalarValue<R>` provides advanced native interoperability, including
the independent runtime-free scalar layer.

The construction refactor implements one closed declaration path for Scalar,
Vector, Matrix and Tensor and one atomic initializer attachment path. Compound
objects delegate to those numerical roles. The obsolete internal builder and
duplicated frontend attachment checks are removed.

Direct native construction now lives behind the explicit public `scalar::native`
boundary. The former `scalar::ScalarValue` export is removed; migrate advanced
imports to `scalar::native::ScalarValue`. Its transparent payload and immediate
checked arithmetic are unchanged. Numerical kernels, operation names, binding
policy, manifests and dependencies retain their existing contracts.

## Category disposition

| Category | Contract retained or clarified | Disposition |
| --- | --- | --- |
| 1. Declaration, literals and materialization | declare, optional representation requirement, in-place recipe attachment and materialization | Canonical construction clarified |
| 2. Immediate native arithmetic | Explicit destinations and checked arithmetic; native constructors serve advanced ABI/kernel interoperability | Ordinary construction clarified; native execution retained |
| 3. Deferred expressions and commands | Construction describes work; materialization initializes the existing run; execute applies a retained update | Settled, unchanged |
| 4. Domain/representation conversion | Explicit inclusion/cast; incompatible widths error; independent conversion does not rebind an owner | Settled, unchanged |
| 5. Axes, index sets and selections | Mathematical labels, default one-based indexing, optional encouraged names, validated ordered axes | Settled, unchanged |
| 6. Views and exclusive access | Borrowed capabilities preserve identity; mutable selections require checked exclusive/disjoint access | Settled, unchanged |
| 7. Initializer composition | Recipes compose without filling numbers; all constraints resolve before numerical initialization | Settled, unchanged |
| 8. Custom initialization | Existing InitializerRecipe contract; callbacks have explicit dtype/shape and failure responsibilities | Settled, unchanged |
| 9. Batch sources and input schemas | Sources may be attached far from declaration or supplied as one validated per-run batch | Settled, unchanged |
| 10. Preparation and independent runs | prepare captures immutable bindings; instantiate returns a new independent numerical owner | Settled, unchanged |
| 11. Retained transitions | Ordered reads observe earlier writes; simultaneous reads use starting state and checked disjoint destinations | Settled, unchanged |
| 12. Observation and traversal | Independent snapshots preserve mathematical roles and dtype; logical and stored-entry traversal remain distinct | Settled, unchanged |
| 13. Canonical persistence | One validated canonical format; prepared I/O makes external effects explicit; decoding does not silently cast or bind dtype | Settled, unchanged |
| 14. Dense, sparse and compact storage | Storage and dtype are separate requirements; one mathematical interface with documented algorithm/workspace support | Settled, unchanged |
| 15. Tensor and matrix algebra | Named mathematical methods, explicit result destinations, checked axis compatibility and declared contraction order | Settled, unchanged |
| 16. Factorizations and solves | Reusable factors and explicit solves; documented numerical conditions, diagnostics and failure contracts | Settled, unchanged |
| 17. Fourier transforms | Explicit sign, normalization, axes and spectrum conventions; public grammar hides backend providers | Settled, unchanged |
| 18. Randomness | Explicit method/seed/coordinates or retained stream state; no implicit entropy or silently restarted streams | Settled, unchanged |
| 19. Categorical and weighted tools | Checked labels/counts, conserved replacement/transfer rules and meaningful change receipts | Settled, unchanged |
| 20. Topologies, graphs and spatial indices | Mathematical structure and geometry remain explicit; cached native structures retain their rebuild contracts | Settled, unchanged |
| 21. Fields | Topology/component structure with one authoritative tensor identity; no duplicated numerical owner | Settled, unchanged |
| 22. Coordinate maps and bases | Explicit source/target spaces and mathematical map/basis operations | Settled, unchanged |
| 23. Model templates | Reusable definitions accept complete run-local inputs; orchestration remains outside math | Settled, unchanged |
| 24. Backend environment and resources | Explicit environment/admission configuration, CPU/mixed placement, coherent internal transfers and placement reports | Settled, unchanged |

The [effect contract](EFFECTS.md) and [whole-crate audit](EFFECT-AUDIT.md) remain
authoritative for returned values, aliases and failure publication. Complete
staged graphs precede in-place materialization. The [coverage ledger](COVERAGE.md)
and operation guides remain authoritative for supported combinations; settled
grammar does not imply a new algorithm, GPU capability or performance guarantee.
