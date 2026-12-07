# Representative API categories

The user requested representative examples for shared grammar rather than a
literal export-by-export walkthrough, then accepted declaration-first native
representation selection and instructed us to settle the unaffected categories.
The earlier settlement is preserved as history. The final review completed all
24 categories under the minimal composition contract; every category was accepted.
Earlier comments remain in [API-REVIEW](API-REVIEW.md).

## Current minimal grammar

The [minimal API audit](MINIMAL-API.md) supersedes the earlier native exceptions.
Every new numerical root uses `declare`, optional `with_representation`, and
in-place `with_initializer`. Input buffers, encoded frames and indexed entries
are recipes accepted by that one attachment method. Source format and callback
ABI do not select the object dtype. The public native scalar wrapper, native
input factories, redundant compound constructors and direct root/model
instantiate shortcuts are removed. Independent runs compose preparation with a
prepared plan's `instantiate`. Earlier review comments remain in API-REVIEW.

The manual category review restarts at 1 after qualification; previous settlement
does not stand in for approval of these revised examples.

## Category disposition

| Category | Contract retained or clarified | Disposition |
| --- | --- | --- |
| 1. Declaration, literals and materialization | declare, optional representation requirement, in-place recipe attachment and materialization | Revised category 1 awaiting comment |
| 2. Scalar arithmetic and destinations | Mathematical objects use explicit destinations; raw checked kernel traits create no alternate owner | Native wrapper removed; revised review pending |
| 3. Deferred expressions and commands | Construction describes work; materialization initializes the existing run; execute applies a retained update | Accepted in final 24-category review |
| 4. Domain/representation conversion | Explicit inclusion/cast; incompatible widths error; independent conversion does not rebind an owner | Accepted in final 24-category review |
| 5. Axes, index sets and selections | Mathematical labels, default one-based indexing, optional encouraged names, validated ordered axes | Accepted in final 24-category review |
| 6. Views and exclusive access | Borrowed capabilities preserve identity; mutable selections require checked exclusive/disjoint access | Accepted in final 24-category review |
| 7. Initializer composition | Recipes compose without filling numbers; all constraints resolve before numerical initialization | Accepted in final 24-category review |
| 8. Custom initialization | Existing InitializerRecipe contract; callbacks have explicit dtype/shape and failure responsibilities | Accepted in final 24-category review |
| 9. Batch sources and input schemas | Sources may be attached far from declaration or supplied as one validated per-run batch | Accepted in final 24-category review |
| 10. Preparation and independent runs | prepare captures immutable bindings; instantiate returns a new independent numerical owner | Accepted in final 24-category review |
| 11. Retained transitions | Ordered reads observe earlier writes; simultaneous reads use starting state and checked disjoint destinations | Accepted in final 24-category review |
| 12. Observation and traversal | Independent snapshots preserve mathematical roles and dtype; logical and stored-entry traversal remain distinct | Accepted in final 24-category review |
| 13. Canonical persistence | One validated canonical format; prepared I/O makes external effects explicit; decoding does not silently cast or bind dtype | Accepted in final 24-category review |
| 14. Dense, sparse and compact storage | Storage and dtype are separate requirements; one mathematical interface with documented algorithm/workspace support | Accepted in final 24-category review |
| 15. Tensor and matrix algebra | Named mathematical methods, explicit result destinations, checked axis compatibility and declared contraction order | Accepted in final 24-category review |
| 16. Factorizations and solves | Reusable factors and explicit solves; documented numerical conditions, diagnostics and failure contracts | Accepted in final 24-category review |
| 17. Fourier transforms | Explicit sign, normalization, axes and spectrum conventions; public grammar hides backend providers | Accepted in final 24-category review |
| 18. Randomness | Explicit method/seed/coordinates or retained stream state; no implicit entropy or silently restarted streams | Accepted in final 24-category review |
| 19. Categorical and weighted tools | Checked labels/counts, conserved replacement/transfer rules and meaningful change receipts | Accepted in final 24-category review |
| 20. Topologies, graphs and spatial indices | Mathematical structure and geometry remain explicit; cached native structures retain their rebuild contracts | Accepted in final 24-category review |
| 21. Fields | Topology/component structure with one authoritative tensor identity; no duplicated numerical owner | Accepted in final 24-category review |
| 22. Coordinate maps and bases | Explicit source/target spaces and mathematical map/basis operations | Accepted in final 24-category review |
| 23. Model templates | Reusable definitions accept complete run-local inputs; orchestration remains outside math | Accepted in final 24-category review |
| 24. Backend environment and resources | Explicit environment/admission configuration, CPU/mixed placement, coherent internal transfers and placement reports | Accepted in final 24-category review |

The [effect contract](EFFECTS.md) and [whole-crate audit](EFFECT-AUDIT.md) remain
authoritative for returned values, aliases and failure publication. Complete
staged graphs precede in-place materialization. The [coverage ledger](COVERAGE.md)
and operation guides remain authoritative for supported combinations; settled
grammar does not imply a new algorithm, GPU capability or performance guarantee.

The final representative review accepted all 24 categories. Collected changes
are described in [the review record](API-REVIEW.md#completed-representative-review-2026-12-06)
and the [current minimal API contract](MINIMAL-API.md).
