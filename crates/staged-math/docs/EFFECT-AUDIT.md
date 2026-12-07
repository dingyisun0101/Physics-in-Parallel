# Crate-wide effect and return audit

This audit implements the user's request to make materialization act on its
receiver and review every public API's effect and required return value.
[EFFECTS](EFFECTS.md) is the user-facing contract. This report records the review;
historical qualification remains evidence for its captured revision.

The numerical counts below describe the earlier materialization audit, before
the completed category review. The current [public inventory](PUBLIC-API.md) and
[effect ledger](../../../tests/staged-math-consumer/public_effect_catalog.json)
govern the operation-first API. Shared MathematicalOperations methods are
inventoried once on their defining trait, with receiver capability bounds.
PendingOperation describes work; final write_result_to selects its destination.
The static completion audit preserves all 104 earlier operation families and
1,835 completion cases, and adds nine approved linear-geometry families.

## Earlier materialization audit: coverage and method

The all-feature rustdoc inventory contains **217 exported items and 4,566 own
signatures and associated items**, including generated ownership/precision
overloads. The [complete effect ledger](../../../tests/staged-math-consumer/public_effect_catalog.json)
classifies every recorded entry. Its
[checker](../../../tests/staged-math-consumer/audit_effects.py) checks coverage,
catalog identity, unit-returning materialization and value-returning independent
factories. Regenerate the public catalog before regenerating the ledger.

The ledger supports a source review; receiver syntax alone does not establish
numerical effects. In particular, consuming a PendingOperation description does not
consume its borrowed operand, a mutable view borrows rather than modifies
numbers, and a Copy scalar receiver can return a computed value. Standard Rust
and Serde protocols retain their documented language contracts.

## Reviewed families and decisions

| Layer / family | Acts on an existing identity or destination | Returns a distinct value or capability |
| --- | --- | --- |
| Domain, axes and selections | No numerical mutation | Index sets, axes, names, selections and validated mappings |
| Native scalar and numeric capabilities | Explicit ThisObject/supplied-output writes | Borrowed arithmetic results, domain inclusion, explicit conversion, moved values and failure-preserving conversion results |
| Initializers and raw input | Root with_initializer attaches once | Recipe composition, custom definitions and captured input descriptions; filling remains deferred |
| Scalar, Vector, Matrix, Tensor | materialize initializes the existing role; explicit commands execute writes | declare, mathematical results, preparation, observations and independent instantiate factories |
| Tensor layouts and storage | Explicit writes preserve the selected destination and fixed representation | Views/access capabilities, independent copies and explicit storage/representation conversion |
| Collections, updates and models | Collection/plan materialize and retained execute affect the existing run | Program composition, prepared plans, reusable model instantiation, checkpoints and independent restoration |
| Linear algebra and factorization | Ready supplied-output solves and explicit writes | Factorizations, solves, diagnostics and prepared algorithm requests; root factorization materializes in place |
| Fourier transforms | Supplied buffers are explicit mutable destinations | Prepared transforms, workspaces, new transform results and deferred commands |
| Coordinates and bases | Root materialization initializes its existing map/basis | Coordinate results, map composition, matrix access and independent owners |
| Random initialization and streams | Stream draws/filling advance explicit RNG state | Drawn values and recipes; indexed definitions do not introduce hidden stream mutation |
| Categorical and weighted selection | Label replacement, Fenwick set/transfer and cache distribution replacement | Meaningful change receipts, selections, summaries and independent observations |
| Topology, graphs and spatial structures | Root materialization; explicit native rebuild/clear/write | Immutable topology, candidate-pair observations, reductions and prepared caches |
| Fields and formulations | Materialization binds the authoritative tensor identity | Field definitions, views, operations and role-preserving observations |
| Canonical serialization | Prepared write execution changes its explicit file/stream destination | Encoding records, prepared I/O plans and decoded definitions; decoding does not bind a numerical owner |
| Environment and resources | Admission/accounting follows the existing backend contract | Consuming environment/resource builders return revised descriptors; reports and contexts are new values |

At that earlier revision, all 104 distinct ResultWriter operation names were included through their own
overloads. The ledger distinguishes 569 borrowed independent-result overloads,
517 owned-source result overloads, 336 deferred existing-destination writes and
477 represented existing-destination writes. These are signature counts, not
independent user concepts or performance measurements.

## Corrections

- All **19** public materialize signatures now take `&mut self` and return
  `Result<()>`. Roots, collections, retained plans and individual updates keep
  their public role through initialization.
- The **36** explicit independent-run factory signatures use instantiate or
  instantiate_from_checkpoint. They must return their new owner. Prepared
  plans and model templates remain reusable; specialized State result types
  remain public advanced APIs and are inferred by normal calls.
- Aliases share the mathematical identity's live owner. Compatible ranked/field
  wrappers observe the same values, including later retained writes. Observation
  checks each alias's requirements against the fixed binding without casting.
- Graph reservations precede callbacks/allocation. Failed initialization releases
  provisional storage and claims. A batch publishes its selected roots only
  after the shared owner is ready; provisional owners cannot execute or be
  observed. Initializer attachment rechecks publication under the configuration
  lock so it cannot race a graph claim.
- Consuming requirements, initializer composition and operation-request builders
  retain their replacement-value contracts. Several construct new definitions;
  turning them into discarded setters would change earlier equations or lose
  configuration. Mutable views remain access capabilities, not numerical copies.
- Observation/checkpoint/encoding remains a returned snapshot. Mutations may
  return a useful receipt or sample. Deferred commands remain values until
  execution; dropping a command performs no numerical write.

## Execution boundary and verification limits

Construct the complete staged program before in-place materialization. A new
in-place graph containing an already materialized identity reports an error;
it cannot replay that identity's initializer into a hidden second owner. Continue
through the retained program's execute method, or explicitly instantiate another
independent run. Only selected/retained roots acquire public live ownership;
temporary graph dependencies remain compiler-managed.

The implementation reuses existing prepared owners and homogeneous numerical
kernels. Shared lifecycle checks and erased observation adaptation occur at
object boundaries, with lazy live-slot allocation for definitions. This audit
does not establish zero overhead or new GPU performance results. The focused
lifecycle tests cover fixed-precision equality, alias consistency, failed-batch
rollback, concurrent initialization and all numerical root families. Full CPU
regression, strict all-feature compilation, documentation checks, frozen-baseline
verification and resource receipts are linked from [READINESS](READINESS.md).
