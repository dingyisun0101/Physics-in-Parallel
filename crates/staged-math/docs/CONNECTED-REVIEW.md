# Connected API review: accepted changes

The twelve connected examples were accepted. The final request authorizes the
complete feedback refactor, including a feature-aware prelude. The
[tutorial](TUTORIAL.md) owns current usage and the [API index](PUBLIC-API.md) owns
the generated signature inventory. Earlier review records preserve discussion;
they are not alternate supported grammars.

## Public grammar

Use `use staged_math::prelude::*;` for the ordinary mathematical API. It supplies
the common objects, required operation/capability traits, literal macros,
initializer helpers, execution types and enabled scientific tools. Feature gates
remain independent. Broad helper names stay in `random` and `serialization`;
backend types and specialized native tools are not flattened into the prelude.
Internal modules import their owning layers, never the prelude.

Every ordinary mathematical root starts with `declare(...)`. Structural
CoordinateSpace and CartesianLattice now follow that entry point too. Lattice
periodicity is an explicit declaration argument; the separate all-periodic
factory is removed. Native representation remains a follow-up requirement and
`with_initializer` remains the single in-place source-attachment method.

`State::declare().include(...)` is the accepted name for mathematical objects
initialized and observed together. Its reusable preparation and independent
owner are `PreparedState` and `StateInstance`. Attaching an UpdatePlan yields a
`StateProgram`, `PreparedStateProgram` and `StateProgramInstance`. These are
renamed lifecycle roles, with the existing ownership and execution machinery;
there are no compatibility aliases or new runtime branches.

Describe operations first and finish with `write_result_to(...)`. Bare
`NewObject` now infers the intrinsic Real codomain of Euclidean/Frobenius norms,
squared norms, axis norms and maximum absolute magnitude. Explicit Real
constraints and supplied destinations retain their existing checked routes.
Inference does not authorize numerical casts or choose another component width.

Complex unconjugated multiplication and summation is `bilinear_pairing`.
`hermitian_inner_product` retains conjugation of the first argument. The former
`bilinear_inner_product` name is removed; numerical kernels, fold order and
precision are unchanged.

RNG capability errors propagate through the ordinary mathematical `Result<T>`
using `?`, retaining their diagnostic and `Unsupported` category. Direct RNG
callers retain the structured RngError. Seeds, methods, indexed coordinate maps,
distribution formulas and random sequences are unchanged.

## Explicit boundaries

NativeRealFourierPlan, NativeRandomStream, NativeWeightedIndex,
NativeNeighborGraph and NativeSpatialIndex are interoperability tools for
already represented buffers or native kernels. Their construction necessarily
fixes a native ABI/precision. They are not alternate mathematical object entry
points; ordinary objects retain deferred representation selection and do not
require these tools.

A SpatialIndex query produces candidate metadata after initialization. A graph
whose edges depend on those candidates therefore needs a second initialization
stage. Candidates are not automatically filtered by a physical distance/cutoff.
The immutable mathematical index requires a new declaration for changed geometry;
the native interoperability index alone provides mutable rebuilding. These
boundaries are explicit rather than implying an unsupported deferred operation.

Canonical I/O has one package-owned format and no user-selectable byte order.
Numerical decoding waits for initialization. Checkpoint restoration preserves
fixed representations and aliases without rerunning initializers; the
application owns revisions, scientific equivalence and external stochastic state.
Workflow retains dispatch/resource admission and artifact policy, and supplies
the admitted context to mathematical initialization and execution.

Materialized Scalar, Tensor, Vector, Matrix, Field, coordinate roles,
factorizations, graphs, spatial indices, weighted distributions and sampled
indices now expose the same `prepare_serialization_to` grammar as independent
owners. Captures remain deferred until I/O execution. Numerical roles that can
share State ownership save through the authoritative observation rather than
requiring a particular specialized runtime owner. Both lifecycles preserve the
same canonical role metadata and numerical bytes.
Canonical loading also retains the saved representation as a hard binding,
including native pointer-width identity. A saved f64 object therefore does not
fall back to a fresh object's f32 default or require a repeated width annotation.
Explicit conflicts still error and conversions remain explicit. Raw native
callback/source ABI validation is unchanged.

## Documentation reconciliation

Rectangular `real!` / `integer!` recipes now appear in the declaration contract.
The tutorial consistently places destinations after operations, uses the
implemented `instantiate_from_checkpoint` name, and teaches the prelude.
The Workflow consumer no longer describes existing mathematical persistence as
future work. Historical evidence and frozen numerical baselines are preserved.

Executing the connected examples also corrected two source-review mistakes.
The checked out-of-range conversion runs before the successful graph is
materialized, so it tests numerical overflow without attempting to claim an
already live identity. Translating selected tensor components uses
`tensor_addition` with an explicitly declared constant tensor. It does not
introduce implicit scalar broadcasting or a second initializer API.

## Verification

The [completed qualification](qualification/connected-review/20261208T202406642292Z/README.md)
records 495 unique CPU library/consumer tests, 20 scalar-only tests, 98 CPU
doctests, all twelve connected examples, the f32/f64 Workflow fixture and 36 exact
frozen downstream comparisons. Independent feature builds, CUDA-enabled
compilation, public documentation, API/effect inventories and layer boundaries
pass under the authorized 30% CPU/RAM ceiling. The captured review record retains
all user comments and the disposition of each accepted example.

Real-device execution and performance were not rerun. Earlier reports retain
their own source scope; the new default norm routes use the existing algorithms.
