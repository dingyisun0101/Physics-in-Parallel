# 11. Advanced extensions

**Outcome:** decide when an advanced API is justified and preserve its contracts.
Start with basic and model APIs and a measured or clearly missing capability.

## Select an extension boundary

| Need | Advanced facility | Responsibility you accept |
| --- | --- | --- |
| Backend-sensitive contiguous access or stored entries | `RawStorage` | Backend-dependent availability, traversal order, and costs. |
| Matrices with a structural invariant | Structured matrix types | Operations whose return type may leave the structure. |
| Custom heterogeneous object state | `AttrsCore`, `PhysObjAdvanced` | Attribute identity, types, and canonical model invariants. |
| Nonstandard interactions or spatial indexing | `Interaction`, `NeighborList` | Topology, query freshness, and engine-level validation. |
| Custom spatial kernel or weighted selection | Kernel and sampling extensions | Correct stochastic and geometric contracts. |

Import `prelude::advanced` explicitly. It does not import the basic or model
preludes. Private engine modules remain private even if their public types are
re-exported by the advanced API.

## Preserve representation semantics

`RawStorage` dense slices exist only for dense storage. Sparse stored-entry order
is unspecified; callbacks avoid an allocation but do not create a deterministic
reduction order. Sort or use a documented reduction when ordering matters.

Structured matrices are not extra backends for the basic `Matrix`. An operation
whose result leaves the represented structure may return a dense/general result.
Do not force a product into an invalid structure just to keep a familiar type.

## Keep one ordinary route

An extension should not introduce parallel configuration, serialization, RNG, or
pool-ownership systems. Use validated runtime values and direct Serde. Keep
scientific adapters in the application when they encode a particular study's
configuration or handoff.

Before implementing an extension, record the missing operation, its expected
shape/state contract, its error and mutation behavior, and a reference case.
Test backend-specific paths, invalid input, and output preservation as applicable.
Use allocation or timing evidence only when performance motivated the extension.

The [advanced reference](../ADVANCED.md) lists exports and compatibility details.
[Independent correctness coverage](../CORRECTNESS.md) supplies examples of testing
against simple references rather than the implementation itself.

---

**Previous:** [10. Parallelism and performance](10-parallelism-and-performance.md) · **Guide index:** [Documentation](../README.md)

**Next:** [12. AI-assisted integration](12-ai-assisted-integration.md)
