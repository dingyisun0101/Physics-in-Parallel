# Implementation progress

This is an incremental implementation checkpoint on the authorized test branch,
not completion of the [full plan](../../../docs/STAGED-MATH-IMPLEMENTATION.md).

## Foundation checkpoint

The native scalar and representative definition/view ownership interfaces compile
in a separate consumer package. The qualified subset includes:

- One method/destination grammar over all twelve primitive integer widths,
  f32/f64 and complex f32/f64 components; separate Boolean logic.
- Checked overflow, finite defaults, explicit type-level IEEE propagation,
  integer quotient meanings, real rounding, explicit numeric conversions,
  optional exact conversions and source recovery after failed consuming casts.
- Exact literal descriptors, one-based defaults, signed integer index sets,
  component labels, explicit range/fixed-index views and owned update recipes.
- An initial real f32/f64 dense CPU path using compute's memory budget and
  initialization/observation lifecycle. Preparation does not fill arrays.
  Connected addition/view constraints resolve before filling; imported f64
  remains f64. Independent launches have separate charged storage.

The [retained report](qualification/foundation/report.json) records commands,
feature variants, actual pass/failure counts, compiler and source fingerprints.
Compiler checks include prohibited implicit casts/domains, single-use adapters,
private modules, escaping/invalidated ready views and conflicting mutable borrows.
The CPU feature run contains 15 consumer runtime tests and 18 rustdoc proofs;
scalar-only and tensor-definition builds also pass their own subsets. Counts
across these feature runs are not distinct test cases.

Formatting, Clippy with warnings denied, Cargo dependency checks, implemented
layer-import checks and all 19 frozen baseline assets pass. Scalar-only use has
no compute/CubeCL/Rayon/Serde dependency. Tensor definitions add compute without
enabling its CPU/GPU backend. Internal tensor sharing is limited to the tensor
module rather than exposed crate-wide.

## Remaining work

The API proof set covers implemented interfaces, not every method in the target
draft. Complete Phase 1 numerical/performance qualification and Phase 2's
multi-object relational binding, staged integer/complex coverage, scalar/container
wrappers, reductions and CUDA vertical slice. The current real-only equality
component is not advertised as the full per-object resolver.

Ready mutable views currently establish access capabilities, without a mutation
method. Retained update attachment/execution, ready writes, tensor conversions,
broader algebra, encoded persistence, structures, algorithms, formulations and
downstream migrations remain work. No new GPU math kernel, performance parity or
downstream qualification is claimed by this checkpoint.
