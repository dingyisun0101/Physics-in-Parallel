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
- A dense CPU path across all twelve integer widths, real/complex f32/f64 and
  Boolean inputs/views, using compute's memory budget and
  initialization/observation lifecycle. Preparation does not fill arrays.
  Scalar execution is independently usable without the tensor feature. Shared
  graph/compiler support never imports public tensor operations. Connected
  addition/view/broadcast/summation constraints resolve before filling; typed inputs
  retain their representation. Independent launches have separate charged storage.
- Inclusive integer lifetime requirements select a minimal width before filling;
  addition derives bounds for its result. Every initialized object is validated
  against its requirements. Initial values alone are not lifetime bounds.
- Full logical-order summation returns a deferred Scalar, including strided and
  empty inputs. Integer intermediate bounds cannot be hidden by final bounds.
- Vector and Matrix definitions, prepared plans, ready states and observations
  share the tensor implementation. Component/row/column accessors preserve
  mathematical argument order. Wrappers add no storage fields or numerical
  copies; explicit general tensor access cannot replace their shape.
- ObjectCollection prepares heterogeneous scalar/container roots together. Shared
  aliases and operation constraints resolve before initialization; independent
  equality components select their own representations. Included roots retain
  shared dependencies once, and failed initialization releases every partial
  output. The same resolver also serves standalone objects.
- CUDA f32/f64 initialization/addition and ordered summation have explicit
  real-device checks. Automatic mixed preparation records independent component
  placement, and public matrix/integer examples verify coherent partial
  observation, repeated launches and cross-component failure cleanup. Ordered
  summation preserves the original fold and does not claim parallel speedup.
- The [numerical contract](NUMERICAL-CONTRACT.md) is a correctness admission gate.
  Raw arithmetic/rounding rejects nonfinite input; validated owners avoid repeated
  input checks. Unsafe complex division intermediates error specifically. Deferred
  errors preserve numerical categories and original mathematical coordinates.
- Finite initialization-local ranges prove safe native addition loops; failed
  proofs fall back to checked execution rather than rejecting valid paired data.

The [implemented coverage ledger](COVERAGE.md) names operations, actual backends,
precision/ordering limits and consumer evidence. The [retained report](qualification/foundation/report.json) records commands,
feature variants, actual pass/failure counts, compiler and source fingerprints.
Compiler checks include prohibited implicit casts/domains, single-use adapters,
private modules, escaping/invalidated ready views and conflicting mutable borrows.
The report contains actual test counts for each feature run. Counts across
scalar-only, definition and CPU feature runs overlap; they are not distinct cases.

Formatting, Clippy with warnings denied, Cargo dependency checks, implemented
layer-import checks and all 19 frozen baseline assets pass. Scalar-only use has
no compute/CubeCL/Rayon/Serde dependency. Tensor definitions add compute without
enabling its CPU/GPU backend. Common support is private to the crate; tensor/scalar wrappers share graph and
compiler machinery through narrow interfaces. Tensor-specific ownership remains
limited to the tensor module.

## Remaining work

The [native CPU crate comparison](PERFORMANCE.md#native-cpu-crates) covers 28
exactly checked allocating/preallocated case profiles against pinned ndarray,
nalgebra and native Vec references. All million-entry and eight-million-entry
allocating cases are within 2.1% of both crate medians on one core. Tiny prepared
launches remain about 18–21× their native allocating equivalents; the largest
preallocated native chains take about a quarter of staged allocating time.
Reusable destinations and safe buffer reuse remain explicit performance work;
neither comparison establishes full algebra coverage or universal parity.

The [native performance report](PERFORMANCE.md) retains all 192 scalar cases.
Facade overhead meets its predeclared checked-kernel budget, but policy costs
against unchecked PiP remain material. The separately retained dense CPU corpus
qualifies 72 contiguous initialization cases against the predeclared budget,
including million-entry addition chains. Tiny prepared launches retain a visible
relative gap; the report includes absolute latency rather than claiming parity.
Preparation selects typed controllers once, caches validation of immutable input
and compiles last-use releases instead of retaining every intermediate array.

The separately retained [container comparison](PERFORMANCE.md#ranked-container-comparison)
ran all 72 declared cases with PiP, Tensor, Vector and Matrix variants. Both the
existing full-initialization budget and the stricter wrapper/Tensor budget pass.
The source archive, exact case identities, raw samples and original budget ledger
are independently checked without rerunning historical measurements.

The [joint-object comparison](PERFORMANCE.md#joint-object-initialization) covers
24 cases with mixed real, bounded integer and Boolean objects. Joint preparation
meets the declared PiP and separate-owner budgets; joint/separate median time
ratios range from 0.798 to 1.008. A tiny collection still takes about 0.462 µs,
roughly 11× the direct PiP/native-field reference. The dense and ranked-container
corpora are rerun when shared binding/runtime changes; earlier evidence is kept.

The API proof set covers implemented interfaces, not every method in the target
draft. Complete the remaining numerical/performance inventory and broader
reductions. The initial CPU/CUDA/mixed vertical slice is recorded separately in
[GPU support](GPU.md); its conservative placement model remains to be tuned.
Per-object binding currently admits the
implemented equality relationships; general domain-changing and explicit
conversion relationships remain future coverage.

Ready mutable views currently establish access capabilities, without a mutation
method. Retained update attachment/execution, ready writes, tensor conversions,
broader algebra, encoded persistence, structures, algorithms, formulations and
downstream migrations remain work. No complete algebra coverage, universal
performance parity or downstream qualification is claimed by this checkpoint.
