# CPU and CUDA mathematical execution

Enable `cuda` with the mathematical features you use. The user-facing grammar is
identical in CPU and mixed mode. CubeCL and NVIDIA numerical providers are
implementation details; users do not upload, download, allocate device arrays or
select a second array API.

```rust
# #[cfg(feature = "cpu")] {
use staged_math::execution::{ComputeEnvironment, ExecutionContext, ExecutionMode};
println!("{}", ComputeEnvironment::inspect());
let execution_context = ExecutionContext::builder()
    .mode(ExecutionMode::Mixed)
    .gpu_memory_limit_bytes(512 * 1024 * 1024)
    .build()?;
for library in execution_context.cuda_libraries() {
    println!("{}: {}", library.name, library.available);
}
println!("GPU dispatches: {}", execution_context.report().gpu_launches);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`require_gpu()` requires an admitted device; it does not force operations onto
it. `gpu_device` selects a stable UUID. `CpuResources` and `resource_lease` keep
admission with the environment and its owners. A CPU context never initializes
CUDA or loads numerical CUDA libraries. Discovery, library loadability, a prepared
alternative and an executed kernel are four distinct facts.

## Coverage

| Family | CUDA implementation | CPU placement retained for |
| --- | --- | --- |
| Elementary arithmetic | Dense f32/f64 addition, subtraction, multiplication, division and real negation, conjugation, absolute value, floor, ceiling, truncation, nearest integer (ties to even), squared magnitude and square root; complex arithmetic, conjugation and principal square root; checked native 8/16/32/64-bit signed/unsigned and pointer-sized arithmetic; Boolean conjunction/disjunction/negation | 128-bit integer arithmetic, unregistered meanings and non-dense arithmetic |
| Layout and ownership | Bit-preserving copies for every registered native representation, broadcasts, permutations, transpose/Hermitian transpose, regular strided views and selected writes | Formats whose own structural invariants need CPU validation/construction |
| Resident chains | Exclusive dense f32/f64 unary and scalar arithmetic chains share one checked pass | Shared/retained intermediate roots, callbacks, layout/domain changes and non-pointwise operations form barriers |
| Tensor algebra | Ordered real/complex inner products, contractions including batches, tensor products, traces and selected-axis sums | Integer contractions and unsupported storage combinations |
| Metrics | Scaled real/complex norms, squared norms, magnitudes, selected-axis metrics and normalization | Integer-to-field metric rules and unsupported compact/sparse layouts |
| Dense native products | Native f32/f64 and complex matrix products/actions through cuBLAS, with explicit native compute precision | Unsupported shapes/formats; generic contractions retain their ordered kernels |
| Systems and factors | Dense native real/complex Cholesky factors, repeated positive-definite solves and triangular solves; checked structure, provider status, finite results and scaled residuals | Full-pivot LU, column-pivot QR, SVD, eigen/Schur methods and other algorithms whose contracts are not replaced by a different vendor algorithm |
| Fourier transforms | Native real half/full spectra and complex forward/inverse transforms through cuFFT; arbitrary argument and batches, explicit normalization | Non-dense transforms and unsupported provider dimensions |
| Sparse actions | Cached CSR source, dense right-hand side and explicitly dense output; ordered real/complex row folds; source matrix never expands into a dense device array | Sparse result construction, sparse factorization and other storage combinations |
| Graph neighborhoods | Ordered real/complex selected and weighted sums; real degree-normalized selected sums; reusable topology/weight caches | Complex selected means and unsupported source layouts |
| Arbitrary callbacks and other algorithms | Native CPU implementation | Rust callbacks do not become device kernels automatically |

Pointer-sized CUDA layouts require a 64-bit host. Supported CUDA hosts use the
native little-endian scalar layouts; canonical file encoding remains independent
of execution layout. Shape/address/provider limits cause a documented CPU choice
at preparation where known. Resource or execution failure after device selection
returns an error; it is never hidden by a silent numerical retry or cast.

## Placement and reports

`BindingReport.placements` describes prepared controllers. A generalized graph's
controller runs on the CPU and can dispatch eligible numerical primitives to the
GPU. `BindingReport.operations` lists those mathematical alternatives, their
object ordinals and environmental availability. `gpu_available` does not promise
that running the operation will select GPU.

Automatic choices include current replicas, full physical native-owner uploads
for selected aliases, compressed sparse payload, host restoration after device
writes, admitted scratch, checked dispatch, first-provider setup and a complete
result observation when future use is unknown. Completed provider use removes
its conservative setup estimate. Ordered folds include their serial dependency
cost; a long scalar sum is not estimated as a parallel tree reduction. Small
host calculations normally remain on the CPU.

`ExecutionContext::report()` supplies actual GPU launch-callback counts, transfer
counts/bytes, synchronization time and retained payload bytes. A vendor callback
can issue several native commands, so `gpu_launches` counts callbacks, not CUDA
instructions or vendor internal kernels. Compare reports around an operation to
check that it actually dispatched GPU work. Observation may add downloads;
repeated observations can use coherent cached regions.

## Transfers and failure preservation

Native CPU owners upload lazily on their first device use and cache their native
representation. Device-produced owners remain resident. Aliases share authority
and invalidation. Host edits invalidate obsolete replicas; device edits mark the
host mirror stale. A later CPU consumer restores that mirror automatically. A
selected write preserves unselected values and uses a private result snapshot so
overlapping views cannot race. No numerical values are read back merely to copy
a valid device result into a compatible field/Boolean destination.

Integer lifetime constraints are checked on resident native values; only a small
status word is observed on success. Constrained destination writes may retain
CPU validation. CPU consumers, file output and whole-object observation are real
materialization boundaries. A selected native CPU owner may require restoring
its full host mirror; sparse/compact destination construction can require CPU
work. These costs remain visible in telemetry.

Numerical failures are detected before publishing a new owner or committing a
prevalidated mathematical result. Errors identify the mathematical problem and
logical coordinate where supported. Backend failure can invalidate a writable
replica; later reads report that failure instead of returning stale host data.
An admission rejection before a write preserves the authoritative destination.

## Numerical meaning and optional runtimes

A representation binds once. Transfers preserve its exact native bytes and never
widen f32 or change an integer width. Real arithmetic keeps signed zero and
subnormal behavior in the qualified fixtures. Ordered sums and contractions
retain their logical recurrence; independent outputs may run concurrently.
Floating-point contraction by the CUDA compiler can change product/add rounding;
CPU/GPU bitwise equality is not promised for every formula. Native BLAS,
Cholesky, norms and Fourier transforms use their documented scientific tolerance
and validation contracts. cuBLAS uses native pedantic compute modes, not TF32.

The optional runtime families are cuBLAS, cuSOLVER, cuFFT and cuSPARSE. Loadability
is inspected through `CudaLibrary`/`CudaLibraryStatus`. The current sparse action
uses our ordered CSR kernels; cuSPARSE loadability is not a claim of a cuSPARSE
numerical path. Missing optional numerical runtimes retain the native CPU
implementation and appear in operation eligibility reports. Configure libraries
before creating the process's GPU environment; availability probes are cached.

The expansion was developed with pinned CubeCL 0.11.4 and cudarc 0.19.10. The
qualification-only NVIDIA runtime versions and loader paths are recorded in the
source-matched receipts. The installation is local to ignored build artifacts;
CPU programs gain no CUDA deployment requirement. Vendor workspaces are queried
or bounded and admitted through compute. Driver/JIT/vendor bookkeeping and
upstream allocation caches are distinct from charged numerical payload.

See [the expansion evidence](CUDA-EXPANSION.md), [readiness](READINESS.md) and
[performance](PERFORMANCE.md) for the actual qualified source, hardware, resource
limits, measured cases and remaining limits.
