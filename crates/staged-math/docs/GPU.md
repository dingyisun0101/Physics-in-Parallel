# CUDA support and automatic placement

The initial real-device slice supports finite Real f32/f64 literal/native/constant
initialization, contiguous addition and contiguous full summation. Vector and
Matrix frontends use the same implementation. Integer, Complex and Boolean
objects retain their CPU implementations; arithmetic over a strided input also
stays on CPU. A GPU-backed view may still have strided selected observation.
This is not complete tensor algebra or linear algebra support.

Users enable the `cuda` feature, create our execution environment and use the
ordinary mathematical API. CubeCL clients, kernels, streams, buffers and transfer
calls remain implementation details. CPU mode does not initialize CUDA. Mixed
mode may admit CUDA and still select CPU for a particular object. Requiring an
accelerator in the environment does not override operation placement.

## Preparation and binding

First collect every alias constraint and select each object's numerical
representation. Then resolve placement for independent numerical dependency groups.
Pure addition groups retain the specialized CPU/CUDA path even when an unrelated
CPU-only primitive is included. A group needing a CPU primitive currently stays on
CPU; further partitioning of a connected group remains future work.
`BindingReport.placements[component]` records target, reason, estimated costs and
cost provenance for each representation component. Several components can share
one CPU dependency group. The same component ordinals appear in
`ObjectBinding.component`. Explicit conversions can give a standalone definition
more than one representation component. A collection can contain GPU real
objects and CPU integer/Boolean/Complex objects without imposing a global dtype
or putting the entire collection on CPU.

The initial model assumes 10 GB/s CPU traffic, 100 GB/s GPU traffic, 8 GB/s host
crossings, 500 ms cold compilation/startup and 50 µs launch/completion per node.
Ordered GPU summation is conservatively charged 1 µs per entry. These are named,
internal initial model parameters, not measured universal device properties.
Preparation also checks required formats, the selected device and a conservative
working-set estimate. The latter currently sums possible allocation sizes and
can reject a GPU choice that a tighter lifetime analysis could admit. It includes
status storage and constant-filling scratch.

Consequently short regions usually stay on CPU even if the kernel cache is warm.
The current model does not learn a per-device cache/crossover history. Changing
those estimates must preserve source/provenance and include new performance
evidence. Automatic selection is not a claim of fastest placement for all inputs.

## Numerical and ownership behavior

Typed input is validated in its original precision before upload. Literal binding
uses the selected precision directly. Each GPU addition checks its result and
records the first unsafe logical entry; initialization reads compact status before
publishing any state. Failure preserves the numerical error category and original
mathematical coordinates. No nonfinite partial output becomes a ready object.

Summation currently uses one GPU unit in the declared logical order, including
the initial additive identity. No tree reassociation or wider accumulator is
silently substituted. Real-device checks cover cancellation, subnormals, signed
zero, empty inputs and overflowing partial sums. This establishes the tested
contract, not a useful GPU reduction speedup. Parallel reductions require a
separately declared accumulation algorithm and its numerical qualification.

GPU buffers are admitted through compute. Checked completion releases references
to consumed intermediates so an addition chain can fit a three-array payload
budget plus status/scratch. Live aliases remain coherent, and weak write tracking
can invalidate them after a later failure without retaining dead allocations.
Repeated initializations have independent storage. Failure in a later CPU
component drops already initialized GPU outputs too.

Observation returns independent host values and verifies native type without
casting. It reads the enclosing selected byte span; repeated reads can use the
coherence cache. Sparse selections can still transfer unused entries within that
span. Retained updates and ready writes through the math facade remain pending;
these checks do not claim a complete transfer-heavy simulation workload.

## Evidence and remaining work

[GPU correctness evidence](qualification/gpu-foundation/latest.json) retains
source hashes/archives, commands and actual hardware. Private bounded kernel tests
disclose synthetic GPU preference to isolate kernel correctness; public mixed
tests use the actual model and assert physical placement. CPU-only and scalar-only
feature configurations remain separate checks.

[Mixed performance evidence](qualification/mixed/latest.json) compares equivalent
PiP, staged CPU and automatically selected mixed work. It reports first launch,
warm launch, observation, memory and actual targets separately. Ambient caches
are disclosed; a first launch is not a controlled cold-compilation experiment.
GPU reduction performance, broader kernels, learned placement and full linear
algebra qualification remain work under the
[completion milestone](../../../docs/STAGED-MATH-COMPLETION.md).
