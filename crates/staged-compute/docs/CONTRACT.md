# staged-compute contract

Status: all five CPU implementation phases passed on coordinated test branches.
The CPU/GPU follow-up is documented in [GPU.md](GPU.md). No release or stress qualification is claimed. The separately approved CPU
performance measurements are recorded in [PERFORMANCE.md](PERFORMANCE.md);
they do not establish universal native-speed execution or zero dispatch overhead.

This engineering component supplies reusable computation descriptions, typed
inputs, one-time binding, independent initialized instances, checked execution
and explicit observation. It introduces no physical model. Numerical fixture
operations are test-owned; mathematical domains and precision rules remain with
their owning libraries.

The implementation owners are definition, input, prepare, execution,
resource, backend, environment and error. Public contracts are deliberate facade reexports;
implementation modules remain private. Use thin module files beside same-named
directories and appropriate local documentation. Internal visibility is private
or narrowly scoped, with pub(crate) as the ceiling.

Construction and planning do not execute numerical operations. Initialization
materializes each shared dependency once per launch. Independent instances share
immutable plans, never mutable buffers. A successful execution establishes
checked completion of all authoritative outputs. Failure does not promise rollback;
failed state cannot masquerade as a completed transition. Observation produces
an independent host value and performs necessary transfers automatically.

CPU execution supports budgeted typed CPU ownership and CubeCL 0.11.4's
process-wide kernel pool, with the approved local scoped-native extension.
Primitive authors may run compiled native CPU kernels on the caller thread or
use `KernelContext::cpu_scope` to submit borrowed Rust jobs to the same pool.
Numerical state uses `HostAllocation<T>`, initialized by
`KernelContext::allocate_host` and accessed through checked `host`/`host_mut`
borrows. Compute supplies no mathematical operation or scalar representation.
Resource admission remains caller-owned. This crate neither schedules experiments nor
creates a second numerical worker pool. Current CubeCL cannot enforce task-private
thread counts; unsupported limits must fail explicitly. Optional CUDA and mixed execution preserve these CPU ownership rules; see [GPU.md](GPU.md).

Approved phases: (1) a real CPU vertical path, (2) composition and deferred inputs,
(3) retained execution, (4) resources and Workflow integration, (5) CPU acceptance.
Each phase receives basic checks followed by its external-consumer integration
test. Bounded CPU performance testing was subsequently approved; stress testing
still requires its separate approval gate.


The application-owned Workflow bridge declares `ComputeRequirement::BackendManaged`
and retains its opaque `CpuAllocation` in a `ResourceLease` implementation. Both
crates remain independent: staged-compute has no Workflow dependency; Workflow has
no staged or CubeCL dependency. Only the integration consumer composes them.
Workflow reserves the whole process-visible CPU capacity, invokes backend-managed
units directly and keeps reservation reporting truthful through the last token.
Optional GPU admission is described in [GPU.md](GPU.md); math-owned serialization remains outside compute.

A successful `prepare` validates requirements and constructs bound execution
recipes. CubeCL can still compile a kernel on first dispatch; preparation does
not promise an eager LLVM compilation or a warmed cache. Owned input is already
realized host data; deferred input retains a loader and performs no source read
until initialization. File formats, typed decoding and reproducible input capture
belong to the input owner and Workflow, never to compute.

The supported extension is trusted library code. Primitive authors must declare
all authoritative buffers and uphold kernel bounds, representation and aliasing
rules. The scoped unsafe launch callback cannot retain upstream clients/handles
or submit work after returning. Callbacks must not recursively enter execution.
A scope acquires the shared backend arena at its first backend access and holds
it through checked completion/drop. While holding it, callbacks must not block
waiting for another thread to enter that arena. Caller-only host operations
do not acquire an unused backend arena or flush an empty device stream.
Pooled native scopes acquire the arena through completion, without creating a
CubeCL client or compiling a kernel. All borrowed jobs finish before return or
panic propagation; detached jobs are unavailable. Nested native scopes run
inline. Recursive compute execution from native bodies or workers is rejected.
Scalar specialization, partitioning and grain remain primitive-owned. Native
scope participation is bounded by the admitted process-visible CPU capacity.
The [local patch](../../../vendor/cubecl-cpu/PATCH.md) documents the required
workspace override for external CPU consumers; this is not a published release.
Host<T> requires
independent mutable data under Clone; sharing immutable data is permitted.


Budgets and `resident_bytes()` count buffer payload bytes (at least one byte for
an empty raw allocation) and native CPU payload declared by the owning primitive.
`HostAllocation<T>` is uniquely owned, reserves before initialization, permits
zero-byte payloads, rejects cross-context borrowing and retains admission.
Independent materialization must return independent mutable data; compute cannot
infer the heap footprint of arbitrary `T`. Supplied `Host<T>` inputs remain
caller-owned and uncharged. Allocation metadata is outside payload accounting.
Each physical allocation or retained cache payload is counted once. Budgets exclude
upstream alignment, allocator caches, host observations, JIT memory and stacks.
They cannot establish a hard process-memory or physical-RAM bound.


## Domain grammar and typed observation

The resource-bound public environment is `ExecutionContext`. `Observation<Value>`
evaluates a read-only measurement in its checked KernelContext and returns an owned,
independent host result. Instance and StatefulInstance supply `observe_with`;
whole-value `observe()` remains an explicit snapshot operation. Failed retained
state rejects both routes. Mathematical owners expose meaningful model nouns and
typed `observe(measurement)` calls; scientific clocks and representation defaults
remain outside compute. See [the grammar](ERGONOMICS.md).
