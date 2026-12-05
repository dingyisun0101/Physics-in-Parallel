# CPU and mixed execution

This test-branch implementation adds optional CUDA execution before staged-math.
It introduces no mathematical domain or physical model. The numerical owners
still select precision once and supply valid algorithms and kernel implementations.

## Ordinary environment API

```rust,no_run
use staged_compute::{ComputeEnvironment, ExecutionContext, Result};

fn main() -> Result<()> {
    println!("{}", ComputeEnvironment::inspect());
    let execution_context = ExecutionContext::mixed()?;
    println!("{:?}", execution_context.report());
    println!("{:?}", execution_context.verify()?);
    Ok(())
}
```

The default build remains definition-only. `cpu` includes native/shared-pool CPU
execution; `cuda` additionally includes the existing CubeCL CUDA runtime and its
LLVM/PTX compiler. The direct cudarc dependency is the same locked version already
used by CubeCL, solely for private driver inspection. No second worker pool or
new backend family is introduced. CPU-only context construction does not probe CUDA.

`ComputeEnvironment::inspect()` returns partial facts: CPU architecture and
process-visible logical capacity; CUDA build/driver discovery status; visible GPU
UUID, name, total memory, compute capability and driver API version. Detection is
not kernel verification. Missing driver support does not hide CPU information.
Total memory is not a free-memory snapshot, grant or reservation. The driver API
version is not an installed-toolkit version. Inspection launches no kernels.

`ExecutionContext::mixed()` accepts CPU fallback when an optional GPU is absent
or cannot initialize. `report()` preserves the reason. The builder can restrict a
stable GPU identity, supply caller-owned resources/leases, set a GPU payload budget
and require a GPU. `require_gpu()` requires an eligible initialized accelerator;
individual operations can still select CPU. `verify()` runs a four-lane integer
kernel and checked readback on each selected backend, retaining resources through
completion. It does not certify every operation, representation or algorithm.

The runnable [environment example](../examples/environment.rs) imports our API
alone. Run with `--features cuda -- --require-gpu` to reject a vacuous CPU fallback.

## Preparation and representation

`Operation`, `Transition` and `Input` retain their deferred lifecycle. Their
prepared execution profiles default conservatively to CPU. Supplied owned inputs
are storage-free host control; unknown deferred loaders remain CPU-only unless
their owner explicitly describes portability. Construction and preparation never
invoke loaders, fill values or execute calibration kernels.

An implementation owner can attach `ExecutionProfile::Portable` with an
`ImplementationEstimate`. The estimate describes complete CPU/GPU duration,
conservative device payload, required scalar formats and its provenance. GPU cost
must include relevant compilation, launch, crossings, reuse and observations.
These are owner-supplied estimates, not automatically measured facts. Missing
estimates, CPU-only numerical nodes, unsupported formats or insufficient budget
select CPU. Unsupported precision is never silently downcast.

The first planner uses one conservative connected group per prepared definition,
including its retained transition. It sums declared costs and conservative payload
requirements, chooses once before initialization and exposes `placement_report()`.
Independent prepared objects can choose different devices in the same context.
It does not promise an optimal partition of a general graph or infer arbitrary
Rust control flow. Portable controllers can use target-specific implementations
at operation boundaries; no placement/type checks are inserted into element loops.

`PrepareContext::gpu_capabilities()` replaces the prototype upstream properties
accessor with our types. Scalar capability requires both arithmetic and buffer
support; operation owners must validate other algorithm-specific requirements.
The existing unsafe kernel-author launch port remains an expert backend adapter;
ordinary environment/model examples need no CubeCL imports or handles.

`Observation` defaults to CPU execution so arbitrary existing host measurements
remain valid. A portable reduction declares `ObservationExecution::Resident` and
runs beside the value. Whole-value observation remains an independent host snapshot.
Only requested results are read back; a GPU total need not download its input.

## Coherence and frequent crossings

One logical `Buffer` retains its context identity, admission and primary storage.
In a context with an eligible GPU it additionally tracks valid byte intervals in
CPU/GPU replicas. Buffer clones and region accesses share this authority. Independent launches
still allocate independent mutable state. No public object or dtype changes on a
transfer.

Reads acquire current regions; writes invalidate intersecting remote regions and
cached host reads. `KernelContext::read_range` returns an independent snapshot.
`write_range` overwrites without downloading old data. Kernel authors use
`BufferAccess::read`, `modify` and `overwrite` with `launch_access` to express
precise regions and avoid acquiring old GPU overwrite destinations. `edit_range` provides a
temporary host slice and publishes it only on successful return. Its borrow cannot
escape. Mutating a snapshot never updates live state. Native opaque `HostAllocation<T>`
remains CPU-only; arbitrary Rust values are not copied to GPU as raw structs.

Read caches are optional under host budgets and do not accumulate overlapping
regions. Secondary physical replicas currently allocate the full logical buffer;
validity/transfer granularity can be smaller. CPU and GPU payloads, secondary
replicas and retained read caches are charged to their respective budgets.
Caller-owned inputs, returned snapshots, allocator alignment/caches, compiler and
driver memory remain outside those payload limits. `resident_bytes()` sums charged
host and GPU payload; `report()` separates the two.

The implementation reuses CubeCL allocation, write/staging, stream and completion
machinery. Cross-device acquisition currently waits for the required source read
before enqueuing its destination write, using an owned staging snapshot so later
source edits cannot change a submitted transfer. Explicit speculative prefetch, double
buffering, mapped/Unified Memory and multi-GPU partitioning are not claimed.
Frequent dependent full-array alternation still incurs its real transfer cost;
the complete-cost estimate should favor CPU when that is cheaper.

CPU-only builds and contexts keep their native path; GPU coherence occurs around
storage accesses, outside numerical loops. Mixed accesses within a context are
serialized to preserve alias coherence. GPU-only storage access does not acquire
the CPU arena. Logical stream identity remains stable across host threads.

## Failure and admission

Successful transitions establish completion. Sources, callbacks and buffers stay
alive until both backends finish, including panic/error paths. Failed mutating
controllers invalidate exported writable aliases, and failed retained instances
reject further stepping/observation. There is no silent CPU replay after execution
begins, rollback promise or representation change on allocation failure.

Workflow now uses `ComputeRequirement::BackendManaged`. The application adapter
retains opaque CPU and optional GPU tokens in `ResourceLease`; neither framework
depends on the other. Operational policy belongs in runtime.json:

```json
{"compute":{"mode":"auto","execution":{"mode":"mixed","require_gpu":true,"gpu_memory_limit_bytes":1073741824}}}
```

The initial Workflow authority couples the whole visible CPU set with an exclusive
process-visible accelerator envelope across active-study tasks/replicates. Numerical
execution selects at most one GPU. Tokens retain admission through the last buffer
or replica owner. This is not OS isolation against unrelated processes/engines.
Actual initialized device identities and fallback facts are recorded once in compute
provenance, outside scientific stepping. Default policy remains CPU.

## Qualification scope

External-consumer fixtures exercise real f32/f64 CUDA kernels, retained updates,
scalar reduction readback, partial host edits, CPU observations, cache coherence,
budget rejection and conservative placement. Synthetic cost inputs deliberately
exercise planner decisions; passing them is not evidence of a performance win.
The GPU latency example records first-dispatch, steady and observation costs separately.
Fresh processes retain ambient compiler/driver caches; these are not forced cache-cold runs.
CPU regression measurements reuse the immutable PiP results rather than rerunning
the old baseline. Real Workflow engine/socket tests verify independently admitted
GPU runs, committed recordings and device provenance. No stress/endurance, release,
production mathematical kernel coverage or universal performance claim is implied.
Measured results and retained attempts are in [the qualification report](GPU-QUALIFICATION.md).


## Scoped numerical-library adapters

`KernelContext::launch_cuda_access` is an unsafe implementation-author port over
admitted buffer regions. It provides temporary device addresses and one owned
stream, completes readable producers, pins managed resources and synchronizes
external work before returning, including errors/unwinding. Addresses, resources
and the stream cannot escape the callback. The adapter must declare every read,
modify and overwrite and reserve its exact native result/scratch first. It does
not own a mathematical algorithm or convert numerical representations.

`CudaLibrary`/`CudaLibraryStatus` inspect optional native runtime loadability after
GPU admission. CPU contexts return no library statuses and load none. The
mathematical owner decides which algorithms and representations it actually
supports; a loadable runtime is not an algorithm qualification. The execution
report's `gpu_launches` counts invoked GPU backend callbacks, including vendor
planning/access callbacks and failed attempts. It is distinct from the vendor's
internal kernel count or proof of a valid numerical result. Transfer telemetry
and live charged CPU/GPU payload remain separate.
