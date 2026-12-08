# staged-compute

> Execution and mathematics now have independent repositories:
> [staged-compute](https://github.com/dingyisun0101/staged-compute) and
> [staged-math](https://github.com/dingyisun0101/staged-math).
> Their source, current contracts, tutorials and verification belong there.
> The staged copies and development records in this repository are retained
> for historical reproducibility and existing migration fixtures.

Deferred definitions and checked reusable execution, with optional CPU and CUDA
backends. All five CPU implementation phases passed on a test branch; the crate is not published.

The staged family follows [intention-revealing interface design](../../docs/DESIGN-PHILOSOPHY.md),
using precise vocabulary for binding, initialization, execution and device
placement. The [planned math API](../../docs/STAGED-MATH.md) adds mathematical
domains and explicit result destinations above this compute foundation.

Separate [CPU performance measurements](docs/PERFORMANCE.md) retain raw samples,
lifecycle costs and native references. They show workload-dependent throughput
and fixed dispatch overhead. The [scoped-native follow-up](docs/CPU-NATIVE-POOL.md)
qualifies the automatic CPU reference primitives against PiP.

The [CPU primitive optimization follow-up](docs/CPU-OPTIMIZATION.md) demonstrates
SIMD lowering, measured plan-local launch selection and ordered pointwise fusion
through the existing API. Numerical policy stays with primitive authors.

The ongoing CPU parity work provides budgeted native CPU storage through
`KernelContext::allocate_host`. Operation authors borrow it with `host`/`host_mut`;
mathematical APIs can choose a native lowering without changing their public
object type or representation binding. There is no extra worker pool.
Host-only execution initializes no CubeCL client and takes no unused backend
arena lock. Deferred native recipes can fill typed storage directly after budget
reservation; byte encoding is required only when the source is actually encoded.
Parallel native operations use `KernelContext::cpu_scope` and borrowed jobs in
the same CubeCL pool, holding its arena until every job completes. Nested native
scopes run inline; panics drain jobs before reaching the retained failure contract.
The [local dependency patch](../../vendor/cubecl-cpu/PATCH.md) records its base
and the workspace override needed by external CPU consumers on this test branch.
The [ongoing parity qualification](docs/CPU-PARITY.md) records cutover controls,
historical allocation/cold-start gaps, and the scoped-native follow-up.

Public APIs are selected crate-root exports. Mathematical precision rules and
physical models belong to consuming libraries. No numeric domain, Serde, Rayon or
GPU runtime is required by the default definition-only build.

See [the contract](docs/CONTRACT.md) and [qualification](docs/QUALIFICATION.md).
The separate [consumer fixture](../../tests/staged-consumer/src/fixture.rs) supplies
arithmetic and CubeCL kernels entirely through the public extension contracts.

Initialization binds policies, prepares the graph and fills independent state.
Advanced users can retain a prepared definition for multiple independent launches.
Observation performs necessary readback automatically. A buffer clone is not a
snapshot. There is no mutable dtype/backend setter and no Instance Clone.

CPU execution needs the `cpu` feature and an exclusive allocation of the entire
CPU set visible to the process. Caller/Workflow resource admission remains
external. Optional budgets count live buffer and declared native CPU payload bytes, excluding upstream alignment,
allocator caches, host observations, LLVM, worker stacks and the complete process.
Native allocation reserves before initialization, retains the admission lease,
rejects foreign-context access and releases its reservation on failure or drop.
Caller-supplied `Host<T>` inputs retain their existing semantics.

A definition can declare a retained transition with `with_transition`. Its
initialized StatefulInstance exposes `execute`, `observe` and completed-step
metadata. A failed transition poisons that instance; snapshots and independent
launches remain unaffected. Source and transition policies bind together before
initialization. Mathematical clocks and update laws remain with their owner.


The ordinary lifecycle is `definition.initialize(&context)?` followed by
`instance.observe()?`. Repeated launches use `definition.prepare(&context)?` and
`prepared.initialize()?`. A retained definition adds `.with_transition(step)` and
its live instance uses `.execute()?`; the semantic owner defines that step.
Explicit policies use `prepare_with` / `initialize_with` and `Bindings` once.
The compute crate supplies no numeric-domain defaults or implicit type conversion.

With Workflow, an application unit declares `ComputeRequirement::BackendManaged`,
retains its `CpuAllocation` in the context's resource lease, and owns observations.
The optional external integration fixture demonstrates two resident transitions
per independent host observation. It uses Workflow's verified artifact reader for
recordings; no device handle is serialized as a checkpoint.


The [domain API grammar](docs/ERGONOMICS.md) demonstrates `define`, `start`,
`advance_to_iteration`, and typed `observe` calls through an independently usable
consumer model. Its runnable example imports only our APIs. Expert compute owners
use `ExecutionContext` (the former `Context`) and `Observation<Value>` for selected
measurements without mandatory whole-value readback. Workflow's registered
simulation facade provides the reusable execution and recording bridge.


[CPU/mixed execution](docs/GPU.md) documents hardware inspection, context setup,
verification, connected placement, automatic coherent transfers and Workflow GPU
admission. Existing CPU qualification remains separate from the new GPU evidence.
The [GPU qualification report](docs/GPU-QUALIFICATION.md) records integrated checks,
stored-baseline CPU comparisons, measured CUDA latency and remaining limits.

`PreparedState::restore(deferred_input, completed_steps)` restores independent
state without rerunning the original initializer. The input metadata must exactly
match the prepared transition; loading remains under compute resource admission.
The owning math/model layer validates numerical checkpoint contents, aliases,
program revision and stochastic state. Compute retains the completed transition
count and failure semantics; applications and Workflow own persistence policy.
