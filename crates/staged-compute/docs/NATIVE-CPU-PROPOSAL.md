# Scoped native execution in the existing CPU pool

Status: explicitly approved and implemented on the test branch, under performance
qualification. The local [dependency patch](../../../vendor/cubecl-cpu/PATCH.md)
records its exact upstream base, lifetime guarantees and external build setup.

The approved CPU fast path already avoids dispatch/JIT for small objects, while
preserving fixed representation, independent state, admission and payload
accounting. Completing each unfused pass before scheduling its successor resolved
the broad pilot's sequence-throughput failures. Before this extension, remaining limits included the
serial fallback on a two-CPU allocation and first-dispatch calibration as high as
15.5 seconds. The [qualification follow-up](CPU-NATIVE-POOL.md) records their
resolution and retained failures. Steady-state throughput alone cannot qualify these lifecycle costs
as comparable to PiP.

## Ownership and interface

Extend the upstream `cubecl-cpu` implementation with a scoped native-task entry
point that uses its existing process-wide pool. Keep the pinned upstream release
as the base and retain a narrow reviewed local dependency patch on the test
branch. No new Rayon pool, independent executor, dependency family, GPU backend,
public mathematical API, or physical-model change is proposed.

The operation-author API follows Rust's established scoped-thread pattern:

```rust,ignore
context.cpu_scope(|scope| {
    for (index, output) in outputs.chunks_mut(grain).enumerate() {
        let inputs = matching_inputs(index, output.len());
        scope.spawn(move || native_kernel(inputs, output));
    }
})?;
```

`staged-compute` supplies admission/lifetime checks and delegates to CubeCL.
CubeCL owns the pool, worker placement and task completion. The primitive owns
grain, array partitioning, representation and compiled numerical functions.
The caller can participate in work, with the total active participants bounded by
the accepted process-visible CPU allocation. Single-CPU work runs inline.

Compute calls into the shared pool use its existing backend-arena serialization,
including completion, so independent native/JIT submissions cannot each claim
the whole admitted CPU set concurrently. Caller-only host operations retain the
arena-free path. A native worker must reject recursive compute execution rather
than wait for the parent scope's arena; native nested work runs inline or within
the already active scope. Direct upstream users need an equally explicit
concurrency/participant bound rather than an unbounded number of active callers.

The existing JIT task continues to carry its engine, resource keepalive, stream
dependency counter and barrier requirements. Native jobs add another task body
inside that same pool rather than synthesizing an LLVM kernel or creating a
second pool. Standard CPU math can use ahead-of-time Rust specialization; custom
CubeCL kernels and future GPU lowering remain available.

## Required guarantees

- A job may borrow disjoint owned CPU slices for the lifetime of the scope.
  Every job finishes before those borrows, the admission lease or payload owner
  can be released. Detached native jobs are not exposed.
- Errors/unwinding drain every submitted job. A panicking worker reports its
  panic and completes its accounting rather than killing the pool or stranding
  a wait. Compute's existing failure/poison behavior remains authoritative.
- Nested scopes cannot deadlock by waiting for workers that are all waiting on
  nested work. A worker-local nested path may execute inline.
- Original JIT ordering, barriers, failed-buffer checks and lifetime rules remain
  intact. Native jobs neither claim to write device buffers nor bypass their
  failure tracking.
- No numeric type, precision default, scientific law, file format or mathematical
  initialization policy moves into the generic executor.

## Qualification

First verify scope lifetimes, nested calls, panic draining, pool reuse, admission
and coexistence with JIT tasks. Then compare identical operations against PiP in
isolated fresh processes, with matched warmup and retained unfiltered samples.
Include first use, initialization and steady-state execution; both precisions;
tiny/odd/tile boundaries and cache/streaming sizes; fused and unfused sequences;
and supported process-visible CPU allocations. Preserve historical data and
record the dependency patch identity with every new result.
