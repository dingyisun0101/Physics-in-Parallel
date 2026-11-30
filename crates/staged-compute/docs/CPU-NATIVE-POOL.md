# Scoped native CPU qualification

The approved extension runs precompiled Rust jobs in CubeCL's existing CPU pool.
All 384 accepted operation/precision/size/allocation comparisons meet the declared
steady target: at most 10% slower than PiP or 100 ns added per call, whichever
allowance is larger. They contain 2,304 fresh processes and 4,608 exact initial
and final result checks. This qualifies the recorded reference primitives and
host, not every program, CPU or scheduling condition.

## API and ownership

Primitive authors use `KernelContext::cpu_scope` and `CpuScope::spawn` for borrowed
Rust jobs. Ordinary definition, initialization, execution and observation APIs
are unchanged. Numerical types remain bound once per object. Typed native
storage retains its payload reservation and admission lease; execution neither
repackages numerical data nor allocates numerical outputs.

The [local CubeCL patch](../../../vendor/cubecl-cpu/PATCH.md) extends the dispatcher
with a native task variant. It creates no second worker pool or dependency family.
JIT tasks retain their engine, resources, dependency counters and barrier behavior.
Native outer callers serialize; jobs are bounded by the admitted CPU capacity.
Nested native scopes execute inline. Pooled compute operations hold the existing
backend arena through completion; caller-only host operations avoid that arena.
Native workers reject recursive compute execution before it could wait on the
parent's arena.

Every borrowed job drains before return or panic propagation. Invariant scoped
lifetimes prohibit escaping borrows. Private lifetime erasure is paired with
completion tickets that outlive closure captures, a body ticket, and a cleanup
guard that drains before the scope is destroyed. Worker panics are retained until
siblings finish and then reach the existing checked failure/poison contract.
The final cleanup cannot unwind while live borrows remain. Queue publication
also counts work before a receiver can decrement it.

Generic compute owns no numeric representation, algorithm, SIMD choice or grain.
The consumer's reference primitives select typed/ISA functions once. Automatic
pointwise and stencil operations use caller-only execution below a per-input
256 KiB grain on allocations up to four CPUs, or 512 KiB on larger allocations.
Single-CPU objects always execute inline. Larger operations share disjoint
256 KiB output tiles among at most eight participants, including the caller.
The shared iterator lets faster participants help finish work without unsafe
numeric pointers. These are measured primitive policies, not portable executor
defaults. Each unfused pass completes before its successor. Sums retain PiP's
serial logical order at every size.

Automatic primitives initialize the shared pool when needed and use no client,
LLVM compilation or JIT tuning. Explicit CubeCL kernel controls remain available
and retain their compilation costs. Workflow continues to own experiment
admission and dispatch. External CPU workspaces must apply the documented local
Cargo patch; this test-branch dependency extension is not a published upstream API.

## Measurements

The recorded host is an i9-13900KF with 32 logical CPUs. Inherited affinity is set
before runtime initialization. Native PiP and automatic objects run in separate
fresh processes with the same visible allocation. Native references retain PiP's
existing Tensor/Model algorithms and caller-owned Rayon pool. Automatic processes
start only the CubeCL pool when needed. Every comparison uses three process
repetitions per implementation and the median of their median batch means.

| Allocation/control | Accepted comparisons | Failed targets |
| --- | ---: | ---: |
| Full allocation: boundaries, bulk, sums and final controls | 98 | 0 |
| Two performance cores, including both precision cutoffs | 70 | 0 |
| Three performance cores, adjacent cutoff controls | 36 | 0 |
| Four performance cores, boundaries and bulk | 80 | 0 |
| One performance core, tiny through one million elements | 50 | 0 |
| One efficiency core, tiny through one million elements | 50 | 0 |
| Total | 384 | 0 |

Both f32 and f64 are covered. Operations are addition, logical-order sum, periodic
one-dimensional Laplacian, three ordered additions fused into one pass, and the
same additions in three separate passes. Bulk controls extend to 8,388,608
elements; sums extend to 2,097,152 so the deterministic fixture's intermediate
sums remain exactly representable in both widths. Fused comparisons include the
benefit of fewer memory passes; they do not isolate generic abstraction overhead.
Separate correctness checks also exercise width-dependent rounding order.

For references taking at least one microsecond, the largest accepted slowdown
is about 6.2%. Below one microsecond, the largest added call cost is under 78 ns. Relative
ratios alone misrepresent very small calls: one-element f32 sum takes about
2.1 ns in PiP and 22.7 ns through the retained lifecycle, an addition of 20.6 ns.
The absolute allowance was declared before qualification.

The final full-allocation controls measure f64 addition at two million elements
at 286.6 microseconds versus PiP's 273.8 microseconds, about 4.7% slower. The
largest bulk slowdown in those final controls is about 5.4%.

Initialization and first dispatch are saved separately. The largest recorded
automatic first dispatch is 16.9 ms versus 13.2 ms for PiP; initialization maxima
are 56.3 ms and 277.7 ms respectively. These maxima span different cases, not
matched ratios or guaranteed bounds. Timers cover object/context construction
and execution, excluding OS process creation. The previous multi-second automatic
LLVM compilation/calibration cost is eliminated. Explicit JIT kernels retain it.

## Failures, source identity and limits

All failed pilots and original samples remain in the evidence. Dispatching one
job per CPU failed all 32 initial full-allocation pilot comparisons. Spin waits
and a separate native inbox did not resolve that design; the inbox was removed.
Fewer participants and shared tiles resolved the bulk failures.

The first four-core qualification missed f64 addition at 65,536 elements by about
20% on the inline path. Lowering the small-allocation grain selects pooled work;
its final median is 5.7 microseconds versus PiP's 8.9 microseconds. All 80 expanded
four-core controls pass, as do the neighboring three-core controls.

Accepted measurements have two preserved source/binary identities. The sole
source change between them is the primitive's cutoff selection in
`performance/diagnostic/instance.rs`. One-CPU objects always remain inline;
two-CPU and full-allocation objects select the same recipes as before. Their
260 accepted comparisons remain applicable. The final binary supplies 124
expanded three/four-core and full-allocation controls. Both exact source snapshots,
the narrow policy diff, all commands and hashes are archived; datasets with
different identities are kept separate.

No outliers are removed. Warmup includes a minimum duration and a completed-call
count; all batch samples, actual warmups, machine envelopes, memory/accounting,
cold costs and source stability checks are retained. Hardware counters and a
sandboxed syscall trace were unavailable; their errors are retained. A permitted
syscall trace is diagnostic evidence only. No governor, host affinity, system
permissions or scientific model was changed. GPU, stress/endurance and arbitrary
custom-kernel performance are outside this qualification.

## Validation and evidence

All 44 checks pass: four core, 31 consumer, four real Workflow integration and
five documentation/API checks, including a borrow-lifetime compile-fail case.
They cover disjoint borrowing, nested scopes, body/worker panic draining, pool
reuse, retained-state poisoning, recursive execution rejection, JIT barriers,
independent objects, both precisions and stencil partition boundaries.
Strict all-feature/all-target Clippy, direct strict Clippy of the patched library,
formatting, definition-only and external-workspace API checks pass. All nineteen
frozen baseline assets are unchanged; no historical numerical baseline is rebuilt.

The [manifest](cpu-native-pool-2026-11-30/manifest.json) indexes the experiment,
development and exact-source archives, including the rejected prototypes and
previous failed qualification. It records the pinned upstream archive, unchanged
registry source, dependency diff and two qualification cohorts. Every archive
member was verified against its original bytes before cleanup.
The [cleanup record](cpu-native-pool-2026-11-30/cleanup.json) lists removed debug
executables, incremental state and archived raw copies, totaling about 4.45 GiB
of logical file data. The current release benchmark, reusable dependency/LLVM caches,
all versioned evidence and frozen assets remain available.

Reproduction uses the existing `cache_diagnostic.py` and `parity_analysis.py`
commands in [the earlier report](CPU-PARITY.md#reproduction), with the recorded
matrix controls. Original complete invocation lists and both qualification
orchestrators are in the evidence. Existing output directories are never replaced.
