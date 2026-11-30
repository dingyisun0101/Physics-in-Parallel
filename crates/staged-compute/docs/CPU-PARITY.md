# CPU parity qualification

This is the retained qualification before the scoped-native pool extension.
Its measurements and limitations remain historical evidence. The
[scoped-native follow-up](CPU-NATIVE-POOL.md) records the approved implementation
and subsequent qualification.

The approved native CPU lowering removes the fixed dispatch/JIT cost from small
objects while preserving the mathematical API, once-bound representation, owned
state, admission and payload accounting. Qualification remains incomplete:
two-CPU allocations and first-use JIT/calibration still have material gaps.

## Implementation and layer boundaries

Generic compute provides `HostAllocation<T>` and checked scoped borrowing. It
reserves declared numerical payload before running the deferred initializer,
retains the admission lease, rejects foreign-context access, and releases the
reservation on failure or drop. Numerical byte counts remain the primitive's
responsibility; they are not inferred from `size_of::<T>()` for heap-owning types.

CPU client creation and backend-arena locking are lazy. Host-only work creates no
unused CubeCL client/pool and takes no unused backend arena. Device-buffer work
still holds the arena through checked completion, including unwinding. A launch
without declared buffers still requires completion. Same-thread recursive scopes
remain rejected, and failed retained transitions remain poisoned.

The external consumer fixture owns native f32/f64 arrays, SIMD entries, ordered
arithmetic and the crossover policy. These are reference primitives, not a new
production mathematical API or a numeric dependency in compute. ISA and scalar
selection occur once per initialized object, outside the numerical loops. Typed
generative initialization avoids an unnecessary encode/decode round trip;
`host-encoded` separately verifies deferred decoding. All numerical storage is
allocated before retained execution, and observations are copied outside timing.

CubeCL selection now includes the useful non-power-of-two upper width after
leaving room for caller/control threads. This resolved the prior narrow f64
addition regression at two million elements without hard-coding a winning width.
Unfused CPU sequences complete each pass before submitting its successor, allowing
the pool to reuse idle workers and their caches. All generated launches remain
checked. Trials using contiguous worker ranges or unchecked kernels were rejected
after they failed to produce a useful improvement; their evidence is retained.

The current primitive uses a 512 KiB per-input serial grain, doubled for its
two-launch reduction. Consequently the element cutoff follows the bound scalar
width. This is a measured policy on the recorded host, not a portable optimum or
a default in generic compute. Whole-process CPU admission remains unchanged.

## Acceptance and measurement

The steady target, declared before these qualification runs, is at most 10%
slowdown relative to native PiP or 100 ns additional call cost, whichever allowance
is larger. Initialization and first dispatch remain separate visible costs. A
steady pass cannot excuse a large cold cost. No finite matrix proves parity for
all programs, hardware, shapes, memory pressure or execution schedules.

Fresh processes isolate native PiP and staged objects. Both use the same inherited
CPU allocation; native PiP keeps its existing algorithms, SIMD and caller-owned
Rayon pool. Staged starts no Rayon pool. Explicit outer `taskset` controls test
supported smaller process-visible allocations without changing an initialized
runtime's affinity. The core still rejects a partial grant within a larger
visible CPU set. Governors, system permissions and perf policy are unchanged.

Each successful process checks the initial and final output exactly and returns
charged payload to zero after drop. All timing samples are retained. Repetitions
rotate process order; comparison uses the median of all independent process
median batch means. Count and minimum-duration warmups precede measurement. The
actual warmup count, cold costs, launch selection, calibration trials, process
memory and source/binary/machine identities are saved.

These deterministic arithmetic laws use exactly representable fixture values.
They do not establish bitwise equality for general scientific reductions, new
physical models or different reduction orders. Historical numerical/performance
assets are unchanged, and are not regenerated to match the new implementation.

## Retained controls

Counts below are operation/precision/length comparisons, each using three fresh
process repetitions per implementation. Earlier failed targets remain in the
evidence even where a later control or implementation resolves them.

| Control | Comparisons | Failed steady targets |
| --- | ---: | ---: |
| One performance core, tiny operations | 40 | 0 |
| One efficiency core, tiny operations | 40 | 0 |
| One performance core, larger arrays, short batches | 20 | 2 |
| Same performance core, targeted longer batches | 8 | 0 |
| One efficiency core, larger arrays | 20 | 0 |
| Two performance cores, automatic serial fallback | 20 | 6 |
| Two performance cores, forced CubeCL controls | 8 | 8 |
| Initial element-based cutoffs | 30 | 2 |
| Native alternatives around those cutoffs | 40 | 3 |
| Current byte-based cutoffs and adjacent odd lengths | 60 | 0 |
| Current cache/streaming bulk controls, 262k–8M elements | 24 | 0 |
| Current reduction cutoffs and bulk controls, through 2M | 10 | 0 |

The two short-batch single-core failures were f32 addition at one million
elements and an unfused f64 chain at 65,536 elements. Longer retained batches
place all eight targeted controls within the target; f32 addition is 1.02× PiP.
Both implementations' original samples show timing variability. This control
does not erase the earlier failures or establish a universal statistical bound.

The native alternatives also show why an unrestricted serial fallback is
unsuitable: at 131,073 f64 elements, native-only addition and unfused chains are
2.73× and 2.53× the parallel PiP reference. The byte-based policy instead leaves
those cases on CubeCL. Its sixty cutoff comparisons all pass, with 720 exact
initial/final checks. Native-only processes record a single thread.

The current bulk controls include addition, stencil, fused and unfused chains
in both precisions at 262,144, 2,097,152 and 8,388,608 elements. The median
ratio is 1.005× for f64 addition at two million elements and 1.006× for its
unfused chain. All twenty-four aggregates pass, although individual process
medians can exceed the target. Reductions separately cover the f32 cutoff at
262,144 elements and both precisions through two million; all ten aggregates
pass. The final three-repeat cutoff/bulk/reduction matrices therefore contain
94 comparisons, 564 fresh processes and 1,128 exact checks. Their largest
observed first dispatch is still measured in seconds, outside the steady target.

These are qualified aggregates on one recorded host. They do not cover every
CPU allocation or hide the demonstrated two-CPU regression.

## Remaining architecture decision

On a two-CPU allocation the current automatic path is serial. In three-repeat
controls it misses six of twenty steady targets, with a worst ratio of 1.93×.
Forcing the existing two-unit CubeCL path also misses all eight targeted
addition/unfused-chain controls, so simply routing those cases to JIT does not
solve the allocation-specific gap.

The broad pilot's first dispatch reaches 15.5 seconds when compiling and tuning
variants. Caller-only native work avoids that cost, but serializing every large
array would sacrifice PiP's parallel throughput. A narrow
[scoped native extension to CubeCL's existing pool](NATIVE-CPU-PROPOSAL.md)
is proposed and awaits approval. It would run precompiled Rust jobs in the same
pool, retain borrowed-data lifetime and panic-draining guarantees, and introduce
no second executor. No dependency patch has been applied.

## Reproduction

Build the opt-in release benchmark with its locked dependency cache:

```sh
CARGO_HOME="$PWD/target/staged-cargo-home" CARGO_TARGET_DIR="$PWD/target/staged-build" \
  cargo +1.97.0 build --offline --release -p staged-consumer --features performance --bin staged-performance -j 2
```

Run an explicit bounded matrix into a new directory; existing evidence is never
replaced. For example, the precision-dependent cutoff controls use:

```sh
python3 tests/staged-consumer/cache_diagnostic.py --run \
  --output target/new-cutover-controls \
  --lengths 65535 65536 65537 131071 131072 131073 \
  --precisions f32 f64 --operations add sum stencil chain separate-chain \
  --modes native automatic --repeats 3 --batch 64 --samples 31 \
  --warmup 64 --warmup-ms 100 --units 32 --lanes 8
python3 tests/staged-consumer/parity_analysis.py target/new-cutover-controls \
  --output target/new-cutover-analysis.json
```

Use `--units` no larger than the process-visible capacity. `host` forces native
CPU arithmetic, `host-encoded` exercises decoding, and `staged` retains fixed
CubeCL controls. Automatic selection is primitive-owned and resolved once.

## Evidence and validation

The [evidence manifest](cpu-parity-2026-11-30/manifest.json) indexes all fifteen
experiment datasets: 2,128 successful fresh processes and 4,256 exact checks,
including pilots and controls whose performance targets failed. Prototypes and
development failures are separate from final qualification. Archives preserve
original JSON/log bytes, per-file hashes, all samples, source/binary identities,
machine envelopes and analysis outputs. Exact measured sources are saved; the
only subsequent Rust source change is a retained rustfmt-only patch. Validation
uses that formatted source. A native-loop disassembly is tied to its binary hash.

All 37 checks pass: four core, twenty-five consumer, four real Workflow
integration and four documentation/API checks. Strict all-feature/all-target
Clippy, formatting and the definition-only feature check pass. All nineteen
frozen baseline assets are unchanged. The sandboxed Workflow attempt failed at
engine startup; a local socket probe recorded `EPERM`. The same approved tests
pass outside that sandbox, where the socket probe succeeds. Both attempts remain
in the evidence. No numerical baseline was rebuilt.

Disposable debug runners, incremental state and diagnostic binary copies are
removed after archival verification. Reusable dependency/LLVM caches and the
current release benchmark remain available; the manifest records cleanup.
