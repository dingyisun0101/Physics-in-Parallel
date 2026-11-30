# CPU performance fixture

This opt-in release binary measures public APIs; it never runs as part of a test
bundle. It has no physical model. Three bounded arithmetic laws use immutable
inputs `a[i] = (i % 16)/8` and `b[i] = 1/2`: `out = a + b`, `out = sum(a)` and
the periodic one-dimensional unit-spacing Laplacian
`out[i] = a[i+1] + a[i-1] - 2*a[i]`. There is one scalar component per site.
All selected inputs, intermediate partial sums and expected outputs are exactly
representable in both precisions. No tolerance or numerical order equivalence
for general scientific data is inferred from these fixtures.

The CPU optimization round adds `((a + b) + b) + b`, with exactly that addition
order. `Chain` performs it in one SIMD kernel/memory pass; `SeparateChain` uses
three kernels and an equally sized scratch buffer. CPU passes complete before
their successors are submitted; the enclosing transition also checks final
completion. Both preserve immutable inputs and the same output.
No physical model or new mathematical public API is introduced.

The explicit CubeCL controls retain the winning unit/lane configuration and original
trial timings in a plan-local OnceLock. The plan fixes the representation, shape,
operation, resource limit and CPU context; there is no process-global selection
cache or user-facing tuning API. Raw and staged controls share this immutable
selection while owning independent numerical buffers. No handle, client or
numerical state survives in the selection. Compilation and tuning occur on first
execution, never in prepare or before deferred initialization. Trials may only
overwrite declared outputs with immutable inputs; this cannot be generalized to
in-place or stochastic updates without separately owned scratch/reference state.

CubeCL's existing native LocalTuner was investigated first. Two diagnostic runs
showed that its device-thread profiling path selected configurations with severe
ordinary caller-thread regressions, even after carrying the scoped stream through
the full profiling round. Those pilots are not acceptance evidence. The final
selector reuses this fixture's standard-library host timing helpers and measures
the actual launch plus buffer-aware completion, in five rotating batches of eight
calls per candidate after compilation warmup. It chooses the smallest median;
all trials are retained in the report. It introduces no dependency, fallback
backend, mathematical DSL, extra worker pool or generic compute policy.

Candidates use powers-of-two unit counts within the accepted limit/useful tile
count and include the non-power-of-two upper limit left after reserving room for
caller/control threads. They use 1/2/4/8 SIMD lanes (one lane for the existing
ordered reduction).
These are a candidate search space, not a hard-coded host winner. Explicit
vector interiors use checked full-vector extents. Scalar tail kernels cover
every remaining element; periodic stencil edges read the original scalar input.
No padding or out-of-bounds masked reads are used. Empty reductions write zero.

The raw and staged adapters share the same launch function and kernels. Each
unit processes up to 4096 consecutive elements with no barrier. The launch uses
up to the selected CPU width in its cube dimension; CubeCL CPU distributes
units to workers and each unit traverses its cubes. Optional `--units N` bounds
primitive launch width within the same unchanged whole-process resource grant;
it does not resize CubeCL's global pool. The final reduction is one unit.
Reduction uses disjoint block partials then a resident second-pass kernel.
Every retained call completes and checks all four authoritative buffers. There
is no hidden observation or per-step allocation of numerical output storage.
The staged adapter intentionally follows the normal public buffer-validation
contract, including small temporary handle/owner vectors outside element loops.
One stable raw stream is reused for the whole run, matching the stable staged
context stream. Fresh streams per raw initialization would measure repeated
runtime memory-pool creation rather than reusable initialization.

Native references call existing PiP Tensor::add_into, Tensor::sum (serial logical
order), and the existing scalar-generic prepared Model Laplacian for both widths.
The native Rayon pool has the same full visible CPU capacity. Its normal native
thresholds remain intact; capacity is not a promise that every operation uses
all workers. Existing numerical source is unchanged. Native algorithms and
reduction order differ from the CubeCL implementation; only raw-versus-staged
isolates abstraction overhead.

Packing, graph preparation, initialization/upload, first dispatch, warmed retained
execution and owned observation are separate. First dispatch shares the process
JIT cache; order is recorded and cannot be used as independent cold-JIT evidence.
Native measurements run in a separate fresh process, without CubeCL workers;
the backend process never starts a Rayon pool. This avoids interleaving two pools
that temporarily poll after work. Execution gets three warmups, nine batches,
and an alternating raw/staged order. The native-only process measures matching
cases separately using the same visible CPU capacity.
Each small case has 32 iterations per batch; other cases have eight. All original
batch means are retained, with median/min/max and no outlier removal. Result
checks and snapshots are outside retained execution. Initialization and observation
timers exclude destruction of the returned value, but include creation/allocation.

Logical payload accounting is checked exactly and returned to zero after each
case. Process RSS/high-water mark/virtual space/thread counts include both
backend implementations, upstream pools, JIT and caches. Native-only totals are
recorded separately. Backend totals do not isolate raw from staged and are not
hard memory limits.
The wrapper must retain source/build/hardware/invocation identity alongside JSON.

## Isolated cache diagnostic

`cache_diagnostic.py` invokes the same release binary with `--diagnostic` in a
fresh process for each operation, precision, length and resident implementation
set. It uses the existing raw, staged and native adapters and the existing
addition/stencil kernels. It introduces no production API or numerical change.
All Rust-runner controls are explicit in each saved command. Fixed units/lanes
avoid launch selection as a confounder; these are experimental controls, not new
primitive defaults. No source packing, allocation, observation, JIT or tuning is
inside the measured batches.

Isolated modes keep exactly one measured object. `raw-staged` keeps independent
raw and staged buffers; `native-pair` keeps two native objects. After initial
exact verification each object receives the same number of completed warmups.
Paired modes rotate the first measured object each round and execute one full
batch before changing objects, matching the historical alternating arrangement.
Every retained batch mean is saved; process order also rotates across repeats.
Initial/final exact checks and return of charged staged payload to zero are
required in every successful process. Native modes initialize no CubeCL client.

The active-array footprint counts only arrays accessed by the kernels: three
per addition object (two inputs/output), two per stencil object (input/output).
It excludes allocated but unused arrays and all other process state. Comparing
this footprint with cache capacity suggests a mechanism but is not a hardware
cache-miss measurement. The evidence records an ordinary `perf stat` capability
probe and its failure reason when counters are unavailable. The runner never
changes affinity, governors, system perf permissions or resource grants.

## Native CPU parity controls

The diagnostic's `host` mode owns typed f32/f64 arrays in a `HostAllocation`.
It reserves the same declared numerical payload before materialization, retains
the same admission lease and preserves immutable inputs, fixed metadata, exact
operation order and independent observations. ISA entries are selected once per
initialized object. Native arithmetic is primitive-owned; generic compute has no
numeric dependency, SIMD policy, threshold or second thread pool.

`automatic` selects a precompiled native CPU recipe before initialization. The
inline per-input grain is 256 KiB for allocations of up to four CPUs and
512 KiB for larger allocations, converted to elements using the bound scalar
width. Single-CPU objects
execute inline. Sums retain PiP's serial logical fold at every size, including
general inputs; they do not regroup arithmetic to obtain parallel speedup.

Larger pointwise and stencil objects use the approved scoped-native extension to
CubeCL's existing pool. A primitive-owned shared iterator lends disjoint 256 KiB
output tiles to at most eight participants, bounded by the admitted capacity and
the number of tiles. The caller also processes tiles. This balances work across
unequal cores without numerical copies, per-element type dispatch, a new pool or
unsafe data pointers. Each unfused pass drains before the next pass begins.
These grains and the participant cap are measured reference-primitive policies,
not generic compute defaults or a portable hardware optimum.

Automatic objects start the existing pool during deferred initialization after
CPU admission. They create no unused client, compile no LLVM kernel and run no
JIT calibration. The explicit raw/staged CubeCL controls retain their plan-local
selector and cold compilation costs. CubeCL still owns the workers; Workflow
still owns experiment admission and dispatch.

Version 2 diagnostic reports also retain initialization, first-dispatch cost,
selected configuration and all calibration samples. `--auto` enables selection
for the fixed CubeCL controls as well; `--modes` chooses process-resident controls.
Addition, reduction, stencil, fused and separate chains are available. Native
references keep the existing PiP implementations and caller-owned Rayon pool;
native staged controls create no Rayon pool. Cold compilation/calibration must
remain visible separately from steady-state execution. The ongoing acceptance
target is at most 10% steady-state slowdown or 100 ns additional call cost,
whichever allowance is larger, with unfiltered repetitions and exact checks.

`host` and automatic native initialization fill typed arrays directly from the
deferred recipe after budget reservation. `host-encoded` separately exercises a
deferred encoded source. Their initial/final states are checked for equality;
neither path repacks or decodes during execution. CubeCL client startup and arena
locking are lazy. Caller-only objects start no unused backend pool and acquire
no unused backend arena; pooled native objects hold the shared arena through
completion without creating a client. This does not change caller/Workflow admission.

`parity_analysis.py` verifies saved source stability, per-file hashes, successful
commands, exact-check counts and zero payload after drop before comparing all
process medians. It keeps datasets with different source identities separate,
retains failed targets, and records cold initialization/dispatch independently.
