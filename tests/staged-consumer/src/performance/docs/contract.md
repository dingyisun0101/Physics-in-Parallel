# CPU performance fixture

This opt-in release binary measures public APIs; it never runs as part of a test
bundle. It has no physical model. Three bounded arithmetic laws use immutable
inputs `a[i] = (i % 16)/8` and `b[i] = 1/2`: `out = a + b`, `out = sum(a)` and
the periodic one-dimensional unit-spacing Laplacian
`out[i] = a[i+1] + a[i-1] - 2*a[i]`. There is one scalar component per site.
All selected inputs, intermediate partial sums and expected outputs are exactly
representable in both precisions. No tolerance or numerical order equivalence
for general scientific data is inferred from these fixtures.

The raw and staged adapters share the same launch function and kernels. Each
unit processes up to 4096 consecutive elements with no barrier. The launch uses
up to the whole visible CPU capacity in its cube dimension; CubeCL CPU distributes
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
