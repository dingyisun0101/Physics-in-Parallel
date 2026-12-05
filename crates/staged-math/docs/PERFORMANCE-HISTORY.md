# Historical record

This page preserves earlier observations and checkpoints. Current completion and
limits are in [readiness](READINESS.md) and [performance](PERFORMANCE.md).

# Mathematical CPU and mixed-mode measurements

## Matched scientific tools

The [source-stable scientific-tool report](qualification/scientific-tools/20261202T085731270358Z/report.json)
passes all 24 profiles and retains 432 rotated samples: f32/f64 at 16, 4,096 and
65,536 entries. Current PiP and staged-math use identical inputs, native reusable
output policy, compiler and one timed CPU. No historical producer was rebuilt.
The [ledger](../../../tests/staged-math-consumer/scientific_tool_ledger.json)
declared the 1.25x reference median + 1000 ns budget before measurement.

| Operation, 65,536 entries | f32 staged / PiP | f64 staged / PiP | Staged f32 / f64 time |
| --- | ---: | ---: | ---: |
| Equal-weight neighborhood mean | 0.799x | 0.730x | 128.80 / 128.78 µs |
| Unequal-weight neighborhood mean | 1.013x | 1.032x | 163.48 / 182.28 µs |
| Indexed normal samples | 1.002x | 0.999x | 1,450.23 / 1,957.80 µs |
| Reusable spatial rebuild | 1.002x | 1.006x | 1,494.28 / 1,502.20 µs |

Equal-weight graph caches retain prefixes computed by the same ordered additions,
then select by neighbor count; this preserves native bits while avoiding repeated
warm floating additions/divisions. Unequal weights retain the ordered reduction.
Indexed samples and candidate-pair order match unchanged PiP exactly. Independent
integer/edge/distance oracles are in the consumer correctness suites.

These measurements cover the native interoperability calls used by current
models. They exclude graph construction, deferred-facade admission, stateful RNG
filling, Fourier and GPU. Full candidate-controller timing/RSS and exact frozen
outputs are a separate gate in [readiness](READINESS.md). Earlier localized
lifecycle and tiny-call overhead below remains visible. The verified resource
scope peaked at 2.91 GiB, with no soft/hard-limit or OOM events.

## Current scientific candidate controllers

The [exact candidate report](qualification/downstream/20261202T092237193409Z/report.json)
retains full-controller timing, setup, raw trial payloads and per-invocation RSS,
alongside all 36 exact correctness comparisons. Ratios below use stored historical
medians and are **diagnostic**: current four logical workers use CPUs 0,1,2,3,
sharing two physical cores; the historical four-worker probes used four physical
cores (0,2,4,6). No historical producer was rebuilt.

| Controller | One-worker ratio range | Four-worker historical ratio range |
| --- | ---: | ---: |
| OmniFluid | 0.983–0.999x | 0.981–1.000x |
| DSES | 0.978–1.209x | 1.406–1.581x |
| Fandong | 0.699–0.925x | 1.029–1.230x |

DSES one-worker Fourier costs are 200.58 µs (f32, 1.209x historical) and
252.10 µs (f64, 1.185x). Finite input/output checks remain enabled. The four-worker
ratios do not establish a matched-hardware model regression or parity; they stay
visible as a measurement limit. The separate matched current-PiP corpus above
passes and isolates the reused native kernels. No universal model speed claim is
made from either corpus.

## Compact matrix lifecycle

The [predeclared ledger](../../../tests/staged-math-consumer/packed_ledger.json)
and [current report](qualification/packed/20261201T221509141545Z/report.json)
cover 12 diagonal profiles and 360 samples: f32/f64, 16/4,096/1,000,000 canonical
entries, positive-zero and nonzero-one clone sources, six variants and five
rotated trials. Initialization always creates canonical zeros. Clone sources
have matching native values and cardinality; the nonzero sources initialize the
entire canonical allocation before timing. Standard Vec and unchanged PiP
DiagonalMatrix provide direct comparisons. Staged timing includes admission,
fixed-binding lifecycle and complete owner drop. Definition construction,
preparation and first initialization are recorded separately. No logical dense
matrix is allocated for the staged diagonal.

| Precision | Canonical entries | Staged zero initialization | Staged / PiP | Staged nonzero clone | Staged / PiP |
| --- | ---: | ---: | ---: | ---: | ---: |
| f32 | 1,000,000 | 70.738 µs | 1.010× | 139.283 µs | 1.006× |
| f64 | 1,000,000 | 154.760 µs | 1.004× | 280.243 µs | 1.005× |

Large initialization is within 1.2% and nonzero cloning within 0.7% of PiP medians
in this bounded run. This is not universal parity: zero-only cloning is
1.90× (f32), 1.82× (f64) slower. The [original zero-only report](qualification/packed/20261201T215811229899Z/report.json)
and [first expanded-fixture report](qualification/packed/20261201T220402000766Z/report.json)
are retained. The gap depends on the numerical source fixture. Allocation/page
backing and caching are plausible explanations, not separately measured facts;
no algorithm change is claimed to eliminate it. Tiny staged clones take about
0.43 µs, roughly 90× the direct PiP allocation/copy in the 16-entry cases. The
report retains every size, source fixture, absolute time and sample range.

Zero/identity initialization and unchanged full-owner copies touch canonical
entries only. Full-owner integer lifetime validation checks canonical entries
and one constant-background witness. A million-entry diagonal occupies 4 MB as
f32 or 1 MB when bounds `0..=7` bind it to u8. These are resident payload sizes,
not process RSS. Selected copies, casts and most arithmetic still traverse
logical entries; specialized diagonal/triangular products, solves and complete
structured performance qualification remain pending. This measurement launches
no GPU work and makes no claim about those algorithms.

## Fused CPU inner products

The [predeclared ledger](../../../tests/staged-math-consumer/inner_product_ledger.json)
and [current report](qualification/inner-products/20261201T221719695039Z/report.json)
cover ten contiguous real profiles and 300 samples: f32/f64, 1 to 1,048,576
entries, six variants, five rotated trials. Inputs are already initialized;
staged result admission/ownership/drop is timed. Recipe construction, preparation
and first full initialization are recorded separately. Each result is checked
exactly against `6 * entries`. PiP, checked/unchecked Vec and pinned nalgebra
0.35.0 provide independent CPU comparisons; historical frozen producers are not
rebuilt or executed.

| Precision | Entries | Staged new result | Staged / PiP | Staged / nalgebra |
| --- | ---: | ---: | ---: | ---: |
| f32 | 1 | 0.363 µs | 95.388× | 423.452× |
| f64 | 1 | 0.362 µs | 127.166× | 422.226× |
| f32 | 4,096 | 1.905 µs | 1.245× | 5.971× |
| f64 | 4,096 | 1.924 µs | 1.255× | 3.930× |
| f32 | 1,048,576 | 398.032 µs | 1.002× | 2.856× |
| f64 | 1,048,576 | 410.464 µs | 1.010× | 1.533× |

The four 262,144/million-entry profiles are within 1.1% of their PiP medians in
this run. Million-entry supplied destinations take 398.188 µs (f32) and 411.862 µs (f64). Corresponding new-result sample ranges are 397.938–398.113 µs (f32) and 407.289–420.019 µs (f64).
Tiny lifecycle overhead and faster differently ordered nalgebra reductions remain
visible. The [diagnostic checkpoint repeat](qualification/inner-products/20261201T204554037584Z/report.json),
[intermediate storage repeat](qualification/inner-products/20261201T220055524956Z/report.json)
and [earlier optimized run](qualification/inner-products/20261201T200203773678Z/report.json)
are preserved. This repeat follows compact storage and result-role/bounds support;
no successful dense numerical-loop reassociation or additional element checks
were introduced.

The [initial report](qualification/inner-products/20261201T195335439413Z/report.json)
is retained: large pairings were about 4× slower than PiP and 3× slower than the
checked native fold. The qualified candidate moves successful field finite
checks to the end of the same ordered fold, replaying checked operations only
to identify a failure. It preserves multiplication and accumulation order,
including signed-zero/subnormal/cancellation cases. Integers keep per-operation
overflow checks. No product array is created.

Nalgebra's pinned `base/blas.rs` implementation uses eight accumulators and a
different reduction order. Its faster results here do not establish equivalence
to the prescribed single logical fold for arbitrary inputs. The benchmark data
give exact results for both algorithms; broader numerical/algorithm selection
remains separate work.

All timing uses one pinned CPU. Build/test scopes enforce the user's
[resource ceiling](../../../docs/STAGED-MATH-RESOURCE-BUDGET.md); the combined
correctness/build/measurement scope peaked at 7.00 GiB RAM. Its soft memory
threshold triggered reclaim; there were no hard-limit or OOM events. These are bounded warm contiguous Real
CPU measurements, not performance qualification for sparse/strided/Complex/
Integer, GPU, multicore, complete initialization, linear algebra or downstream
scientific applications. All frozen numerical assets stayed unchanged.

## Native CPU crates

The [native crate run index](qualification/native-crates/latest.json) identifies
run `20261201T062023661215Z`. The reference crates are pinned benchmark-only
dependencies: [ndarray 0.17.2](https://docs.rs/ndarray/0.17.2/ndarray/) and
[nalgebra 0.35.0](https://docs.rs/nalgebra/0.35.0/nalgebra/). That historical run
used both as benchmark-only dependencies. The current optional `algorithms`
feature also uses nalgebra internally; default scalar and tensor-only builds do
not depend on it. ndarray remains a benchmark reference. Their enabled features are recorded from Cargo's
resolved graph: ndarray `std`; nalgebra `std,matrixmultiply`. No reference Rayon
or BLAS feature is enabled. A standard-library Vec control and existing PiP are
measured alongside them.

All 28 declared case profiles completed with exact correctness checks: seven
length/chain combinations, f32/f64 and two allocation contracts. This produces
112 variant measurements and 1,008 retained timing samples. The CPU is an Intel
Core i9-13900KF, pinned to core 0 with one admitted thread. All variants use the
same Rust 1.97.0 release build and workspace optimization profile, without added
CPU-specific or floating-point flags. The source archive, lockfile, selected
features, environment, dynamic libraries and raw samples are retained. Source
hashes remained unchanged during the run; maximum runtime RSS was 431,632 KiB.

Each allocating launch fills one contiguous quarter-valued source and computes
`result = source + source`, then adds the original source `steps - 1` times.
It allocates a new result for each operation and drops all per-launch owners.
Both native operands are borrowed explicitly to avoid owned-buffer recycling.
Staged warm launches reuse their prepared typed controller. Definition
construction, preparation, first initialization and full observation are measured
separately and excluded from the warm times below. These are CPU timings only.

Median warm allocating times are:

| Entries / additions | Precision | Staged CPU | ndarray | nalgebra | Staged / ndarray | Staged / nalgebra |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 1 | f32 | 0.272 µs | 0.015 µs | 0.013 µs | 18.46× | 20.82× |
| 1 / 1 | f64 | 0.268 µs | 0.015 µs | 0.013 µs | 18.11× | 20.55× |
| 4,096 / 16 | f32 | 5.456 µs | 3.652 µs | 3.548 µs | 1.494× | 1.538× |
| 4,096 / 16 | f64 | 11.262 µs | 10.206 µs | 10.143 µs | 1.103× | 1.110× |
| 1,048,576 / 64 | f32 | 14.580 ms | 14.565 ms | 14.557 ms | 1.001× | 1.002× |
| 1,048,576 / 64 | f64 | 37.036 ms | 36.940 ms | 36.997 ms | 1.003× | 1.001× |
| 8,388,608 / 96 | f32 | 973.452 ms | 973.421 ms | 971.616 ms | 1.000× | 1.002× |
| 8,388,608 / 96 | f64 | 1978.408 ms | 1976.586 ms | 1982.741 ms | 1.001× | 0.998× |

Across every million-entry and eight-million-entry case, including single
additions, staged is within 2.1% of both reference crates' medians. This is an
observed range on this machine, not a statistical equivalence or universal
performance claim. Small operations retain material overhead. The 4,096-entry
single f32 addition takes 0.591 µs through staged versus 0.335 µs for ndarray and
0.282 µs for nalgebra: 1.76× and 2.10× respectively. PiP and Vec results for every
case remain in the report rather than being omitted when they are faster.
Single-addition million-entry trials are noisier: the largest full sample range
is 46.6% of its median (nalgebra f32). The reported 2.1% difference between medians
must not be interpreted as that level of measurement accuracy.

Staged retains its finite-input/result error policy, including conservative range
proofs that admit unchecked inner loops when safe. Native references use ordinary
floating arithmetic without equivalent errors. Every fixture's intermediate
values are exactly representable and bounded by 24.25, and every output entry is
checked exactly before timing. The comparison does not isolate the cost of the
execution API from the cost of its numerical policy.

The separate preallocated profile owns inputs and outputs before timing. Its
first addition overwrites the destination and subsequent additions update that
destination in place, preserving the same arithmetic order. It excludes filling
inputs, allocation, dropping owners and staged execution. Public ndarray Zip and
in-place addition, nalgebra `add_to` and in-place addition, and native slices
implement this profile. Staged has no current ready-destination equivalent, so
there is no claimed staged preallocated comparison.

For the eight-million-entry/96-addition cases:

| Precision | ndarray preallocated | nalgebra preallocated | Vec preallocated | Staged allocating / fastest native preallocated |
| --- | ---: | ---: | ---: | ---: |
| f32 | 236.891 ms | 239.203 ms | 240.230 ms | 4.11× |
| f64 | 517.636 ms | 517.128 ms | 517.284 ms | 3.83× |

These cross-profile ratios include differences in allocation, page commitment,
buffer traffic and cache residency. They identify a practical target for reusable
destinations and eligible internal buffer reuse; they do not establish a 4×
arithmetic-kernel deficit. Preallocated arrays for all three native variants
remain allocated throughout that profile. Each profile independently calibrates
a common repetition count to at least 5 ms for every variant, then records nine
trials with rotating variant order. No speed acceptance threshold was set or
retrofitted for this exploratory comparison.

Reproduce with `python3 tests/staged-math-consumer/native_crates_performance.py`.
Verify all retained case identities, medians, ratios, samples, feature selections
and source archives with `python3 tests/staged-math-consumer/verify_evidence.py`.
This corpus does not measure reductions, matrix products, solvers, decompositions,
strided arithmetic, multicore scaling, GPU execution or downstream scientific
models. Those require their own comparable native references as implemented.

## Native scalar addition

The [latest run index](qualification/native-scalar/latest.json) identifies the
retained report containing every
declared case, raw paired samples, compiler, CPU/affinity and source hashes.
Each timestamped source archive preserves its measured revision; earlier reports
remain unchanged. The latest native run is `20261201T023039981997Z`. The independent-buffer pilot
is retained separately; the refined run makes all variants borrow identical
allocations to remove that source of cache/address bias.

All 192 declared cases ran: sixteen numerical representations, four lengths and
three explicit destination forms. All met the predeclared facade budget against
the direct kernel with the same checked numerical policy. That budget does not
accept the cost of the policy itself and does not establish parity with PiP.

Representative ratios for 1,048,576 entries and an existing destination are:

| Representation | staged / unchecked PiP | staged / direct checked kernel |
| --- | ---: | ---: |
| i8 | 3.859 | 1.000 |
| i128 | 1.035 | 1.017 |
| f32 | 1.405 | 1.002 |
| f64 | 1.076 | 0.991 |
| Complex f32 | 1.202 | 0.864 |
| Complex f64 | 1.131 | 0.997 |

Inputs are validated outside timing for both checked variants. The direct
checked reference checks only new results, matching validated ScalarValue
semantics; it does not repeat the raw public capability's input checks. Complex
kernels now inline through their private proof boundary.

This isolates checked scalar addition and destination grammar. It does not
measure tensor initialization, reductions, mutable views, GPU kernels or models.
Setup/validation occurs outside the preallocated core timing and is recorded
separately. Runtime maximum RSS was 84,208 KiB; build memory is not included.

The meaningful remaining slowdowns are in checked paths. Native scalar operations
still check their result. Dense initialization now has an independently tested
range-proof path: immutable source ranges establish representable endpoint sums
before entering a native loop. An inconclusive proof falls back to checking actual
paired results. These initialization facts are not lifetime guarantees for later
mutations. Dense and retained execution require their own measured qualification;
the scalar measurements do not establish their performance.

Reproduce this bounded corpus with:

```sh
python3 tests/staged-math-consumer/performance.py
```

Each invocation retains a separate timestamped run, including failures. Do not compare an unchecked
reference with a checked candidate and attribute the entire difference to the API.

## Prepared dense initialization

The [dense CPU run index](qualification/dense-cpu/latest.json) identifies a
separately retained 72-case run, with its own source archive and predeclared
case ledger. All cases completed within the declared 1.20× PiP plus 2 µs
per-launch triage budget. Source hashes remained unchanged during the run. The latest dense run is
`20261201T054407479486Z`, after coherent CUDA storage and component placement were
integrated. Earlier source archives and reports remain available.

Both variants import the same exact fixture values, evaluate additions in the
same order, allocate results and drop all per-launch owners. Warm staged launches
reuse a prepared typed controller and cached validation of immutable input.
Construction, preparation, first initialization and observation are separate.
Each staged launch has a strict charged-payload budget of three arrays; consumed
intermediates are released at their statically compiled last use. Views still
retain their aliased source allocation.

For 1,048,576 entries, median staged/PiP initialization ratios were:

| Representation | One addition | 64 additions |
| --- | ---: | ---: |
| i8 | 1.004 | 0.859 |
| u32 | 0.984 | 0.772 |
| f32 | 0.983 | 0.775 |
| f64 | 0.985 | 0.810 |
| Complex f32 | 0.880 | 0.768 |
| Complex f64 | 0.868 | 0.643 |

Tiny launches have a real relative gap: a one-element single addition took
0.217–0.224 µs through staged initialization, about 5.25–5.80× the direct PiP
path. The fixed overhead is below the predeclared absolute allowance, but that
does not mean the relative slowdown disappeared. A one-element 64-addition
launch took 3.49–3.84 µs, about 1.89–2.18× PiP. Native scalar use avoids the
prepared execution lifecycle and has its own measurements above.

For the million-entry single f32 addition, construction took 1.232 ms,
preparation 4.369 µs, first initialization 2.896 ms and observation 0.180 ms.
Maximum measured process RSS across this corpus was 151,940 KiB. Charged native
payload, immutable descriptors, host snapshots and allocator caches are distinct.

These measurements qualify this bounded contiguous initialization corpus. They
do not cover retained mutation, strided arithmetic, reductions, GPU or models.
Reproduce it with `python3 tests/staged-math-consumer/dense_performance.py`;
each invocation retains a separate timestamped run, including failures.

The complete measured case identities, samples and archived source hashes can be
verified without rerunning measurements:

```sh
python3 tests/staged-math-consumer/verify_evidence.py
```

## Ranked container comparison

The [container run index](qualification/container-cpu/latest.json) identifies run
`20261201T054519631538Z`. All 72 declared cases ran through four variants: PiP,
Tensor, Vector and Matrix, with nine rotating paired trials per variant. Values
and arithmetic order match exactly before timing. The staged variants share the
same immutable typed input and each launch has the same three-array charged
payload limit. A matrix has one row and `length` columns in this timing corpus;
asymmetric multirow/strided layouts have separate correctness tests.

All cases pass the existing PiP budget of 1.20× plus 2 µs per launch. Vector and
Matrix also pass a predeclared wrapper budget of 1.10× Tensor plus 100 ns per
launch. Source hashes remained unchanged during measurement. No budgets were
adjusted after measurement; the archived source includes the original case ledger.

The earlier run `20261201T043228237978Z` is retained with its wrapper-budget
failure for f32, 4,096 entries and one addition. Its roughly 10 µs trials show a
frequency/timing transition and an outlier: Matrix/Tensor median time was 1.334×.
The new measurement protocol calibrates a common repetition count until every
variant takes at least 5 ms, then retains nine rotating trials. It changes sample
duration, not mathematical work or comparison budgets. The rerun measures that
case at 1.007× Matrix/Tensor in the retained historical run
`20261201T043507832271Z`. This resolves the observed measurement instability;
it does not prove that all future timing variation is absent.

Across million-entry cases, median Vector/Tensor ratios range from 0.982 to
1.022; Matrix/Tensor from 0.963 to 1.018. Across the full corpus the respective
ranges are 0.966–1.032 and 0.963–1.027. These are measured ratios, not a claim of
exactly zero elapsed-time overhead or statistical significance. The wrappers are
transparent one-field owners; they add no storage fields, payload copies or
numerical loops. Consumer checks cover that layout and unchanged allocation when
moving a ready wrapper into the general Tensor interface.

For million-entry cases, median wrapper/Tensor ratios were:

| Representation | Vector: one addition | Matrix: one addition | Vector: 64 additions | Matrix: 64 additions |
| --- | ---: | ---: | ---: | ---: |
| i8 | 1.002 | 1.000 | 0.996 | 0.994 |
| u32 | 0.982 | 0.963 | 0.995 | 0.996 |
| f32 | 0.992 | 0.987 | 0.996 | 0.998 |
| f64 | 1.019 | 1.010 | 1.003 | 0.997 |
| Complex f32 | 1.019 | 1.014 | 0.996 | 0.998 |
| Complex f64 | 1.013 | 1.014 | 1.004 | 1.001 |

The existing tiny-launch gap remains: one-element single-addition Vector and
Matrix launches take 0.226–0.237 µs, about 5.82–6.50× PiP. This stays visible even
though absolute allowances pass. Maximum process RSS was 152,132 KiB.

This qualifies contiguous prepared addition initialization through these wrappers,
not matrix products, retained mutation, GPU or downstream models. Reproduce with
`python3 tests/staged-math-consumer/container_performance.py`; each run preserves
its own reports, raw samples, source archive and failures.

## Joint object initialization

The [joint-object run index](qualification/objects-cpu/latest.json) identifies run
`20261201T054707894415Z`. Its 24 declared cases cover real f32/f64 tensors,
four lengths and three addition-chain lengths. Each case also initializes an
independent Integer scalar, selected as u8 from its lifetime bounds, and a Boolean
scalar. All three variants produce exactly equal values before timing: allocating
PiP with native scalar fields, three separately prepared staged owners, and one
ObjectCollection. Each staged variant has the same charged budget of three real
arrays plus two scalar bytes. Construction, preparation, first launch and
observation are measured separately from warm initialization.

All cases pass the predeclared PiP triage budget of 1.20× plus 2 µs per launch
and the joint/separate budget of 1.10× plus 100 ns per launch. Nine rotating paired
trials are retained for each variant; measured source hashes remained unchanged.
Across this corpus, joint/separate median time ratios range from 0.798 to 1.008.

Representative million-entry ratios are:

| Representation | Joint / separate: one addition | Joint / PiP: one addition | Joint / separate: 64 additions | Joint / PiP: 64 additions |
| --- | ---: | ---: | ---: | ---: |
| f32 | 0.994 | 0.954 | 1.000 | 0.743 |
| f64 | 1.008 | 0.986 | 0.998 | 0.812 |

The tiny-launch gap remains material: a one-element single-addition collection
takes 0.462–0.463 µs, about 11.31–11.44× PiP's 0.041 µs, while taking about 0.80×
the time of three separately prepared staged owners. Passing the absolute budget
does not establish PiP parity. Maximum process RSS was 95,612 KiB.

This corpus qualifies CPU joint initialization of independent equality components.
It does not measure retained writes, heterogeneous GPU placement, general
conversion relationships or downstream models. Reproduce it with
`python3 tests/staged-math-consumer/object_collection_performance.py`; reports,
samples, source archives and failures are retained per invocation.

## Automatic mixed CPU/CUDA initialization

The [mixed run index](qualification/mixed/latest.json) identifies run
`20261201T055548978363Z`. All eight predeclared cases ran through allocating PiP,
staged CPU and automatic mixed execution. The GPU was an RTX 4090 with driver
580.178.04; the report records its identity, actual placement, compiler/profile
sources and raw samples. CPU work was pinned to one admitted core, with PiP
limited to one thread. These ratios compare against that single-core reference.

Each case initializes a constant quarter-valued source and evaluates the same
ordered addition chain at f32/f64. Values are checked exactly before timing.
The four workloads are one entry/one addition, 4,096 entries/16 additions,
1,048,576 entries/64 additions, and 8,388,608 entries/96 additions. Preparation
selects CPU for the first three and GPU for the last; tests assert these actual
targets rather than infer GPU execution from a compiled feature.

All cases pass the predeclared 1.20× PiP plus 2 µs warm-initialization budget and
the mixed/CPU budget of 1.10× plus 500 ns. A common repetition count is calibrated
to at least 5 ms per variant, followed by nine rotating paired trials. Sources
remain unchanged during measurement. Maximum runtime RSS was 470,080 KiB,
including runtime overhead and host snapshots; it is not GPU payload usage.

For the largest 96-addition chains:

| Precision | PiP warm initialization | Staged CPU warm initialization | Mixed GPU warm initialization | CPU / GPU |
| --- | ---: | ---: | ---: | ---: |
| f32 | 979.753 ms | 992.612 ms | 13.624 ms | 72.86× |
| f64 | 1973.460 ms | 1999.034 ms | 25.733 ms | 77.68× |

GPU first initialization took 23.811 ms for f32 and 39.590 ms for f64. These are
ambient-cache observations; no controlled cold-JIT claim is made. Full first
observation took 39.664 ms and 75.513 ms respectively, compared with CPU
observation at 9.647 ms and 19.404 ms. Transfer and observation costs remain
visible and are excluded from warm-initialization ratios. The previous retained
mixed run, `20261201T053944425631Z`, predates the contiguous readback fast path;
no report or sample was overwritten. Strided observation still gathers a selected
enclosing span, while contiguous readback avoids per-entry index arithmetic.

Smaller mixed regions remain on CPU and take 0.994–1.016× staged CPU time across
these six cases. Tiny mixed initialization still takes 0.276–0.279 µs versus
PiP's approximately 0.039 µs: a 7.04–7.19× relative gap. Passing the absolute
allowance does not establish tiny-operation parity.

This corpus qualifies only the declared initialization workloads on this machine.
It does not qualify a universal placement model, parallel ordered reduction,
retained updates, all transfer frequencies or linear algebra. The initial model
includes a conservative startup charge and does not learn warm-cache history.
Reproduce with `python3 tests/staged-math-consumer/mixed_performance.py` on admitted
CUDA hardware. The independent real-device correctness report and its explicit
hardware-test counts are in [GPU support](GPU.md).

## Structured diagonal products and actions

The [longer paired checkpoint](qualification/structured/20261201T233913723764Z/report.json)
retains 12 f32/f64 profiles and 378 samples against Vec, nalgebra DVector and PiP's
existing diagonal action. All complete calls allocate/drop an independent output;
staged additionally includes admission, fixed bindings and numerical validation.
Sources and all 19 frozen assets stayed unchanged during measurement. Each run
used one pinned CPU inside the 30% resource scope. This is a kernel checkpoint,
not complete structured algebra or scientific downstream performance qualification.

Every million-entry profile meets the predeclared reference budgets. Staged/Vec
median ratios are 1.045/1.069 for f32/f64 matrix-vector actions and 1.022/1.037 for
diagonal matrix products. Corresponding actions take 0.332/0.480 of PiP time and
0.722/0.786 of nalgebra time. Products take 0.515/0.507 of nalgebra time. The
canonical contiguous path fuses independent multiplication, writing and finiteness
checks; integer multiplication remains checked, and ordered signed-zero results
are preserved. No reduction is reassociated and no unsafe buffer filling is added.

The **whole strict corpus does not pass**: four 4,096-entry profiles exceed the
Vec median-times-1.25 plus 1,000 ns allowance by approximately 64, 230, 179 and
373 ns. Their complete staged medians are 1.65–2.44 microseconds. The corresponding
PiP/nalgebra comparisons and all sixteen-entry absolute budgets pass. Preserve
these localized misses instead of treating large-case results as universal parity.

The [first run](qualification/structured/20261201T232727983096Z/report.json)
retains the push-loop bottleneck and failed budgets. The [fused-fill repeat](qualification/structured/20261201T233149453236Z/report.json)
improves those kernels but has a noisy f64 million-entry action (0.888–2.083 ms).
Only sample duration/count increased for the longer checkpoint; passing budgets
and case identities did not change. Raw ranges and every failure remain archived.
Later changes separate private modules and fix structural-zero unary/cast behavior;
this report's source archive identifies the exact measured checkpoint.

## Compact ordered reductions

The [predeclared ledger](../../../tests/staged-math-consumer/compact_reduction_ledger.json)
compares complete ready diagonal sums and bilinear pairings at 16, 4,096 and
1,048,576 stored entries, in f32/f64. Vec and current PiP Tensor contain the
independent diagonal coefficients and preserve ordered folds. Every staged call
includes scalar admission, validation, allocation and drop; observations and
initialization are outside timing. Nalgebra DVector is recorded separately since
its dot may reassociate. The unchanged gate is staged median ≤ 1.25 × each ordered
reference median + 1,000 ns.

The [source-stable repeat](qualification/compact-reductions/20261202T041920620557Z/report.json)
retains all 432 samples across 12 profiles, nine rotated trials per variant, a
single measured CPU, compiler/hardware/profile records, exact sources/lockfile and
verified resource caps. All ordered-reference gates pass. Million-entry medians:

| Precision | Operation | Staged | PiP | Staged/PiP | Nalgebra |
| --- | --- | ---: | ---: | ---: | ---: |
| f32 | Full sum | 411.61 µs | 410.87 µs | 1.002 | 1,006.56 µs |
| f64 | Full sum | 416.45 µs | 414.93 µs | 1.004 | 1,015.36 µs |
| f32 | Bilinear pairing | 411.61 µs | 411.67 µs | 1.000 | 103.94 µs |
| f64 | Bilinear pairing | 417.55 µs | 417.53 µs | 1.000 | 168.93 µs |

Tiny complete staged calls take 0.32–0.38 µs, with a large relative lifecycle cost
against bare scalar returns. At 4,096 entries the ratios to PiP are 1.23–1.26;
the absolute overhead remains within the predeclared gate. Nalgebra's large dot
is 2.5–4.0× faster under its different order. These comparisons do not establish
universal parity or qualification of triangular, reflected, aliased, selected-axis,
integer, GPU or scientific downstream performance.

The [first failed run](qualification/structured/20261202T040300001118Z/report.json)
is retained with its unchanged budgets and exact sources. Large sums were about
37% slower while pairings already matched. Disassembly showed accumulator stack
spills between unrolled sum groups; an isolated native slice fold removes those
spills while preserving every addition's order. [Before/after code-generation evidence](qualification/readiness-development/compact-sum-codegen/after.json)
and both measurements remain available. All 19 frozen assets were verified before
and after each run; no historical numerical producer was rerun.
