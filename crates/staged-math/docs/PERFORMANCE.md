# CPU and mixed performance qualification

All three complete CPU and mixed rounds pass their fixed budgets on the final
expanded runtime. Each round measures 1,122 CPU and 1,130 mixed cases. The
[readiness aggregate](READINESS.md) matches every round to current runtime source,
correctness/integration gates, raw samples and completed resource receipts.

The final rounds use physical CPU core 4 with read-only frequency/activity
observations. An earlier core-0 round had a shared timing transition and three
coordinate-family misses; its cause remains unresolved. The
[retained record](PERFORMANCE-HISTORY.md#retained-cpu-timing-transition-and-fixed-core-final-protocol)
includes that failure and the six subsequent unchanged-executable controls.
No system governor or global affinity was changed.

| Mode | Round 1 | Round 2 | Round 3 |
| --- | --- | --- | --- |
| CPU | [1,122 cases, zero misses](qualification/performance-rounds/cpu/round-1/20261205T170850803364Z/report.json) | [1,122 cases, zero misses](qualification/performance-rounds/cpu/round-2/20261205T172009077875Z/report.json) | [1,122 cases, zero misses](qualification/performance-rounds/cpu/round-3/20261205T173119058016Z/report.json) |
| Mixed | [1,130 cases, zero misses](qualification/performance-rounds/mixed/round-1/20261205T171406832508Z/report.json) | [1,130 cases, zero misses](qualification/performance-rounds/mixed/round-2/20261205T172520877557Z/report.json) | [1,130 cases, zero misses](qualification/performance-rounds/mixed/round-3/20261205T173634400966Z/report.json) |

## Comparisons and retained corrections

Complete-call comparisons allow **1.25 times the matched reference median plus
1,000 ns**; native scalars allow **1.10 times plus 0.5 ns**. Existing native-facade,
collection and GPU ledgers retain their own fixed allowances. Collection results
must meet **1.20 times PiP plus 2,000 ns**, and joint collection initialization
must meet **1.10 times independent initialization plus 100 ns**. No thresholds
were widened. Passing does not imply an identical latency or ratio at tiny sizes.

The measured corrections remove redundant host access and placement reports,
share proved immutable dense geometry, specialize native integer success paths,
and select a measured native f64 register width from output alignment. Complete
initialization ranges can prove squares finite; CPU and GPU writes invalidate
that proof. Numerical loops retain their native representation and error rules.
Equal warm-up and shared batch calibration keep short scalar comparisons balanced;
all rotated samples remain available.

The [focused solve comparisons](qualification/cuda-expansion/diagnosis/20261205T125452964142Z/report.json)
passed all 128 comparisons in two independent repetitions: native f32/f64,
dense/sparse, dimensions 16/32/64/96, CPU/mixed and two physical cores. Numerical
outputs matched the native reference exactly. These focused measurements remain
separate from the three complete CPU and mixed rounds above.

The [focused matrix-product comparisons](qualification/cuda-expansion/diagnosis/20261205T135100708368Z/report.json)
also passed all 128 comparisons over the same sizes, modes and physical cores,
with exact native numerical comparisons. Sparse-output eligibility checks,
canonical-zero construction and CSR-prefix scanning remove preparation work
without changing summation order or representation.

Four broad-family controls before the subsequent matrix-action/Fourier changes passed all 2,028 comparisons: [core 0 cpu](qualification/cuda-expansion/optimization/cpu/20261205T144637086815Z/report.json), [core 0 mixed](qualification/cuda-expansion/optimization/mixed/20261205T145445218167Z/report.json), [core 4 cpu](qualification/cuda-expansion/optimization/cpu/20261205T145600193346Z/report.json), [core 4 mixed](qualification/cuda-expansion/optimization/mixed/20261205T145715754150Z/report.json).
They are partial-family controls; the complete three-round gate remains separate.

Four general-operation controls passed all 360 comparisons after matrix-action and complex Fourier
preparation improvements: [core 0 cpu](qualification/cuda-expansion/optimization/cpu/20261205T160012172303Z/report.json), [core 0 mixed](qualification/cuda-expansion/optimization/mixed/20261205T160658345532Z/report.json), [core 4 cpu](qualification/cuda-expansion/optimization/cpu/20261205T160711959861Z/report.json), [core 4 mixed](qualification/cuda-expansion/optimization/mixed/20261205T160725770657Z/report.json).
They remain separate from the complete final rounds.

The [optimization history](PERFORMANCE-HISTORY.md#cuda-expansion-optimization-evidence-and-retained-failures)
retains every failed attempt, generated-code inspection, loop experiment and
correction rationale. No failed evidence or samples were removed.

References include unchanged current PiP, ordered checked/unchecked native loops,
Vec and nalgebra where operation/allocation contracts match. Measurements use physical core 4 with read-only
frequency/activity observations,
native precision, release builds, rotated samples and complete call
costs. Reduction-order distinctions remain explicit. Collection/source/archive
checks recompute medians and budgets without repeating historical measurements.

| Family | CPU cases | Mixed cases |
| --- | ---: | ---: |
| Native scalar operations | 157 | 157 |
| Broad arithmetic, factors and scientific operations | 507 | 507 |
| Scientific native interoperability | 24 | 24 |
| Structured actions | 12 | 12 |
| General inner products | 20 | 20 |
| Compact reductions | 12 | 12 |
| Packed initialization and copies | 24 | 24 |
| Object collections | 24 | 24 |
| Native facade | 192 | 192 |
| Tensor layouts | 60 | 60 |
| General operations and multiple axes | 90 | 90 |
| Automatic device placement | 0 | 8 |

The eight automatic-placement cases use f32/f64 at 1, 4,096, 1,048,576 and
8,388,608 entries. Two largest cases execute/reside on CUDA; six smaller cases
select CPU. This ledger does not imply every eligible operation runs on GPU.

## Expanded provider measurements

The device report linked in [readiness](READINESS.md) retains 180 forced-provider
records: 30 operation/type profiles, three rounds and nine alternating CPU/GPU
samples per record, each with and without complete observation. The table gives
round-three ranges across each operation's measured types of **GPU median / CPU
median**. Smaller ratios mean lower GPU time. First use, transfers, retained bytes
and dispatch counts remain separate fields in the raw records.

| Forced operation | Resident execution ratio | Execution plus observation ratio |
| --- | ---: | ---: |
| compressed sparse action | 0.134–0.139× | 0.385–0.559× |
| elementwise addition | 0.251–1.263× | 0.685–4.049× |
| elementwise negation | 0.523–1.134× | 2.030–4.012× |
| elementwise square root | 0.321–0.841× | 1.730–3.497× |
| native cuBLAS product versus checked CPU core | 0.002–0.006× | 0.004–0.009× |
| native layout copy | 0.495–0.883× | 2.047–4.046× |
| ordered matrix contraction | 0.018–0.019× | 0.019–0.023× |
| real Fourier transform | 0.453–0.456× | 0.798–0.869× |
| reusable Cholesky factor construction | 4.235–4.744× | 3.973–4.096× |
| scaled norm | 2.028–2.982× | 2.136–3.267× |
| weighted graph neighborhood | 0.014–0.015× | 0.036–0.044× |

These are provider comparisons, not automatic placement passes or universal GPU
speedup claims. In particular, native cuBLAS is compared with the checked ordered
CPU core, not a separately tuned CPU BLAS. Matrix contractions retain their ordered
recurrence. Startup and transfer costs can dominate small operations; the conservative
placement model accounts for them and retains CPU alternatives. GPU-only algorithm
coverage is listed precisely in [GPU.md](GPU.md).

All heavy jobs are serial under nine CPU equivalents and 8 GiB host RAM. Device
measurements use 38/128 SMs and 6 GiB device memory, with verified teardown. The
finite corpus establishes the agreed “roughly on par” gate; it does not establish
parity for arbitrary shapes, data, hardware or algorithms. Native sparse
factorization remains outside this provider campaign.

The final downstream report retains controller timing/RSS alongside 36 exact
comparisons. Ratios against stored historical timings are diagnostic because host
conditions differ. No historical producer was rebuilt. Full physics-model
throughput claims require a separately controlled study.
