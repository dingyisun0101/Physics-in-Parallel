# CPU and mixed performance qualification

The final full CPU and mixed rounds pass every declared budget: 1,122 CPU cases
and 1,130 mixed cases, with zero misses. Their runtime hashes match the final
correctness and integration gates in [readiness](READINESS.md). All raw samples,
source archives and resource receipts are retained beside each report.

| Mode | Round 1: inventory | Round 2: correction | Round 3: final full corpus |
| --- | --- | --- | --- |
| CPU | [972 cases, 157 misses](qualification/performance-rounds/cpu/round-1/20261204T045808804974Z/report.json) | [972 cases, 43 misses](qualification/performance-rounds/cpu/round-2/20261204T060122217208Z/report.json) | [1,122 cases, zero misses](qualification/performance-rounds/cpu/round-3/20261204T123607968636Z/report.json) |
| Mixed | [980 cases, 94 misses](qualification/performance-rounds/mixed/round-1/20261204T052927309780Z/report.json) | [980 cases, 46 misses](qualification/performance-rounds/mixed/round-2/20261204T064038499781Z/report.json) | [1,130 cases, zero misses](qualification/performance-rounds/mixed/round-3/20261204T130033902715Z/report.json) |

The final corpus adds 60 tensor-layout and 90 general-operation cases to the
initial inventory. Failed intermediate final-round attempts remain archived;
passing later attempts does not remove earlier observations. The
[historical performance record](PERFORMANCE-HISTORY.md) preserves earlier ledgers,
localized gaps and controller timing qualifications.

## Comparisons and acceptance

Complete-call comparisons use at most **1.25 times the matched reference median
plus 1,000 ns**. Native scalar operations use **1.10 times plus 0.5 ns**.
The existing native-facade, collection and GPU ledgers retain their own fixed
allowances. These thresholds were fixed before measurement and were not widened.
Tiny complete calls can therefore pass while costing hundreds of nanoseconds
more than a direct native expression; a passing gate does not mean identical
latency or a 1.25 ratio at every size. Per-case ratios remain in the reports.

References include unchanged current PiP, ordered checked/unchecked native loops,
Vec and nalgebra where their operation/allocation contracts match. Comparisons
retain reduction-order distinctions. Timing uses one pinned CPU, native selected
precision, release builds, rotated samples and complete operation costs. The
source/archive and raw-sample audit recomputes medians and acceptance without
rerunning historical measurements.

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

The eight device-placement cases use f32/f64 at 1, 4,096, 1,048,576 and 8,388,608
entries. The two largest cases actually reside on CUDA; six smaller cases select
CPU. Real initialization/addition/ordered sum form the qualified CUDA subset.
Other operations use CPU placement in mixed mode; no GPU linalg or FFT result is
inferred. The verified device partition is 38/128 SMs and 6 GiB memory, with
successful teardown. Host work is capped at nine CPU equivalents and 8 GiB RAM.

## Interpretation

This finite corpus now meets the agreed “roughly on par” gate. It is not a proof
for arbitrary data, shapes, hardware or all possible algorithms. Sparse
factorization uses explicit dense workspace; a native sparse factor provider is
not measured here. Startup/preparation, reusable execution and observation are
recorded separately where the ledger defines them.

The [final downstream controller report](qualification/downstream/20261205T005353695594Z/report.json) retains timing/RSS
alongside 36 exact compatibility checks. Its ratios against stored historical
runs remain diagnostic because host conditions differ. No old producer was
rebuilt. Use matched primitive measurements to assess these kernel changes;
full physics-model throughput claims need a separately controlled study.
