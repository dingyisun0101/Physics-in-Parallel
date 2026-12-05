# Mathematical crate readiness

CUDA expansion is currently in progress; see [the expansion record](CUDA-EXPANSION.md).
The completed campaign below qualifies commit `fcb0a638164fee07c1c5dcac34ef19bbd4c291ce`
and its archived runtime. Its receipts do not qualify the subsequent working-tree changes.

The approved three-phase campaign is complete on `codex/scalar-preparation-test`.
The [historical final aggregate](qualification/readiness/20261205T010053073326Z/report.json) verifies that campaign's runtime against archived
sources, completed resource receipts, raw samples and unchanged frozen references.

| Gate | Result | Evidence |
| --- | --- | --- |
| Complete CPU correctness | 422 tests; all 70 consumer suites selected, plus library tests | [Report](qualification/refactor-foundation/20261204T130619209165Z/report.json) |
| Public documentation and static checks | CPU/scalar doctests, CUDA-enabled strict Clippy, generated docs, API inventory | [Report](qualification/refactor-final/20261205T010020723713Z/report.json) |
| Actual-device qualification suite | 46 tests, no failures or ignored tests | [Report](qualification/gpu-foundation/20261205T004841899014Z/report.json) |
| Final CPU performance | 1,122 cases, zero budget misses | [Report](qualification/performance-rounds/cpu/round-3/20261204T123607968636Z/report.json) |
| Final mixed performance | 1,130 cases, zero budget misses | [Report](qualification/performance-rounds/mixed/round-3/20261204T130033902715Z/report.json) |
| Frozen downstream compatibility | 36 exact comparisons, f32/f64 and workers 1/4 | [Report](qualification/downstream/20261205T005353695594Z/report.json) |
| Workflow integration | Exact engine/socket/admission/recording test in both precisions | [Report](qualification/workflow-final/20261205T005740857376Z/report.json) |

Three downstream ergonomics rounds passed: 28, 93 and 173 cases respectively.
The last round includes two pre-existing ignored extended/campaign tests; they
are disclosed in its combined report. They are separate from the zero-skip GPU
suite. [Execution](REFACTOR-EXECUTION.md) links each round and its corrections.

The [tutorial](TUTORIAL.md) and [public API index](PUBLIC-API.md) cover 220 exports
and 4,609 own signatures. Independent scalar-only, deferred, tensor, algorithm,
sparse, structure, formulation, transform, random-stream and Serde configurations
passed. Lower layers do not depend on physics or Workflow. Definitions infer
domains, bind a representation once per owner, reject silent conversions and
require explicit ownership/result choices. Optional labels are encouraged.

The final CPU and mixed measurements use the same runtime source. Host scopes
limit the task to nine of 32 CPU equivalents and 8 GiB RAM. Actual CUDA work uses
a verified private partition of 38/128 multiprocessors (29.6875%) and 6 GiB device
memory; successful teardown is recorded. Only one heavy job runs at a time.

## Scope and limits

Passing means the finite declared corpus meets its fixed budgets; tiny complete
calls retain visible lifecycle overhead. It is not universal parity for every
shape, value, machine or algorithm. [Performance](PERFORMANCE.md) explains the
absolute allowances, native references and retained misses.

CUDA supports real initialization, addition and ordered summation. Other
mathematical operations select supported CPU placement in mixed mode. The GPU
suite includes CPU library tests as well as actual-device tests; its count is not
a count of distinct CUDA operations. GPU linear algebra and FFT are not claimed.

Dense/Sparse inputs are supported by the documented operations. The factorization
provider uses explicitly admitted dense workspace for sparse inputs; native
sparse factorization remains a separate provider. Full real/complex CPU Fourier
transforms are supported. Physical units/metrics/frame identity and periodic
minimum-image cell geometry remain application responsibilities.

OmniFluid, DSES and fandong use the new native mathematical tools with their
existing scientific models. This is not a full migration to a staged physics
crate. [Actual downstream changes](DOWNSTREAM-CHANGES.md) show that boundary.
All 19 frozen assets remain unchanged; no historical producer was rebuilt.
Local unpublished paths are approved test-branch migration exceptions. No main
merge, crate publication or production study is included.
