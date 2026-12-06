# Separate declaration and literal initializer recipes

Approved API revision on `codex/scalar-preparation-test`, starting at
`922bdada9ff2510c23fcec95de151eb5624900db`. The user instructed "do it" after
proposing structure-only declaration, separate in-place initializer attachment,
and literal macros that return recipes.

```rust,ignore
let mut temperature = Scalar::declare()?;
temperature.with_initializer(real!(273.15))?;
let temperature_state = temperature.materialize(&execution_context)?;
```

The [declaration contract](../../../DECLARATION.md) is authoritative. All eleven
numerical root roles follow it. Attachment returns `Result<()>`, preserves earlier
aliases/equations, and rejects duplicate or invalid sources. Native represented
inputs keep their dtype; literal recipes remain independent across permitted
precisions. Arrays require an explicit fill recipe. Scalar operands accept
literal recipes directly without a caller conversion.

## Verification

| Check | Result | Evidence |
| --- | --- | --- |
| Complete CPU correctness selection | 446 passed, zero failed/ignored; 23 library tests plus 423 consumer tests | [Full report](../../refactor-foundation/20261206T002405485892Z/report.json) |
| Consumer selection | All 72 suites selected; the CUDA-gated suite has zero tests under CPU features | [Runner and selection](../../refactor-foundation/20261206T002405485892Z/runner.py) |
| Focused recipe semantics | Six new tests: independent precisions/owners, explicit fills, all scalar destination modes, dtype preservation and recoverable source errors | [Focused log](preflight-recipe-grammar.log.gz) |
| Independent layers | Scalar-only, deferred, tensor, algorithms, sparse, structures, formulations, transforms, random streams and Serde: strict Clippy passed | [Full report](../../refactor-foundation/20261206T002405485892Z/report.json) |
| Library and consumer static checks | Strict all-feature/all-target Clippy passed, including CUDA consumers and benchmark fixtures | [Library checks](preflight-report.json), [consumer checks](final-static-report.json) |
| Minimal CUDA consumer | Compiles with optional sparse/algorithm features disabled | [Report](cuda-minimal-report.json) |
| Documentation | 59 ordinary doctests and 34 compile-fail tests passed; strict all-feature documentation passed | [Doctest log](preflight-doctests.log.gz), [documentation log](preflight-public-docs.log.gz) |
| Public API | Catalog and reduction audits passed; 217 math exports, 104 operation names, 52 compute exports | [Catalog audit](preflight-api-check.log.gz), [surface](preflight-api-surface.json) |
| Frozen baselines | Verify-only checks passed before and after; manifest unchanged | [Full report](../../refactor-foundation/20261206T002405485892Z/report.json) |

The CPU run captured 751 files and verified that none changed during execution.
The later CUDA-only fixture correction is isolated in
[the post-CPU patch](post-cpu-gpu.patch): it declares a scalar receiver before
attaching the literal recipe and preserves a conditional attachment guard. That
whole file is excluded from CPU compilation. Both all-feature and minimal-CUDA
compilation pass on the final source. [Final hashes](final-source.json) and
[the final source archive](final-sources.tar.gz) distinguish that final tree from
the CPU run's archived source.

The first full attempt exposed an extra anonymous initialization buffer against
the existing two-array admission/identity test. Fresh, uniquely owned recipe
results now lower directly into the declaration's owner slot when requirements
are compatible; existing objects and aliases retain an independent copying
boundary. The original binding-count and memory-budget assertions remain intact.
[That failed attempt](../../refactor-foundation/20261206T000309593851Z/report.json)
is retained. The second attempt exposed a literal-token assertion querying the
declaration instead of its initializer recipe; the exact expected token is
unchanged. [Its report](../../refactor-foundation/20261206T001923847823Z/report.json)
is also retained. The initial all-feature compilation caught the remaining
CUDA-only literal receiver; [its failure log](initial-static-all-consumer-features-clippy.log.gz)
and subsequent passing checks are retained separately.

## Resources and limits

Builds and tests ran serially in the established cgroup wrapper: nine of 32 CPU
equivalents (28.125%) and 8 GiB of 30.62 GiB RAM (26.12%). The successful complete
CPU run peaked at 2.01 GiB. Each run has its finalized limits/accounting receipt;
the wrapper enforced the approved 30% ceiling. [CPU receipt](../../refactor-foundation/20261206T002405485892Z/limits.json),
[preflight receipt](preflight-limits.json), [all-feature receipt](final-static-limits.json),
[minimal-CUDA receipt](cuda-minimal-limits.json).

Completed test executables and their test incrementals were removed periodically.
[Cleanup receipts](cleanup.json) record actual reclaimed bytes while preserving
frozen results, source archives, reports, logs and shared dependency caches.

This checkpoint changes the declaration/recipe frontend and preparation ownership
handling. Numerical kernels, dependency manifests, compute/backend code and frozen
expected values are unchanged. It contains no new GPU execution, performance
measurements, or production downstream campaign. Historical device/performance
evidence remains explicitly identified in [readiness](../../../READINESS.md).

The manual walkthrough remains at **1 / 373**. Earlier comments and this revision
are retained in [the review continuation](review-continuation.json); no next entry
has been presented. [Machine-readable summary](summary.json).
