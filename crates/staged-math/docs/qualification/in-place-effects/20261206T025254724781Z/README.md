# In-place materialization and effect audit verification

Ordinary mathematical roles, collections and retained commands initialize in
place. Explicit instantiate factories return independent owners. The complete
effect audit covers 217 exports and 4,566 signatures/associated items.

- Complete CPU regression: **459 passed, 0 failed, 0 ignored**, across all
  73 consumer suites plus the library. The CUDA-only consumer target
  contains zero tests in this CPU configuration; it is not device evidence.
- **96 doctests pass**. Strict all-feature library/consumer Clippy, independent
  layer builds, warning-free public documentation, boundary checks and both
  public inventories pass. CUDA-enabled targets compile; no GPU operation or
  performance campaign was executed for this change.
- Twelve new external lifecycle tests plus one internal publication proof cover
  aliases, retained writes, fixed f32/f64 equality, rollback, concurrency and all
  numerical root families. All 77 modified existing consumer files differ
  only in factory spelling and formatting; numerical assertions are unchanged.
- Frozen baselines were verified before and after, never regenerated. Their
  manifest hash and unchanged source hashes are recorded in [the summary](summary.json).
- The resource wrapper enforced **9/32 CPU equivalents and 8 GiB RAM** (both below
  30%). Final usage/peak receipts are archived with each completed check.
- Cleanup reclaimed **48.94 GiB** of completed debug executables and
  test incremental artifacts. Numerical evidence, sources and shared dependency
  libraries remain.

See [CPU report](../../refactor-foundation/20261206T025334983945Z/report.json), [frozen source archive](../../refactor-foundation/20261206T025334983945Z/sources.tar.gz),
[CPU limits](../../refactor-foundation/20261206T025334983945Z/limits.json), [preflight report](preflight.json),
[preflight limits](preflight-limits.json), [regression cleanup](../../refactor-foundation/20261206T025334983945Z/cleanup.json)
and [additional cleanup](additional-cleanup.json). Raw command logs are retained
as gzip files. Earlier GPU/performance reports apply to their own captured source.
