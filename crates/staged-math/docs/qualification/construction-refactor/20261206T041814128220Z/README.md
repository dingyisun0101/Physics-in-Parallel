# Construction refactor verification

Scalar/Vector/Matrix/Tensor now share one closed declaration function and one
exact-signature, lifecycle-checked atomic recipe attachment path. Compound roles
delegate to their authoritative numerical object. The obsolete internal builder
and duplicate frontend checks are removed; tensor attachment no longer copies
its axes solely to validate the recipe.

Advanced native values move to **scalar::native::ScalarValue**. The former
scalar::ScalarValue export is removed. Current consumers/examples use the explicit
boundary; its implementation stays private. The native implementation body is
identical apart from imports/relocation, and existing size/width/arithmetic proofs
pass. The Workflow consumer uses declare/attachment and explicit instantiate in
place of stale API spellings, preserving its series model and precision.

- Complete CPU regression: **459 passed, 0 failed,
  0 ignored**, all 73 consumer suites plus library tests.
  The CUDA-only suite has zero runtime cases in this CPU configuration.
- **101 crate doctests and 4 README examples pass**,
  including rejection of the removed root export and private native implementation.
- The existing finite Workflow engine/socket/recording fixture passes in **f32
  and f64** with unchanged expected initial/final numerical values. Its output
  includes compilation and execution separately; it is not a performance result.
- Strict all-feature library/math-consumer Clippy, Workflow-consumer Clippy,
  eleven independent layer configurations, default native tests, warning-free
  default/all-feature docs, API/effect inventories and layer boundaries pass.
- The public inventory remains **217 exports and 4,566
  signature/associated entries**. The moved native public path is intentionally
  breaking; operation names, numerical policies and unaffected categories remain.
- All 22 modified existing math consumer files retain their executable
  bodies apart from native namespace qualification and formatting. No baseline
  values were modified or historical producers rerun; frozen assets verify before/after.
- Each heavy job ran serially with **9/32 CPU equivalents and 8 GiB RAM**, both
  below 30%. Final receipts retain actual peaks and usage. No new GPU runtime,
  performance, extended production study or stress campaign ran.
- Periodic cleanup discarded **50.20 GiB cumulatively** of completed
  debug test executables/incremental artifacts. This is generated-artifact removal,
  not a claim of that much net disk reduction; shared dependencies/evidence remain.

See [CPU regression](../../refactor-foundation/20261206T042823127644Z/report.json), [captured source archive](../../refactor-foundation/20261206T042823127644Z/sources.tar.gz),
[CPU limits](../../refactor-foundation/20261206T042823127644Z/limits.json), [final checks](final-checks/report.json),
[final limits](final-checks/limits.json), [preflight](preflight/report.json),
[preflight limits](preflight/limits.json), [summary](summary.json),
[source hashes](final-source.json), [regression cleanup](../../refactor-foundation/20261206T042823127644Z/cleanup.json) and
[early cleanup](pre-regression-cleanup.json). Raw command logs remain compressed.
