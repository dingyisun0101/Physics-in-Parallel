# Uniform mathematical declaration qualification

Completed the approved declaration migration on `codex/scalar-preparation-test`,
based on `9e34b6db2ac3deee53bf423cf020b7a7ab1c3230`. The archived source files
and SHA-256 map in `report.json` identify the exact implementation tested.

The common contract is `declare(structure, Option<Initializer>)`,
`set_initializer(recipe)` and `materialize(context)`. Eleven numerical roles
implement it. Sources remain numerically deferred; late attachment preserves
identity, rejects duplicates/signature changes/cycles, and cannot change prepared
snapshots. Models retain complete run-local batch materialization. Mathematical
operation names remain unchanged. The public surface replaces three builders
with the common declaration methods: 219 to 216 exported mathematical items;
104 mathematical operation names remain. Counts describe API inventory, not
numerical coverage or conceptual complexity.

## Verification

- Full CPU gate: **440 tests passed**, no failures or ignored tests; all 71
  available consumer suites selected. GPU-only suites contain no CPU tests.
- Strict CPU consumer Clippy, layer/dependency checks and all ten independent
  configurations passed, including scalar-only with no execution dependency.
- Strict all-feature/all-target mathematical Clippy compiled CUDA paths. Strict
  all-feature public documentation generation passed.
- **58 regular doctests and 33 compile-fail doctests passed**. The public API
  documentation audit and mathematical-operation/RNG-source preservation check
  passed. Preflight logs and exact commands are included.
- Eleven focused declaration tests cover early/late sources, f32/f64 bits,
  native integer preservation, duplicate/conflicting sources, signature checks,
  shared identity, direct and concurrent cycles, independent owners, prepared
  snapshots, borrowed custom recipes, all numerical roles, graph batch topology,
  and canonical file sources with different local display names.
- Frozen assets were verified before and after; no baseline producer ran or
  expected value changed. All 749 captured files remained unchanged during the
  final gate. No dependency or compute/backend implementation changed.

CUDA execution and performance measurements were not rerun for this API change.
Prior performance evidence remains historical. The separate conversion-effect
and compute-backend-isolation audit recommendations remain future work.

## Resources, artifacts and continuation

Both preflight and final qualification used verified cgroup limits of nine CPU
equivalents out of 32 and 8 GiB RAM out of 30.6 GiB, below the approved 30%
ceiling. Final peak RAM was 3.37 GiB, with no OOM events. `limits.json` and the
report contain finalized accounting after the outer limiter exited.

Completed debug executables, test incremental directories and redundant source
archives from preliminary runs were removed: 43.81 GiB in total. Sources, logs,
frozen results, dependency caches and the final source archive were retained.
Cleanup records identify every removed artifact.

`migration-scope.json` records the two feature-boundary failures corrected during
preliminary qualification and the interrupted run used to finish module layout.
Their reports/logs remain in the neighboring timestamped directories.
`review-continuation.json` preserves all ten collected comments and keeps the
manual walkthrough paused at entry 3 of 372. Its source catalog hash identifies
the updated inventory; earlier presentations and proposals remain historical.
