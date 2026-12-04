# Readiness for the physics crate

This readiness assessment records the earlier source snapshots linked below.
The accepted refactor is active; its current gates and remaining work are in
[REFACTOR-EXECUTION.md](REFACTOR-EXECUTION.md). The active resource ceiling is 30%.
The refactor phase has passed its full CPU/public-API gate, including full
Complex Fourier. Three downstream ergonomics rounds and three performance rounds
per execution mode must finish before the current campaign is ready to close.


The finite approved mathematical inventory is recorded in [coverage](COVERAGE.md),
with [reviewable downstream code](DOWNSTREAM-CHANGES.md) and every legacy declaration accounted for in the [source map](../../../docs/STAGED-MATH-PIP-API-MAP.md).
The [tutorial](TUTORIAL.md) teaches the public grammar; [PUBLIC-API.md](PUBLIC-API.md)
and the reviewed signature inventory account for every exported item/overload.
The authoritative aggregate is `qualification/readiness/latest.json`: readiness
requires its referenced report to pass all gates for the current runtime sources.
A historical pass is not automatically evidence for later source changes.

## Consumer contract

Mathematical definitions describe domains, axes, initializers and operations.
Preparation selects representation once per numerical identity, checks all aliases
and connected precision requirements, and reports placement without filling.
Initialization creates independent owners. f32 is the Real default; declared
Integer lifetime bounds select a sufficient minimal width. A native/encoded input
already has an ABI and therefore constrains type immediately. Conversions/copies
are explicit and create new owners; conflicting widths never silently cast.

Use the explicit result writer for each operation. Borrowing, updating a supplied
owner, updating this owner, consuming and changing mathematical codomain have
separate signatures. Shape/domain changes cannot rebind an existing owner. A failed
consuming operation returns its source. Mathematical ready destinations stage and
validate results before publication; explicitly destructive native FFT workspaces
have a separately documented failure contract.

Scalar-only remains independent of compute/tensors. Tensor definitions need no
execution backend. Structures and fields need neither nalgebra nor a pool;
algorithms add internal nalgebra, transforms internal RustFFT, and stateful streams
the same pinned rand family already used by PiP. No backend handle or extra worker
pool is exposed. Internal fields and composite root-selection helpers remain
private or crate-scoped; layer checks reject upward imports and application/Rayon
coupling.

Physics should compose these public mathematical definitions and transitions,
retain one authoritative collection and let compute own admitted execution and
transport. Physics owns laws, units, constraints and integrator order. Workflow
owns experiment admission, scheduling, files and recording. An observation is an
independent host value, not a second authoritative model state.

## Qualification gates

1. The comprehensive CPU runner covers native and deferred operations, all enabled
   scientific families, independent feature configurations, failure ownership,
   strict linting, public documentation and layer/dependency checks. It also
   compiles CUDA and exercises CPU APIs with CUDA enabled. It checks frozen assets
   before and after, and verifies sources did not change during the run.
2. Existing representative algebra measurements and the new predeclared scientific
   tool ledger retain every raw sample and miss. The new matched comparisons use
   identical current-PiP inputs, affinity, output policy and compiler. The budget
   stays 1.25 times the matched reference median plus 1000 ns; it was declared
   before running. Historical tiny-call and localized diagnostic overhead remains
   visible in [performance](PERFORMANCE.md).
3. Full current application suites and strict lint checks pass separately. They
   cover 175 cases, including Workflow integration. Two pre-existing ignored
   checks remain excluded: OmniFluid's 4,000-step continuation requiring external
   verification output and Fandong's separate native campaign/sealing test.
4. OmniFluid, DSES-simulator and fandong candidates compare exact frozen f32/f64
   trajectories, replay and large final states for workers 1/4. All 19 historical
   assets remain immutable; the runner has no historical-producer build/recovery
   path. Full controller timing and RSS are retained separately from correctness.

Historical four-worker probes used CPUs 0,2,4,6 (four physical cores). Current
capped probes use 0,1,2,3 (two physical cores with SMT). Their time ratios are
reported as diagnostics, not silently promoted to matched-hardware acceptance.
The matched primitive corpus separates kernel regressions from this difference.

## Explicit limits

Readiness covers the declared operations and CPU scientific workflows, not every
mathematical algorithm or representation/layout combination in existence. Dense-workspace
factorizations accept Dense/Sparse sources with explicit permission, reported
reservations and unchanged source storage; native sparse factorization is a
separate provider choice. Unit direction at zero errors. No physical metric/frame,
full complex Fourier transform or periodic minimum-image cell search is inferred.
Native stateful RNG persistence is application-owned; retained mathematical RNG
uses an explicit included Integer counter for checkpoint continuation.

CUDA remains the earlier qualified real initialization/addition/ordered-sum
subset. A private MPS partition has now been verified at 38/128 multiprocessors and
6 GiB GPU memory; the active CPU/RAM ceiling is 30%. Historical readiness
receipts did not execute GPU work. Current mixed measurements are tracked
by the refactor execution record. Other math
operations use supported CPU placement in mixed mode. This is not a claim of
complete GPU algebra or universal PiP parity.

All code stays on authorized test branches. Local unpublished mathematical paths
and the temporary current-source physical override are intentional migration
exceptions, documented in each downstream repository. No publication, main merge,
production campaign or physics-model migration is included.
