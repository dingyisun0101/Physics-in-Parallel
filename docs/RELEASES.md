# Release and migration notes

## 4.2.0-alpha — pairing and sampling upgrade — 2026-11-28

This release changes higher-dimensional radial pairing. Radii remain in lattice
sites: rank one retains truncation, while ranks two and higher round components
to nearest integer and redraw zero moves when c >= 1. This is a discretized
continuous radial law, not an exact pointwise lattice power law. See
[pairing contracts](PAIRING.md) for realized distributions, bounds, symmetry,
self-pairs, and reproducibility limits.

- Rank-one positive-mu sequences retain their existing inversion and random
  coordinates when inverse powers are representable and distinct. Degenerate
  inverse powers now use a finite log-space fallback.
- `PairSampler` supports allocation-free random access and parallel iteration.
  Buffered generation shares its implementation and no longer retains
  sweep-sized direction, length, or Haar workspaces.
- `PairGenerator::with_geometry` exposes boundary-resolved flat targets.
  Shape-only construction keeps raw targets and reports no flat-target cache.
  Dense slice and row accessors avoid repeated backend inspection.
- Reflective indexing now handles very large valid extents and `isize::MIN`
  coordinates without overflowing the signed reflection period.
- `PairingMethod::Mixture` combines complete pairing rules with indexed choices.
  **PairingMethod is no longer Copy**; clone configurations retained after passing
  them by value, and handle Mixture in exhaustive matches.
- Optional geometry helpers provide inscribed periodic bounds in site units.
  Negative uniform-distance bounds are rejected; zero remains supported.
  Power-law mu = 0 now samples log-uniform radii.
- `sampling::fill_with_counts` provides exact composition and indexed shuffle;
  frequency apportionment is a separate helper with explicit tie-breaking.
- `rng::domain` provides stable named hashes; `rng::domains::RESERVED` publishes
  existing and new PiP domains. Existing numeric domain identities are unchanged.
- All direct dependency requirements and Cargo.lock are refreshed. Stateful RNG
  provenance now identifies Rand 0.10.4 and PCG 0.10.3. The indexed RNG mapping
  remains version 1; the pairing mapping is version 2.

Tensor-family schema version 2 is unchanged. Existing configurations without
mixtures remain readable, subject to the tightened distance validation.
Review changed radial results before comparing scientific outputs with 4.1.1.
An exact lattice PMF and a physical-distance radial API are not introduced.
No previous release is yanked. See the [dependency inventory](DEPENDENCIES.md).
The [upgrade validation record](UPGRADE-VALIDATION.md) lists checks and limits.

## 4.1.1-alpha — documentation patch

This release replaces the introductory README with a science-focused overview,
adds twelve numbered chapters with next-page navigation, and supplies a
canonical AI instruction file with a general-project migration procedure.
Detailed API, performance, correctness, SIMD, and NumPy references remain linked
from the documentation index.

Runtime code, public APIs, dependencies, and serialized formats are unchanged
from 4.1.0-alpha. Applications can update their exact pin to
`physics_in_parallel = "=4.1.1-alpha"`. This patch does not yank earlier releases.

Validation covers formatting, all release targets and doctests, numerical
references in one- and four-worker pools, explicit SIMD correctness with LLVM
auto-vectorization disabled, ten NumPy tests, rustdoc, and the publication dry
run. All six complete Rust guide programs were also compiled and run against
the published 4.1.0-alpha API; the matrix output was read back with the Python
helper. All 160 Markdown links were checked against the release source tree.
The performance timing test remains opt-in; this patch adds no benchmark claims.

For adopting PiP in an existing project, see
[project migration](AGENTS.md#migrate-an-existing-project-to-pip). The historical
breaking-release notes below concern upgrades from older PiP generations.

## 4.1.0-alpha — breaking alpha release

PiP 4.1 alpha continues the 4.0 alpha rewrite and replaces the 3.x API.
Public APIs and serialized representations may change between alpha releases.
This is an intentional breaking update: review constructors, extension
traits, error matches, and persisted data before changing your dependency to
`physics_in_parallel = "=4.1.0-alpha"`. Rust 1.97 or newer is required.
Pin the exact alpha version and do not treat alpha data formats as archival.

### Upgrading from 3.x

- Use universal `Tensor`, `Matrix`, and `VectorList` containers with an explicit
  `Backend::Dense` or `Backend::Sparse` constructor argument.
- Import numerical foundations from `prelude::basic` and particle models from
  `prelude::models`. Raw storage and generic engines belong to the independent
  `prelude::advanced` layer.
- Pass an explicit `ResolvedRng` to stochastic operations. PiP no longer accepts
  optional seeds or provides an implicit entropy fallback.
- Configure one application-owned Rayon pool and call `set_max_threads` at
  startup to cap participation in each PiP operation.
- Use validated Serde directly. Applications own files, checkpoints, JSON-string
  helpers, configuration, output directories, and aggregation policy.
- There are no 3.x compatibility wrappers or legacy-data readers. Convert old
  data in an application using the version that originally wrote it.

### Upgrading from the 4.0 alphas

- The schema-v2 tensor wire format from `4.0.0-alpha.2` is retained. Schema-v1
  tensor documents from `4.0.0-alpha.1` remain unsupported. The package version
  and JSON schema version are separate; do not change a document's version to 5.
- Validation rejects oversized logical index spaces, invalid indexed RNG
  methods, unusable boundary geometry, and malformed storage payloads.
  Deserializing shapes whose product exceeds `isize::MAX` now returns an error.
- Universal container decoding now preserves full-width `i128`/`u128` values
  regardless of JSON field order. Missing, null, duplicate, or crossed storage
  fields are rejected consistently.
- Advanced `NeighborListError` has capacity and nonfinite-position variants;
  update exhaustive matches. Particle neighbor queries before rebuilding fail
  explicitly, and positions must remain unchanged between rebuild and query.
- Force contributions accumulate directly into acceleration. Large kinetic
  observations use fixed reduction blocks. These changes can alter floating
  rounding; see the [numerical contracts](PERFORMANCE.md#numerical-behavior).

### Performance and validation

Release builds enable LLVM auto-vectorization at optimization level 3, with fat
LTO and one codegen unit. Consumer applications must put these profile settings
in their own workspace root. Runtime AVX2/AVX-512 dispatch retains portable
fallbacks. Fast math is not enabled.

Dense output reuse, single-pass allocating scale, borrowed particle columns,
retained neighbor buffers, and bounded parallel observations reduce memory work.
See [benchmarks](BENCHMARKS.md) for measured gains and regressions; these are not
a claim of general superiority over optimized Rust or other numerical libraries.

Dedicated [correctness tests](CORRECTNESS.md) compare basic, model, and advanced
APIs with independent references, including 31 reference tests and JSON
regressions. The [SIMD suite](SIMD.md) checks all explicit floating kernels and
can report timings with normal auto-vectorization or an opt-in scalar baseline.

Guides now live in `docs/`. The root README and crate API entry point link to
them. Temporary refactor plans and operation logs have been removed; curated
benchmark CSVs remain under `benches/results/`.

### Earlier releases and yanking

The 4.1.0-alpha release procedure included yanking earlier versions after
verification. This is historical release policy, not a requirement for later
patches. Yanking does not remove a crate or invalidate an existing lockfile.
See [Cargo's yank documentation](https://doc.rust-lang.org/cargo/commands/cargo-yank.html).

## Maintainer release checks

Run from the repository root with normal compiler settings:

```sh
cargo fmt --all -- --check
cargo test --locked --release --all-targets
cargo test --locked --release --doc
bash tests/run_correctness.sh
bash tests/run_simd.sh --no-autovectorize
python3 -m unittest python/test_numpy_support.py
cargo doc --locked --no-deps
cargo publish --locked --dry-run
```

Inspect the package contents and ensure the Python checks actually run with
NumPy installed. Commit the complete change, successfully push the branch and
the matching release tag, then publish the crate. Confirm that the online package and
README are usable before updating downstream dependencies to that version.
Do not yank earlier releases as part of this upgrade.
