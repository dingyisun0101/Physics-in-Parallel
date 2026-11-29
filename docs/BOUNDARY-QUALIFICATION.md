# Boundary refactor qualification

Numerical implementation tested: `24572d88976ab830459e9e7509e30415b530d211`,
on `codex/scalar-preparation-test`. Documentation and evidence commits may follow
without changing the tested numerical code.

The [layer review](LAYERS.md) describes the new scopes and public contracts.
The [core code selection](DOWNSTREAM-REVIEW.md) contains unchanged, pinned
downstream excerpts. Machine-readable results and hashes are in
[boundary-qualification.json](../tests/migration/boundary-qualification.json).
The [original report](MIGRATION-QUALIFICATION.md) retains the earlier evidence.

## Correctness and API checks

- Release all-target suite: **128 pass, one ignored**. Examples and opt-in
  benchmarks compile.
- Six doctests pass, including two compile-fail checks for private compiler and
  execution modules. Clippy passes with warnings denied.
- Scalar-only arithmetic works through `math::scalar` for all primitive integer
  widths, f32/f64 and both complex widths. Direct container, RNG, geometry and
  particle entry points work without a model. The scalar-only example runs.
- A factory returning `impl Formulation` can leave representation selection to
  its caller. Application drivers use only public `Prepared` and `Domain` bounds.
- Nested pointwise expressions and combinations of nonlocal operands match an
  independent neighbor-based reference bitwise in f32/f64 with one/four workers.
  Arithmetic order and simultaneous reads are preserved.
- Warmed f32 nested diffusion, a two-stencil expression and u16 count updates
  execute 100 steps with zero counted allocations in the one-worker fixture.
- Separately compiled old/new probes match exactly for all eleven records with
  one/four workers. The old source is immutable baseline
  `9108e4af6d1eae5f574e8ef6dcd98f3716cc5f2e`; both runners use the same frozen
  dependency lock. The comparison records a clean candidate checkout.
- The diffusion example retains its previous totals after 100 steps:
  f64 `0.9999999999999991`, f32 `0.9999985`.

## Repeated downstream checks

| Consumer | Passing checks | Comparison with captured baseline |
| --- | ---: | --- |
| OmniFluid | 72, one ignored | Same successful test names |
| DSES simulator | 55 standard + two Workflow checks | Same successful test names |
| DSES dispatcher | 15 | Same successful test names |
| fandong | 37, one ignored | Same successful test names |

Each revision is pinned in the code-selection document and JSON evidence.
Complete sources and fixtures were extracted into disposable snapshots. Only
snapshot manifests were adapted: patch PiP to the candidate, upgrade OmniFluid's
exact PiP pin from 4.1 to 4.2, and relocate the dispatcher's simulator path.
Candidate locks match the earlier qualification locks. Consumer Rust source
hashes are unchanged before/after the runs. Original repositories and production
manifests remain untouched.

The consumer command was
`cargo +1.97.0 test --offline --locked --workspace --lib --tests`, with a shared
disposable target and incremental/debug information disabled. Workflow tests ran
in an environment permitting child processes. No production campaigns ran.
Python analysis was not rerun for this Rust boundary refactor; its previous
44-pass/one-skip result remains historical evidence. Archived DSES remains a
source audit, with no active PiP dependency.

## Performance

The former nested-expression path could evaluate stencils per element. The
executor now classifies pointwise nodes recursively and evaluates all stencils
in bulk. Both nonlocal operands use scratch allocated at preparation.

Two benchmark runs used the same dtype, arithmetic order, reusable buffers and
caller-owned one/four-worker pools. The repeat run below used an Intel
i9-13900KF, affinity CPUs 0/2/4/6, Rust 1.97.0/LLVM 22.1.6, opt-level 3, fat LTO,
one codegen unit and no fast-math. Each median covers nine samples after warmup.

| f64 diffusion, 128 × 128 | Workers | Concrete median, µs | Prepared median, µs |
| --- | ---: | ---: | ---: |
| `u + 0.01 * laplacian(u)` | 1 | 16.46 | 16.26 |
| `(u + 0.0) + 0.01 * laplacian(u)` | 1 | 17.34 | 17.15 |
| `u + 0.01 * laplacian(u)` | 4 | 11.75 | 12.19 |
| `(u + 0.0) + 0.01 * laplacian(u)` | 4 | 12.07 | 11.55 |

The added `+ 0.0` is retained in both nested cases. The implementation does not
simplify mathematical expressions by changing floating-point semantics.
Sample ranges overlap for corresponding cases in the repeat run. These results
support removal of the large nested-expression penalty, with comparable cost
to the matching concrete loops on this machine. They do not prove a universal
whole-library zero-cost result. All rows and ranges from both runs are retained
in the JSON evidence; preparation costs are measured separately.

## Remaining scope

Existing direct APIs remain compatible. Prepared particle dynamics, random
distributions, ordered pair events, sparse kernels and GPU execution remain
unfinished migration families. CPU `Prepared::field` promises a borrowed host
tensor; it is not a device residency contract. See the
[availability table](NEXT-API.md) before adopting a proposed API.

The [original reproduction commands](MIGRATION-QUALIFICATION.md#reproduce-and-retain-evidence)
also reproduce this follow-up. The preparation benchmark now includes nested
expressions and a matching handwritten nested loop. After retaining compact
logs, JSON outputs and locks, the disposable consumer snapshots and build target
are removed. The comparator removes generated probe build targets by default.
