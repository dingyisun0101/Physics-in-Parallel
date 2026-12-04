# Internal sparse linear-algebra backend proposal

Status: proposed dependency, awaiting explicit approval. No faer dependency,
lockfile change or provider implementation has been added. Checked against
primary upstream sources on December 4, 2026 UTC.

The remaining mathematical coverage gate requires linear algebra on sparse as
well as dense inputs. Current nalgebra-based factorization and solve controllers
reject sparse storage. Requiring callers to copy their own objects into dense
storage would fragment the accepted mathematical API. Unreported internal dense
materialization would also hide a potentially substantial working-memory cost.

## Proposed dependency and ownership

Pin optional internal `faer = "=0.24.4"`, disable default features, and select
only `std` and `sparse-linalg`. Keep scalar-only dependencies independent. Users
continue to use staged-math definitions, destinations, diagnostics and execution
contexts; backend arrays and solver types remain private.

Faer's published manifest identifies the MIT license and Rust 1.84 minimum.
Its default feature set enables Rayon, random distributions and NPY support;
the proposed selection excludes those optional features. Its standard feature
includes internal GEMM implementations and numerical support crates. The
implementation must inspect the resolved feature graph, use explicit sequential
execution for admitted calls and verify that it creates no worker pool. Existing
compute admission remains the resource owner. These are qualification obligations,
not claims about a dependency graph that has already been built.
[Published manifest](https://docs.rs/crate/faer/latest/source/Cargo.toml.orig).

Faer supplies sparse LU, QR, Cholesky, triangular solves and symbolic analysis.
These capabilities fit the missing numerical layer without adding application
or physics policy. Its GitHub mirror reports approximately 2,600 stars and
116 forks; upstream development has moved to Codeberg. I consider it an
established numerical upstream consistent with the requested dependency policy.
[Sparse modules](https://docs.rs/faer/latest/faer/sparse/linalg/index.html),
[official mirror and migration notice](https://github.com/sarah-quinones/faer-rs).

## Mathematical and memory contracts

Preserve the accepted dtype, ordered-index, storage, destination and error rules.
An algorithm's internal working storage is separate from the input object's
representation. Preparation must disclose required sparse or dense workspaces;
allocation must pass compute admission, with contextual capacity/resource errors
and partial-owner cleanup. When source sparsity is unknown before initialization,
report that uncertainty and admit symbolic/numerical allocations when their sizes
become known. Preserve supplied result bindings and avoid caller-managed copies.

Provider similarity alone does not prove interchangeable algorithms. Current LU
documents full pivoting; QR documents column pivoting and rank behavior. Faer's
sparse implementations have their own ordering and numerical contracts. Check
those against each operation before selecting a provider. Preserve the current
decomposition identities, permutation meanings, rank checks and least-squares
requirements. A different pivot/rank contract needs an explicit decision; this
dependency approval does not authorize silently changing it. Full SVD, Schur and
eigenvector requests can inherently need dense results or workspaces even for
sparse coefficients; report and admit that work explicitly.
[Sparse LU contract](https://docs.rs/faer/latest/faer/sparse/linalg/lu/index.html),
[sparse QR contract](https://docs.rs/faer/latest/faer/sparse/linalg/qr/index.html).

## Implementation and acceptance gate

1. Inventory all current sparse rejections and numerical/workspace contracts.
   Separate direct sparse operations from operations requiring dense working data.
2. Add the pinned optional backend after approval, inspect the resolved dependency
   features, and implement private adapters only where contracts match.
3. Cover dense/sparse coefficients and right-hand sides across both real and both
   complex precisions, mathematical labels, empty/rectangular/singular cases,
   decomposition reconstruction and independently evaluated residuals. Preserve
   existing scientific tolerances and frozen reference assets.
4. Check new, supplied and consuming destinations, shared factors, checkpoints,
   explicit conversions, allocation failures and independent feature builds.
5. Continue the already authorized three downstream ergonomics rounds and the
   separate three CPU plus three mixed-mode performance rounds. New dependency
   compilation or correctness checks do not count as performance qualification.

All host work remains subject to the current 30% resource ceiling and serial
heavy-job admission. Major dependency selection requires approval under the
[engineering-building skill](/home/acht/.codex/plugins/cache/acht-guidelines-marketplace/acht-guidelines/2.0.0/skills/engineering-building/SKILL.md):
"Explicit approval remains necessary for material scope, architecture, public
contracts, safety assumptions, major dependencies/hardware, significant budgets,
upstream changes, custom Git reconciliation, and testing-stage transitions."
