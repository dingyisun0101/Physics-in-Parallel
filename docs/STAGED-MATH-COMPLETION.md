# Tensor and linear algebra completion milestone

Status: user-directed next milestone after the current CPU/GPU foundation round;
not an implementation or qualification claim. This expands Phase 4 of the
[implementation plan](STAGED-MATH-IMPLEMENTATION.md). The
[coverage ledger](../crates/staged-math/docs/COVERAGE.md) remains the authority for
what actually runs today.

## Required sequence

1. Finish the current foundation round: real-device CUDA addition and reduction,
   CPU/mixed execution through the same public grammar, binding inspection,
   coherent observation and independent repeated initialization.
2. Complete the ownership prerequisites: ready writes, executable in-place and
   reusable destinations, consuming operations, explicit copies/conversions,
   permutations and retained buffer reuse. Keep encoded-input work in Phase 3;
   persistence is not evidence of algebra coverage.
3. Complete entrywise/scalar actions, reductions, vector operations, transposes,
   broadcasting, tensor products and contractions, matrix products and batched
   products. Qualify each operation group before depending on it.
4. Complete linear solves and LU, QR and Cholesky factorizations, followed by
   eigenproblems and SVD. Cover real and complex f32/f64 where mathematically
   admissible. An integer input requires an explicit domain change before an
   operation needing a field; there is no silent conversion.
5. Audit the existing PiP mathematical surface against the new API, close every
   required coverage gap and meet the accepted representative performance gate
   before moving to structures, formulations or downstream cutover. Preserve all
   frozen references; further optimization remains follow-up work.

## Operation inventory

This is a required inventory, not a promise to implement every mathematical
operation in existence. It combines the existing PiP tensor/matrix/vector-list
surface with the tensor algebra and linear algebra families explicitly discussed
with the user. Map mathematical meaning into the agreed named-method grammar;
old names, zero-based indexing and unsafe behavior are not compatibility goals.

| Family | Required coverage |
| --- | --- |
| Construction and access | Zero, one, constant, identity, typed/encoded input and generated initialization; explicit element/axis access, filling and independent copies. Distinguish mathematical indices from storage addresses. |
| Elementwise and scalar actions | Addition, subtraction, multiplication, division, scaling, conjugation, absolute value, squared magnitude and square root; admit only valid domains and explicitly defined codomains. |
| Mapping and broadcasting | Checked unary/binary mapping contracts, explicit axis-aware broadcasting, permutations, transpose and Hermitian transpose. Arbitrary host callbacks retain declared host-only support unless a device lowering is supplied. |
| Reductions and vector operations | Full and selected-axis summation, bilinear and Hermitian inner products, squared norms and norms, normalization, cross and wedge products; zero-vector behavior, conjugation and accumulation are explicit. |
| Matrix and tensor products | Matrix–vector, matrix–matrix and batched products, tensor product and general explicit-axis contraction. Check contracted index sets and preserve free-axis meaning. |
| Matrix observations | Trace and maximum absolute magnitude; return the correct scalar domain and preserve failure diagnostics. |
| Vector batches | Per-vector scaling, norms and normalization, component access and polar-coordinate conversion with a stated dimensional/domain contract. |
| Linear systems | General, triangular and positive-definite solves, multiple right-hand sides and least squares; factorization reuse and explicit singular/rank-deficient dispositions. |
| Factorizations | Pivoted LU, QR and Cholesky; factors preserve index relationships, expose permutations where applicable and support reuse without refactorization. |
| Spectral operations | Real/complex general eigenproblems, symmetric/Hermitian eigenproblems and SVD; document ordering, conjugation, non-unique vectors/subspaces and convergence status. |
| Storage and ownership | Dense and sparse equivalents of existing PiP operations, supported structured and batched forms, regular/strided views, all mathematically meaningful result destinations and explicit representation changes. Never silently densify, resize, cast or replace an initialized binding. |

The parity audit starts with `src/math/tensor/universal.rs`,
`universal_matrix.rs`, `universal_vector_list.rs` and the exported generic and
structured interfaces. Every public operation receives a row in a detailed
mapping ledger with its new meaning, supported combinations and evidence. An
intentional semantic replacement needs an explicit explanation; an existing
operation cannot disappear merely because it is absent from a broad family name.
The [finite declaration map](STAGED-MATH-PIP-API-MAP.md) records the current audit,
including structured aliases, random filling and advanced raw storage. Check it
with `python3 tests/migration/audit_math_surface.py`; mapped meaning alone is not
complete support or performance evidence.

For each family, enumerate admissible Integer widths, Real, Complex and Boolean
combinations. Generalization does not authorize Boolean arithmetic, integer
division with a silently changed codomain, or a decomposition that silently
converts integers to floating point. Unsupported mathematical combinations fail
at the appropriate compile/preparation boundary. A valid required combination
that is still unimplemented remains unfinished work; returning `Unsupported`
does not satisfy that row's completion gate.

## Algorithm and performance acceptance

The user-approved performance gate is now roughly comparable cost for equivalent
representative work; further optimization follows functional completion. Finding
the fastest implementation is not a prerequisite for advancing to physics.
The retained native CPU addition comparison establishes a foundation checkpoint,
not performance qualification for unimplemented algebra or complete scientific
applications. Report absolute and relative gaps and variability honestly; this
qualitative decision does not invent a new numerical percentage threshold or
rewrite historical benchmark budgets.

Use appropriate qualified algorithms for the declared workload classes. There
is no claim of one universally most efficient algorithm.
Preparation selects by shape, representation, layout, sparsity/structure,
hardware capabilities, numerical requirements and total execution cost. Selection
stays outside element loops. Keep CubeCL and vendor/backend handles internal;
the user uses staged-math and compute's environment API.

Executable in-place, supplied-destination and consuming operations, explicit
conversions, retained updates and required storage forms remain functional API
requirements. Deferring optimization does not defer their implementation.

Reuse established, widely adopted numerical implementations where they fit the
approved dependency and resource-ownership rules. Smaller projects may inform
the design or serve as source references, not become crate dependencies. Do not
add a dependency, a competing worker pool or a vendor-library deployment contract
merely by documenting this objective. Verify candidates and obtain any genuinely
new material dependency/architecture approval at the concrete selection point.

Choose appropriate native, blocked/tiled, parallel or specialized paths where
they apply; exhaustive tuning and alternative-kernel optimization can follow
completion. Support reuse of factorizations, scratch and destinations. A GPU
selection must account for synchronization, transfer and residency costs rather
than report only kernel time. Sparse and structured
inputs need their own cost and correctness evidence.

Each operation's benchmark ledger is declared before measurement. Include tiny,
transition and large cases; rectangular and asymmetric dimensions; contiguous,
strided, sparse and batched layouts; f32/f64 and applicable complex/integer forms;
admitted CPU participation, resident GPU, mixed mode and repeated transfers.
Separate construction, preparation, first execution, warm execution, allocation,
observation and memory costs. Use adequate sample durations and paired trials.
Compare with PiP where it implements equivalent work and an established numerical
kernel reference for the selected algorithm. Retain all failures and source
archives. Report both relative and absolute gaps; an absolute allowance cannot
be presented as elimination of a large relative slowdown.

## Numerical and completion gates

Every operation follows the [numerical contract](../crates/staged-math/docs/NUMERICAL-CONTRACT.md):
correctness within its declared finite-precision algorithm and accuracy contract,
or a specific error. Explicit errors cover shape/index mismatches, domain/type
conflicts, integer overflow, nonfinite values, invalid factorization assumptions,
singular systems and failure to converge where the method can identify them.
Do not promise universal detection of ill-conditioning from a finite result.
Expose applicable residual, rank, convergence and conditioning diagnostics.

Check small independent references, malformed and adversarial inputs, empty and
degenerate dimensions, complex conjugation, aliasing and destination preservation.
For solves and decompositions, test residuals/reconstruction and applicable
orthogonality/unitarity, rank and subspace properties; sign/phase choices do not
define mathematical failure. Set scientific tolerances from precision, scale and
method before observing results. Keep exact checks for integer state and frozen
within-precision paths where the prescribed operation order applies. Do not
silently reassociate an operation whose contract fixes accumulation order.

Completion requires every required row to have an implemented public operation,
explicit support matrix, numerical/error evidence and performance evidence for
its supported workloads. CPU fallback is recorded as CPU execution, never as a
passed GPU kernel. Required GPU coverage needs real-device evidence. Unresolved
valid-operation gaps prevent functional completion. Performance qualification
uses the accepted roughly comparable gate for representative equivalent work,
with known localized gaps and deferred optimization recorded explicitly. Do not
label a materially slower representative workload roughly comparable merely
because optimization is deferred. Report functional and performance status
separately.

This milestone does not authorize publishing, main-branch merging, scientific
model changes, stress/endurance testing or deleting archived references. The
existing stage approvals and periodic artifact cleanup remain in effect.
