# Shared factorization dependencies

Create a factorization definition once, then use it for every solve or component
that belongs to that decomposition. `Factorization::clone` preserves its graph
identity. Independently constructing another factorization creates a different
identity, even for the same matrix and algorithm. Changing the convergence limit
also constructs a new factor definition.

Declaration and preparation perform no numerical decomposition. Initializing a
result computes each reachable factor identity once for that run. Multiple roots
must be initialized together through ObjectCollection or a model to share one
run. Calling `materialize` separately starts independent runs. A ready
FactorizationState supplies the immediate form when the application wants to
retain factors and request results later.

Deferred and ready factors support the same mathematical component names.
Borrowed definitions produce new Matrix/Vector definitions, consuming operations
retain their source on construction failure, and supplied definitions produce
updates through the ordinary result-destination grammar. Real singular values
and Hermitian eigenvalues require the Real codomain choice, or a supplied Real
vector; Complex source component precision is preserved without a cast.

In retained execution, factors are immutable snapshots of their initialization
operator. Updating the model's matrix does not mutate or automatically rebuild
those factors. Explicitly construct and materialize new factors to use a changed
operator. Basis coordinates, rank validation and linear combinations share the
same generating-vector snapshot within one run.

The ordinary graph owns the factor dependency. There is no process-global
numerical cache, source-mutation listener or additional worker pool. Native
numerical arrays remain specialized by representation. Factor storage and source
coefficients remain charged to compute's resident allocation budget; dropping
the final run owner releases them. An initialization failure drops partial
owners. Ordinary scalar and tensor allocations acquire no artifact cache field.

A retained checkpoint saves each factor's canonical original operator alongside
the model's mutable numerical owners. Restoration reconstructs the same
algorithm from that saved operator, rather than from the potentially updated
model matrix. It skips the original initializer and retains the transition
counter. It does not serialize backend executable state. Reconstruction has the
same mathematical/numerical contract as a fresh decomposition on those stored
coefficients; it is not a cross-platform promise of identical eigenvector phases
or bases in degenerate subspaces.

Standalone factor owners also provide `prepare_serialization_to` under `serde`.
`Factorization::<Algorithm>::prepare_deserialization_from` retains the saved
operator and checks the requested mathematical algorithm. Its execution returns
a deferred factor definition; numerical decomposition still waits for
initialization. Saved source precision is preserved unless one explicit
`with_conversion_to` or `with_exact_conversion_to` request selects another new
operator representation. Invalid coefficients and exact-conversion failures
are reported during numerical initialization. Backend factor arrays are never
the wire format.

Decompositions preserve native f32/f64 and corresponding Complex components.
The CPU providers cover the documented algorithms. Mixed mode additionally has
qualified dense real/complex CUDA Cholesky construction and repeated solves;
LU, QR, SVD and eigen/Schur algorithms retain their CPU implementations. Sparse
inputs can require explicitly admitted dense working storage. See
[working storage](WORKING-STORAGE.md), [GPU coverage](GPU.md) and
[performance qualification](PERFORMANCE.md) for the current combinations and
measured limits. Compilation or library availability alone does not establish
that a GPU factorization executed.
