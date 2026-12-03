# Explicit and inferred scalar domains

Research recorded 2026-12-02 during the user-facing API review. The user requested
comparison with related crates before reaching a conclusion, then accepted the
architectural conclusion with "Agreed". Implementation remains deferred until
the collected review discussion; no migration or new performance qualification
has been performed.

## Conclusion

Recommend inferred domains in ordinary user code, explicit domain constraints
inside the mathematical graph, and specialized typed numerical kernels after
preparation. Keep domain restrictions and intentional codomain changes visible
when they express mathematical intent. Do not require repeated container labels.

Omitting `::<Real>` alone does not require erasing a Rust generic parameter.
Constructor inference already solves many cases. The stronger reason for
non-generic public definition handles is the desired combination of plain
`Vector` in model fields and function signatures, domain-polymorphic recipes,
and source domains supplied by runtime file metadata. This conclusion interprets
the user's requirement for all layers above scalar as including those uses.

The underlying algebra remains mathematically significant: ordering, division,
conjugation and admissible codomains depend on it. Infer it from evidence and
validate it; never infer it merely from the appearance of numerical values.

## Three distinct choices

| Choice | User notation | Domain checking | Main consequence |
| --- | --- | --- | --- |
| Explicit static domain | `Vector<Real>` | Rust traits can reject unavailable operations at compilation | Repeated labels and generic bounds in application structures/functions |
| Inferred static domain | Constructor omits the domain, but returns `Vector<D>` | Retains the same static checks once Rust infers D | Function signatures/model fields still need a concrete type or generics; runtime file metadata cannot choose a Rust type parameter |
| Domain inferred by a deferred graph | Public `Vector` records domain constraints internally | Known errors at definition construction; unresolved relationships checked during preparation | Handles polymorphic identities and runtime sources uniformly, with fewer Rust compile-time domain guarantees |

These are choices about knowledge and validation stages, not evidence that one
particular spelling is faster. Shape/value checks also remain relevant for
statically typed numerical libraries.

## Related crates inspected

Only primary documentation/source was used. Versions identify consulted pages,
not proposed dependencies or an ecosystem-wide compatibility assessment.

### nalgebra 0.35.0

`Matrix<T, R, C, S>` retains a static scalar type. Constructor examples omit T
when inputs determine it; generic algorithms use bounds such as `RealField`
and `ComplexField`. This demonstrates annotation-free construction with retained
type-level information. Its T generally selects a native scalar representation,
so adopting its inference directly would not provide our separate late dtype
binding contract. Sources: [matrix API](https://docs.rs/nalgebra/0.35.0/nalgebra/base/struct.Matrix.html),
[construction guide](https://nalgebra.rs/docs/user_guide/vectors_and_matrices/),
[generic programming](https://nalgebra.rs/docs/user_guide/generic_programming/).

Local nalgebra 0.34.2 source was also read for Matrix, DMatrix and constructors;
the workspace lockfile pins 0.35.0. No dependency or lockfile was changed.

### ndarray 0.17.2

`Array<A, D>` has a static element type. `from_elem` examples infer A from the
supplied element. `zeros` documents inference from surrounding use, with explicit
annotations available to control the result. A source-free identity does not
uniquely specify an element type by itself. Source:
[ArrayBase constructors](https://docs.rs/ndarray/0.17.2/ndarray/struct.ArrayBase.html#method.zeros).
Local 0.17.2 ArrayBase and constructor implementations were also inspected.

### faer 0.24.4

`Mat<T>` retains T; `from_fn` obtains elements from a callback returning T.
The zero constructor requires `ComplexField`. This is another example of
inference combined with explicit algebraic capability bounds, rather than a
domain-free numerical object. Sources:
[Mat API](https://docs.rs/faer/0.24.4/faer/mat/type.Mat.html),
[crate examples](https://docs.rs/faer/0.24.4/faer/).
Search results also exposed similarly named forks; those were not used.

### Burn 0.22 documentation

The current API has `Tensor<const D: usize, K = Float>`. Float/Int/Bool kind is
type-level, while element dtype is runtime metadata. Device defaults can be
configured before first use. This is a useful precedent for separating a
numerical category from storage width, although its defaults bind earlier than
our proposed mathematical preparation. Sources:
[tensor API](https://burn.dev/docs/burn/tensor/struct.Tensor.html),
[tensor book](https://burn.dev/books/burn/building-blocks/tensor.html).
An older contributor page still described an additional backend generic; the
current API and current user book were used for the comparison.

### Candle 0.11.1

`Tensor` is non-generic and stores DType metadata. Native constructors determine
dtype from their inputs; zero/one constructors accept dtype explicitly.
Matrix multiplication checks matching storage dtypes, and `to_dtype` explicitly
converts. Erased public handles therefore need not imply silent promotion.
Sources: [Tensor API](https://docs.rs/candle-core/latest/candle_core/struct.Tensor.html),
[implementation](https://docs.rs/candle-core/latest/src/candle_core/tensor.rs.html).
This is a runtime tensor comparison, not evidence of our deferred lifecycle or
scientific-domain coverage.

### Polars 0.55.2 API and current lazy guide

Rust `Expr` is a non-generic expression enum. Lazy schemas and datatype
expressions support type resolution during planning and schema checks before
data processing. This is the closest consulted precedent for our deferred
definition layer, although Polars is a dataframe system rather than a tensor
algebra library. Sources:
[Expr](https://docs.rs/polars/0.55.2/polars/prelude/enum.Expr.html),
[schema checking](https://docs.pola.rs/user-guide/lazy/schemas/),
[datatype expressions](https://docs.pola.rs/user-guide/lazy/datatype_exprs/).
Its optimizer also performs [type coercion](https://docs.pola.rs/user-guide/lazy/optimizations/);
that policy is incompatible with our no-silent-cast contract and is not proposed.

## Findings in the current staged-math code

The existing [qualified tutorial](TUTORIAL.md) already constructs a Vector from
`input::native_values` without `::<Real>`. Thus some earlier review examples
included unnecessary annotations. No new test run is claimed here.

Current [Tensor definitions](../src/tensor/definition.rs) and
[ranked wrappers](../src/tensor/ranked.rs) retain D statically. Mathematical
methods use domain trait bounds. [Scalar definitions](../src/scalar/literal/descriptor.rs)
separate that domain from a later representation requirement. Public erasure
would change those compile-time guarantees and requires deliberate replacement
validation; it is not just a documentation cleanup.

[NativeValues](../src/initialization/source.rs) already retains a homogeneous
`Vec<R>` behind whole-buffer erasure and resolves it outside numerical loops.
This is an existing implementation pattern to preserve when extending domain
inference. It does not prove performance parity for the proposed frontend.

## Recommended rules for our stack

1. Scalar definitions, native source types and serialized metadata supply domain
   facts. `real!(1)` remains Real even though its value is an integer.
2. Operations add compatibility and admissibility requirements. Conflicting
   known domains error; domain inclusions and representation conversions remain
   deliberate mathematical requests.
3. Zero/one/identity recipes carry unresolved domain variables until their
   connected requirements are known. Retain the proposed preparation-time Real
   default only for an otherwise unconstrained numerical component. This default
   remains a review proposal. Integer lifetime requirements still apply.
4. Preparation resolves domain, dtype and admitted operations for each shared
   identity. Independent components can differ. A ready owner keeps its domain
   and dtype; a later conflict does not trigger rebinding or an implicit cast.
5. Public definitions and handles can stay uniform across containers, fields,
   higher structures and file-sourced data. Generic typed kernels and their
   algebraic bounds stay internal. Optional explicit domain constraints express
   requirements rather than acting as routine constructor labels.
6. Diagnose known incompatibilities during definition construction and all
   remaining domain conflicts during preparation, before numerical filling.
   Value-dependent failures retain explicit numerical execution diagnostics.
7. Keep homogeneous native buffers and select kernels outside element loops.
   Rust generics support compile-time specialization, as described in the
   [Rust book](https://doc.rust-lang.org/book/ch10-01-syntax.html#performance-of-code-using-generics).
   Preparation/dispatch latency and tiny-operation overhead still require
   measurement against the existing baseline before accepting an implementation.

If the requirement were limited to annotation-free constructors, inferred
generic containers would be the smaller change. For the broader staged API,
recommend non-generic deferred handles with explicit checked domain information
and typed execution underneath. This is a design conclusion, not a claim of
measured zero overhead, and no upstream dependency is proposed.
