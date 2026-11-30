# Numeric representations on the test branch

Model definitions use mathematical numbers. A prepared object owns one concrete
representation for its lifetime. No execution method reselects it, widens it or
moves buffers between representations. CPU kernels use ordinary primitive
arithmetic, statically specialized by Rust; runtime selection happens outside
numerical element loops. These APIs are not yet published.

`Model::prepare()` defaults to f32 real and complex components. Explicit
`Representation::F64` remains available. Signed integers and counts default to
i64/u64 in the expression API; narrower types require caller-supplied profiles
because arbitrary evolving expressions do not supply a provable lifetime bound.
Legacy concrete particle constructors retain their f64 defaults.

Applications can accept `NumericalRequirements`, using six decimal digits by
default and seven to fifteen digits to require f64. `real_precision_for(values)`
also checks finite input magnitudes and relative rounding, including subnormals.
This is arithmetic precision, not a trajectory-error guarantee. The application
must validate its domain, derived coefficients and scientific accuracy separately.
A prepared object never silently promotes after a failed step.

The compatibility contract is exact equality **within the selected precision**.
Refactoring must preserve arithmetic order, indexed random coordinates, update
decisions and integer state. Native f32 is checked against f32 arithmetic;
the legacy f64 path is checked against the old f64 implementation. No tolerance
is substituted for trajectory, threshold, count or replay comparisons. F32 and
f64 may legitimately produce different trajectories. Explicit narrowing also
changes the numerical contract; widening retains the already-rounded inputs.
Bitwise claims apply to the qualified compiler, CPU and execution configuration,
not arbitrary platforms or math-library implementations.

## Independent layers

Use `math::scalar::{Scalar, Number, RealScalar}` for numbers alone. `Scalar` is
the existing unified arithmetic contract; `RealScalar` describes the capabilities
ordered real algorithms need. Neither requires a model or an execution engine.
Use arrays, geometry, particles or `formulation` independently as needed.

Arrays and graph weights accept the existing signed/unsigned widths, f32/f64 and
complex types where mathematically meaningful. Continuous particle dynamics and
samplers support f32/f64. Stateful tensor filling supports uniform integer and
Bernoulli sampling in every primitive integer width, with checked target bounds.
Its legacy `UniformInt` configuration still uses inclusive i64 bounds; indexed
integer tensor distributions remain unsupported for every width. Algorithms
requiring real ordering do not pretend to support arbitrary integer or complex inputs.

## Bounded integers

`UnsignedValues::new(values, maximum)` chooses u8/u16/u32/u64/u128 from an
inclusive bound that must cover all future values. `ConservedCounts::new(counts)`
uses the total population, not the largest current count. `CategoricalLattice`
uses the complete category domain. These objects expose no width setter.
Advanced visitors receive typed slices once per operation and must preserve the
bound and domain invariants; they cannot replace or resize the selected buffers.

Standalone `UnsignedValues` serialization retains its bound. Conserved counts
serialize as the existing count array, from which the total bound is reconstructed.
Categorical lattice serialization retains the existing lattice format; a parent
checkpoint must supply the complete category domain through consuming
`bind_categories` before execution, including currently absent categories.

## Explicit casts

```rust
use physics_in_parallel::math::{Backend, Scalar, Tensor};
let scalar: f32 = 0.1_f64.try_cast()?;
let original = Tensor::from_values(&[2], Backend::Dense, vec![1_i64, 2])?;
let copy = original.try_clone_as::<u8>()?;
let moved = copy.try_cast::<u16>()?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`try_cast::<Target>(self)` consumes the source and creates a new representation.
`try_clone_as::<Target>(&self)` preserves the source and returns independent state.
Arrays, counted labels, lattices, graphs, particle state, spring laws/networks,
Langevin thermostats and prepared computations follow this convention. The target
of a prepared computation is a `Representation<...>` profile; compact erased
integer buffers materialize a concrete `Vec<T>` or `SquareLattice<T>`.

Casts use `Scalar::try_cast`: finite overflow fails, float precision may round,
and fractional float-to-integer conversion truncates. Integer-to-integer
conversion preserves values or fails. Domain operations additionally validate
invariants: counted state must represent the entire conserved population, even
when no current category individually reaches it. Particle casts convert canonical
real columns together and retain custom columns and stable attribute IDs.

Prepared conversions retain current values, bound numerical constants, field IDs
and update count. Thermostats retain RNG configuration and their stream counter.
Derived target caches are rebuilt. Widening cannot recover information previously
rounded away. A failed borrowed conversion preserves its source; a consuming
fallible conversion has ordinary Rust move semantics and does not return the source.

Conversions allocate at the explicit boundary. They are not claimed to be zero
copy. No cast or setup-number tag is introduced in steady-state scalar loops.
GPU residency, device execution and automatic host/device transfers are future work.

[Correctness and cost qualification](REPRESENTATION-QUALIFICATION.md) records the
checked source, downstream fixtures, timings and remaining limits.
