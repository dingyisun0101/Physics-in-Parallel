# 10. Parallelism and performance

**Outcome:** configure execution once, reuse storage, and evaluate performance
without changing numerical meaning. Use release builds for measurements.

## Pool ownership and the PiP cap

PiP uses the caller's active Rayon pool. The application may configure one shared
pool at startup, as in chapter 3, or use a runner-owned pool. PiP never creates or
resizes a pool. `set_max_threads(Some(n))` caps participation by one PiP operation;
it is not a global scheduler or a replacement for the pool's size.

Set process-wide policy before concurrent work. Do not build pools per particle,
per operation, or per timestep. Concurrent tasks still need application-level
resource coordination. A one-thread operation can use SIMD; parallelism and
vectorization are separate mechanisms.

## Reuse allocations deliberately

Prefer `*_into` methods when the caller can retain correctly shaped output.
Keep vector extraction buffers and neighbor pair buffers across iterations.
Use `kinetic_summary` for combined observations. Start with the ordinary APIs
before replacing them with raw storage for an assumed speedup.

Sparse operations must preserve implicit-zero semantics and result occupancy.
A zero-preserving map differs from a general map, and a sparse result can become
large even when the input had few stored entries. Read complexity contracts.

## Preserve the arithmetic contract

PiP selects portable, AVX2, or AVX-512 numerical kernels internally where supported.
Do not add SIMD-specific user types, padded vector dimensions, or platform flags
just to use the ordinary API. Hardware availability and internal thresholds do
not establish that the widest SIMD path is always fastest.

Fast math is not enabled. Individual reductions have documented ordering; indexed
randomness is not a universal promise of bitwise floating-point equivalence.
Validate tolerances, nonfinite behavior, signed zero, and integer overflow
semantics when optimizing scientific code.

## Measure an application workload

Record the hardware, compiler, flags, worker count, shape, backend, occupancy,
allocation behavior, and warmup policy. Separate allocation cost from reusable
output throughput. Compare equivalent numerical work under the same conditions.
Do not advertise debug-versus-release or mismatched-thread measurements as a
library speedup.

Use [performance contracts](../PERFORMANCE.md) for detailed execution and memory
behavior, [benchmarks](../BENCHMARKS.md) for measured workloads, and
[SIMD comparisons](../SIMD.md) for correctness and optional timing commands.
The existing measurements have specific hardware and workload limits; this
documentation release introduces no new performance claims.

---

**Previous:** [9. Serialization and NumPy](9-serialization-and-numpy.md) · **Guide index:** [Documentation](../README.md)

**Next:** [11. Advanced extensions](11-advanced-extensions.md)
