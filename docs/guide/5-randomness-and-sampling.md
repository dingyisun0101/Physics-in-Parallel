# 5. Randomness and sampling

**Outcome:** make random sampling explicit and reproducible within the selected
operation's contract. You should know the vector-list shape convention.

## Resolve both the seed and method

Public stochastic operations take `ResolvedRng` or a validated `IndexedRng`.
A numeric seed alone is not the complete random specification. There is no implicit entropy fallback.
Use an indexed method for indexed operations; passing an unsupported method
returns an error rather than silently changing algorithms.

This complete example samples four two-dimensional vectors:

```rust
use physics_in_parallel::prelude::basic::{
    Backend, ResolvedRng, RngMethod, VectorList, VectorSamplingMethod, sample_vectors,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut points = VectorList::<f64>::zeros(2, 4, Backend::Dense)?;
    let rng = ResolvedRng::new(23, RngMethod::IndexedSplitMix64);
    sample_vectors(&mut points, VectorSamplingMethod::Uniform { low: 1.0, high: 2.0 }, rng)?;
    assert_eq!(points.shape(), [4, 2]);
    assert!(points.values().all(|v| (1.0..2.0).contains(&v)));
    println!("seed={}, method={}", rng.seed(), rng.method().name());
    Ok(())
}
```

Expect `seed=23, method=splitmix64_indexed`. Sampling preserves the destination's
backend; randomizing a sparse container does not automatically make it dense.

Applications with a caller-owned native executor can use
`space::sample_vectors_indexed_on_caller` with an explicit `IndexedRng`. It runs
the same four vector sampling methods entirely on the caller, without initializing
or entering Rayon. Step-zero domains, row/component coordinates and native f32/f64
arithmetic match `sample_vectors` with the indexed method; the destination backend
and failure-atomic validation remain the same. Existing stateful methods continue
to use `sample_vectors` in the caller's Rayon pool. For boundary application without
pool dispatch, visit the rows and call `ContinuousBoundary::apply_position`.

## Keep the random contract stable

Indexed sampling derives values from explicit indices, supporting
schedule-independent operations. Preserve seed, method/version, indices, and
stream meanings when comparing runs. Long-lived stochastic components retain
counters where needed; replacing them on every step can restart the stream.

For stateful methods, preserve call order and continuation state. Do not assume
that two different RNG methods with the same seed generate matching values, or
that indexed randomness makes every floating reduction bitwise invariant.

`ResolvedRng::from_entropy(method)` explicitly requests host entropy. Use it only
when nondeterminism is intentional, then retain the resolved value as provenance.
Do not use entropy as recovery from a missing scientific seed.

## Integrate with a study runner

If a workflow system derives purpose-specific seeds, adapt those resolved values
into `ResolvedRng` at the application boundary. PiP does not depend on a workflow
framework or derive experiment identities. Separate initialization, thermostat,
and other scientific random purposes when the study requires independent streams.

See [RNG rustdoc](https://docs.rs/physics_in_parallel/4.2.0-alpha/physics_in_parallel/rng/index.html)
for supported methods and errors, and [correctness evidence](../CORRECTNESS.md)
for independent references and replay coverage.

---

**Previous:** [4. Tensors, matrices, and vectors](4-tensors-matrices-and-vectors.md) · **Guide index:** [Documentation](../README.md)

**Next:** [6. Spaces, lattices, and pairs](6-spaces-lattices-and-pairs.md)
