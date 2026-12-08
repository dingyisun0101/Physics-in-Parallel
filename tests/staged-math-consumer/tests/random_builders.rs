#![cfg(all(feature = "cpu", feature = "algorithms"))]
use staged_math::{
    algorithm::random::{
        IndexedBernoulli, IndexedNormal, IndexedRng, IndexedUniform, RandomCoordinates,
        ResolvedRng, RngMethod,
    },
    domain::Axis,
    execution::ExecutionContext,
    real,
    tensor::Vector,
};

#[test]
fn unsupported_rng_methods_propagate_through_the_mathematical_result() -> staged_math::Result<()> {
    fn request_indexed() -> staged_math::Result<()> {
        IndexedRng::new(ResolvedRng::new(771, RngMethod::Pcg64))?;
        Ok(())
    }
    let error = request_indexed().unwrap_err();
    assert_eq!(error.kind(), staged_math::ErrorKind::Unsupported);
    assert!(error.to_string().contains("pcg64"));
    assert!(error.to_string().contains("IndexedRng"));
    Ok(())
}

#[test]
fn indexed_recipes_require_named_parameters_even_for_empty_objects() {
    let context = ExecutionContext::cpu().unwrap();
    let random = IndexedRng::new(ResolvedRng::new(771, RngMethod::IndexedSplitMix64)).unwrap();
    let coordinates = RandomCoordinates::new(0, 531);
    let axis = Axis::with_length(0).unwrap();
    let error = Vector::declare(axis.clone())
        .and_then(|mut declaration| {
            declaration.with_initializer(IndexedNormal::new(random, coordinates).mean(real!(0)))?;
            Ok(declaration)
        })
        .err()
        .unwrap();
    assert!(error.to_string().contains("standard deviation"));
    assert!(
        Vector::declare(axis.clone())
            .and_then(|mut declaration| {
                declaration
                    .with_initializer(IndexedUniform::new(random, coordinates).maximum(real!(1)))?;
                Ok(declaration)
            })
            .is_err()
    );
    assert!(
        Vector::declare(axis)
            .and_then(|mut declaration| {
                declaration.with_initializer(IndexedBernoulli::new(random, coordinates))?;
                Ok(declaration)
            })
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "random-streams")]
#[test]
fn seeded_named_recipes_are_deferred_and_each_initialization_replays_exactly() {
    use staged_math::algorithm::random::{
        seeded_bernoulli, seeded_normal, seeded_uniform, seeded_uniform_integer,
    };
    let context = ExecutionContext::cpu().unwrap();
    let identity = ResolvedRng::new(771, RngMethod::ChaCha8);
    let axis = Axis::with_length(31).unwrap();
    let mut source = Vector::declare(axis.clone()).unwrap();
    source
        .with_initializer(
            seeded_normal(identity)
                .mean(real!(2))
                .standard_deviation(real!(0.5)),
        )
        .unwrap();
    let prepared = source.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let first = prepared.instantiate().unwrap().observe().unwrap();
    let second = prepared.instantiate().unwrap().observe().unwrap();
    assert_eq!(
        first.native_values::<f32>().unwrap(),
        second.native_values::<f32>().unwrap()
    );
    assert!(
        Vector::declare(axis.clone())
            .and_then(|mut declaration| {
                declaration.with_initializer(seeded_normal(identity).mean(real!(0)))?;
                Ok(declaration)
            })
            .is_err()
    );
    assert!(
        Vector::declare(axis.clone())
            .and_then(|mut declaration| {
                declaration.with_initializer(seeded_uniform(identity).maximum(real!(1)))?;
                Ok(declaration)
            })
            .is_err()
    );
    assert!(
        Vector::declare(axis.clone())
            .and_then(|mut declaration| {
                declaration.with_initializer(seeded_bernoulli(identity))?;
                Ok(declaration)
            })
            .is_err()
    );
    assert!(
        Vector::declare(axis)
            .and_then(|mut declaration| {
                declaration.with_initializer(
                    seeded_uniform_integer(identity).minimum(staged_math::integer!(0)),
                )?;
                Ok(declaration)
            })
            .is_err()
    );
}
