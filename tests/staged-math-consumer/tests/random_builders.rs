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
fn indexed_recipes_require_named_parameters_even_for_empty_objects() {
    let context = ExecutionContext::cpu().unwrap();
    let random = IndexedRng::new(ResolvedRng::new(771, RngMethod::IndexedSplitMix64)).unwrap();
    let coordinates = RandomCoordinates::new(0, 531);
    let axis = Axis::with_length(0).unwrap();
    let error = Vector::declare(
        axis.clone(),
        Some((IndexedNormal::new(random, coordinates).mean(real!(0))).into()),
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("standard deviation"));
    assert!(
        Vector::declare(
            axis.clone(),
            Some((IndexedUniform::new(random, coordinates).maximum(real!(1))).into())
        )
        .is_err()
    );
    assert!(
        Vector::declare(
            axis,
            Some((IndexedBernoulli::new(random, coordinates)).into())
        )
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
    let source = Vector::declare(
        axis.clone(),
        Some(
            (seeded_normal(identity)
                .mean(real!(2))
                .standard_deviation(real!(0.5)))
            .into(),
        ),
    )
    .unwrap();
    let prepared = source.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let first = prepared.materialize().unwrap().observe().unwrap();
    let second = prepared.materialize().unwrap().observe().unwrap();
    assert_eq!(
        first.native_values::<f32>().unwrap(),
        second.native_values::<f32>().unwrap()
    );
    assert!(
        Vector::declare(
            axis.clone(),
            Some((seeded_normal(identity).mean(real!(0))).into())
        )
        .is_err()
    );
    assert!(
        Vector::declare(
            axis.clone(),
            Some((seeded_uniform(identity).maximum(real!(1))).into())
        )
        .is_err()
    );
    assert!(Vector::declare(axis.clone(), Some((seeded_bernoulli(identity)).into())).is_err());
    assert!(
        Vector::declare(
            axis,
            Some((seeded_uniform_integer(identity).minimum(staged_math::integer!(0))).into())
        )
        .is_err()
    );
}
