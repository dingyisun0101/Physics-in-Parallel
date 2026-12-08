#![cfg(all(feature = "cpu", feature = "serde"))]
//! A materialized mathematical handle writes the same canonical format as an independent owner.
use staged_math::prelude::*;

/// Compare complete canonical bytes, including role metadata and represented payloads.
macro_rules! canonical_ownership_paths {
    ($context:expr, $role:ty, $definition:expr) => {{
        let mut definition = $definition;
        let independent = definition.prepare(&$context)?.instantiate()?;
        let mut expected = Vec::new();
        independent
            .prepare_serialization_to(serialization::writer(&mut expected))?
            .execute()?;

        let mut before_initialization = Vec::new();
        assert!(
            definition
                .prepare_serialization_to(serialization::writer(&mut before_initialization))?
                .execute()
                .is_err()
        );
        assert!(before_initialization.is_empty());

        definition.materialize(&$context)?;
        let mut actual = Vec::new();
        definition
            .prepare_serialization_to(serialization::writer(&mut actual))?
            .execute()?;
        assert_eq!(actual, expected);

        let restored = <$role>::prepare_deserialization_from(serialization::reader(
            std::io::Cursor::new(actual),
        ))?
        .execute()?
        .prepare(&$context)?
        .instantiate()?;
        let mut rewritten = Vec::new();
        restored
            .prepare_serialization_to(serialization::writer(&mut rewritten))?
            .execute()?;
        assert_eq!(rewritten, expected);
    }};
}

#[test]
fn numerical_containers_keep_one_canonical_format_for_both_lifecycles() -> Result<()> {
    let execution_context = ExecutionContext::cpu()?;
    canonical_ownership_paths!(execution_context, Scalar, {
        let mut scalar = Scalar::declare()?.with_representation::<f64>()?;
        scalar.with_initializer(real!(-0.0))?;
        scalar
    });
    canonical_ownership_paths!(execution_context, Vector, {
        let mut vector = Vector::declare(Axis::with_labels(["x", "y"])?)?;
        vector.with_initializer(real!([1, -0.0]))?;
        vector
    });
    canonical_ownership_paths!(execution_context, Matrix, {
        let mut matrix = Matrix::declare(Axis::with_length(2)?, Axis::with_length(2)?)?
            .with_storage(Storage::Diagonal)?;
        matrix.with_initializer(real!([[2, 0], [0, 3]]))?;
        matrix
    });
    canonical_ownership_paths!(execution_context, Tensor, {
        let mut tensor = Tensor::declare([Axis::with_integer_indices(-1..=0)?])?;
        tensor.with_initializer(integer!([2, 7]))?;
        tensor
    });
    Ok(())
}

#[cfg(all(
    feature = "algorithms",
    feature = "structures",
    feature = "formulations"
))]
#[test]
fn compound_roles_preserve_the_same_canonical_metadata_and_native_values() -> Result<()> {
    let execution_context = ExecutionContext::cpu()?;
    let coordinate_space = CoordinateSpace::declare(Axis::with_labels(["x", "y"])?);
    canonical_ownership_paths!(execution_context, LinearMap, {
        let mut map = LinearMap::declare(coordinate_space.clone(), coordinate_space.clone())?;
        map.with_initializer(real!([[1, 0], [0, 1]]))?;
        map
    });
    canonical_ownership_paths!(execution_context, Basis, {
        let mut basis = Basis::declare(coordinate_space.clone(), coordinate_space.clone())?;
        basis.with_initializer(real!([[1, 0], [0, 1]]))?;
        basis
    });
    canonical_ownership_paths!(execution_context, MetricTensor, {
        let mut metric = MetricTensor::declare(coordinate_space)?;
        metric.with_initializer(real!([[2, 0], [0, 3]]))?;
        metric
    });
    canonical_ownership_paths!(execution_context, Field, {
        let mut field = Field::declare(
            CartesianLattice::declare([Axis::with_integer_indices(-1..=0)?], [true])?,
            [],
        )?;
        field.with_initializer(real!([1, 2]))?;
        field
    });
    canonical_ownership_paths!(execution_context, NeighborGraph, {
        let mut graph = NeighborGraph::declare(Axis::with_integer_indices(-1..=0)?, [[-1, 0]])?;
        graph.with_initializer(integer!([2]))?;
        graph
    });
    canonical_ownership_paths!(execution_context, SpatialIndex, {
        let components = Axis::with_labels(["x", "y"])?;
        let mut minimum = Vector::declare(components.clone())?;
        minimum.with_initializer(real!([0, 0]))?;
        let mut maximum = Vector::declare(components.clone())?;
        maximum.with_initializer(real!([4, 4]))?;
        let mut index = SpatialIndex::declare(
            Axis::with_length(2)?,
            components,
            &minimum,
            &maximum,
            real!(1),
        )?;
        index.with_initializer(real!([[0, 0], [1, 1]]))?;
        index
    });
    canonical_ownership_paths!(execution_context, Factorization<PivotedLu>, {
        let mut factors =
            Factorization::<PivotedLu>::declare(Axis::with_length(2)?, Axis::with_length(2)?)?;
        factors.with_initializer(real!([[2, 0], [0, 3]]))?;
        factors
    });
    canonical_ownership_paths!(execution_context, WeightedDistribution, {
        let mut distribution = WeightedDistribution::declare(Axis::with_labels(["west", "east"])?)?;
        distribution.with_initializer(integer!([2, 1]))?;
        distribution
    });
    canonical_ownership_paths!(execution_context, SampledIndex, {
        let mut distribution = WeightedDistribution::declare(Axis::with_labels(["west", "east"])?)?;
        distribution.with_initializer(integer!([2, 1]))?;
        let random = IndexedRng::new(ResolvedRng::new(7182, RngMethod::IndexedSplitMix64))?;
        (&distribution)
            .weighted_sampling(
                &random,
                SamplingCoordinates {
                    iteration: 0,
                    stream: random::domain("canonical.materialized.selection.v1"),
                    item: 0,
                    component: 0,
                },
            )
            .write_result_to(NewObject)?
    });
    Ok(())
}

#[test]
fn a_state_owned_scalar_saves_its_current_value_without_an_owner_conversion() -> Result<()> {
    let execution_context = ExecutionContext::cpu()?;
    let mut temperature = Scalar::declare()?;
    temperature.with_initializer(real!(3))?;
    let update = (&mut temperature)
        .scalar_addition(real!(2))
        .write_result_to(ThisObject)?;
    let mut state = State::declare()
        .include(&temperature)
        .with_transition(UpdatePlan::ordered((update,)));
    state.materialize(&execution_context)?;
    state.execute()?;

    let mut bytes = Vec::new();
    temperature
        .prepare_serialization_to(serialization::writer(&mut bytes))?
        .execute()?;
    let mut restored = Scalar::declare()?;
    restored.with_initializer(Scalar::prepare_deserialization_from(
        serialization::reader(std::io::Cursor::new(bytes)),
    )?)?;
    restored.materialize(&execution_context)?;
    assert_eq!(restored.observe()?.native_value::<f32>()?, 5.0);
    Ok(())
}

#[cfg(all(feature = "algorithms", feature = "structures"))]
#[test]
fn a_state_owned_metric_saves_its_coefficients_and_space() -> Result<()> {
    let execution_context = ExecutionContext::cpu()?;
    let coordinate_space = CoordinateSpace::declare(Axis::with_labels(["x", "y"])?);
    let mut metric = MetricTensor::declare(coordinate_space.clone())?;
    metric.with_initializer(real!([[2, 0], [0, 3]]))?;
    let mut state = State::declare().include(metric.coefficients());
    state.materialize(&execution_context)?;

    let mut bytes = Vec::new();
    metric
        .prepare_serialization_to(serialization::writer(&mut bytes))?
        .execute()?;
    let mut restored = MetricTensor::prepare_deserialization_from(serialization::reader(
        std::io::Cursor::new(bytes),
    ))?
    .execute()?;
    restored.materialize(&execution_context)?;
    assert_eq!(restored.coordinate_space(), &coordinate_space);
    assert_eq!(
        restored.observe()?.native_values::<f32>()?,
        &[2., 0., 0., 3.]
    );
    Ok(())
}
