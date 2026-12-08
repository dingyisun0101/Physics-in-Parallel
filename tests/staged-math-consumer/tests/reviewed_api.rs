//! Regressions for the collected category review, including mathematical failure contracts.
#![cfg(all(feature = "algorithms", feature = "structures", feature = "cpu"))]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    algorithm::coordinates::{Basis, LinearMap, MetricTensor},
    domain::{Axis, Complex},
    execution::{ExecutionContext, UpdatePlan},
    integer, real,
    scalar::{ComplexValue, Scalar},
    structure::{CoordinateSpace, NeighborGraph},
    tensor::{Storage, Tensor, Vector},
};

fn plane() -> CoordinateSpace {
    CoordinateSpace::declare(Axis::with_labels(["x", "y"]).unwrap())
}
fn metric(values: staged_math::initialization::Initializer) -> MetricTensor {
    let mut metric = MetricTensor::declare(plane()).unwrap();
    metric.with_initializer(values).unwrap();
    metric
}
#[test]
fn destination_resolves_the_principal_root_domain_and_ready_failure_preserves_the_destination() {
    let context = ExecutionContext::cpu().unwrap();
    let mut value = Scalar::declare().unwrap();
    value.with_initializer(real!(-4)).unwrap();
    let mut root = (&value)
        .square_root()
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap();
    root.materialize(&context).unwrap();
    assert_eq!(
        root.observe()
            .unwrap()
            .native_value::<ComplexValue<f32>>()
            .unwrap(),
        ComplexValue::new(0., 2.)
    );
    assert!(
        (&value)
            .square_root()
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    let source = value.prepare(&context).unwrap().instantiate().unwrap();
    let mut destination = Scalar::declare().unwrap();
    destination.with_initializer(real!(7)).unwrap();
    let mut destination = destination
        .prepare(&context)
        .unwrap()
        .instantiate()
        .unwrap();
    assert!(
        (&source)
            .square_root()
            .write_result_to(&mut destination)
            .is_err()
    );
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        7.
    );
}
#[test]
fn deferred_operands_preserve_identity_and_recipes_have_explicit_shape() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_labels(["left", "right"]).unwrap();
    let mut values = Vector::declare(axis).unwrap();
    let product = (&values)
        .hadamard_product(&values)
        .write_result_to(NewObject)
        .unwrap();
    values.with_initializer(real!([2, 3])).unwrap();
    let prepared = product.prepare(&context).unwrap();
    assert!(
        !prepared
            .binding_report()
            .operations
            .iter()
            .any(|item| item.operation == "independent numerical copy")
    );
    let product = prepared.instantiate().unwrap();
    assert_eq!(
        product.observe().unwrap().native_values::<f32>().unwrap(),
        [4., 9.]
    );
    let sum = (&values)
        .tensor_addition(real!([4, 5]))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        sum.prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [6., 8.]
    );
    assert!(
        (&values)
            .tensor_addition(real!([1, 2, 3]))
            .write_result_to(NewObject)
            .is_err()
    );
    let mut matrix = staged_math::tensor::Matrix::declare(
        Axis::with_length(2).unwrap(),
        Axis::with_length(2).unwrap(),
    )
    .unwrap();
    assert_eq!(
        matrix
            .with_initializer(real!([[1, 2], [3]]))
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    matrix.with_initializer(real!([[1, 2], [3, 4]])).unwrap();
    assert_eq!(
        matrix
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1., 2., 3., 4.]
    );
}
#[test]
fn array_tokens_bind_to_minimal_integer_width_and_exact_requested_real_precision() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2).unwrap();
    let mut values = Tensor::declare([axis.clone()]).unwrap();
    values.with_initializer(integer!([-129, 32768])).unwrap();
    let prepared = values.prepare(&context).unwrap();
    let ready = prepared.instantiate().unwrap();
    assert_eq!(ready.representation_name(), "i32");
    assert_eq!(
        ready.observe().unwrap().native_values::<i32>().unwrap(),
        [-129, 32768]
    );
    let mut real_values = Tensor::declare([axis])
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    real_values
        .with_initializer(real!([0.1, 1.2345678901234567]))
        .unwrap();
    assert_eq!(
        real_values
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        [0.1_f64, 1.2345678901234567_f64]
    );
}
#[test]
fn graph_recipes_use_declared_node_and_edge_order() {
    let context = ExecutionContext::cpu().unwrap();
    let mut graph = NeighborGraph::declare(
        Axis::with_labels(["left", "middle", "right"]).unwrap(),
        [["left", "middle"], ["middle", "right"]],
    )
    .unwrap();
    graph.with_initializer(real!([1, 1])).unwrap();
    let mut totals = (&graph)
        .weighted_neighborhood_summation(real!([1, 2, 3]))
        .write_result_to(NewObject)
        .unwrap();
    totals.materialize(&context).unwrap();
    assert_eq!(
        totals.observe().unwrap().native_values::<f32>().unwrap(),
        [2., 4., 2.]
    );
}
#[test]
fn supplied_recipe_update_uses_the_same_retained_identity() {
    let context = ExecutionContext::cpu().unwrap();
    let mut vector = Vector::declare(Axis::with_length(2).unwrap()).unwrap();
    vector.with_initializer(real!([1, 2])).unwrap();
    let update = (&mut vector)
        .tensor_addition(real!([3, 4]))
        .write_result_to(ThisObject)
        .unwrap();
    let mut simulation = UpdatePlan::ordered((update,))
        .prepare(&context)
        .unwrap()
        .instantiate()
        .unwrap();
    simulation.execute().unwrap();
    simulation.execute().unwrap();
    assert_eq!(
        simulation
            .observe(&vector)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [7., 10.]
    );
}
#[test]
fn positive_geometry_supports_pairings_norms_distances_and_angles() {
    let context = ExecutionContext::cpu().unwrap();
    let geometry = metric(real!([[4, 0], [0, 1]]));
    let squared = (&geometry)
        .squared_norm(real!([1, 2]))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        squared
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        8.
    );
    let pairing = (&geometry)
        .metric_pairing(real!([1, 2]), real!([3, 4]))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        pairing
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        20.
    );
    let distance = (&geometry)
        .squared_distance(real!([1, 2]), real!([3, 4]))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        distance
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        20.
    );
    let angle = (&geometry)
        .angle(real!([1, 0]), real!([0, 1]))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        angle
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        std::f32::consts::FRAC_PI_2
    );
    let ready = geometry.prepare(&context).unwrap().instantiate().unwrap();
    let mut vector = Vector::declare(plane().coordinate_axis().clone()).unwrap();
    vector.with_initializer(real!([1, 2])).unwrap();
    let vector = vector.prepare(&context).unwrap().instantiate().unwrap();
    assert_eq!(
        (&ready)
            .squared_norm(&vector)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        8.
    );
    assert_eq!(
        (&ready)
            .norm(&vector)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        8_f32.sqrt()
    );
}
#[test]
fn indefinite_metrics_allow_pairing_but_reject_norms_and_invalid_geometry_is_never_published() {
    let context = ExecutionContext::cpu().unwrap();
    let geometry = metric(real!([[1, 0], [0, -1]]));
    geometry.prepare(&context).unwrap().instantiate().unwrap();
    let pairing = (&geometry)
        .metric_pairing(real!([2, 1]), real!([2, 1]))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        pairing
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        3.
    );
    let norm = (&geometry)
        .norm(real!([2, 1]))
        .write_result_to(NewObject)
        .unwrap();
    assert!(norm.prepare(&context).unwrap().instantiate().is_err());
    for mut geometry in [
        metric(real!([[1, 2], [0, 1]])),
        metric(real!([[1, 0], [0, 0]])),
    ] {
        assert!(geometry.materialize(&context).is_err());
        assert!(geometry.observe().is_err());
    }
}
#[test]
fn compact_diagonal_geometry_has_no_dense_workspace_requirement() {
    let context = ExecutionContext::cpu().unwrap();
    let geometry = metric(real!([[4, 0], [0, 1]]))
        .with_storage(Storage::Diagonal)
        .unwrap();
    let squared = (&geometry)
        .squared_norm(real!([1, 2]))
        .write_result_to(NewObject)
        .unwrap();
    let prepared = squared.prepare(&context).unwrap();
    assert!(
        prepared
            .binding_report()
            .objects
            .iter()
            .filter_map(|object| object.working_storage.as_ref())
            .all(|x| !x.explicit_choice_required)
    );
    assert_eq!(
        prepared
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        8.
    );
}
#[test]
fn hermitian_geometry_has_a_real_squared_norm_and_no_implicit_complex_angle() {
    let context = ExecutionContext::cpu().unwrap();
    let mut geometry = MetricTensor::declare(plane()).unwrap();
    geometry
        .with_initializer(vec![
            ComplexValue::new(2_f32, 0.),
            ComplexValue::new(0., 1.),
            ComplexValue::new(0., -1.),
            ComplexValue::new(3., 0.),
        ])
        .unwrap();
    let values = vec![ComplexValue::new(1_f32, 1.), ComplexValue::new(2., -1.)];
    let squared = (&geometry)
        .squared_norm(values.clone())
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        squared
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        25.
    );
    let angle = (&geometry)
        .angle(values.clone(), values)
        .write_result_to(NewObject)
        .unwrap();
    assert!(angle.prepare(&context).is_err());
}
#[test]
fn basis_changes_transform_metric_components_consistently() {
    let context = ExecutionContext::cpu().unwrap();
    let geometry = metric(real!([[4, 0], [0, 1]]));
    let coordinates = CoordinateSpace::declare(Axis::with_labels(["a", "b"]).unwrap());
    let mut basis = Basis::declare(coordinates.clone(), plane()).unwrap();
    basis.with_initializer(real!([[2, 0], [0, 3]])).unwrap();
    let changed = (&geometry)
        .basis_transformation(&basis)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        changed
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .coefficients()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [16., 0., 0., 9.]
    );
    let squared = (&changed)
        .squared_norm(real!([1, 2]))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        squared
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        52.
    );
    let mut standard = Basis::declare(plane(), plane()).unwrap();
    standard
        .with_initializer(staged_math::initialization::identity_matrix())
        .unwrap();
    let change = (&basis)
        .basis_transformation(&standard)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(change.source_space(), &coordinates);
    assert_eq!(
        change
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .coefficients()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [2., 0., 0., 3.]
    );
}
#[test]
fn rectangular_composition_and_metric_adjoint_have_distinct_mathematical_roles() {
    let context = ExecutionContext::cpu().unwrap();
    let single = CoordinateSpace::declare(Axis::with_labels(["s"]).unwrap());
    let mut projection = LinearMap::declare(plane(), single.clone()).unwrap();
    projection.with_initializer(real!([[1, 2]])).unwrap();
    let mut inclusion = LinearMap::declare(single.clone(), plane()).unwrap();
    inclusion.with_initializer(real!([[3], [4]])).unwrap();
    let composition = (&projection)
        .composition(&inclusion)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(composition.source_space(), &single);
    assert_eq!(
        composition
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .coefficients()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [11.]
    );
    let mut map = LinearMap::declare(plane(), plane()).unwrap();
    map.with_initializer(real!([[1, 2], [0, 1]])).unwrap();
    let source_metric = metric(real!([[2, 0], [0, 1]]));
    let target_metric = metric(real!([[3, 0], [0, 4]]));
    let adjoint = (&map)
        .adjoint(&source_metric, &target_metric)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        adjoint
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .coefficients()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1.5, 0., 6., 4.]
    );
}
#[cfg(feature = "formulations")]
#[test]
fn field_recipe_inherits_topology_but_existing_field_must_agree_in_periodicity() {
    use staged_math::{formulation::Field, structure::CartesianLattice};
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2).unwrap();
    let mut field = Field::declare(
        CartesianLattice::declare([axis.clone()], [true; 1]).unwrap(),
        [],
    )
    .unwrap();
    field.with_initializer(real!([1, 2])).unwrap();
    let sum = (&field)
        .field_addition(real!([3, 4]))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        sum.prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [4., 6.]
    );
    let mut other =
        Field::declare(CartesianLattice::declare([axis], [false]).unwrap(), []).unwrap();
    other.with_initializer(real!([3, 4])).unwrap();
    assert!(
        (&field)
            .field_addition(&other)
            .write_result_to(NewObject)
            .is_err()
    );
}
#[test]
fn scaling_recipes_use_the_indices_remaining_after_the_component_axis() {
    let context = ExecutionContext::cpu().unwrap();
    let mut matrix = staged_math::tensor::Matrix::declare(
        Axis::with_labels(["x", "y"])
            .unwrap()
            .with_name("component")
            .unwrap(),
        Axis::with_length(2).unwrap(),
    )
    .unwrap();
    matrix.with_initializer(real!([[1, 2], [3, 4]])).unwrap();
    let scaled = (&matrix)
        .axis_scalar_multiplication("component", real!([10, 100]))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        scaled
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [10., 200., 30., 400.]
    );
}
#[test]
fn nontrivial_congruence_preserves_geometry_with_named_coordinate_arguments() {
    let context = ExecutionContext::cpu().unwrap();
    let ambient = CoordinateSpace::declare(
        Axis::with_labels(["x", "y"])
            .unwrap()
            .with_name("ambient")
            .unwrap(),
    );
    let local = CoordinateSpace::declare(
        Axis::with_labels(["u", "v"])
            .unwrap()
            .with_name("local")
            .unwrap(),
    );
    let mut geometry = MetricTensor::declare(ambient.clone()).unwrap();
    geometry
        .with_initializer(real!([[2, 0.1], [0.1, 1]]))
        .unwrap();
    let mut basis = Basis::declare(local, ambient).unwrap();
    basis
        .with_initializer(real!([[0.3, 0.7], [-1.2, 2.3]]))
        .unwrap();
    let changed = (&geometry)
        .basis_transformation(&basis)
        .write_result_to(NewObject)
        .unwrap();
    let squared = (&changed)
        .squared_norm(real!([1.4, -0.2]))
        .write_result_to(NewObject)
        .unwrap();
    let observed = squared
        .prepare(&context)
        .unwrap()
        .instantiate()
        .unwrap()
        .observe()
        .unwrap()
        .native_value::<f32>()
        .unwrap();
    assert!((observed - 4.61656).abs() < 128. * f32::EPSILON * 4.61656);
    let ready_geometry = geometry.prepare(&context).unwrap().instantiate().unwrap();
    let ready_basis = basis.prepare(&context).unwrap().instantiate().unwrap();
    let changed = (&ready_geometry)
        .basis_transformation(&ready_basis)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        changed.coordinate_space(),
        basis.generating_map().source_space()
    );
}
#[cfg(feature = "serde")]
#[test]
fn canonical_metric_round_trip_retains_space_and_values_and_revalidates_geometry() {
    use staged_math::serialization;
    let context = ExecutionContext::cpu().unwrap();
    let mut geometry = metric(real!([[4, 0], [0, 1]]));
    geometry.materialize(&context).unwrap();
    let mut bytes = Vec::new();
    geometry
        .prepare_serialization_to(serialization::writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    let mut restored = MetricTensor::prepare_deserialization_from(serialization::reader(
        std::io::Cursor::new(bytes),
    ))
    .unwrap()
    .execute()
    .unwrap();
    assert!(restored.observe().is_err());
    restored.materialize(&context).unwrap();
    assert_eq!(restored.coordinate_space(), geometry.coordinate_space());
    assert_eq!(
        restored.observe().unwrap().native_values::<f32>().unwrap(),
        [4., 0., 0., 1.]
    );
}

#[test]
fn array_syntax_never_merges_adjacent_tokens_or_publishes_a_failed_attachment() {
    let context = ExecutionContext::cpu().unwrap();
    let mut values = Vector::declare(Axis::with_length(2).unwrap()).unwrap();
    for invalid in [
        real!([1 2]),
        real!([1,,2]),
        real!([[1][2]]),
        real!([1, [2]]),
    ] {
        assert!(values.with_initializer(invalid).is_err());
    }
    values.with_initializer(real!([-1, 2])).unwrap();
    assert_eq!(
        values
            .prepare(&context)
            .unwrap()
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [-1., 2.]
    );
}

#[test]
fn geometric_destinations_preserve_consumed_sources_and_ready_bindings() {
    let context = ExecutionContext::cpu().unwrap();
    let mut original = LinearMap::declare(plane(), plane()).unwrap();
    original
        .with_initializer(staged_math::initialization::identity_matrix())
        .unwrap();
    let line = CoordinateSpace::declare(Axis::with_labels(["s"]).unwrap());
    let mut incompatible = LinearMap::declare(line.clone(), line).unwrap();
    incompatible.with_initializer(real!([[1]])).unwrap();
    let failure = original
        .composition(&incompatible)
        .write_result_to(NewObject)
        .unwrap_err();
    assert_eq!(failure.error().kind(), ErrorKind::Indices);
    let original = failure.into_source();
    let mut original = original.prepare(&context).unwrap().instantiate().unwrap();
    let mut scale = LinearMap::declare(plane(), plane()).unwrap();
    scale.with_initializer(real!([[2, 0], [0, 2]])).unwrap();
    let scale = scale.prepare(&context).unwrap().instantiate().unwrap();
    (&mut original)
        .composition(&scale)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(
        original
            .coefficients()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [2., 0., 0., 2.]
    );
    let geometry = metric(real!([[4, 0], [0, 1]]))
        .prepare(&context)
        .unwrap()
        .instantiate()
        .unwrap();
    let mut vector = Vector::declare(plane().coordinate_axis().clone()).unwrap();
    vector.with_initializer(real!([2, 0])).unwrap();
    let vector = vector.prepare(&context).unwrap().instantiate().unwrap();
    let mut result = Scalar::declare().unwrap();
    result.with_initializer(real!(7)).unwrap();
    let mut result = result.prepare(&context).unwrap().instantiate().unwrap();
    (&geometry)
        .norm(&vector)
        .write_result_to(&mut result)
        .unwrap();
    assert_eq!(result.observe().unwrap().native_value::<f32>().unwrap(), 4.);
}
#[cfg(not(feature = "cuda"))]
#[test]
fn f64_geometry_uses_the_same_grammar_in_cpu_and_mixed_cpu_fallback() {
    for context in [
        ExecutionContext::cpu().unwrap(),
        ExecutionContext::mixed().unwrap(),
    ] {
        let mut geometry = MetricTensor::declare(plane())
            .unwrap()
            .with_representation::<f64>()
            .unwrap();
        geometry.with_initializer(real!([[4, 0], [0, 1]])).unwrap();
        let squared = (&geometry)
            .squared_norm(real!([1, 2]))
            .write_result_to(NewObject)
            .unwrap();
        let squared = squared.prepare(&context).unwrap().instantiate().unwrap();
        assert_eq!(squared.representation_name(), "f64");
        assert_eq!(
            squared
                .observe()
                .unwrap()
                .native_value::<f64>()
                .unwrap()
                .to_bits(),
            8_f64.to_bits()
        );
        assert_eq!(context.report().gpu_launches, 0);
    }
}

#[test]
fn independent_metric_copies_preserve_geometry_and_choose_no_new_precision() {
    let context = ExecutionContext::cpu().unwrap();
    let original = metric(real!([[4, 0], [0, 1]]));
    let copied = (&original)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(copied.coordinate_space(), original.coordinate_space());
    let original = original.prepare(&context).unwrap().instantiate().unwrap();
    let copied = (&original)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        copied.coefficients().representation_name(),
        original.coefficients().representation_name()
    );
    assert_eq!(
        copied
            .coefficients()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [4., 0., 0., 1.]
    );
    let mut vector = Vector::declare(plane().coordinate_axis().clone()).unwrap();
    vector.with_initializer(real!([1, 2])).unwrap();
    let vector = vector.prepare(&context).unwrap().instantiate().unwrap();
    let norm = (&copied).norm(&vector).write_result_to(NewObject).unwrap();
    assert_eq!(
        norm.observe().unwrap().native_value::<f32>().unwrap(),
        8_f32.sqrt()
    );
}
