//! The declaration contract is independent of attachment time, representation and mathematical role.
#![cfg(feature = "scalar-cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, Result,
    execution::{ExecutionContext, Initializers, ObjectCollection},
    initialization::{self, InitializerRecipe},
    real,
    scalar::Scalar,
};
use std::sync::{
    Arc, Barrier,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn early_and_late_sources_preserve_native_bits_without_casts() {
    let context = ExecutionContext::cpu().unwrap();
    for value in [-0_f32, 0.1_f32, f32::MIN_POSITIVE] {
        let mut early = Scalar::declare().unwrap();
        early.with_initializer(value).unwrap();
        let early = early
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let mut late = Scalar::declare().unwrap();
        late.with_initializer(value).unwrap();
        assert_eq!(
            early
                .observe()
                .unwrap()
                .native_value::<f32>()
                .unwrap()
                .to_bits(),
            value.to_bits()
        );
        assert_eq!(
            late.prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap()
                .observe()
                .unwrap()
                .native_value::<f32>()
                .unwrap()
                .to_bits(),
            value.to_bits()
        );
    }
    for value in [-0_f64, 0.1_f64, f64::MIN_POSITIVE] {
        let mut source = Scalar::declare()
            .unwrap()
            .with_representation::<f64>()
            .unwrap();
        source.with_initializer(value).unwrap();
        assert_eq!(
            source
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap()
                .observe()
                .unwrap()
                .native_value::<f64>()
                .unwrap()
                .to_bits(),
            value.to_bits()
        );
    }
    let mut conflict = Scalar::declare().unwrap();
    conflict.with_initializer(1_f64).unwrap();
    let conflict = conflict.with_representation::<f32>().unwrap();
    assert_eq!(
        conflict.prepare(&context).err().unwrap().kind(),
        ErrorKind::Representation
    );
}

#[test]
fn attaching_after_equation_construction_preserves_alias_identity() {
    let context = ExecutionContext::cpu().unwrap();
    let mut temperature = Scalar::declare().unwrap();
    let alias = temperature.clone();
    let increase = (&alias)
        .scalar_addition(&real!(2))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        increase.prepare(&context).err().unwrap().kind(),
        ErrorKind::Domain
    );
    temperature.with_initializer(real!(273.15)).unwrap();
    let state = increase
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        state
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap()
            .to_bits(),
        (273.15_f32 + 2_f32).to_bits()
    );
    assert_eq!(
        alias
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .representation_name(),
        "f32"
    );
    assert_eq!(
        alias.clone().with_initializer(real!(1)).unwrap_err().kind(),
        ErrorKind::Domain
    );
}

#[test]
fn supplied_recipe_never_fills_numbers_before_materialization_and_runs_are_independent() {
    let context = ExecutionContext::cpu().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&calls);
    let mut source = Scalar::declare()
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    source
        .with_initializer(initialization::generated_native(move |_| {
            observed.fetch_add(1, Ordering::SeqCst);
            Ok(7_i16)
        }))
        .unwrap();
    let prepared = source.prepare(&context).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let mut first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    first.write_native_value(9_i16).unwrap();
    assert_eq!(second.observe().unwrap().native_value::<i16>().unwrap(), 7);
}

#[test]
fn rejected_cycles_do_not_publish_sources_and_mutual_attachment_is_atomic() {
    let context = ExecutionContext::cpu().unwrap();
    let mut first = Scalar::declare().unwrap();
    let own_alias = first.clone();
    assert_eq!(
        first.with_initializer(own_alias).unwrap_err().kind(),
        ErrorKind::Domain
    );
    let mut second = Scalar::declare().unwrap();
    let barrier = Arc::new(Barrier::new(2));
    let first_alias = first.clone();
    let second_alias = second.clone();
    let first_barrier = Arc::clone(&barrier);
    let left = std::thread::spawn(move || {
        let mut target = first_alias;
        first_barrier.wait();
        target.with_initializer(second_alias)
    });
    let first_alias = first.clone();
    let second_alias = second.clone();
    let right = std::thread::spawn(move || {
        let mut target = second_alias;
        barrier.wait();
        target.with_initializer(first_alias)
    });
    let left = left.join().unwrap();
    let right = right.join().unwrap();
    assert_ne!(left.is_ok(), right.is_ok());
    if left.is_ok() {
        second.with_initializer(real!(4)).unwrap();
    } else {
        first.with_initializer(real!(4)).unwrap();
    }
    assert_eq!(
        first
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        4.
    );
    assert_eq!(
        second
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        4.
    );
}

#[test]
fn prepared_snapshot_stays_fixed_and_new_run_sources_cannot_override_attachment() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Scalar::declare().unwrap();
    let prepared = source
        .clone()
        .with_representation::<i16>()
        .unwrap()
        .prepare_from(2_i16, &context)
        .unwrap();
    let bindings = Initializers::new()
        .with_initializer(&source, 9_i16)
        .unwrap();
    source.with_initializer(3_f64).unwrap();
    let source = source.with_representation::<f64>().unwrap();
    assert_eq!(
        prepared
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        2
    );
    assert_eq!(
        source
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        3.
    );
    assert!(source.prepare_from(4_f64, &context).is_err());
    assert!(
        ObjectCollection::new()
            .include(&source)
            .prepare_from(bindings, &context)
            .is_err()
    );
}

#[test]
fn custom_borrowed_recipe_is_consumed_before_its_configuration_expires() {
    struct Decimal<'a>(&'a str);
    impl InitializerRecipe<Scalar> for Decimal<'_> {
        fn define(self, axes: &[staged_math::domain::Axis]) -> Result<Scalar> {
            assert!(axes.is_empty());
            staged_math::initialization::Initializer::from_real_decimal(self.0)?.define(axes)
        }
    }
    let mut source = Scalar::declare().unwrap();
    {
        let text = String::from("1.25");
        source.with_initializer(Decimal(&text)).unwrap();
    }
    let context = ExecutionContext::cpu().unwrap();
    assert_eq!(
        source
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        1.25
    );
    assert!(
        {
            let mut scalar_literal = staged_math::scalar::Scalar::declare().unwrap();
            scalar_literal.with_initializer(real!(1)).unwrap();
            scalar_literal
        }
        .with_initializer(real!(2))
        .is_err()
    );
    assert!(
        Scalar::declare()
            .and_then(|mut declaration| {
                declaration.with_initializer(real!(1))?;
                Ok(declaration)
            })
            .unwrap()
            .with_initializer(real!(2))
            .is_err()
    );
}

#[cfg(feature = "cpu")]
#[test]
fn scalar_vector_matrix_tensor_share_optional_declaration_and_late_attachment() {
    use staged_math::{
        domain::Axis,
        tensor::{Matrix, Tensor, Vector},
    };
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2).unwrap();
    let mut vector = Vector::declare(axis.clone())
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    vector.with_initializer(vec![1_i8, -2]).unwrap();
    let mut matrix = Matrix::declare(axis.clone(), axis.clone()).unwrap();
    matrix
        .with_initializer(initialization::identity_matrix())
        .unwrap();
    let mut tensor = Tensor::declare([axis])
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    tensor.with_initializer(vector.clone()).unwrap();
    assert_eq!(
        vector
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<i8>()
            .unwrap(),
        [1, -2]
    );
    assert_eq!(
        tensor
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<i8>()
            .unwrap(),
        [1, -2]
    );
    assert_eq!(
        matrix
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1., 0., 0., 1.]
    );
    assert!(
        Tensor::declare([Axis::with_length(3).unwrap()])
            .and_then(|mut declaration| {
                declaration.with_initializer(vec![1_f32, 2.])?;
                Ok(declaration)
            })
            .is_err()
    );
}

#[cfg(all(feature = "cpu", feature = "structures", feature = "formulations"))]
#[test]
fn field_and_graph_sources_preserve_predeclared_structure_in_joint_batches() {
    use staged_math::{
        domain::Axis,
        formulation::Field,
        structure::{CartesianLattice, NeighborGraph},
    };
    let context = ExecutionContext::cpu().unwrap();
    let nodes = Axis::with_length(3).unwrap();
    let mut graph = NeighborGraph::declare(nodes.clone(), [[1, 2], [2, 3]]).unwrap();
    let lattice = CartesianLattice::periodic([nodes]).unwrap();
    let mut field = Field::declare(lattice.clone(), []).unwrap();
    let collection = ObjectCollection::new().include(&graph).include(&field);
    let sources = Initializers::new()
        .with_initializer(&graph, vec![2_f32, 3.])
        .unwrap()
        .with_initializer(&field, initialization::constant(real!(4)))
        .unwrap();
    let batch = collection
        .prepare_from(sources, &context)
        .unwrap()
        .instantiate()
        .unwrap();
    assert_eq!(
        batch
            .observe(&graph)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [2., 3.]
    );
    assert_eq!(
        batch
            .observe(&field)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [4.; 3]
    );
    graph.with_initializer(initialization::ones()).unwrap();
    field.with_initializer(initialization::zeros()).unwrap();
    assert_eq!(
        graph
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .edge_count(),
        2
    );
    assert_eq!(
        field
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .topology()
            .axes(),
        lattice.axes()
    );
    assert_eq!(
        batch
            .observe(&graph)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [2., 3.]
    );
}

#[cfg(all(feature = "algorithms", feature = "structures"))]
#[test]
fn mathematical_algorithm_roles_accept_declaration_before_their_values_exist() {
    use staged_math::{
        algorithm::{
            Factorization, PivotedLu,
            coordinates::{Basis, LinearMap},
            sampling::WeightedDistribution,
        },
        domain::Axis,
        structure::{CoordinateSpace, SpatialIndex},
        tensor::Vector,
    };
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2).unwrap();
    let space = CoordinateSpace::new(axis.clone().with_name("component").unwrap());
    let mut map = LinearMap::declare(space.clone(), space.clone()).unwrap();
    let mut basis = Basis::declare(space.clone(), space).unwrap();
    let mut factors = Factorization::<PivotedLu>::declare(axis.clone(), axis.clone()).unwrap();
    map.with_initializer(initialization::identity_matrix())
        .unwrap();
    basis
        .with_initializer(initialization::identity_matrix())
        .unwrap();
    factors
        .with_initializer(initialization::identity_matrix())
        .unwrap();
    assert_eq!(
        map.prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .coefficients()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1., 0., 0., 1.]
    );
    assert!(
        basis
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_ok()
    );
    assert_eq!(
        factors
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .representation_name(),
        "f32"
    );
    let mut distribution = WeightedDistribution::declare(axis.clone())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    distribution.with_initializer(vec![1_u8, 2]).unwrap();
    assert_eq!(
        distribution
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .total_weight,
        3
    );
    let mut minimum = Vector::declare(axis.clone())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    minimum.with_initializer(vec![0_f32, 0.]).unwrap();
    let mut maximum = Vector::declare(axis.clone())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    maximum.with_initializer(vec![2_f32, 2.]).unwrap();
    let mut index = SpatialIndex::declare(axis.clone(), axis, &minimum, &maximum, &real!(1))
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    index
        .with_initializer(vec![0.25_f32, 0.5, 1.25, 1.5])
        .unwrap();
    assert_eq!(
        index
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe_positions()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [0.25, 0.5, 1.25, 1.5]
    );
}

#[cfg(all(feature = "serde", feature = "structures"))]
#[test]
fn canonical_graph_batches_check_topology_and_restore_an_independent_run() {
    use staged_math::{
        ThisObject,
        domain::Axis,
        execution::{ModelInputSchema, UpdatePlan},
        structure::NeighborGraph,
    };
    let context = ExecutionContext::cpu().unwrap();
    let graph = NeighborGraph::declare(Axis::with_length(3).unwrap(), [[1, 2], [2, 3]])
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    let mut clock = staged_math::scalar::Scalar::declare().unwrap();
    clock.with_initializer(real!(0)).unwrap();
    let update = (&mut clock)
        .scalar_addition(&real!(1))
        .write_result_to(ThisObject)
        .unwrap();
    let model = ObjectCollection::new()
        .include(&graph)
        .include(&clock)
        .with_transition(UpdatePlan::ordered((update,)));
    let schema = ModelInputSchema::new("graph-inputs:v1")
        .unwrap()
        .with_input("weights", &graph)
        .unwrap();
    let inputs = Initializers::new()
        .with_initializer(&graph, vec![2_i16, 3])
        .unwrap();
    let first = model
        .prepare_from(inputs, &context)
        .unwrap()
        .instantiate()
        .unwrap();
    let saved = schema.capture_from(&first).unwrap();
    let second = model
        .prepare_from(schema.initializers_from(&saved).unwrap(), &context)
        .unwrap()
        .instantiate()
        .unwrap();
    assert_eq!(
        second
            .observe(&graph)
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        [2, 3]
    );
    let renamed_graph = NeighborGraph::declare(
        Axis::with_length(3).unwrap().with_name("vertex").unwrap(),
        [[1, 2], [2, 3]],
    )
    .unwrap();
    let compatible = ModelInputSchema::new("graph-inputs:v1")
        .unwrap()
        .with_input("weights", &renamed_graph)
        .unwrap();
    assert!(compatible.initializers_from(&saved).is_ok());
    let different_graph =
        NeighborGraph::declare(Axis::with_length(3).unwrap(), [[1, 3], [2, 3]]).unwrap();
    let incompatible = ModelInputSchema::new("graph-inputs:v1")
        .unwrap()
        .with_input("weights", &different_graph)
        .unwrap();
    assert!(incompatible.initializers_from(&saved).is_err());
}

#[cfg(all(feature = "serde", feature = "cpu"))]
#[test]
fn canonical_file_initializers_keep_declaration_names_and_native_bits() {
    use staged_math::{domain::Axis, serialization, tensor::Vector};
    use std::io::Cursor;
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Vector::declare(Axis::with_length(2).unwrap().with_name("saved").unwrap())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    source.with_initializer(vec![-0_f32, 1.25]).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bytes = Vec::new();
    source
        .prepare_serialization_to(serialization::writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    let saved =
        Vector::prepare_deserialization_from(serialization::reader(Cursor::new(bytes))).unwrap();
    let mut destination =
        Vector::declare(Axis::with_length(2).unwrap().with_name("declared").unwrap()).unwrap();
    destination.with_initializer(saved).unwrap();
    let restored = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(restored.component_axis().name(), Some("declared"));
    let observed = restored.observe().unwrap();
    let values = observed.native_values::<f32>().unwrap();
    assert_eq!(values[0].to_bits(), (-0_f32).to_bits());
    assert_eq!(values[1].to_bits(), 1.25_f32.to_bits());
}
