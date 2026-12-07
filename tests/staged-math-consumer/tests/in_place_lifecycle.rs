//! Public lifecycle effects preserve identity, precision and one numerical owner per live run.
#![cfg(feature = "cpu")]
use staged_math::{
    MathematicalOperations, NewObject, Result, ThisObject,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization, real,
    scalar::Scalar,
    tensor::{Axis, Matrix, Tensor, Vector},
};

#[test]
fn scalar_materializes_in_place_once_and_missing_source_can_be_repaired() {
    let context = ExecutionContext::cpu().unwrap();
    let mut temperature = Scalar::declare().unwrap();
    let mut alias = temperature.clone();
    assert!(temperature.observe().is_err());
    assert!(temperature.materialize(&context).is_err());
    temperature.with_initializer(real!(-0.0)).unwrap();
    let initialized: Result<()> = temperature.materialize(&context);
    initialized.unwrap();
    assert_eq!(
        temperature
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap()
            .to_bits(),
        (-0_f32).to_bits()
    );
    assert_eq!(
        alias
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap()
            .to_bits(),
        (-0_f32).to_bits()
    );
    assert!(temperature.materialize(&context).is_err());
    assert!(alias.materialize(&context).is_err());
    assert!(alias.with_initializer(real!(1)).is_err());
    assert!(alias.with_representation::<f64>().is_err());
}

#[test]
fn ranked_aliases_and_preexisting_conflicting_requirements_share_one_binding() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2).unwrap();
    let mut tensor = Tensor::declare([axis.clone(), axis]).unwrap();
    tensor.with_initializer(vec![1_f32, 2., 3., 4.]).unwrap();
    let mut matrix = Matrix::from_tensor(&tensor).unwrap();
    let conflicting = tensor.clone().with_representation::<f64>().unwrap();
    let initialized: Result<()> = matrix.materialize(&context);
    initialized.unwrap();
    assert_eq!(
        matrix.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 2., 3., 4.]
    );
    assert_eq!(
        tensor.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 2., 3., 4.]
    );
    assert!(conflicting.observe().is_err());
    assert!(tensor.materialize(&context).is_err());
}

#[test]
fn collection_publication_binds_original_handles_and_rolls_back_every_root_on_error() {
    let context = ExecutionContext::cpu().unwrap();
    let mut first = Scalar::declare().unwrap();
    first.with_initializer(real!(2)).unwrap();
    let mut second = Scalar::declare().unwrap();
    let mut collection = ObjectCollection::new().include(&first).include(&second);
    assert!(collection.materialize(&context).is_err());
    assert!(first.observe().is_err());
    assert!(second.observe().is_err());
    second.with_initializer(real!(5)).unwrap();
    collection.materialize(&context).unwrap();
    assert_eq!(first.observe().unwrap().native_value::<f32>().unwrap(), 2.);
    assert_eq!(second.observe().unwrap().native_value::<f32>().unwrap(), 5.);
    assert_eq!(
        collection
            .observe(&second)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        5.
    );
    assert!(first.materialize(&context).is_err());
    assert!(collection.materialize(&context).is_err());
}

#[test]
fn retained_updates_change_the_existing_run_and_original_alias_observations() {
    let context = ExecutionContext::cpu().unwrap();
    let mut count = Scalar::declare().unwrap();
    let alias = count.clone();
    let increment = (&mut count)
        .scalar_addition(real!(1))
        .write_result_to(ThisObject)
        .unwrap();
    let mut program = UpdatePlan::ordered((increment,));
    assert!(program.execute().is_err());
    count.with_initializer(real!(3)).unwrap();
    program.materialize(&context).unwrap();
    assert_eq!(count.observe().unwrap().native_value::<f32>().unwrap(), 3.);
    program.execute().unwrap();
    assert_eq!(program.completed_steps().unwrap(), 1);
    assert_eq!(alias.observe().unwrap().native_value::<f32>().unwrap(), 4.);
    assert_eq!(
        program
            .observe(&count)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        4.
    );
    assert!(count.materialize(&context).is_err());
    // Another in-place program must not silently replay this live input's initializer.
    let mut another = (&count)
        .scalar_addition(real!(2))
        .write_result_to(NewObject)
        .unwrap();
    assert!(another.materialize(&context).is_err());
    assert_eq!(count.observe().unwrap().native_value::<f32>().unwrap(), 4.);
    // Explicit independent factories retain the immutable declaration/recipe semantics.
    let independent = program
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        independent
            .observe(&count)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        3.
    );
}

#[test]
fn a_single_update_has_the_same_in_place_lifecycle_without_hidden_execution() {
    let context = ExecutionContext::cpu().unwrap();
    let mut value = Scalar::declare().unwrap();
    value.with_initializer(real!(7)).unwrap();
    let mut update = (&mut value)
        .scalar_multiplication(real!(2))
        .write_result_to(ThisObject)
        .unwrap();
    assert!(update.execute().is_err());
    update.materialize(&context).unwrap();
    assert_eq!(update.observe().unwrap().native_value::<f32>().unwrap(), 7.);
    update.execute().unwrap();
    assert_eq!(
        update.observe().unwrap().native_value::<f32>().unwrap(),
        14.
    );
    assert_eq!(value.observe().unwrap().native_value::<f32>().unwrap(), 14.);
}

#[test]
fn independent_prepared_instances_keep_exact_results_within_each_precision() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($representation:ty) => {{
            let mut value = Scalar::declare()
                .unwrap()
                .with_representation::<$representation>()
                .unwrap();
            value.with_initializer(real!(0.1)).unwrap();
            let mut doubled = (&value)
                .scalar_addition(real!(0.1))
                .write_result_to(NewObject)
                .unwrap();
            let expected = doubled
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap()
                .observe()
                .unwrap()
                .native_value::<$representation>()
                .unwrap();
            doubled.materialize(&context).unwrap();
            let actual = doubled
                .observe()
                .unwrap()
                .native_value::<$representation>()
                .unwrap();
            assert_eq!(actual.to_bits(), expected.to_bits());
            let mut independent = doubled
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            independent
                .write_native_value(9 as $representation)
                .unwrap();
            assert_eq!(
                doubled
                    .observe()
                    .unwrap()
                    .native_value::<$representation>()
                    .unwrap()
                    .to_bits(),
                actual.to_bits()
            );
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn concurrent_aliases_cannot_materialize_the_same_owner_twice() {
    let context = ExecutionContext::cpu().unwrap();
    let mut value = Scalar::declare().unwrap();
    value.with_initializer(real!(11)).unwrap();
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let mut other = value.clone();
    let other_context = context.clone();
    let other_barrier = barrier.clone();
    let thread = std::thread::spawn(move || {
        other_barrier.wait();
        other.materialize(&other_context)
    });
    barrier.wait();
    let first = value.materialize(&context);
    let second = thread.join().unwrap();
    assert_ne!(first.is_ok(), second.is_ok());
    assert_eq!(value.observe().unwrap().native_value::<f32>().unwrap(), 11.);
}

#[test]
fn failed_callback_rolls_back_the_batch_and_releases_partial_numerical_storage() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    let context = ExecutionContext::cpu().unwrap();
    let succeed = Arc::new(AtomicBool::new(false));
    let gate = succeed.clone();
    let mut first = Scalar::declare().unwrap();
    first.with_initializer(real!(2)).unwrap();
    let mut second = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    second
        .with_initializer(initialization::generated_native::<f32, _>(move |_| {
            Ok(if gate.load(Ordering::Acquire) {
                5.
            } else {
                f32::NAN
            })
        }))
        .unwrap();
    let mut collection = ObjectCollection::new().include(&first).include(&second);
    assert!(collection.materialize(&context).is_err());
    assert!(first.observe().is_err());
    assert!(second.observe().is_err());
    assert_eq!(context.resident_bytes(), 0);
    succeed.store(true, Ordering::Release);
    collection.materialize(&context).unwrap();
    assert_eq!(first.observe().unwrap().native_value::<f32>().unwrap(), 2.);
    assert_eq!(second.observe().unwrap().native_value::<f32>().unwrap(), 5.);
}

#[cfg(feature = "algorithms")]
#[test]
fn sampled_indices_and_distribution_aliases_observe_one_batch_owner() {
    use staged_math::{
        algorithm::{
            random::{IndexedRng, ResolvedRng, RngMethod},
            sampling::{SamplingCoordinates, WeightedDistribution},
        },
        tensor::Index,
    };
    let context = ExecutionContext::cpu().unwrap();
    let random = IndexedRng::new(ResolvedRng::new(731, RngMethod::IndexedSplitMix64)).unwrap();
    let coordinates = SamplingCoordinates {
        iteration: 0,
        stream: 17,
        item: 0,
        component: 0,
    };
    let mut distribution =
        WeightedDistribution::declare(Axis::with_labels(["west", "east"]).unwrap())
            .unwrap()
            .with_representation::<u16>()
            .unwrap();
    distribution.with_initializer(vec![0_u16, 4]).unwrap();
    let selection = (&distribution)
        .weighted_sampling(&random, coordinates)
        .write_result_to(NewObject)
        .unwrap();
    let mut batch = ObjectCollection::new()
        .include(&distribution)
        .include(&selection);
    batch.materialize(&context).unwrap();
    assert_eq!(selection.observe().unwrap(), Index::from("east"));
    assert_eq!(distribution.observe().unwrap().summary().total_weight, 4);
    assert!(distribution.materialize(&context).is_err());
}

#[cfg(feature = "sparse")]
#[test]
fn dense_and_sparse_vectors_keep_the_same_in_place_contract() {
    for storage in [
        staged_math::tensor::Storage::Dense,
        staged_math::tensor::Storage::Sparse,
    ] {
        let context = ExecutionContext::cpu().unwrap();
        let mut vector = Vector::declare(Axis::with_length(3).unwrap())
            .unwrap()
            .with_storage(storage)
            .unwrap()
            .with_representation::<i16>()
            .unwrap();
        vector.with_initializer(vec![0_i16, -2, 0]).unwrap();
        vector.materialize(&context).unwrap();
        assert_eq!(
            vector.observe().unwrap().native_values::<i16>().unwrap(),
            &[0, -2, 0]
        );
    }
}

#[cfg(all(feature = "structures", feature = "formulations"))]
#[test]
fn fields_and_graphs_materialize_their_existing_mathematical_roles() {
    use staged_math::{
        formulation::Field,
        structure::{CartesianLattice, NeighborGraph},
    };
    let context = ExecutionContext::cpu().unwrap();
    let nodes = Axis::with_length(3).unwrap();
    let mut field =
        Field::declare(CartesianLattice::periodic([nodes.clone()]).unwrap(), []).unwrap();
    field
        .with_initializer(initialization::constant(real!(4)))
        .unwrap();
    field.materialize(&context).unwrap();
    assert_eq!(
        field.observe().unwrap().native_values::<f32>().unwrap(),
        &[4.; 3]
    );
    assert_eq!(
        field
            .values()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[4.; 3]
    );
    let mut graph = NeighborGraph::declare(nodes, [[1, 2], [2, 3]])
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    graph.with_initializer(vec![2_f64, 3.]).unwrap();
    graph.materialize(&context).unwrap();
    assert!(graph.materialize(&context).is_err());
}

#[cfg(all(feature = "algorithms", feature = "structures"))]
#[test]
fn algorithm_objects_initialize_caches_and_report_results_on_the_same_objects() {
    use staged_math::{
        algorithm::{
            Factorization, PivotedLu,
            coordinates::{Basis, LinearMap},
            sampling::WeightedDistribution,
        },
        structure::{CoordinateSpace, SpatialIndex},
    };
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2).unwrap();
    let space = CoordinateSpace::new(axis.clone().with_name("component").unwrap());
    let mut map = LinearMap::declare(space.clone(), space.clone()).unwrap();
    map.with_initializer(initialization::identity_matrix())
        .unwrap();
    map.materialize(&context).unwrap();
    assert_eq!(
        map.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 0., 0., 1.]
    );
    let mut basis = Basis::declare(space.clone(), space).unwrap();
    basis
        .with_initializer(initialization::identity_matrix())
        .unwrap();
    basis.materialize(&context).unwrap();
    assert_eq!(basis.diagnostics().unwrap().numerical_rank, Some(2));
    let mut factors = Factorization::<PivotedLu>::declare(axis.clone(), axis.clone()).unwrap();
    factors
        .with_initializer(initialization::identity_matrix())
        .unwrap();
    factors.materialize(&context).unwrap();
    assert!(factors.diagnostics().is_ok());
    let mut distribution = WeightedDistribution::declare(axis.clone())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    distribution.with_initializer(vec![1_u8, 2]).unwrap();
    distribution.materialize(&context).unwrap();
    assert_eq!(distribution.observe().unwrap().summary().total_weight, 3);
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
    let mut index = SpatialIndex::declare(axis.clone(), axis, &minimum, &maximum, real!(1))
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    index
        .with_initializer(vec![0.25_f32, 0.5, 1.25, 1.5])
        .unwrap();
    index.materialize(&context).unwrap();
    assert_eq!(
        index
            .observe_positions()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[0.25, 0.5, 1.25, 1.5]
    );
}
