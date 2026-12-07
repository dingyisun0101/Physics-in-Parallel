#![cfg(feature = "cpu")]
use staged_math::{
    MathematicalOperations, ThisObject,
    domain::{Axis, Selection},
    execution::{ExecutionContext, UpdatePlan},
    initialization::constant,
    real,
    tensor::{Matrix, Tensor, Vector},
};

#[test]
fn scalar_update_initialization_and_execution_have_distinct_effects() {
    let context = ExecutionContext::cpu().unwrap();
    let mut amplitude = staged_math::scalar::Scalar::declare().unwrap();
    amplitude.with_initializer(real!(1)).unwrap();
    let update = (&mut amplitude)
        .scalar_addition(&real!(0.5))
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = update.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let mut first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    assert_eq!(first.observe().unwrap().native_value::<f32>().unwrap(), 1.);
    first.execute().unwrap();
    assert_eq!(first.observe().unwrap().native_value::<f32>().unwrap(), 1.5);
    assert_eq!(second.observe().unwrap().native_value::<f32>().unwrap(), 1.);
    assert_eq!(first.completed_steps(), 1);
}

#[test]
fn heterogeneous_tuple_updates_need_no_manual_conversion_or_collection() {
    let context = ExecutionContext::cpu().unwrap();
    let mut amplitude = staged_math::scalar::Scalar::declare().unwrap();
    amplitude.with_initializer(real!(1)).unwrap();
    let scalar_update = (&mut amplitude)
        .scalar_addition(&real!(2))
        .write_result_to(ThisObject)
        .unwrap();
    let mut vector = Vector::declare(Axis::with_length(2).unwrap()).unwrap();
    vector.with_initializer(constant(real!(3))).unwrap();
    let vector_update = (&mut vector)
        .scalar_multiplication(&real!(2))
        .write_result_to(ThisObject)
        .unwrap();
    let mut matrix =
        Matrix::declare(Axis::with_length(1).unwrap(), Axis::with_length(2).unwrap()).unwrap();
    matrix.with_initializer(constant(real!(5))).unwrap();
    let matrix_update = (&mut matrix)
        .negation()
        .write_result_to(ThisObject)
        .unwrap();
    let mut run = UpdatePlan::ordered((scalar_update, vector_update, matrix_update))
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe(&amplitude)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        3.
    );
    assert_eq!(
        run.observe(&vector)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[6.; 2]
    );
    assert_eq!(
        run.observe(&matrix)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[-5.; 2]
    );
}

#[test]
fn ordered_and_simultaneous_groups_keep_their_read_semantics() {
    let context = ExecutionContext::cpu().unwrap();
    for simultaneous in [false, true] {
        let mut left = staged_math::scalar::Scalar::declare().unwrap();
        left.with_initializer(real!(1)).unwrap();
        let mut right = staged_math::scalar::Scalar::declare().unwrap();
        right.with_initializer(real!(2)).unwrap();
        let assign_left = (&right).assignment().write_result_to(&mut left).unwrap();
        let assign_right = (&left).assignment().write_result_to(&mut right).unwrap();
        let plan = if simultaneous {
            UpdatePlan::simultaneous((assign_left, assign_right))
        } else {
            UpdatePlan::ordered((assign_left, assign_right))
        };
        let mut run = plan
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        run.execute().unwrap();
        assert_eq!(
            run.observe(&left).unwrap().native_value::<f32>().unwrap(),
            2.
        );
        assert_eq!(
            run.observe(&right).unwrap().native_value::<f32>().unwrap(),
            if simultaneous { 1. } else { 2. }
        );
    }
}

#[test]
fn selected_updates_capture_the_whole_owner_and_default_to_the_selected_observation() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(4).unwrap()])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    source.with_initializer(vec![1_f32, 2., 3., 4.]).unwrap();
    let mut selected = source
        .view(Selection::new().select_range(1, 2..=3).unwrap())
        .unwrap();
    let update = (&mut selected)
        .scalar_addition(&real!(10))
        .write_result_to(ThisObject)
        .unwrap();
    let mut run = update
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe().unwrap().native_values::<f32>().unwrap(),
        &[12., 13.]
    );
    assert_eq!(
        run.observe_object(&source)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[1., 12., 13., 4.]
    );
}

#[test]
fn permutation_aliases_capture_the_owner_without_copying_or_losing_the_mapping() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source =
        Tensor::declare([Axis::with_length(2).unwrap(), Axis::with_length(3).unwrap()])
            .unwrap()
            .with_representation::<f32>()
            .unwrap();
    source
        .with_initializer(vec![1_f32, 2., 3., 4., 5., 6.])
        .unwrap();
    let mut transposed = source.permuted_view([2, 1]).unwrap();
    let mut additions = Tensor::declare(transposed.axes().to_vec())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    additions
        .with_initializer(vec![10_f32, 20., 30., 40., 50., 60.])
        .unwrap();
    let update = (&mut transposed)
        .tensor_addition(&additions)
        .write_result_to(ThisObject)
        .unwrap();
    let mut run = update
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe_object(&source)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[11., 32., 53., 24., 45., 66.]
    );
}

#[test]
fn read_only_outputs_are_retained_explicitly_and_overlapping_writes_are_rejected() {
    let context = ExecutionContext::cpu().unwrap();
    let mut amplitude = staged_math::scalar::Scalar::declare().unwrap();
    amplitude.with_initializer(real!(1)).unwrap();
    let mut increment = staged_math::scalar::Scalar::declare().unwrap();
    increment.with_initializer(real!(0.5)).unwrap();
    let update = (&mut amplitude)
        .scalar_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    let run = UpdatePlan::ordered((update.clone(),))
        .retain(&increment)
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        run.observe(&increment)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        0.5
    );
    let error = UpdatePlan::simultaneous((update.clone(), update))
        .prepare(&context)
        .err()
        .unwrap();
    assert!(error.to_string().contains("overlap"));
    assert!(
        UpdatePlan::ordered(())
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
}

#[test]
fn single_update_failure_uses_the_common_poisoned_state_contract() {
    let context = ExecutionContext::cpu().unwrap();
    let mut amplitude = staged_math::scalar::Scalar::declare().unwrap();
    amplitude.with_initializer(real!(1)).unwrap();
    let update = (&mut amplitude)
        .scalar_division(&real!(0))
        .write_result_to(ThisObject)
        .unwrap();
    let mut run = update
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(run.execute().is_err());
    assert!(run.is_failed());
    assert_eq!(run.completed_steps(), 0);
    assert!(run.observe().is_err());
    assert!(run.execute().is_err());
}
