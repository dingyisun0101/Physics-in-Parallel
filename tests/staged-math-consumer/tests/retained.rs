#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, ThisObject,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization, real,
    scalar::IntegerBounds,
    tensor::{Axis, Selection, Tensor},
};

/// Later ordered reads see earlier writes; simultaneous reads see the starting state.
#[test]
fn update_order_is_explicit_and_initialization_is_independent() {
    let context = ExecutionContext::cpu().unwrap();
    for simultaneous in [false, true] {
        let mut first = staged_math::scalar::Scalar::declare().unwrap();
        first.with_initializer(real!(1.0)).unwrap();
        let mut second = staged_math::scalar::Scalar::declare().unwrap();
        second.with_initializer(real!(10.0)).unwrap();
        let mut increment = staged_math::scalar::Scalar::declare().unwrap();
        increment.with_initializer(real!(1.0)).unwrap();
        let first_update = (&mut first)
            .scalar_addition(&increment)
            .write_result_to(ThisObject)
            .unwrap();
        let second_update = (&first)
            .scalar_addition(&increment)
            .write_result_to(&mut second)
            .unwrap();
        let transition = if simultaneous {
            UpdatePlan::simultaneous(())
        } else {
            UpdatePlan::ordered(())
        }
        .include(first_update)
        .include(second_update);
        let prepared = ObjectCollection::new()
            .include(&first)
            .include(&second)
            .with_transition(transition)
            .prepare(&context)
            .unwrap();
        assert_eq!(prepared.representation_of(&first).unwrap(), "f32");
        let mut state = prepared.instantiate().unwrap();
        let independent = prepared.instantiate().unwrap();
        assert_eq!(
            state
                .observe(&first)
                .unwrap()
                .native_value::<f32>()
                .unwrap(),
            1.
        );
        assert_eq!(state.completed_steps(), 0);
        state.execute().unwrap();
        assert_eq!(
            state
                .observe(&first)
                .unwrap()
                .native_value::<f32>()
                .unwrap(),
            2.
        );
        assert_eq!(
            state
                .observe(&second)
                .unwrap()
                .native_value::<f32>()
                .unwrap(),
            if simultaneous { 2. } else { 3. }
        );
        state.execute().unwrap();
        assert_eq!(
            state
                .observe(&first)
                .unwrap()
                .native_value::<f32>()
                .unwrap(),
            3.
        );
        assert_eq!(
            state
                .observe(&second)
                .unwrap()
                .native_value::<f32>()
                .unwrap(),
            if simultaneous { 3. } else { 4. }
        );
        assert_eq!(state.completed_steps(), 2);
        assert_eq!(
            independent
                .observe(&first)
                .unwrap()
                .native_value::<f32>()
                .unwrap(),
            1.
        );
        assert!(state.observe(&increment).is_err());
        drop((state, independent, prepared));
        assert_eq!(context.resident_bytes(), 0);
    }
}

/// Regular aliases share current values and preserve labels across retained steps.
#[test]
fn view_updates_reach_only_included_regions_and_overlap_is_checked_before_filling() {
    let context = ExecutionContext::cpu().unwrap();
    let mut values = Tensor::declare([
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap(),
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    values.with_initializer(vec![1_f32, 2., 3., 4.]).unwrap();
    let column = values
        .view(Selection::new().fix_index("component", "y").unwrap())
        .unwrap();
    let mut increment = Tensor::declare(column.axes().to_vec()).unwrap();
    increment.with_initializer(initialization::ones()).unwrap();
    let mut selected = values
        .view_mut(Selection::new().fix_index("component", "y").unwrap())
        .unwrap();
    let update = (&mut selected)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    drop(selected);
    let prepared = ObjectCollection::new()
        .include(&values)
        .include(&column)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
    state.execute().unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&values)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[1., 4., 3., 6.]
    );
    assert_eq!(
        state
            .observe(&column)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[4., 6.]
    );
    let mut increment = Tensor::declare(values.axes().to_vec()).unwrap();
    increment.with_initializer(initialization::ones()).unwrap();
    let first = (&mut values)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    let second = (&mut values)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    let overlap = ObjectCollection::new()
        .include(&values)
        .with_transition(UpdatePlan::simultaneous((first, second)));
    assert_eq!(
        overlap.prepare(&context).err().unwrap().kind(),
        ErrorKind::Aliasing
    );
    let outside = (&mut values)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(
        ObjectCollection::new()
            .include(&column)
            .with_transition(UpdatePlan::ordered((outside,)))
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Aliasing
    );
}

/// Future type conflicts fail at preparation, without decoding deferred numerical input.
#[test]
fn future_updates_participate_in_one_binding_and_failure_poisons_only_that_launch() {
    let context = ExecutionContext::cpu().unwrap();
    let mut value = staged_math::scalar::Scalar::declare().unwrap();
    value.with_initializer(real!(1.0)).unwrap();
    let mut value = value.with_representation::<f32>().unwrap();
    let mut increment = staged_math::scalar::Scalar::declare().unwrap();
    increment.with_initializer(real!(1.0)).unwrap();
    let increment = increment.with_representation::<f64>().unwrap();
    let update = (&mut value)
        .scalar_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(
        ObjectCollection::new()
            .include(&value)
            .with_transition(UpdatePlan::ordered((update,)))
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    let mut value = Tensor::declare([Axis::with_length(1)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<u8>()
    .unwrap();
    value.with_initializer(vec![0_u8]).unwrap();
    let mut value = value
        .with_integer_bounds(IntegerBounds::inclusive(0..=2).unwrap())
        .unwrap();
    let mut increment = Tensor::declare(value.axes().to_vec())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    increment.with_initializer(vec![1_u8]).unwrap();
    let update = (&mut value)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&value)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
    state.execute().unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&value)
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[2]
    );
    assert_eq!(state.execute().unwrap_err().kind(), ErrorKind::Domain);
    assert!(state.is_failed());
    assert_eq!(state.completed_steps(), 2);
    assert!(state.observe(&value).is_err());
    assert!(state.execute().is_err());
    assert_eq!(
        prepared
            .instantiate()
            .unwrap()
            .observe(&value)
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[0]
    );
}

/// Future erroneous expressions are not evaluated when only initial state is requested.
#[test]
fn future_arithmetic_is_deferred_until_execute_and_simultaneous_values_are_frozen() {
    let context = ExecutionContext::cpu().unwrap();
    let mut value = staged_math::scalar::Scalar::declare().unwrap();
    value.with_initializer(real!(1.0)).unwrap();
    let mut zero = staged_math::scalar::Scalar::declare().unwrap();
    zero.with_initializer(real!(0.0)).unwrap();
    let update = (&mut value)
        .scalar_division(&zero)
        .write_result_to(ThisObject)
        .unwrap();
    let mut state = ObjectCollection::new()
        .include(&value)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        state
            .observe(&value)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        1.
    );
    assert_eq!(state.execute().unwrap_err().kind(), ErrorKind::Domain);
    let mut first = staged_math::scalar::Scalar::declare().unwrap();
    first.with_initializer(real!(2.0)).unwrap();
    let mut second = staged_math::scalar::Scalar::declare().unwrap();
    second.with_initializer(real!(5.0)).unwrap();
    let first_update = (&second)
        .scalar_addition(&zero)
        .write_result_to(&mut first)
        .unwrap();
    let second_update = (&first)
        .scalar_addition(&zero)
        .write_result_to(&mut second)
        .unwrap();
    let mut swap = ObjectCollection::new()
        .include(&first)
        .include(&second)
        .with_transition(UpdatePlan::simultaneous((first_update, second_update)))
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    swap.execute().unwrap();
    assert_eq!(
        swap.observe(&first).unwrap().native_value::<f32>().unwrap(),
        5.
    );
    assert_eq!(
        swap.observe(&second)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        2.
    );
}

/// A narrow permanent alias constrains exactly its own coordinates, not neighboring values.
#[test]
fn retained_alias_bounds_are_enforced_only_at_their_actual_coordinates() {
    let context = ExecutionContext::cpu().unwrap();
    let mut values = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<u8>()
    .unwrap();
    values.with_initializer(vec![0_u8, 0]).unwrap();
    let mut values = values
        .with_integer_bounds(IntegerBounds::inclusive(0..=10).unwrap())
        .unwrap();
    let narrow = values
        .view(Selection::new().select_range("site", 1..=1).unwrap())
        .unwrap()
        .with_integer_bounds(IntegerBounds::inclusive(0..=1).unwrap())
        .unwrap();
    for (increment, succeeds) in [(vec![0_u8, 5], true), (vec![2_u8, 0], false)] {
        let mut increments = Tensor::declare(values.axes().to_vec())
            .unwrap()
            .with_representation::<u8>()
            .unwrap();
        increments.with_initializer(increment).unwrap();
        let update = (&mut values)
            .tensor_addition(&increments)
            .write_result_to(ThisObject)
            .unwrap();
        let mut state = ObjectCollection::new()
            .include(&values)
            .include(&narrow)
            .with_transition(UpdatePlan::ordered((update,)))
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        if succeeds {
            state.execute().unwrap();
            assert_eq!(
                state
                    .observe(&values)
                    .unwrap()
                    .native_values::<u8>()
                    .unwrap(),
                &[0, 5]
            );
            assert_eq!(
                state
                    .observe(&narrow)
                    .unwrap()
                    .native_values::<u8>()
                    .unwrap(),
                &[0]
            );
        } else {
            assert_eq!(state.execute().unwrap_err().kind(), ErrorKind::Domain);
        }
    }
}

/// Permutations preserve original-owner regions for exclusion and current-value reads.
#[test]
fn disjoint_simultaneous_regions_and_permuted_aliases_keep_one_owner() {
    let context = ExecutionContext::cpu().unwrap();
    let mut values = Tensor::declare([
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    values.with_initializer(vec![1_f32, 2., 3., 4.]).unwrap();
    let permuted = values.permuted_view(["component", "row"]).unwrap();
    let mut updates = UpdatePlan::simultaneous(());
    for name in ["x", "y"] {
        let region = values
            .view(Selection::new().fix_index("component", name).unwrap())
            .unwrap();
        let mut increments = Tensor::declare(region.axes().to_vec()).unwrap();
        increments.with_initializer(initialization::ones()).unwrap();
        let mut view = values
            .view_mut(Selection::new().fix_index("component", name).unwrap())
            .unwrap();
        updates = updates.include(
            (&mut view)
                .tensor_addition(&increments)
                .write_result_to(ThisObject)
                .unwrap(),
        );
    }
    let mut state = ObjectCollection::new()
        .include(&values)
        .include(&permuted)
        .with_transition(updates)
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&values)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[2., 3., 4., 5.]
    );
    assert_eq!(
        state
            .observe(&permuted)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[2., 4., 3., 5.]
    );
}
