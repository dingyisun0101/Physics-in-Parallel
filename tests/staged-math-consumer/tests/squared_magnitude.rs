#![cfg(feature = "cpu")]
use staged_math::{
    MathematicalOperations, NewObject, ThisObject,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization,
    scalar::IntegerBounds,
    tensor::{Axis, Matrix, Tensor},
};

#[test]
fn unbound_integer_width_accounts_for_squared_and_absolute_value_ranges() {
    let context = ExecutionContext::cpu().unwrap();
    let mut value = staged_math::scalar::Scalar::declare().unwrap();
    value.with_initializer(staged_math::integer!(20)).unwrap();
    let value = value
        .with_integer_bounds(IntegerBounds::inclusive(0..=20).unwrap())
        .unwrap();
    let squared = (&value)
        .squared_magnitude()
        .write_result_to(NewObject)
        .unwrap();
    let state = squared
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(state.representation_name(), "u16");
    assert_eq!(state.observe().unwrap().native_value::<u16>().unwrap(), 400);
    let mut minimum = staged_math::scalar::Scalar::declare().unwrap();
    minimum
        .with_initializer(staged_math::integer!(-128))
        .unwrap();
    let minimum = minimum
        .with_integer_bounds(IntegerBounds::inclusive(-128..=127).unwrap())
        .unwrap();
    let absolute = minimum
        .absolute_value()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(absolute.representation_name(), "i16");
    assert_eq!(
        absolute.observe().unwrap().native_value::<i16>().unwrap(),
        128
    );
}

#[test]
fn ranked_and_retained_squared_results_preserve_checked_destination_contracts() {
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Matrix::declare(
        Axis::with_length(1)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    definition.with_initializer(vec![-3_f64, 4.]).unwrap();
    let mut state = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&mut state)
        .squared_magnitude()
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(
        state.observe().unwrap().native_values::<f64>().unwrap(),
        &[9., 16.]
    );
    let mut destination = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap();
    destination
        .with_initializer(initialization::zeros())
        .unwrap();
    let mut destination = destination
        .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
        .unwrap();
    let mut source = Tensor::declare(destination.axes().to_vec())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    source.with_initializer(vec![3_i16, 4]).unwrap();
    let update = (&source)
        .squared_magnitude()
        .write_result_to(&mut destination)
        .unwrap();
    let mut state = ObjectCollection::new()
        .include(&source)
        .include(&destination)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&destination)
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[9, 16]
    );
}
