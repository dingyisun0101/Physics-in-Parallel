#![cfg(feature = "cpu")]
use staged_math::{
    NewObject, ThisObject, WriteResultTo,
    domain::Integer,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization, input,
    scalar::IntegerBounds,
    tensor::{Axis, Matrix, Tensor},
};

#[test]
fn unbound_integer_width_accounts_for_squared_and_absolute_value_ranges() {
    let context = ExecutionContext::cpu().unwrap();
    let value = staged_math::integer!(20)
        .with_integer_bounds(IntegerBounds::inclusive(0..=20).unwrap())
        .unwrap();
    let squared = (&value)
        .write_result_to(NewObject)
        .squared_magnitude()
        .unwrap();
    let state = squared.initialize(&context).unwrap();
    assert_eq!(state.representation_name(), "u16");
    assert_eq!(state.observe().unwrap().native_value::<u16>().unwrap(), 400);
    let minimum = staged_math::integer!(-128)
        .with_integer_bounds(IntegerBounds::inclusive(-128..=127).unwrap())
        .unwrap();
    let absolute = minimum
        .write_result_to(NewObject)
        .absolute_value()
        .unwrap()
        .initialize(&context)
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
    let definition = Matrix::from_initializer(
        Axis::with_length(1)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
        input::native_values(vec![-3_f64, 4.]),
    )
    .unwrap();
    let mut state = definition.initialize(&context).unwrap();
    (&mut state)
        .write_result_to(ThisObject)
        .squared_magnitude()
        .unwrap();
    assert_eq!(
        state.observe().unwrap().native_values::<f64>().unwrap(),
        &[9., 16.]
    );
    let mut destination = Tensor::<Integer>::from_initializer(
        [Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap()],
        initialization::zeros(),
    )
    .unwrap()
    .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
    .unwrap();
    let source = Tensor::from_initializer(
        destination.axes().to_vec(),
        input::native_values(vec![3_i16, 4]),
    )
    .unwrap();
    let update = (&source)
        .write_result_to(&mut destination)
        .squared_magnitude()
        .unwrap();
    let mut state = ObjectCollection::new()
        .include(&source)
        .include(&destination)
        .with_transition(UpdatePlan::ordered((update,)))
        .initialize(&context)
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
