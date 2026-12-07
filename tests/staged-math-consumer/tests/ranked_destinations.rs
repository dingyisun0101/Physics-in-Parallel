#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    scalar::{ComplexValue, Scalar},
    tensor::{Axis, Matrix, Vector},
};

#[test]
fn matrix_and_reduction_destinations_are_uniform_across_field_precisions() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($native:ty,$value:expr) => {{
            let value = $value;
            let mut definition = Matrix::declare(
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("row"))
                    .unwrap(),
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("column"))
                    .unwrap(),
            )
            .unwrap()
            .with_representation::<$native>()
            .unwrap();
            definition
                .with_initializer(vec![value(1), value(2), value(3), value(4)])
                .unwrap();
            let mut matrix = definition
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut destination = Matrix::declare(
                definition.row_axis().clone(),
                definition.column_axis().clone(),
            )
            .unwrap()
            .with_representation::<$native>()
            .unwrap();
            destination.with_initializer(vec![value(0); 4]).unwrap();
            let mut destination = destination
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            (&matrix)
                .hermitian_transpose()
                .write_result_to(&mut destination)
                .unwrap();
            assert_eq!(
                destination
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[value(1), value(3), value(2), value(4)]
            );
            (&mut matrix)
                .transpose()
                .write_result_to(ThisObject)
                .unwrap();
            assert_eq!(matrix.row_axis().name(), Some("row"));
            assert_eq!(
                matrix
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[value(1), value(3), value(2), value(4)]
            );
            let matrix = matrix.transpose().write_result_to(NewObject).unwrap();
            let mut right = Vector::declare(
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("component"))
                    .unwrap(),
            )
            .unwrap()
            .with_representation::<$native>()
            .unwrap();
            right.with_initializer(vec![value(1), value(2)]).unwrap();
            let right = right
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut result = Vector::declare(matrix.row_axis().clone())
                .unwrap()
                .with_representation::<$native>()
                .unwrap();
            result.with_initializer(vec![value(0); 2]).unwrap();
            let mut result = result
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            (&matrix)
                .matrix_vector_multiplication(&right)
                .write_result_to(&mut result)
                .unwrap();
            assert_eq!(
                result
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[value(5), value(11)]
            );
            let mut scalar = Scalar::declare()
                .unwrap()
                .with_representation::<$native>()
                .unwrap();
            scalar.with_initializer(value(0)).unwrap();
            let mut scalar = scalar
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            (&matrix).trace().write_result_to(&mut scalar).unwrap();
            assert_eq!(
                scalar.observe().unwrap().native_value::<$native>().unwrap(),
                value(5)
            );
            matrix
                .as_tensor()
                .summation()
                .write_result_to(&mut scalar)
                .unwrap();
            assert_eq!(
                scalar.observe().unwrap().native_value::<$native>().unwrap(),
                value(10)
            );
            let sum = matrix
                .into_tensor()
                .summation()
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(
                sum.observe().unwrap().native_value::<$native>().unwrap(),
                value(10)
            );
        }};
    }
    check!(f32, |value: i32| value as f32);
    check!(f64, |value: i32| value as f64);
    check!(ComplexValue<f32>, |value: i32| ComplexValue::new(
        value as f32,
        0.0
    ));
    check!(ComplexValue<f64>, |value: i32| ComplexValue::new(
        value as f64,
        0.0
    ));
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn vector_destinations_preserve_cross_and_inner_product_meanings() {
    let context = ExecutionContext::cpu().unwrap();
    let axes = Axis::with_labels(["x", "y", "z"])
        .and_then(|declared_axis| declared_axis.with_name("component"))
        .unwrap();
    let mut first = Vector::declare(axes.clone())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    first.with_initializer(vec![1_i16, 0, 0]).unwrap();
    let mut first = first
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut second = Vector::declare(axes)
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    second.with_initializer(vec![0_i16, 1, 0]).unwrap();
    let second = second
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&mut first)
        .cross_product(&second)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(
        first.observe().unwrap().native_values::<i16>().unwrap(),
        &[0, 0, 1]
    );
    let mut scalar = Scalar::declare()
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    scalar.with_initializer(7_i16).unwrap();
    let mut scalar = scalar
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let wedge_axes = Axis::with_labels(["x", "y", "z"])
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let mut wedge = Matrix::declare(wedge_axes.clone(), wedge_axes.with_name("column").unwrap())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    wedge.with_initializer(vec![0_i16; 9]).unwrap();
    let mut wedge = wedge
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&first)
        .exterior_product(&second)
        .write_result_to(&mut wedge)
        .unwrap();
    assert_eq!(
        wedge.observe().unwrap().native_values::<i16>().unwrap(),
        &[0, 0, 0, 0, 0, -1, 0, 1, 0]
    );
    (&first)
        .hermitian_inner_product(&first)
        .write_result_to(&mut scalar)
        .unwrap();
    assert_eq!(scalar.observe().unwrap().native_value::<i16>().unwrap(), 1);
    let product = first
        .bilinear_inner_product(&second)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(product.observe().unwrap().native_value::<i16>().unwrap(), 0);
}

#[test]
fn deferred_ranked_destinations_execute_through_the_retained_update_contract() {
    let context = ExecutionContext::cpu().unwrap();
    let mut matrix = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    matrix.with_initializer(vec![1_f64, 2., 3., 4.]).unwrap();
    let mut right = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    right.with_initializer(vec![1_f64, 2.]).unwrap();
    let mut result = Vector::declare(matrix.row_axis().clone())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    result.with_initializer(vec![0_f64; 2]).unwrap();
    let mut trace = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    trace.with_initializer(0_f64).unwrap();
    let transpose = (&mut matrix)
        .transpose()
        .write_result_to(ThisObject)
        .unwrap();
    let multiply = (&matrix)
        .matrix_vector_multiplication(&right)
        .write_result_to(&mut result)
        .unwrap();
    let observe_trace = (&matrix).trace().write_result_to(&mut trace).unwrap();
    let prepared = ObjectCollection::new()
        .include(&matrix)
        .include(&right)
        .include(&result)
        .include(&trace)
        .with_transition(UpdatePlan::ordered((transpose, multiply, observe_trace)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&result)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[7., 10.]
    );
    assert_eq!(
        state
            .observe(&trace)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        5.
    );
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&result)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[5., 11.]
    );
}

#[test]
fn rank_and_shape_failures_preserve_in_place_supplied_and_consumed_owners() {
    let context = ExecutionContext::cpu().unwrap();
    let mut matrix = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    matrix
        .with_initializer(vec![1_f32, 2., 3., 4., 5., 6.])
        .unwrap();
    let mut matrix = matrix
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&mut matrix)
            .transpose()
            .write_result_to(ThisObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    assert_eq!(
        matrix.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 2., 3., 4., 5., 6.]
    );
    let mut wrong = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    wrong.with_initializer(vec![1_f32, 2.]).unwrap();
    let wrong = wrong
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let failure = matrix
        .matrix_vector_multiplication(&wrong)
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Indices);
    let recovered = failure.into_source();
    assert_eq!(
        recovered.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 2., 3., 4., 5., 6.]
    );
    let mut destination = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    destination.with_initializer(8_f32).unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&recovered)
            .trace()
            .write_result_to(&mut destination)
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        8.
    );
}
