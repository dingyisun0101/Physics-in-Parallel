#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, NewObject, ThisObject, WriteResultTo,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    input,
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
            .unwrap();
            definition
                .with_initializer(input::native_values(vec![
                    value(1),
                    value(2),
                    value(3),
                    value(4),
                ]))
                .unwrap();
            let mut matrix = definition.materialize(&context).unwrap();
            let mut destination = Matrix::declare(
                definition.row_axis().clone(),
                definition.column_axis().clone(),
            )
            .unwrap();
            destination
                .with_initializer(input::native_values(vec![value(0); 4]))
                .unwrap();
            let mut destination = destination.materialize(&context).unwrap();
            (&matrix)
                .write_result_to(&mut destination)
                .hermitian_transpose()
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
                .write_result_to(ThisObject)
                .transpose()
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
            let matrix = matrix.write_result_to(NewObject).transpose().unwrap();
            let mut right = Vector::declare(
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("component"))
                    .unwrap(),
            )
            .unwrap();
            right
                .with_initializer(input::native_values(vec![value(1), value(2)]))
                .unwrap();
            let right = right.materialize(&context).unwrap();
            let mut result = Vector::declare(matrix.row_axis().clone()).unwrap();
            result
                .with_initializer(input::native_values(vec![value(0); 2]))
                .unwrap();
            let mut result = result.materialize(&context).unwrap();
            (&matrix)
                .write_result_to(&mut result)
                .matrix_vector_multiplication(&right)
                .unwrap();
            assert_eq!(
                result
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[value(5), value(11)]
            );
            let mut scalar = Scalar::declare().unwrap();
            scalar
                .with_initializer(input::native_value(value(0)))
                .unwrap();
            let mut scalar = scalar.materialize(&context).unwrap();
            (&matrix).write_result_to(&mut scalar).trace().unwrap();
            assert_eq!(
                scalar.observe().unwrap().native_value::<$native>().unwrap(),
                value(5)
            );
            matrix
                .as_tensor()
                .write_result_to(&mut scalar)
                .summation()
                .unwrap();
            assert_eq!(
                scalar.observe().unwrap().native_value::<$native>().unwrap(),
                value(10)
            );
            let sum = matrix
                .into_tensor()
                .write_result_to(NewObject)
                .summation()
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
    let mut first = Vector::declare(axes.clone()).unwrap();
    first
        .with_initializer(input::native_values(vec![1_i16, 0, 0]))
        .unwrap();
    let mut first = first.materialize(&context).unwrap();
    let mut second = Vector::declare(axes).unwrap();
    second
        .with_initializer(input::native_values(vec![0_i16, 1, 0]))
        .unwrap();
    let second = second.materialize(&context).unwrap();
    (&mut first)
        .write_result_to(ThisObject)
        .cross_product(&second)
        .unwrap();
    assert_eq!(
        first.observe().unwrap().native_values::<i16>().unwrap(),
        &[0, 0, 1]
    );
    let mut scalar = Scalar::declare().unwrap();
    scalar.with_initializer(input::native_value(7_i16)).unwrap();
    let mut scalar = scalar.materialize(&context).unwrap();
    let wedge_axes = Axis::with_labels(["x", "y", "z"])
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let mut wedge =
        Matrix::declare(wedge_axes.clone(), wedge_axes.with_name("column").unwrap()).unwrap();
    wedge
        .with_initializer(input::native_values(vec![0_i16; 9]))
        .unwrap();
    let mut wedge = wedge.materialize(&context).unwrap();
    (&first)
        .write_result_to(&mut wedge)
        .exterior_product(&second)
        .unwrap();
    assert_eq!(
        wedge.observe().unwrap().native_values::<i16>().unwrap(),
        &[0, 0, 0, 0, 0, -1, 0, 1, 0]
    );
    (&first)
        .write_result_to(&mut scalar)
        .hermitian_inner_product(&first)
        .unwrap();
    assert_eq!(scalar.observe().unwrap().native_value::<i16>().unwrap(), 1);
    let product = first
        .write_result_to(NewObject)
        .bilinear_inner_product(&second)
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
    .unwrap();
    matrix
        .with_initializer(input::native_values(vec![1_f64, 2., 3., 4.]))
        .unwrap();
    let mut right = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap();
    right
        .with_initializer(input::native_values(vec![1_f64, 2.]))
        .unwrap();
    let mut result = Vector::declare(matrix.row_axis().clone()).unwrap();
    result
        .with_initializer(input::native_values(vec![0_f64; 2]))
        .unwrap();
    let mut trace = Scalar::declare().unwrap();
    trace.with_initializer(input::native_value(0_f64)).unwrap();
    let transpose = (&mut matrix)
        .write_result_to(ThisObject)
        .transpose()
        .unwrap();
    let multiply = (&matrix)
        .write_result_to(&mut result)
        .matrix_vector_multiplication(&right)
        .unwrap();
    let observe_trace = (&matrix).write_result_to(&mut trace).trace().unwrap();
    let prepared = ObjectCollection::new()
        .include(&matrix)
        .include(&right)
        .include(&result)
        .include(&trace)
        .with_transition(UpdatePlan::ordered((transpose, multiply, observe_trace)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.materialize().unwrap();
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
    .unwrap();
    matrix
        .with_initializer(input::native_values(vec![1_f32, 2., 3., 4., 5., 6.]))
        .unwrap();
    let mut matrix = matrix.materialize(&context).unwrap();
    assert_eq!(
        (&mut matrix)
            .write_result_to(ThisObject)
            .transpose()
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
    .unwrap();
    wrong
        .with_initializer(input::native_values(vec![1_f32, 2.]))
        .unwrap();
    let wrong = wrong.materialize(&context).unwrap();
    let failure = matrix
        .write_result_to(NewObject)
        .matrix_vector_multiplication(&wrong)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Indices);
    let recovered = failure.into_source();
    assert_eq!(
        recovered.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 2., 3., 4., 5., 6.]
    );
    let mut destination = Scalar::declare().unwrap();
    destination
        .with_initializer(input::native_value(8_f32))
        .unwrap();
    let mut destination = destination.materialize(&context).unwrap();
    assert_eq!(
        (&recovered)
            .write_result_to(&mut destination)
            .trace()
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
