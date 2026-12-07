#![cfg(feature = "algorithms")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    algorithm::{InitializedLinearSystemRightHandSide, LinearSystemRightHandSide},
    execution::ExecutionContext,
    tensor::{Axis, Matrix, MatrixState, Vector},
};

/// Public role bounds suffice for a generic consumer; no backend or private trait is named.
fn define_solve<R: LinearSystemRightHandSide>(
    operator: &Matrix,
    right: &R,
) -> staged_math::Result<R> {
    operator.linear_solve(right).write_result_to(NewObject)
}
fn solve<R: InitializedLinearSystemRightHandSide>(
    operator: &MatrixState,
    right: &R,
) -> staged_math::Result<R> {
    operator.linear_solve(right).write_result_to(NewObject)
}

#[test]
fn vector_systems_preserve_role_indices_and_all_four_field_precisions() {
    use staged_math::scalar::ComplexValue;
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($native:ty,$value:expr,$magnitude:expr,$tolerance:expr) => {{
            let value = $value;
            let magnitude = $magnitude;
            let row = Axis::with_integer_indices(-1..=0)
                .and_then(|declared_axis| declared_axis.with_name("equation"))
                .unwrap();
            let column = row.with_name("unknown").unwrap();
            let mut operator = Matrix::declare(row.clone(), column.clone())
                .unwrap()
                .with_representation::<$native>()
                .unwrap();
            operator
                .with_initializer(vec![value(4.), value(1.), value(1.), value(3.)])
                .unwrap();
            let mut right = Vector::declare(row)
                .unwrap()
                .with_representation::<$native>()
                .unwrap();
            right.with_initializer(vec![value(1.), value(2.)]).unwrap();
            let solution = define_solve(&operator, &right).unwrap();
            assert_eq!(solution.component_axis(), &column);
            let observed = solution
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap()
                .observe()
                .unwrap();
            for (actual, expected) in observed
                .native_values::<$native>()
                .unwrap()
                .iter()
                .zip([value(1. / 11.), value(7. / 11.)])
            {
                assert!(magnitude(*actual - expected) < $tolerance);
            }
            let operator = operator
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let right = right
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let solution = solve(&operator, &right).unwrap();
            for (actual, expected) in solution
                .observe()
                .unwrap()
                .native_values::<$native>()
                .unwrap()
                .iter()
                .zip([value(1. / 11.), value(7. / 11.)])
            {
                assert!(magnitude(*actual - expected) < $tolerance);
            }
            let positive = (&operator)
                .positive_definite_solve(&right)
                .write_result_to(NewObject)
                .unwrap();
            for (actual, expected) in positive
                .observe()
                .unwrap()
                .native_values::<$native>()
                .unwrap()
                .iter()
                .zip([value(1. / 11.), value(7. / 11.)])
            {
                assert!(magnitude(*actual - expected) < $tolerance);
            }
            let factors = (&operator)
                .lu_factorization()
                .write_result_to(NewObject)
                .unwrap();
            let factored = (&factors)
                .linear_solve(&right)
                .write_result_to(NewObject)
                .unwrap();
            for (actual, expected) in factored
                .observe()
                .unwrap()
                .native_values::<$native>()
                .unwrap()
                .iter()
                .zip([value(1. / 11.), value(7. / 11.)])
            {
                assert!(magnitude(*actual - expected) < $tolerance);
            }
            let mut destination = Vector::declare(column)
                .unwrap()
                .with_representation::<$native>()
                .unwrap();
            destination.with_initializer(vec![value(0.); 2]).unwrap();
            let mut destination = destination
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            (&operator)
                .linear_solve(&right)
                .write_result_to(&mut destination)
                .unwrap();
            assert_eq!(
                destination
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                solution
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap()
            );
            let consumed = operator
                .linear_solve(&right)
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(
                consumed
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                solution
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap()
            );
        }};
    }
    // Accuracy criteria are specified by precision before observing solutions.
    check!(
        f32,
        |value: f64| value as f32,
        |value: f32| value.abs() as f64,
        2e-5
    );
    check!(f64, |value: f64| value, |value: f64| value.abs(), 1e-12);
    check!(
        ComplexValue<f32>,
        |value: f64| ComplexValue::new(value as f32, 0.),
        |value: ComplexValue<f32>| value.norm() as f64,
        2e-5
    );
    check!(
        ComplexValue<f64>,
        |value: f64| ComplexValue::new(value, 0.),
        |value: ComplexValue<f64>| value.norm(),
        1e-12
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn vector_triangular_and_least_squares_paths_use_the_same_checked_algorithms() {
    let context = ExecutionContext::cpu().unwrap();
    let row = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("equation"))
        .unwrap();
    let column = row.with_name("unknown").unwrap();
    let mut lower = Matrix::declare(row.clone(), column.clone())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    lower.with_initializer(vec![2_f64, 0., 1., 3.]).unwrap();
    let mut right = Vector::declare(row.clone())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    right.with_initializer(vec![2_f64, 7.]).unwrap();
    let solution = (&lower)
        .lower_triangular_solve(&right)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        solution.observe().unwrap().native_values::<f64>().unwrap(),
        &[1., 2.]
    );
    let mut upper = Matrix::declare(row.clone(), column)
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    upper.with_initializer(vec![2_f64, 1., 0., 3.]).unwrap();
    let upper = upper
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut right = Vector::declare(row)
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    right.with_initializer(vec![4_f64, 6.]).unwrap();
    let right = right
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&upper)
            .upper_triangular_solve(&right)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 2.]
    );
    let row = Axis::with_integer_indices(-1..=1)
        .and_then(|declared_axis| declared_axis.with_name("equation"))
        .unwrap();
    let column = Axis::with_labels(["x", "y"])
        .and_then(|declared_axis| declared_axis.with_name("unknown"))
        .unwrap();
    let mut operator = Matrix::declare(row.clone(), column)
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    operator
        .with_initializer(vec![1_f64, 0., 0., 1., 1., 1.])
        .unwrap();
    let mut right = Vector::declare(row)
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    right.with_initializer(vec![1_f64, 2., 3.]).unwrap();
    let solution = (&operator)
        .least_squares(&right)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    for (actual, expected) in solution
        .observe()
        .unwrap()
        .native_values::<f64>()
        .unwrap()
        .iter()
        .zip([1., 2.])
    {
        assert!((actual - expected).abs() < 1e-12);
    }
    let factor = (&operator)
        .qr_factorization()
        .write_result_to(NewObject)
        .unwrap();
    let solution = (&factor)
        .least_squares(&right)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    for (actual, expected) in solution
        .observe()
        .unwrap()
        .native_values::<f64>()
        .unwrap()
        .iter()
        .zip([1., 2.])
    {
        assert!((actual - expected).abs() < 1e-12);
    }
    let factor = factor
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let right = right
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let solution = (&factor)
        .least_squares(&right)
        .write_result_to(NewObject)
        .unwrap();
    for (actual, expected) in solution
        .observe()
        .unwrap()
        .native_values::<f64>()
        .unwrap()
        .iter()
        .zip([1., 2.])
    {
        assert!((actual - expected).abs() < 1e-12);
    }
}

#[test]
fn empty_and_singular_vector_systems_report_precise_dispositions() {
    let context = ExecutionContext::cpu().unwrap();
    let row = Axis::with_length(0)
        .and_then(|declared_axis| declared_axis.with_name("equation"))
        .unwrap();
    let mut operator = Matrix::declare(
        row.clone(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("unknown"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    operator.with_initializer(Vec::<f64>::new()).unwrap();
    let mut right = Vector::declare(row)
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    right.with_initializer(Vec::<f64>::new()).unwrap();
    let solution = (&operator)
        .least_squares(&right)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        solution.observe().unwrap().native_values::<f64>().unwrap(),
        &[0.; 3]
    );
    let row = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("equation"))
        .unwrap();
    let mut operator = Matrix::declare(row.clone(), row.with_name("unknown").unwrap())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    operator.with_initializer(vec![1_f64, 2., 2., 4.]).unwrap();
    let operator = operator
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut right = Vector::declare(row.clone())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    right.with_initializer(vec![3_f64, 6.]).unwrap();
    let right = right
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let failure = operator
        .linear_solve(&right)
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Domain);
    let recovered = failure.into_source();
    assert_eq!(
        recovered.observe().unwrap().native_values::<f64>().unwrap(),
        &[1., 2., 2., 4.]
    );
    let mut narrow = Vector::declare(row)
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    narrow.with_initializer(vec![3_f32, 6.]).unwrap();
    let narrow = narrow
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&recovered)
            .linear_solve(&narrow)
            .write_result_to(NewObject)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
}
