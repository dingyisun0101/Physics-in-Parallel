#![cfg(feature = "algorithms")]
use staged_math::{
    ErrorKind, NewObject, WriteResultTo,
    domain::Real,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    input,
    tensor::{Axis, Matrix, Vector},
};

#[test]
fn factorization_precision_remains_unresolved_until_an_explicit_first_binding_requirement() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let matrix = Matrix::<Real>::from_initializer(
        axis.clone(),
        axis.with_name("column").unwrap(),
        staged_math::initialization::identity_matrix(),
    )
    .unwrap();
    let definition = matrix
        .write_result_to(NewObject)
        .lu_factorization()
        .unwrap();
    let factor = definition
        .with_representation::<f64>()
        .unwrap()
        .initialize(&context)
        .unwrap();
    assert_eq!(factor.representation_name(), "f64");
    assert_eq!(
        factor
            .write_result_to(NewObject)
            .upper_triangular_factor()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 0., 0., 1.]
    );
    let matrix = Matrix::from_initializer(
        axis.clone(),
        axis.with_name("column").unwrap(),
        input::native_values(vec![1_f32, 0., 0., 1.]),
    )
    .unwrap();
    assert!(
        matrix
            .write_result_to(NewObject)
            .lu_factorization()
            .unwrap()
            .with_representation::<f64>()
            .unwrap()
            .prepare(&context)
            .is_err()
    );
}

#[test]
fn retained_factors_support_vector_destinations_and_consuming_extraction() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let operator = Matrix::from_initializer(
        axis.clone(),
        axis.with_name("column").unwrap(),
        input::native_values(vec![2_f64, 0., 0., 4.]),
    )
    .unwrap();
    let right = Vector::from_initializer(axis.clone(), input::native_values(vec![2_f64, 8.]))
        .unwrap()
        .initialize(&context)
        .unwrap();
    let mut destination =
        Vector::from_initializer(axis.clone(), input::native_values(vec![0_f64; 2]))
            .unwrap()
            .initialize(&context)
            .unwrap();
    let factors = operator
        .clone()
        .initialize(&context)
        .unwrap()
        .write_result_to(NewObject)
        .lu_factorization()
        .unwrap();
    (&factors)
        .write_result_to(&mut destination)
        .linear_solve(&right)
        .unwrap();
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 2.]
    );
    let mut upper = Matrix::from_initializer(
        axis.clone(),
        axis.with_name("column").unwrap(),
        input::native_values(vec![0_f64; 4]),
    )
    .unwrap()
    .initialize(&context)
    .unwrap();
    (&factors)
        .write_result_to(&mut upper)
        .upper_triangular_factor()
        .unwrap();
    let observed = upper.observe().unwrap();
    assert!(
        observed
            .native_values::<f64>()
            .unwrap()
            .iter()
            .all(|value| value.is_finite())
    );
    let solution = factors
        .write_result_to(NewObject)
        .linear_solve(&right)
        .unwrap();
    assert_eq!(
        solution.observe().unwrap().native_values::<f64>().unwrap(),
        &[1., 2.]
    );
    let singular = operator
        .initialize(&context)
        .unwrap()
        .write_result_to(NewObject)
        .singular_value_decomposition()
        .unwrap();
    let mut values = Vector::from_initializer(axis, input::native_values(vec![0_f64; 2]))
        .unwrap()
        .initialize(&context)
        .unwrap();
    (&singular)
        .write_result_to(&mut values)
        .singular_values()
        .unwrap();
    assert_eq!(
        values.observe().unwrap().native_values::<f64>().unwrap(),
        &[4., 2.]
    );
    let consumed = singular
        .write_result_to(NewObject.codomain::<Real>())
        .singular_values()
        .unwrap();
    assert_eq!(
        consumed.observe().unwrap().native_values::<f64>().unwrap(),
        &[4., 2.]
    );
}

#[test]
fn failed_consuming_factorization_and_solving_return_the_original_owners() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let operator = Matrix::from_initializer(
        axis.clone(),
        axis.with_name("column").unwrap(),
        input::native_values(vec![1_f64, 2., 2., 1.]),
    )
    .unwrap()
    .initialize(&context)
    .unwrap();
    let failure = operator
        .write_result_to(NewObject)
        .cholesky_factorization()
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Domain);
    assert_eq!(
        failure
            .into_source()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 2., 2., 1.]
    );
    let singular = Matrix::from_initializer(
        axis.clone(),
        axis.with_name("column").unwrap(),
        input::native_values(vec![1_f64, 2., 2., 4.]),
    )
    .unwrap()
    .initialize(&context)
    .unwrap();
    let factors = singular
        .write_result_to(NewObject)
        .lu_factorization()
        .unwrap();
    let right = Vector::from_initializer(axis, input::native_values(vec![3_f64, 6.]))
        .unwrap()
        .initialize(&context)
        .unwrap();
    let failure = factors
        .write_result_to(NewObject)
        .linear_solve(&right)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Domain);
    let recovered = failure.into_source();
    assert_eq!(recovered.representation_name(), "f64");
    assert!(
        (&recovered)
            .write_result_to(NewObject)
            .upper_triangular_factor()
            .is_ok()
    );
}

#[test]
fn factor_recipes_write_vector_solutions_through_explicit_retained_updates() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let operator = Matrix::from_initializer(
        axis.clone(),
        axis.with_name("column").unwrap(),
        input::native_values(vec![2_f64, 0., 0., 4.]),
    )
    .unwrap();
    let right =
        Vector::from_initializer(axis.clone(), input::native_values(vec![2_f64, 8.])).unwrap();
    let mut destination =
        Vector::from_initializer(axis, input::native_values(vec![0_f64; 2])).unwrap();
    let factor = (&operator)
        .write_result_to(NewObject)
        .lu_factorization()
        .unwrap();
    let update = (&factor)
        .write_result_to(&mut destination)
        .linear_solve(&right)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&operator)
        .include(&right)
        .include(&destination)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.initialize().unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&destination)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 2.]
    );
    let solution = factor
        .write_result_to(NewObject)
        .linear_solve(&right)
        .unwrap()
        .initialize(&context)
        .unwrap();
    assert_eq!(
        solution.observe().unwrap().native_values::<f64>().unwrap(),
        &[1., 2.]
    );
}
