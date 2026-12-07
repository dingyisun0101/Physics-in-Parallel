#![cfg(feature = "algorithms")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    domain::Real,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    tensor::{Axis, Matrix, Vector},
};

#[test]
fn factorization_precision_remains_unresolved_until_an_explicit_first_binding_requirement() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let mut matrix = Matrix::declare(axis.clone(), axis.with_name("column").unwrap()).unwrap();
    matrix
        .with_initializer(staged_math::initialization::identity_matrix())
        .unwrap();
    let definition = matrix
        .lu_factorization()
        .write_result_to(NewObject)
        .unwrap();
    let factor = definition
        .with_representation::<f64>()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(factor.representation_name(), "f64");
    assert_eq!(
        factor
            .upper_triangular_factor()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 0., 0., 1.]
    );
    let mut matrix = Matrix::declare(axis.clone(), axis.with_name("column").unwrap())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    matrix.with_initializer(vec![1_f32, 0., 0., 1.]).unwrap();
    assert!(
        matrix
            .lu_factorization()
            .write_result_to(NewObject)
            .unwrap()
            .with_representation::<f64>()
            .is_err()
    );
}

#[test]
fn retained_factors_support_vector_destinations_and_consuming_extraction() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let mut operator = Matrix::declare(axis.clone(), axis.with_name("column").unwrap())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    operator.with_initializer(vec![2_f64, 0., 0., 4.]).unwrap();
    let mut right = Vector::declare(axis.clone())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    right.with_initializer(vec![2_f64, 8.]).unwrap();
    let right = right
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut destination = Vector::declare(axis.clone())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    destination.with_initializer(vec![0_f64; 2]).unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let factors = operator
        .clone()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .lu_factorization()
        .write_result_to(NewObject)
        .unwrap();
    (&factors)
        .linear_solve(&right)
        .write_result_to(&mut destination)
        .unwrap();
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 2.]
    );
    let mut upper = Matrix::declare(axis.clone(), axis.with_name("column").unwrap())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    upper.with_initializer(vec![0_f64; 4]).unwrap();
    let mut upper = upper
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&factors)
        .upper_triangular_factor()
        .write_result_to(&mut upper)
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
        .linear_solve(&right)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        solution.observe().unwrap().native_values::<f64>().unwrap(),
        &[1., 2.]
    );
    let singular = operator
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .singular_value_decomposition()
        .write_result_to(NewObject)
        .unwrap();
    let mut values = Vector::declare(axis)
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    values.with_initializer(vec![0_f64; 2]).unwrap();
    let mut values = values
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&singular)
        .singular_values()
        .write_result_to(&mut values)
        .unwrap();
    assert_eq!(
        values.observe().unwrap().native_values::<f64>().unwrap(),
        &[4., 2.]
    );
    let consumed = singular
        .singular_values()
        .write_result_to(NewObject.codomain::<Real>())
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
    let mut operator = Matrix::declare(axis.clone(), axis.with_name("column").unwrap())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    operator.with_initializer(vec![1_f64, 2., 2., 1.]).unwrap();
    let operator = operator
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let failure = operator
        .cholesky_factorization()
        .write_result_to(NewObject)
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
    let mut singular = Matrix::declare(axis.clone(), axis.with_name("column").unwrap())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    singular.with_initializer(vec![1_f64, 2., 2., 4.]).unwrap();
    let singular = singular
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let factors = singular
        .lu_factorization()
        .write_result_to(NewObject)
        .unwrap();
    let mut right = Vector::declare(axis)
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    right.with_initializer(vec![3_f64, 6.]).unwrap();
    let right = right
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let failure = factors
        .linear_solve(&right)
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Domain);
    let recovered = failure.into_source();
    assert_eq!(recovered.representation_name(), "f64");
    assert!(
        (&recovered)
            .upper_triangular_factor()
            .write_result_to(NewObject)
            .is_ok()
    );
}

#[test]
fn factor_recipes_write_vector_solutions_through_explicit_retained_updates() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let mut operator = Matrix::declare(axis.clone(), axis.with_name("column").unwrap())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    operator.with_initializer(vec![2_f64, 0., 0., 4.]).unwrap();
    let mut right = Vector::declare(axis.clone())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    right.with_initializer(vec![2_f64, 8.]).unwrap();
    let mut destination = Vector::declare(axis)
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    destination.with_initializer(vec![0_f64; 2]).unwrap();
    let factor = (&operator)
        .lu_factorization()
        .write_result_to(NewObject)
        .unwrap();
    let update = (&factor)
        .linear_solve(&right)
        .write_result_to(&mut destination)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&operator)
        .include(&right)
        .include(&destination)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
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
        .linear_solve(&right)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        solution.observe().unwrap().native_values::<f64>().unwrap(),
        &[1., 2.]
    );
}
