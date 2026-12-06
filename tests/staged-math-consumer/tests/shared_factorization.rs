#![cfg(all(feature = "cpu", feature = "algorithms"))]
use staged_math::{
    NewObject, ThisObject, WriteResultTo,
    domain::Real,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization, real,
    tensor::{Axis, Matrix, Vector},
};
fn matrix(values: Vec<f64>) -> Matrix {
    Matrix::declare(Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap())
        .and_then(|declaration| {
            let mut declaration = declaration.with_representation::<f64>()?;
            declaration.with_initializer(values)?;
            Ok(declaration)
        })
        .unwrap()
}
fn vector(values: Vec<f64>) -> Vector {
    Vector::declare(Axis::with_length(2).unwrap())
        .and_then(|declaration| {
            let mut declaration = declaration.with_representation::<f64>()?;
            declaration.with_initializer(values)?;
            Ok(declaration)
        })
        .unwrap()
}
fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }
}
#[test]
fn solves_and_components_share_one_definition_and_independent_runs() {
    let context = ExecutionContext::cpu().unwrap();
    let operator = matrix(vec![4., 1., 1., 3.]);
    let right = vector(vec![1., 2.]);
    let factors = (&operator)
        .write_result_to(NewObject)
        .lu_factorization()
        .unwrap();
    let first = (&factors)
        .write_result_to(NewObject)
        .linear_solve(&right)
        .unwrap();
    let second = (&factors.clone())
        .write_result_to(NewObject)
        .linear_solve(&right)
        .unwrap();
    let lower = (&factors)
        .write_result_to(NewObject)
        .lower_triangular_factor()
        .unwrap();
    let upper = (&factors)
        .write_result_to(NewObject)
        .upper_triangular_factor()
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&first)
        .include(&second)
        .include(&lower)
        .include(&upper)
        .prepare(&context)
        .unwrap();
    // Four results, one operator, one RHS and exactly one shared factor node.
    assert_eq!(prepared.binding_report().objects.len(), 7);
    assert_eq!(context.resident_bytes(), 0);
    let run = prepared.instantiate().unwrap();
    let independent = prepared.instantiate().unwrap();
    close(
        run.observe(&first).unwrap().native_values::<f64>().unwrap(),
        &[1. / 11., 7. / 11.],
    );
    assert_eq!(
        run.observe(&first).unwrap().native_values::<f64>().unwrap(),
        run.observe(&second)
            .unwrap()
            .native_values::<f64>()
            .unwrap()
    );
    assert_eq!(
        run.observe(&lower).unwrap().native_values::<f64>().unwrap(),
        independent
            .observe(&lower)
            .unwrap()
            .native_values::<f64>()
            .unwrap()
    );
    drop(run);
    drop(independent);
    assert_eq!(context.resident_bytes(), 0);
}
#[test]
fn retained_factors_are_snapshots_even_when_the_operator_changes() {
    let context = ExecutionContext::cpu().unwrap();
    let mut operator = matrix(vec![4., 1., 1., 3.]);
    let factors = (&operator)
        .write_result_to(NewObject)
        .lu_factorization()
        .unwrap();
    let right = vector(vec![1., 2.]);
    let mut solution = vector(vec![0., 0.]);
    let update_operator = (&mut operator)
        .write_result_to(ThisObject)
        .scalar_multiplication(&real!(2))
        .unwrap();
    let update_solution = (&factors)
        .write_result_to(&mut solution)
        .linear_solve(&right)
        .unwrap();
    let prepared = UpdatePlan::ordered((update_operator, update_solution))
        .prepare(&context)
        .unwrap();
    let mut run = prepared.instantiate().unwrap();
    let before = context.resident_bytes();
    for _ in 0..3 {
        run.execute().unwrap();
        close(
            run.observe(&solution)
                .unwrap()
                .native_values::<f64>()
                .unwrap(),
            &[1. / 11., 7. / 11.],
        );
        assert_eq!(context.resident_bytes(), before);
    }
    close(
        run.observe(&operator)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[32., 8., 8., 24.],
    );
    drop(run);
    assert_eq!(context.resident_bytes(), 0);
}
#[cfg(feature = "serde")]
#[test]
fn checkpoint_rebuilds_the_saved_factor_operator_not_the_updated_matrix() {
    let context = ExecutionContext::cpu().unwrap();
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&calls);
    let mut operator =
        Matrix::declare(Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap())
            .unwrap()
            .with_representation::<f64>()
            .unwrap();
    operator
        .with_initializer(initialization::generated_native::<f64, _>(move |indices| {
            count.fetch_add(1, Ordering::SeqCst);
            let value = if indices[0] != indices[1] {
                1.
            } else if indices[0] == 1.into() {
                4.
            } else {
                3.
            };
            Ok(value)
        }))
        .unwrap();
    let factors = (&operator)
        .write_result_to(NewObject)
        .lu_factorization()
        .unwrap();
    let right = vector(vec![1., 2.]);
    let mut solution = vector(vec![0., 0.]);
    let update_operator = (&mut operator)
        .write_result_to(ThisObject)
        .scalar_multiplication(&real!(2))
        .unwrap();
    let update_solution = (&factors)
        .write_result_to(&mut solution)
        .linear_solve(&right)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&operator)
        .include(&solution)
        .with_transition(UpdatePlan::ordered((update_operator, update_solution)))
        .prepare(&context)
        .unwrap();
    let mut run = prepared.instantiate().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 4);
    run.execute().unwrap();
    let checkpoint = run.checkpoint("shared-factor:v1").unwrap();
    let mut restored = prepared
        .instantiate_from_checkpoint(&checkpoint, "shared-factor:v1")
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 4);
    run.execute().unwrap();
    restored.execute().unwrap();
    assert_eq!(
        run.observe(&operator)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        restored
            .observe(&operator)
            .unwrap()
            .native_values::<f64>()
            .unwrap()
    );
    close(
        restored
            .observe(&solution)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1. / 11., 7. / 11.],
    );
    assert_eq!(restored.completed_steps(), 2);
    drop(run);
    drop(restored);
    assert_eq!(context.resident_bytes(), 0);
}
#[test]
fn deferred_spectra_and_components_match_ready_results_and_precision() {
    let context = ExecutionContext::cpu().unwrap();
    let operator = matrix(vec![4., 1., 1., 3.]);
    let svd = (&operator)
        .write_result_to(NewObject)
        .singular_value_decomposition()
        .unwrap();
    let singular_values = (&svd)
        .write_result_to(NewObject.codomain::<Real>())
        .singular_values()
        .unwrap();
    let left = (&svd)
        .write_result_to(NewObject)
        .left_singular_vectors()
        .unwrap();
    let ready = svd
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let expected = (&ready)
        .write_result_to(NewObject.codomain::<Real>())
        .singular_values()
        .unwrap();
    assert_eq!(
        singular_values
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        expected.observe().unwrap().native_values::<f64>().unwrap()
    );
    assert_eq!(
        left.prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .representation_name(),
        "f64"
    );
    let eigen = (&operator)
        .write_result_to(NewObject)
        .hermitian_eigendecomposition()
        .unwrap();
    let eigenvalues = (&eigen)
        .write_result_to(NewObject.codomain::<Real>())
        .eigenvalues()
        .unwrap();
    assert_eq!(
        eigenvalues
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap()
            .len(),
        2
    );
}
#[test]
fn every_deferred_matrix_component_matches_the_ready_contract() {
    let context = ExecutionContext::cpu().unwrap();
    let operator = matrix(vec![4., 1., 1., 3.]);
    macro_rules! compare {
        ($factorization:ident; $($component:ident),+) => {{
            let factors = (&operator).write_result_to(NewObject).$factorization().unwrap();
            let ready = factors.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            $(
                let deferred = (&factors).write_result_to(NewObject).$component().unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap();
                let expected = (&ready).write_result_to(NewObject).$component().unwrap().observe().unwrap();
                assert_eq!(deferred.native_values::<f64>().unwrap(), expected.native_values::<f64>().unwrap());
            )+
        }};
    }
    compare!(lu_factorization;lower_triangular_factor,upper_triangular_factor,row_permutation,column_permutation);
    compare!(qr_factorization;orthonormal_column_factor,upper_triangular_factor,column_permutation);
    compare!(cholesky_factorization;lower_triangular_factor);
    compare!(singular_value_decomposition;left_singular_vectors,right_singular_vectors_adjoint);
    compare!(hermitian_eigendecomposition;eigenvectors);
    compare!(schur_decomposition;schur_vectors,schur_form);
    let general = (&operator)
        .write_result_to(NewObject.codomain::<staged_math::domain::Complex>())
        .eigendecomposition()
        .unwrap();
    let ready = general
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let values = (&general)
        .write_result_to(NewObject)
        .eigenvalues()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap();
    assert_eq!(
        values
            .native_values::<staged_math::scalar::ComplexValue<f64>>()
            .unwrap(),
        (&ready)
            .write_result_to(NewObject)
            .eigenvalues()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<staged_math::scalar::ComplexValue<f64>>()
            .unwrap()
    );
    let vectors = (&general)
        .write_result_to(NewObject)
        .eigenvectors()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap();
    assert_eq!(
        vectors
            .native_values::<staged_math::scalar::ComplexValue<f64>>()
            .unwrap(),
        (&ready)
            .write_result_to(NewObject)
            .eigenvectors()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<staged_math::scalar::ComplexValue<f64>>()
            .unwrap()
    );
}
#[test]
fn supplied_and_consuming_deferred_components_use_shared_dependencies() {
    let context = ExecutionContext::cpu().unwrap();
    let operator = matrix(vec![4., 1., 1., 3.]);
    let factors = (&operator)
        .write_result_to(NewObject)
        .cholesky_factorization()
        .unwrap();
    let mut lower = matrix(vec![0.; 4]);
    let update = (&factors)
        .write_result_to(&mut lower)
        .lower_triangular_factor()
        .unwrap();
    let mut run = update
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    let expected = factors
        .write_result_to(NewObject)
        .lower_triangular_factor()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap();
    assert_eq!(
        run.observe().unwrap().native_values::<f64>().unwrap(),
        expected.native_values::<f64>().unwrap()
    );
    let svd = (&operator)
        .write_result_to(NewObject)
        .singular_value_decomposition()
        .unwrap();
    let mut values = Vector::declare(
        Axis::with_length(2)
            .unwrap()
            .with_name("spectral_index")
            .unwrap(),
    )
    .unwrap();
    values.with_initializer(initialization::zeros()).unwrap();
    let update = (&svd)
        .write_result_to(&mut values)
        .singular_values()
        .unwrap();
    let mut run = update
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    let expected = svd
        .write_result_to(NewObject.codomain::<Real>())
        .singular_values()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap();
    assert_eq!(
        run.observe().unwrap().native_values::<f64>().unwrap(),
        expected.native_values::<f64>().unwrap()
    );
}
#[cfg(feature = "structures")]
#[test]
fn basis_coordinates_and_linear_combinations_use_the_same_immutable_generators() {
    use staged_math::structure::CoordinateSpace;
    let context = ExecutionContext::cpu().unwrap();
    let space = CoordinateSpace::new(Axis::with_length(2).unwrap());
    let mut generators = matrix(vec![2., 0., 0., 4.]);
    let map = {
        let mut coordinate_map =
            staged_math::algorithm::coordinates::LinearMap::declare(space.clone(), space.clone())
                .unwrap();
        coordinate_map.with_initializer(&generators).unwrap();
        coordinate_map
    };
    let basis = {
        let map = &map;
        let mut basis = staged_math::algorithm::coordinates::Basis::declare(
            map.source_space().clone(),
            map.target_space().clone(),
        )
        .unwrap();
        basis.with_initializer(map.coefficients()).unwrap();
        basis
    };
    let ambient = vector(vec![2., 8.]);
    let coefficients = vector(vec![1., 2.]);
    let mut coordinates = vector(vec![0., 0.]);
    let mut reconstructed = vector(vec![0., 0.]);
    let coordinates_expression = (&basis)
        .write_result_to(NewObject)
        .coordinates_in_basis(&ambient)
        .unwrap();
    let reconstructed_expression = (&basis)
        .write_result_to(NewObject)
        .linear_combination(&coefficients)
        .unwrap();
    let update_generators = (&mut generators)
        .write_result_to(ThisObject)
        .scalar_multiplication(&real!(2))
        .unwrap();
    let update_coordinates = (&coordinates_expression)
        .write_result_to(&mut coordinates)
        .assignment()
        .unwrap();
    let update_reconstructed = (&reconstructed_expression)
        .write_result_to(&mut reconstructed)
        .assignment()
        .unwrap();
    let mut run =
        UpdatePlan::ordered((update_generators, update_coordinates, update_reconstructed))
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
    for _ in 0..2 {
        run.execute().unwrap();
        close(
            run.observe(&coordinates)
                .unwrap()
                .native_values::<f64>()
                .unwrap(),
            &[1., 2.],
        );
        close(
            run.observe(&reconstructed)
                .unwrap()
                .native_values::<f64>()
                .unwrap(),
            &[2., 8.],
        );
    }
}
#[test]
fn failed_factor_dependency_initialization_releases_all_admitted_arrays() {
    let context = ExecutionContext::cpu().unwrap();
    let indefinite = matrix(vec![1., 2., 2., 1.]);
    let factors = (&indefinite)
        .write_result_to(NewObject)
        .cholesky_factorization()
        .unwrap();
    let component = (&factors)
        .write_result_to(NewObject)
        .lower_triangular_factor()
        .unwrap();
    let prepared = component.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert!(prepared.instantiate().is_err());
    assert_eq!(context.resident_bytes(), 0);
    let right = vector(vec![1., 1.]);
    let solution = (&factors)
        .write_result_to(NewObject)
        .linear_solve(&right)
        .unwrap();
    assert!(
        solution
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
}
