#![cfg(feature = "algorithms")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    domain::{Complex, Real},
    execution::ExecutionContext,
    scalar::ComplexValue,
    tensor::{Axis, Matrix},
};
fn matrix(values: Vec<f64>, rows: usize, columns: usize) -> Matrix {
    Matrix::declare(
        Axis::with_length(rows)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(columns)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .and_then(|declaration| {
        let mut declaration = declaration.with_representation::<f64>()?;
        declaration.with_initializer(values)?;
        Ok(declaration)
    })
    .unwrap()
}
fn rhs(values: Vec<f64>, rows: usize, columns: usize) -> Matrix {
    Matrix::declare(
        Axis::with_length(rows)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(columns)
            .and_then(|declared_axis| declared_axis.with_name("right_hand_side"))
            .unwrap(),
    )
    .and_then(|declaration| {
        let mut declaration = declaration.with_representation::<f64>()?;
        declaration.with_initializer(values)?;
        Ok(declaration)
    })
    .unwrap()
}
fn close(left: &[f64], right: &[f64], tolerance: f64) {
    assert_eq!(left.len(), right.len());
    for (a, b) in left.iter().zip(right) {
        assert!((a - b).abs() <= tolerance, "{a} versus {b}");
    }
}
fn product(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    (0..m * n)
        .map(|entry| {
            (0..k)
                .map(|p| a[entry / n * k + p] * b[p * n + entry % n])
                .sum()
        })
        .collect()
}
fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    (0..m * n)
        .map(|entry| a[entry % m * n + entry / m])
        .collect()
}
#[test]
fn retained_lu_cholesky_and_deferred_solve_preserve_values_and_reuse_factors() {
    let environment = ExecutionContext::cpu().unwrap();
    let a = matrix(vec![4., 1., 1., 3.], 2, 2);
    let b = rhs(vec![1., 2.], 2, 1);
    let definition = (&a).lu_factorization().write_result_to(NewObject).unwrap();
    let prepared = definition.prepare(&environment).unwrap();
    assert_eq!(environment.resident_bytes(), 0);
    let factors = prepared.instantiate().unwrap();
    assert_eq!(factors.diagnostics().unwrap().numerical_rank, Some(2));
    let b_state = b
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    for _ in 0..2 {
        let mut x = (&factors)
            .linear_solve(&b_state)
            .write_result_to(NewObject)
            .unwrap();
        close(
            x.observe().unwrap().native_values::<f64>().unwrap(),
            &[1. / 11., 7. / 11.],
            1e-14,
        );
        // A solver may reuse immutable RHS geometry, never its numerical owner.
        x.write_native_values(&[0_f64; 2]).unwrap();
        assert_eq!(
            b_state.observe().unwrap().native_values::<f64>().unwrap(),
            &[1., 2.]
        );
    }
    let lazy = (&definition)
        .linear_solve(&b)
        .write_result_to(NewObject)
        .unwrap();
    close(
        lazy.prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1. / 11., 7. / 11.],
        1e-14,
    );
    let l = (&factors)
        .lower_triangular_factor()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let u = (&factors)
        .upper_triangular_factor()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let p = (&factors)
        .row_permutation()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let q = (&factors)
        .column_permutation()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    close(
        &product(
            &product(
                p.native_values::<f64>().unwrap(),
                &[4., 1., 1., 3.],
                2,
                2,
                2,
            ),
            q.native_values::<f64>().unwrap(),
            2,
            2,
            2,
        ),
        &product(
            l.native_values::<f64>().unwrap(),
            u.native_values::<f64>().unwrap(),
            2,
            2,
            2,
        ),
        1e-13,
    );
    let cholesky = (&a)
        .cholesky_factorization()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let l = (&cholesky)
        .lower_triangular_factor()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let l = l.native_values::<f64>().unwrap();
    close(
        &product(l, &transpose(l, 2, 2), 2, 2, 2),
        &[4., 1., 1., 3.],
        1e-13,
    );
    let x = (&cholesky)
        .linear_solve(&b_state)
        .write_result_to(NewObject)
        .unwrap();
    close(
        x.observe().unwrap().native_values::<f64>().unwrap(),
        &[1. / 11., 7. / 11.],
        1e-14,
    );
    let singular = (&matrix(vec![1., 2., 2., 4.], 2, 2))
        .lu_factorization()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&singular)
            .linear_solve(&b_state)
            .write_result_to(NewObject)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    let indefinite = (&matrix(vec![1., 2., 2., 1.], 2, 2))
        .cholesky_factorization()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        indefinite
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    #[cfg(feature = "sparse")]
    {
        // Rectangular packing must retain empty logical rows and column order.
        let operator = matrix(
            vec![1., 0., 2., 0., 0., 0., 0., 3., 0., 0., 0., 0., 4., 0., 5.],
            5,
            3,
        );
        let sparse = operator
            .clone()
            .with_storage(staged_math::tensor::Storage::Sparse)
            .unwrap();
        let dense = (&operator)
            .lu_factorization()
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let sparse = (&sparse)
            .lu_factorization()
            .with_dense_workspace()
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        macro_rules! same_component {
            ($method:ident) => {
                assert_eq!(
                    (&dense)
                        .$method()
                        .write_result_to(NewObject)
                        .unwrap()
                        .observe()
                        .unwrap()
                        .native_values::<f64>()
                        .unwrap(),
                    (&sparse)
                        .$method()
                        .write_result_to(NewObject)
                        .unwrap()
                        .observe()
                        .unwrap()
                        .native_values::<f64>()
                        .unwrap()
                );
            };
        }
        same_component!(lower_triangular_factor);
        same_component!(upper_triangular_factor);
        same_component!(row_permutation);
        same_component!(column_permutation);
    }
}
#[test]
fn qr_svd_and_spectral_factors_reconstruct_independent_references() {
    let environment = ExecutionContext::cpu().unwrap();
    let values = [1., 2., 3., 4., 5., 7.];
    let a = matrix(values.to_vec(), 3, 2);
    let b = rhs(vec![3., 7., 12.], 3, 1)
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let qr = (&a)
        .qr_factorization()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let x = (&qr).least_squares(&b).write_result_to(NewObject).unwrap();
    close(
        x.observe().unwrap().native_values::<f64>().unwrap(),
        &[1., 1.],
        1e-12,
    );
    let q = (&qr)
        .orthonormal_column_factor()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let r = (&qr)
        .upper_triangular_factor()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let p = (&qr)
        .column_permutation()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    close(
        &product(&values, p.native_values::<f64>().unwrap(), 3, 2, 2),
        &product(
            q.native_values::<f64>().unwrap(),
            r.native_values::<f64>().unwrap(),
            3,
            2,
            2,
        ),
        1e-12,
    );
    let svd = (&a)
        .singular_value_decomposition()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let u = (&svd)
        .left_singular_vectors()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let vt = (&svd)
        .right_singular_vectors_adjoint()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let s = (&svd)
        .singular_values()
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap()
        .observe()
        .unwrap();
    let s = s.native_values::<f64>().unwrap();
    assert!(s[0] >= s[1]);
    let mut us = u.native_values::<f64>().unwrap().to_vec();
    for row in 0..3 {
        for column in 0..2 {
            us[row * 2 + column] *= s[column];
        }
    }
    close(
        &product(&us, vt.native_values::<f64>().unwrap(), 3, 2, 2),
        &values,
        1e-12,
    );
    let underdetermined = matrix(vec![1., 0., 0., 0., 1., 0.], 2, 3);
    let minnorm = (&underdetermined)
        .singular_value_decomposition()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let b = rhs(vec![2., 3.], 2, 1)
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    close(
        (&minnorm)
            .least_squares(&b)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[2., 3., 0.],
        1e-12,
    );
    let symmetric = matrix(vec![2., 1., 1., 2.], 2, 2);
    let eig = (&symmetric)
        .hermitian_eigendecomposition()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let eigenvalues = (&eig)
        .eigenvalues()
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap()
        .observe()
        .unwrap();
    let eigenvectors = (&eig)
        .eigenvectors()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let v = eigenvectors.native_values::<f64>().unwrap();
    let mut vl = v.to_vec();
    for row in 0..2 {
        for column in 0..2 {
            vl[row * 2 + column] *= eigenvalues.native_values::<f64>().unwrap()[column];
        }
    }
    close(&product(&[2., 1., 1., 2.], v, 2, 2, 2), &vl, 1e-12);
    let schur = (&matrix(vec![0., -1., 1., 0.], 2, 2))
        .schur_decomposition()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let q = (&schur)
        .schur_vectors()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let t = (&schur)
        .schur_form()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let q = q.native_values::<f64>().unwrap();
    close(
        &product(
            &product(q, t.native_values::<f64>().unwrap(), 2, 2, 2),
            &transpose(q, 2, 2),
            2,
            2,
            2,
        ),
        &[0., -1., 1., 0.],
        1e-12,
    );
}
#[test]
fn complex_f32_hermitian_svd_and_solves_keep_the_component_precision() {
    let environment = ExecutionContext::cpu().unwrap();
    let c = ComplexValue::<f32>::new;
    let mut a = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap();
    a.with_initializer(vec![c(4., 0.), c(0., 1.), c(0., -1.), c(3., 0.)])
        .unwrap();
    let eig = (&a)
        .hermitian_eigendecomposition()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let values = (&eig)
        .eigenvalues()
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap();
    assert_eq!(values.representation_name(), "f32");
    let values = values.observe().unwrap();
    let values = values.native_values::<f32>().unwrap();
    assert!((values[0] + values[1] - 7.).abs() < 1e-5);
    let factors = (&a)
        .cholesky_factorization()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut rhs = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(1)
            .and_then(|declared_axis| declared_axis.with_name("rhs"))
            .unwrap(),
    )
    .unwrap();
    rhs.with_initializer(vec![c(1., 0.), c(2., 0.)]).unwrap();
    let rhs = rhs
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let x = (&factors)
        .linear_solve(&rhs)
        .write_result_to(NewObject)
        .unwrap();
    let observed = x.observe().unwrap();
    let x = observed.native_values::<ComplexValue<f32>>().unwrap();
    assert!((c(4., 0.) * x[0] + c(0., 1.) * x[1] - c(1., 0.)).norm() < 1e-5);
    assert!((c(0., -1.) * x[0] + c(3., 0.) * x[1] - c(2., 0.)).norm() < 1e-5);
    let svd = (&a)
        .singular_value_decomposition()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&svd)
            .singular_values()
            .write_result_to(NewObject.codomain::<Real>())
            .unwrap()
            .representation_name(),
        "f32"
    );
}

#[test]
fn general_eigenpairs_embed_real_inputs_explicitly_and_identify_defective_eigenspaces() {
    let environment = ExecutionContext::cpu().unwrap();
    let rotation = matrix(vec![0., -1., 1., 0.], 2, 2);
    let eigen = (&rotation)
        .eigendecomposition()
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        eigen.representation_name(),
        std::any::type_name::<ComplexValue<f64>>()
    );
    let eigenvalues = (&eigen)
        .eigenvalues()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let eigenvectors = (&eigen)
        .eigenvectors()
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    let values = eigenvalues.native_values::<ComplexValue<f64>>().unwrap();
    let vectors = eigenvectors.native_values::<ComplexValue<f64>>().unwrap();
    for column in 0..2 {
        assert!((values[column].norm() - 1.).abs() < 1e-12);
        assert!((-vectors[2 + column] - values[column] * vectors[column]).norm() < 1e-12);
        assert!((vectors[column] - values[column] * vectors[2 + column]).norm() < 1e-12);
    }
    let defective = matrix(vec![1., 1., 0., 1.], 2, 2);
    let failed = (&defective)
        .eigendecomposition()
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .err()
        .unwrap();
    assert_eq!(failed.kind(), ErrorKind::Domain);
    assert!(failed.to_string().contains("defective"));
    let repeated = matrix(vec![2., 0., 0., 2.], 2, 2);
    let repeated = (&repeated)
        .eigendecomposition()
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&repeated)
            .eigenvalues()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f64>>()
            .unwrap(),
        &[ComplexValue::new(2., 0.); 2]
    );
}

#[test]
fn empty_operators_have_exact_factors_solves_and_rectangular_minimum_norm_solutions() {
    let environment = ExecutionContext::cpu().unwrap();
    let empty = matrix(Vec::new(), 0, 0);
    let lu = (&empty)
        .lu_factorization()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(lu.diagnostics().unwrap().numerical_rank, Some(0));
    assert!(
        (&lu)
            .lower_triangular_factor()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap()
            .is_empty()
    );
    let b = rhs(Vec::new(), 0, 2)
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        (&lu)
            .linear_solve(&b)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap()
            .is_empty()
    );
    let cholesky = (&empty)
        .cholesky_factorization()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(cholesky.diagnostics().unwrap().numerical_rank, Some(0));
    let eig = (&empty)
        .hermitian_eigendecomposition()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        (&eig)
            .eigenvalues()
            .write_result_to(NewObject.codomain::<Real>())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap()
            .is_empty()
    );
    let generalized = (&empty)
        .eigendecomposition()
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        (&generalized)
            .eigenvalues()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f64>>()
            .unwrap()
            .is_empty()
    );
    let wide = matrix(Vec::new(), 0, 3);
    let svd = (&wide)
        .singular_value_decomposition()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let zeros = (&svd)
        .least_squares(&b)
        .write_result_to(NewObject)
        .unwrap()
        .observe()
        .unwrap();
    assert_eq!(zeros.native_values::<f64>().unwrap(), &[0.; 6]);
    let tall = matrix(Vec::new(), 3, 0);
    let qr = (&tall)
        .qr_factorization()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let b = rhs(vec![1., 2., 3.], 3, 1)
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        (&qr)
            .least_squares(&b)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap()
            .is_empty()
    );
    let zero = matrix(vec![0.; 4], 2, 2);
    let eig = (&zero)
        .hermitian_eigendecomposition()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(eig.diagnostics().unwrap().numerical_rank, Some(0));
    let mut a = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("contracted"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    a.with_initializer(Vec::<f64>::new()).unwrap();
    let mut b = Matrix::declare(
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("contracted"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    b.with_initializer(Vec::<f64>::new()).unwrap();
    assert_eq!(
        (&a).matrix_multiplication(&b)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[0.; 6]
    );
}
