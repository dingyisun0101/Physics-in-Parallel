#![cfg(feature = "algorithms")]
use staged_math::{
    ErrorKind, NewObject, WriteResultTo,
    execution::ExecutionContext,
    input,
    scalar::ComplexValue,
    tensor::{Axis, Matrix},
};

/// Four field representations use exact dyadic references and the same triangular contract.
#[test]
fn triangular_and_direct_solves_cover_real_and_complex_component_precisions() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! real_case {
        ($kind:ty) => {{
            let mut operator = Matrix::declare(
                Axis::with_integer_indices(-1..=0)
                    .and_then(|declared_axis| declared_axis.with_name("row"))
                    .unwrap(),
                Axis::with_integer_indices(-1..=0)
                    .and_then(|declared_axis| declared_axis.with_name("column"))
                    .unwrap(),
            )
            .unwrap();
            operator
                .with_initializer(input::native_values(vec![
                    2 as $kind, 0 as $kind, 1 as $kind, 2 as $kind,
                ]))
                .unwrap();
            let mut right = Matrix::declare(
                Axis::with_integer_indices(-1..=0)
                    .and_then(|declared_axis| declared_axis.with_name("row"))
                    .unwrap(),
                Axis::with_labels(["first", "second"])
                    .and_then(|declared_axis| declared_axis.with_name("rhs"))
                    .unwrap(),
            )
            .unwrap();
            right
                .with_initializer(input::native_values(vec![
                    2 as $kind,
                    4 as $kind,
                    5 as $kind,
                    10 as $kind,
                ]))
                .unwrap();
            let lazy = (&operator)
                .write_result_to(NewObject)
                .lower_triangular_solve(&right)
                .unwrap();
            assert_eq!(
                lazy.instantiate(&context)
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[1 as $kind, 2 as $kind, 2 as $kind, 4 as $kind]
            );
            let operator = operator.instantiate(&context).unwrap();
            let right = right.instantiate(&context).unwrap();
            let solved = (&operator)
                .write_result_to(NewObject)
                .lower_triangular_solve(&right)
                .unwrap();
            let mut destination = solved.try_clone().unwrap();
            (&operator)
                .write_result_to(&mut destination)
                .linear_solve(&right)
                .unwrap();
            assert_eq!(
                destination
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[1 as $kind, 2 as $kind, 2 as $kind, 4 as $kind]
            );
            let upper = (&operator).write_result_to(NewObject).transpose().unwrap();
            let mut upper_right = Matrix::declare(
                Axis::with_integer_indices(-1..=0)
                    .and_then(|declared_axis| declared_axis.with_name("row"))
                    .unwrap(),
                Axis::with_labels(["first", "second"])
                    .and_then(|declared_axis| declared_axis.with_name("rhs"))
                    .unwrap(),
            )
            .unwrap();
            upper_right
                .with_initializer(input::native_values(vec![
                    4 as $kind, 8 as $kind, 4 as $kind, 8 as $kind,
                ]))
                .unwrap();
            let upper_right = upper_right.instantiate(&context).unwrap();
            let solved = upper
                .write_result_to(NewObject)
                .upper_triangular_solve(&upper_right)
                .unwrap();
            assert_eq!(
                solved.observe().unwrap().native_values::<$kind>().unwrap(),
                &[1 as $kind, 2 as $kind, 2 as $kind, 4 as $kind]
            );
        }};
    }
    real_case!(f32);
    real_case!(f64);
    macro_rules! complex_case {
        ($kind:ty) => {{
            let c = ComplexValue::<$kind>::new;
            let mut operator = Matrix::declare(
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("row"))
                    .unwrap(),
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("column"))
                    .unwrap(),
            )
            .unwrap();
            operator
                .with_initializer(input::native_values(vec![
                    c(2., 0.),
                    c(0., 0.),
                    c(1., 1.),
                    c(2., 0.),
                ]))
                .unwrap();
            let operator = operator.instantiate(&context).unwrap();
            let mut right = Matrix::declare(
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("row"))
                    .unwrap(),
                Axis::with_length(1)
                    .and_then(|declared_axis| declared_axis.with_name("rhs"))
                    .unwrap(),
            )
            .unwrap();
            right
                .with_initializer(input::native_values(vec![c(2., 0.), c(5., 1.)]))
                .unwrap();
            let right = right.instantiate(&context).unwrap();
            let solved = (&operator)
                .write_result_to(NewObject)
                .lower_triangular_solve(&right)
                .unwrap();
            assert_eq!(
                solved
                    .observe()
                    .unwrap()
                    .native_values::<ComplexValue<$kind>>()
                    .unwrap(),
                &[c(1., 0.), c(2., 0.)]
            );
        }};
    }
    complex_case!(f32);
    complex_case!(f64);
}

/// Structure, singularity and precision errors preserve supplied storage and consuming sources.
#[test]
fn structural_errors_and_failed_consuming_solves_remain_specific() {
    let context = ExecutionContext::cpu().unwrap();
    let matrix = |values| {
        Matrix::declare(
            Axis::with_integer_indices(-1..=0)
                .and_then(|declared_axis| declared_axis.with_name("row"))
                .unwrap(),
            Axis::with_integer_indices(-1..=0)
                .and_then(|declared_axis| declared_axis.with_name("column"))
                .unwrap(),
        )
        .and_then(|mut declaration| {
            declaration.with_initializer(input::native_values(values))?;
            Ok(declaration)
        })
        .unwrap()
    };
    let mut right = Matrix::declare(
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(1)
            .and_then(|declared_axis| declared_axis.with_name("rhs"))
            .unwrap(),
    )
    .unwrap();
    right
        .with_initializer(input::native_values(vec![1_f64, 2.]))
        .unwrap();
    let right = right.instantiate(&context).unwrap();
    let mut destination = right.try_clone().unwrap();
    let wrong = matrix(vec![2_f64, 1., 1., 2.])
        .instantiate(&context)
        .unwrap();
    assert_eq!(
        (&wrong)
            .write_result_to(&mut destination)
            .lower_triangular_solve(&right)
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 2.]
    );
    let singular = matrix(vec![0_f64, 0., 1., 2.])
        .instantiate(&context)
        .unwrap();
    let failure = singular
        .write_result_to(NewObject)
        .lower_triangular_solve(&right)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Domain);
    assert!(failure.error().to_string().contains("row=-1, column=-1"));
    assert_eq!(
        failure
            .into_source()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[0., 0., 1., 2.]
    );
    let narrow = wrong.try_clone_as::<f32>().unwrap();
    assert_eq!(
        (&narrow)
            .write_result_to(NewObject)
            .lower_triangular_solve(&right)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
}

/// Direct SVD handles underdetermined systems; Cholesky rejects a false structural assumption.
#[test]
fn direct_minimum_norm_and_positive_definite_solves_share_the_factor_contracts() {
    let context = ExecutionContext::cpu().unwrap();
    let mut wide = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap();
    wide.with_initializer(input::native_values(vec![1_f64, 0., 0., 0., 1., 0.]))
        .unwrap();
    let mut right = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(1)
            .and_then(|declared_axis| declared_axis.with_name("rhs"))
            .unwrap(),
    )
    .unwrap();
    right
        .with_initializer(input::native_values(vec![2_f64, 3.]))
        .unwrap();
    let solved = (&wide)
        .write_result_to(NewObject)
        .least_squares(&right)
        .unwrap()
        .instantiate(&context)
        .unwrap();
    assert_eq!(
        solved.observe().unwrap().native_values::<f64>().unwrap(),
        &[2., 3., 0.]
    );
    let mut positive = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap();
    positive
        .with_initializer(input::native_values(vec![4_f64, 0., 0., 4.]))
        .unwrap();
    assert_eq!(
        (&positive)
            .write_result_to(NewObject)
            .positive_definite_solve(&right)
            .unwrap()
            .instantiate(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[0.5, 0.75]
    );
}
