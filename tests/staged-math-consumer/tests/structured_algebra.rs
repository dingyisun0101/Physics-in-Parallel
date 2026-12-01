#![cfg(feature = "algorithms")]
use staged_math::{
    ErrorKind, NewObject, WriteResultTo,
    domain::Real,
    execution::ExecutionContext,
    initialization, input,
    tensor::{Axis, Matrix, Storage, Vector},
};

#[test]
fn compact_products_match_independent_logical_references_and_vector_actions() {
    let context = ExecutionContext::cpu().unwrap();
    for storage in [
        Storage::Diagonal,
        Storage::UpperTriangular,
        Storage::StrictUpperTriangular,
        Storage::LowerTriangular,
        Storage::StrictLowerTriangular,
    ] {
        let axis = Axis::with_integer_indices("row", -1..=2).unwrap();
        let definition = Matrix::<Real>::from_initializer(
            axis.clone(),
            axis.renamed("column").unwrap(),
            initialization::canonical_entries(
                storage,
                initialization::arithmetic_progression(
                    staged_math::real!(1),
                    staged_math::real!(1),
                ),
            ),
        )
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
        let coefficients = definition.initialize(&context).unwrap();
        let dense = coefficients
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap()
            .to_vec();
        let product = (&coefficients)
            .write_result_to(NewObject)
            .matrix_multiplication(&coefficients)
            .unwrap();
        let expected: Vec<_> = (0..4)
            .flat_map(|row| (0..4).map(move |column| (row, column)))
            .map(|(row, column)| {
                (0..4).fold(0_f64, |sum, k| {
                    sum + dense[row * 4 + k] * dense[k * 4 + column]
                })
            })
            .collect();
        assert_eq!(
            product.observe().unwrap().native_values::<f64>().unwrap(),
            expected
        );
        assert_eq!(product.storage(), storage);
        let vector = Vector::from_initializer(
            axis.renamed("component").unwrap(),
            input::native_values(vec![1_f64, 2., 3., 4.]),
        )
        .unwrap()
        .initialize(&context)
        .unwrap();
        let action = (&coefficients)
            .write_result_to(NewObject)
            .matrix_vector_multiplication(&vector)
            .unwrap();
        let expected: Vec<_> = (0..4)
            .map(|row| (0..4).fold(0_f64, |sum, k| sum + dense[row * 4 + k] * (k + 1) as f64))
            .collect();
        assert_eq!(
            action.observe().unwrap().native_values::<f64>().unwrap(),
            expected
        );
    }
}

#[test]
fn million_entry_diagonal_products_and_substitution_do_not_expand_the_operator() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length("row", 1_000_000).unwrap();
    let definition = Matrix::<Real>::from_initializer(
        axis.clone(),
        axis.renamed("column").unwrap(),
        initialization::canonical_entries(
            Storage::Diagonal,
            initialization::constant(staged_math::real!(2)),
        ),
    )
    .unwrap();
    let values = definition.initialize(&context).unwrap();
    let product = (&values)
        .write_result_to(NewObject)
        .matrix_multiplication(&values)
        .unwrap();
    assert_eq!(product.storage(), Storage::Diagonal);
    assert_eq!(context.resident_bytes(), 8_000_000);
    let right = Vector::<Real>::from_initializer(axis, initialization::ones())
        .unwrap()
        .initialize(&context)
        .unwrap();
    let solution = (&values)
        .write_result_to(NewObject)
        .lower_triangular_solve(&right)
        .unwrap();
    assert_eq!(context.resident_bytes(), 16_000_000);
    let observed = solution.observe().unwrap();
    assert!(
        observed
            .native_values::<f32>()
            .unwrap()
            .iter()
            .all(|value| *value == 0.5)
    );
    assert_eq!(
        product.observe().unwrap().stored_entries::<f32>().unwrap()[999_999].native_value(),
        4.
    );
}

#[test]
fn triangular_solves_cover_compact_rhs_precisions_and_structural_failures() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($native:ty,$value:expr,$norm:expr,$tolerance:expr) => {{
            let value = $value;
            for upper in [false, true] {
                let axis = Axis::with_integer_indices("equation", -1..=1).unwrap();
                let entries = if upper {
                    vec![
                        value(2.),
                        value(1.),
                        value(-1.),
                        value(3.),
                        value(2.),
                        value(4.),
                    ]
                } else {
                    vec![
                        value(2.),
                        value(1.),
                        value(3.),
                        value(-1.),
                        value(2.),
                        value(4.),
                    ]
                };
                let operator = Matrix::from_initializer(
                    axis.clone(),
                    axis.renamed("unknown").unwrap(),
                    initialization::canonical_entries(
                        if upper {
                            Storage::UpperTriangular
                        } else {
                            Storage::LowerTriangular
                        },
                        input::native_values(entries),
                    ),
                )
                .unwrap();
                let expected = [value(1.), value(2.), value(3.)];
                let dense = operator
                    .initialize(&context)
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap()
                    .to_vec();
                let rhs: Vec<_> = (0..3)
                    .map(|row| {
                        (0..3).fold(value(0.), |sum, column| {
                            sum + dense[row * 3 + column] * expected[column]
                        })
                    })
                    .collect();
                let right = Vector::from_initializer(axis, input::native_values(rhs)).unwrap();
                let solution = if upper {
                    (&operator)
                        .write_result_to(NewObject)
                        .upper_triangular_solve(&right)
                } else {
                    (&operator)
                        .write_result_to(NewObject)
                        .lower_triangular_solve(&right)
                }
                .unwrap()
                .initialize(&context)
                .unwrap();
                for (actual, expected) in solution
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap()
                    .iter()
                    .zip(expected)
                {
                    assert!(($norm)(*actual - expected) < $tolerance);
                }
            }
        }};
    }
    check!(f32, |value: f32| value, |value: f32| value.abs(), 1e-5);
    check!(f64, |value: f64| value, |value: f64| value.abs(), 1e-12);
    check!(
        staged_math::scalar::ComplexValue<f32>,
        |value: f32| staged_math::scalar::ComplexValue::new(value, 0.),
        |value: staged_math::scalar::ComplexValue<f32>| value.norm(),
        1e-5
    );
    check!(
        staged_math::scalar::ComplexValue<f64>,
        |value: f64| staged_math::scalar::ComplexValue::new(value, 0.),
        |value: staged_math::scalar::ComplexValue<f64>| value.norm(),
        1e-12
    );
    let axis = Axis::with_length("row", 2).unwrap();
    let singular = Matrix::<Real>::from_initializer(
        axis.clone(),
        axis.renamed("column").unwrap(),
        initialization::zeros(),
    )
    .unwrap()
    .with_storage(Storage::StrictUpperTriangular)
    .unwrap();
    let right = Vector::from_initializer(axis, initialization::ones()).unwrap();
    let solve = (&singular)
        .write_result_to(NewObject)
        .upper_triangular_solve(&right)
        .unwrap();
    assert_eq!(
        solve.initialize(&context).err().unwrap().kind(),
        ErrorKind::Domain
    );
    assert_eq!(context.resident_bytes(), 0);
}
