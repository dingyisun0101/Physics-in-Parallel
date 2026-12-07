#![cfg(feature = "algorithms")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    execution::ExecutionContext,
    initialization,
    tensor::{Axis, Matrix, Storage, Vector},
};

#[test]
fn diagonal_products_bind_once_to_the_smallest_sufficient_integer_width() {
    use staged_math::scalar::IntegerBounds;
    let context = ExecutionContext::cpu().unwrap();
    let mut coefficient = staged_math::scalar::Scalar::declare().unwrap();
    coefficient
        .with_initializer(staged_math::integer!(7))
        .unwrap();
    let coefficient = coefficient
        .with_integer_bounds(IntegerBounds::inclusive(0..=7).unwrap())
        .unwrap();
    for length in [0, 5_000] {
        let axis = Axis::with_length(length)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap();
        let mut diagonal =
            Matrix::declare(axis.clone(), axis.with_name("column").unwrap()).unwrap();
        diagonal
            .with_initializer(initialization::canonical_entries(
                Storage::Diagonal,
                initialization::constant(coefficient.clone()),
            ))
            .unwrap();
        let square = (&diagonal)
            .matrix_multiplication(&diagonal)
            .write_result_to(NewObject)
            .unwrap();
        let initialized = square
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        assert_eq!(initialized.representation_name(), "u8");
        assert!(
            initialized
                .observe()
                .unwrap()
                .stored_entries::<u8>()
                .unwrap()
                .iter()
                .all(|entry| entry.native_value() == 49)
        );
        // A hard u8 request must accept the same proof; it cannot widen on execution.
        square
            .with_representation::<u8>()
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let values = diagonal
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        assert_eq!(values.representation_name(), "u8");
        let square = (&values)
            .matrix_multiplication(&values)
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(square.representation_name(), "u8");
        let mut vector = Vector::declare(axis).unwrap();
        vector
            .with_initializer(initialization::constant(coefficient.clone()))
            .unwrap();
        let action = (&diagonal)
            .matrix_vector_multiplication(&vector)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        assert_eq!(action.representation_name(), "u8");
        assert_eq!(
            action.observe().unwrap().native_values::<u8>().unwrap(),
            vec![49; length]
        );
        let vector = vector
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let action = (&values)
            .matrix_vector_multiplication(&vector)
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(action.representation_name(), "u8");
    }
}

#[test]
fn diagonal_width_proofs_distinguish_right_operand_from_complete_pairing() {
    use staged_math::scalar::IntegerBounds;
    let context = ExecutionContext::cpu().unwrap();
    let mut coefficient = staged_math::scalar::Scalar::declare().unwrap();
    coefficient
        .with_initializer(staged_math::integer!(7))
        .unwrap();
    let coefficient = coefficient
        .with_integer_bounds(IntegerBounds::inclusive(0..=7).unwrap())
        .unwrap();
    let axis = Axis::with_length(6)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let mut diagonal = Matrix::declare(axis.clone(), axis.with_name("column").unwrap()).unwrap();
    diagonal
        .with_initializer(initialization::canonical_entries(
            Storage::Diagonal,
            initialization::constant(coefficient.clone()),
        ))
        .unwrap();
    let mut dense = Matrix::declare(axis.clone(), axis.with_name("column").unwrap()).unwrap();
    dense
        .with_initializer(initialization::constant(coefficient))
        .unwrap();
    let product = (&dense)
        .matrix_multiplication(&diagonal)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(product.representation_name(), "u8");
    assert_eq!(
        product.observe().unwrap().native_values::<u8>().unwrap(),
        &[49; 36]
    );
    let values = dense
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let diagonal_values = diagonal
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let product = (&values)
        .matrix_multiplication(&diagonal_values)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        product.observe().unwrap().native_values::<u8>().unwrap(),
        &[49; 36]
    );
    // Contracting both axes sums six nonzero products, so a one-term proof is invalid.
    let pairing = diagonal
        .as_tensor()
        .contraction(diagonal.as_tensor(), [("row", "row"), ("column", "column")])
        .write_result_to(NewObject)
        .unwrap();
    let result = pairing
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        result.observe().unwrap().native_values::<u16>().unwrap(),
        &[294]
    );
    let error = pairing
        .with_representation::<u8>()
        .unwrap()
        .prepare(&context)
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Representation);
}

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
        let axis = Axis::with_integer_indices(-1..=2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap();
        let mut definition =
            Matrix::declare(axis.clone(), axis.with_name("column").unwrap()).unwrap();
        definition
            .with_initializer(initialization::canonical_entries(
                storage,
                initialization::arithmetic_progression()
                    .first_term(staged_math::real!(1))
                    .common_difference(staged_math::real!(1)),
            ))
            .unwrap();
        let definition = definition.with_representation::<f64>().unwrap();
        let coefficients = definition
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let dense = coefficients
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap()
            .to_vec();
        let product = (&coefficients)
            .matrix_multiplication(&coefficients)
            .write_result_to(NewObject)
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
        let mut vector = Vector::declare(axis.with_name("component").unwrap())
            .unwrap()
            .with_representation::<f64>()
            .unwrap();
        vector.with_initializer(vec![1_f64, 2., 3., 4.]).unwrap();
        let vector = vector
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let action = (&coefficients)
            .matrix_vector_multiplication(&vector)
            .write_result_to(NewObject)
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
    let axis = Axis::with_length(1_000_000)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let mut definition = Matrix::declare(axis.clone(), axis.with_name("column").unwrap()).unwrap();
    definition
        .with_initializer(initialization::canonical_entries(
            Storage::Diagonal,
            initialization::constant(staged_math::real!(2)),
        ))
        .unwrap();
    let values = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let product = (&values)
        .matrix_multiplication(&values)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(product.storage(), Storage::Diagonal);
    assert_eq!(context.resident_bytes(), 8_000_000);
    let mut right = Vector::declare(axis).unwrap();
    right.with_initializer(initialization::ones()).unwrap();
    let right = right
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let solution = (&values)
        .lower_triangular_solve(&right)
        .write_result_to(NewObject)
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
                let axis = Axis::with_integer_indices(-1..=1)
                    .and_then(|declared_axis| declared_axis.with_name("equation"))
                    .unwrap();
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
                let mut operator =
                    Matrix::declare(axis.clone(), axis.with_name("unknown").unwrap())
                        .unwrap()
                        .with_representation::<$native>()
                        .unwrap();
                operator
                    .with_initializer(initialization::canonical_entries(
                        if upper {
                            Storage::UpperTriangular
                        } else {
                            Storage::LowerTriangular
                        },
                        entries,
                    ))
                    .unwrap();
                let expected = [value(1.), value(2.), value(3.)];
                let dense = operator
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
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
                let mut right = Vector::declare(axis)
                    .unwrap()
                    .with_representation::<$native>()
                    .unwrap();
                right.with_initializer(rhs).unwrap();
                let solution = if upper {
                    (&operator)
                        .upper_triangular_solve(&right)
                        .write_result_to(NewObject)
                } else {
                    (&operator)
                        .lower_triangular_solve(&right)
                        .write_result_to(NewObject)
                }
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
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
    let axis = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let mut singular = Matrix::declare(axis.clone(), axis.with_name("column").unwrap()).unwrap();
    singular.with_initializer(initialization::zeros()).unwrap();
    let singular = singular
        .with_storage(Storage::StrictUpperTriangular)
        .unwrap();
    let mut right = Vector::declare(axis).unwrap();
    right.with_initializer(initialization::ones()).unwrap();
    let solve = (&singular)
        .upper_triangular_solve(&right)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        solve
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn direct_canonical_products_validate_overflow_and_preserve_ordered_zero_bits() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! overflow {
        ($native:ty,$maximum:expr) => {{
            let row = Axis::with_length(1)
                .and_then(|declared_axis| declared_axis.with_name("row"))
                .unwrap();
            let mut operator = Matrix::declare(row.clone(), row.with_name("column").unwrap())
                .unwrap()
                .with_representation::<$native>()
                .unwrap();
            operator
                .with_initializer(initialization::canonical_entries(
                    Storage::Diagonal,
                    vec![$maximum],
                ))
                .unwrap();
            let operator = operator
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut two = Vector::declare(row)
                .unwrap()
                .with_representation::<$native>()
                .unwrap();
            two.with_initializer(vec![2 as $native]).unwrap();
            let two = two
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let error = (&operator)
                .matrix_vector_multiplication(&two)
                .write_result_to(NewObject)
                .err()
                .unwrap();
            assert_eq!(error.kind(), ErrorKind::Overflow);
            assert_eq!(
                operator
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[$maximum]
            );
            assert_eq!(
                (&operator)
                    .matrix_multiplication(&operator)
                    .write_result_to(NewObject)
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Overflow
            );
        }};
    }
    overflow!(f32, f32::MAX);
    overflow!(f64, f64::MAX);
    overflow!(i8, i8::MAX);
    overflow!(u128, u128::MAX);
    let row = Axis::with_length(1)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let mut operator = Matrix::declare(row.clone(), row.with_name("column").unwrap())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    operator
        .with_initializer(initialization::canonical_entries(
            Storage::Diagonal,
            vec![-0_f64],
        ))
        .unwrap();
    let operator = operator
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut one = Vector::declare(row)
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    one.with_initializer(vec![1_f64]).unwrap();
    let one = one
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let result = (&operator)
        .matrix_vector_multiplication(&one)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        result.observe().unwrap().native_values::<f64>().unwrap()[0].to_bits(),
        0_f64.to_bits()
    );
}
