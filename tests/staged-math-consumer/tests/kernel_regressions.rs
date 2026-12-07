#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    execution::ExecutionContext,
    tensor::{Axis, Matrix, Storage, Tensor, Vector},
};

#[test]
fn grouped_contractions_preserve_native_fold_bits_and_late_failure_ownership() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let axis = |length, name| Axis::with_length(length).unwrap().with_name(name).unwrap();
            let a = (0..32)
                .map(|i| match i % 7 {
                    0 => -0.0 as $r,
                    1 => 0.0 as $r,
                    2 => <$r>::MIN_POSITIVE,
                    3 => -<$r>::MIN_POSITIVE,
                    4 => 1.1 as $r,
                    5 => -0.75 as $r,
                    _ => 3.5 as $r,
                })
                .collect::<Vec<_>>();
            let b = (0..48)
                .map(|i| match i % 5 {
                    0 => -0.0 as $r,
                    1 => 0.5 as $r,
                    2 => -0.25 as $r,
                    3 => 1.3 as $r,
                    _ => -2.0 as $r,
                })
                .collect::<Vec<_>>();
            let left_axes = [axis(2, "batch"), axis(2, "row"), axis(8, "term")];
            let right_axes = [axis(2, "draw"), axis(8, "contract"), axis(3, "column")];
            let mut left = Tensor::declare(left_axes.clone())
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
            left.with_initializer(a.clone()).unwrap();
            let left = left
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut right = Tensor::declare(right_axes.clone())
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
            right.with_initializer(b.clone()).unwrap();
            let right = right
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let actual = (&left)
                .batched_contraction(&right, [("term", "contract")], [("batch", "draw")])
                .write_result_to(NewObject)
                .unwrap();
            let mut expected = Vec::new();
            for batch in 0..2 {
                for row in 0..2 {
                    for column in 0..3 {
                        let mut sum = 0.0 as $r;
                        for term in 0..8 {
                            sum += a[(batch * 2 + row) * 8 + term]
                                * b[(batch * 8 + term) * 3 + column];
                        }
                        expected.push(sum.to_bits());
                    }
                }
            }
            assert_eq!(
                actual
                    .observe()
                    .unwrap()
                    .native_values::<$r>()
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
            );
            let actual = (&left)
                .contraction(&right, [("row", "draw"), ("term", "contract")])
                .write_result_to(NewObject)
                .unwrap();
            let mut expected = Vec::new();
            for batch in 0..2 {
                for column in 0..3 {
                    let mut sum = 0.0 as $r;
                    for term in 0..16 {
                        sum += a[batch * 16 + term] * b[term * 3 + column];
                    }
                    expected.push(sum.to_bits());
                }
            }
            assert_eq!(
                actual
                    .observe()
                    .unwrap()
                    .native_values::<$r>()
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
            );
            let actual = (&left)
                .contraction(&right, [("batch", "draw"), ("term", "contract")])
                .write_result_to(NewObject)
                .unwrap();
            let mut expected = Vec::new();
            for row in 0..2 {
                for column in 0..3 {
                    let mut sum = 0.0 as $r;
                    for batch in 0..2 {
                        for term in 0..8 {
                            sum += a[(batch * 2 + row) * 8 + term]
                                * b[(batch * 8 + term) * 3 + column];
                        }
                    }
                    expected.push(sum.to_bits());
                }
            }
            assert_eq!(
                actual
                    .observe()
                    .unwrap()
                    .native_values::<$r>()
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
            );
            let mut a = vec![0.0 as $r; 32];
            a[31] = <$r>::MAX;
            let mut b = vec![1.0 as $r; 48];
            b[47] = 2.0 as $r;
            let mut left = Tensor::declare(left_axes)
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
            left.with_initializer(a.clone()).unwrap();
            let left = left
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut right = Tensor::declare(right_axes)
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
            right.with_initializer(b).unwrap();
            let right = right
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let bytes = context.resident_bytes();
            assert_eq!(
                (&left)
                    .batched_contraction(&right, [("term", "contract")], [("batch", "draw")])
                    .write_result_to(NewObject)
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Overflow
            );
            assert_eq!(left.observe().unwrap().native_values::<$r>().unwrap(), a);
            assert_eq!(
                (&left)
                    .contraction(&right, [("batch", "draw"), ("term", "contract")])
                    .write_result_to(NewObject)
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Overflow
            );
            assert_eq!(context.resident_bytes(), bytes);
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn separated_arguments_and_permuted_broadcasting_cover_every_numeric_width() {
    use staged_math::scalar::ComplexValue;
    let context = ExecutionContext::cpu().unwrap();
    let storages = [
        Storage::Dense,
        #[cfg(feature = "sparse")]
        Storage::Sparse,
    ];
    macro_rules! check {
        ($r:ty,$value:expr) => {{
            let value = $value;
            for storage in storages {
                let axis =
                    |length, name| Axis::with_length(length).unwrap().with_name(name).unwrap();
                let a = (0..12)
                    .map(|i| value((i % 3 + 1) as u8))
                    .collect::<Vec<_>>();
                let b = (0..12)
                    .map(|i| value((i % 4 + 1) as u8))
                    .collect::<Vec<_>>();
                let mut left =
                    Tensor::declare([axis(2, "sample"), axis(2, "free"), axis(3, "term")])
                        .unwrap()
                        .with_representation::<$r>()
                        .unwrap();
                left.with_initializer(a.clone()).unwrap();
                let left = left
                    .with_storage(storage)
                    .unwrap()
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let mut right =
                    Tensor::declare([axis(2, "draw"), axis(3, "contract"), axis(2, "column")])
                        .unwrap()
                        .with_representation::<$r>()
                        .unwrap();
                right.with_initializer(b.clone()).unwrap();
                let right = right
                    .with_storage(storage)
                    .unwrap()
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let actual = (&left)
                    .contraction(&right, [("sample", "draw"), ("term", "contract")])
                    .write_result_to(NewObject)
                    .unwrap();
                let mut expected = Vec::new();
                for free in 0..2 {
                    for column in 0..2 {
                        let mut sum = value(0);
                        for sample in 0..2 {
                            for term in 0..3 {
                                sum += a[(sample * 2 + free) * 3 + term]
                                    * b[(sample * 3 + term) * 2 + column];
                            }
                        }
                        expected.push(sum);
                    }
                }
                assert_eq!(
                    actual.observe().unwrap().native_values::<$r>().unwrap(),
                    expected
                );
                let actual = (&left)
                    .axis_summation(["sample", "term"])
                    .write_result_to(NewObject)
                    .unwrap();
                let mut expected = Vec::new();
                for free in 0..2 {
                    let mut sum = value(0);
                    for sample in 0..2 {
                        for term in 0..3 {
                            sum += a[(sample * 2 + free) * 3 + term];
                        }
                    }
                    expected.push(sum);
                }
                assert_eq!(
                    actual.observe().unwrap().native_values::<$r>().unwrap(),
                    expected
                );
                let actual = (&left)
                    .broadcasting(
                        [
                            axis(2, "copy"),
                            axis(3, "term"),
                            axis(2, "sample"),
                            axis(2, "free"),
                        ],
                        ["sample", "free", "term"],
                    )
                    .write_result_to(NewObject)
                    .unwrap();
                let mut expected = Vec::new();
                for _ in 0..2 {
                    for term in 0..3 {
                        for sample in 0..2 {
                            for free in 0..2 {
                                expected.push(a[(sample * 2 + free) * 3 + term]);
                            }
                        }
                    }
                }
                assert_eq!(
                    actual.observe().unwrap().native_values::<$r>().unwrap(),
                    expected
                );
            }
        }};
    }
    macro_rules! integers{($($r:ty),*)=>{$(check!($r,|n:u8|n as $r);)*};}
    integers!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    check!(f32, |n: u8| n as f32);
    check!(f64, |n: u8| n as f64);
    check!(ComplexValue<f32>, |n: u8| ComplexValue::new(
        n as f32,
        (n % 3) as f32
    ));
    check!(ComplexValue<f64>, |n: u8| ComplexValue::new(
        n as f64,
        (n % 3) as f64
    ));
}

#[cfg(feature = "algorithms")]
#[test]
fn qualified_banded_solvers_cover_all_field_precisions_and_source_formats() {
    use staged_math::scalar::ComplexValue;
    let context = ExecutionContext::cpu().unwrap();
    let storages = [
        Storage::Dense,
        #[cfg(feature = "sparse")]
        Storage::Sparse,
    ];
    macro_rules! check {
        ($r:ty,$value:expr,$magnitude:expr,$tolerance:expr) => {{
            let value = $value;
            let magnitude = $magnitude;
            let size = 16;
            let expected = (0..size)
                .map(|i| value(0.5 + (i % 3) as f64 / 4., (i % 3) as f64 / 8. - 0.125))
                .collect::<Vec<_>>();
            for upper in [false, true] {
                let mut coefficients = vec![value(0., 0.); size * size];
                for row in 0..size {
                    for column in 0..size {
                        coefficients[row * size + column] = if row == column {
                            value(2., 0.)
                        } else if (upper && column == row + 1) || (!upper && row == column + 1) {
                            value(0.25, 0.125)
                        } else if (upper && column == row + 2) || (!upper && row == column + 2) {
                            value(-0.125, 0.)
                        } else {
                            value(0., 0.)
                        };
                    }
                }
                let rhs = (0..size)
                    .map(|row| {
                        (0..size).fold(value(0., 0.), |sum, column| {
                            sum + coefficients[row * size + column] * expected[column]
                        })
                    })
                    .collect::<Vec<_>>();
                for storage in storages {
                    let indices = Axis::with_length(size).unwrap();
                    let mut operator = Matrix::declare(indices.clone(), indices.clone())
                        .unwrap()
                        .with_representation::<$r>()
                        .unwrap();
                    operator.with_initializer(coefficients.clone()).unwrap();
                    let operator = operator
                        .with_storage(storage)
                        .unwrap()
                        .prepare(&context)
                        .and_then(|prepared| prepared.instantiate())
                        .unwrap();
                    let mut right = Vector::declare(indices)
                        .unwrap()
                        .with_representation::<$r>()
                        .unwrap();
                    right.with_initializer(rhs.clone()).unwrap();
                    let right = right
                        .prepare(&context)
                        .and_then(|prepared| prepared.instantiate())
                        .unwrap();
                    for _ in 0..2 {
                        let solution = if upper {
                            (&operator)
                                .upper_triangular_solve(&right)
                                .write_result_to(NewObject)
                        } else {
                            (&operator)
                                .lower_triangular_solve(&right)
                                .write_result_to(NewObject)
                        }
                        .unwrap();
                        for (&actual, &expected) in solution
                            .observe()
                            .unwrap()
                            .native_values::<$r>()
                            .unwrap()
                            .iter()
                            .zip(&expected)
                        {
                            assert!(magnitude(actual - expected) < $tolerance);
                        }
                    }
                    let least = (&operator)
                        .least_squares(&right)
                        .with_dense_workspace()
                        .write_result_to(NewObject)
                        .unwrap();
                    for (&actual, &expected) in least
                        .observe()
                        .unwrap()
                        .native_values::<$r>()
                        .unwrap()
                        .iter()
                        .zip(&expected)
                    {
                        assert!(magnitude(actual - expected) < $tolerance);
                    }
                    let factors = (&operator)
                        .lu_factorization()
                        .with_dense_workspace()
                        .write_result_to(NewObject)
                        .unwrap();
                    let solution = (&factors)
                        .linear_solve(&right)
                        .write_result_to(NewObject)
                        .unwrap();
                    for (&actual, &expected) in solution
                        .observe()
                        .unwrap()
                        .native_values::<$r>()
                        .unwrap()
                        .iter()
                        .zip(&expected)
                    {
                        assert!(magnitude(actual - expected) < $tolerance);
                    }
                    assert_eq!(operator.storage(), storage);
                }
            }
        }};
    }
    check!(
        f32,
        |re, _| re as f32,
        |v: f32| v.abs(),
        128. * f32::EPSILON
    );
    check!(f64, |re, _| re, |v: f64| v.abs(), 128. * f64::EPSILON);
    check!(
        ComplexValue<f32>,
        |re, im| ComplexValue::new(re as f32, im as f32),
        |v: ComplexValue<f32>| v.norm(),
        256. * f32::EPSILON
    );
    check!(
        ComplexValue<f64>,
        |re, im| ComplexValue::new(re, im),
        |v: ComplexValue<f64>| v.norm(),
        256. * f64::EPSILON
    );
}

#[cfg(feature = "algorithms")]
#[test]
fn matrix_qualification_caches_cannot_hide_changed_structure_or_symmetry() {
    use staged_math::scalar::ComplexValue;
    let context = ExecutionContext::cpu().unwrap();
    let storages = [
        Storage::Dense,
        #[cfg(feature = "sparse")]
        Storage::Sparse,
    ];
    macro_rules! check {
        ($r:ty,$value:expr) => {{
            let value = $value;
            for storage in storages {
                let indices = Axis::with_length(2).unwrap();
                let mut operator = Matrix::declare(indices.clone(), indices.clone())
                    .unwrap()
                    .with_representation::<$r>()
                    .unwrap();
                operator
                    .with_initializer(vec![value(2.), value(0.), value(0.25), value(2.)])
                    .unwrap();
                let mut operator = operator
                    .with_storage(storage)
                    .unwrap()
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let mut right = Vector::declare(indices)
                    .unwrap()
                    .with_representation::<$r>()
                    .unwrap();
                right.with_initializer(vec![value(1.), value(1.)]).unwrap();
                let right = right
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let solution = (&operator)
                    .lower_triangular_solve(&right)
                    .write_result_to(NewObject)
                    .unwrap();
                assert_eq!(
                    solution.observe().unwrap().native_values::<$r>().unwrap(),
                    [value(0.5), value(0.4375)]
                );
                operator.write_native_element(1, 2, value(1.)).unwrap();
                assert_eq!(
                    (&operator)
                        .lower_triangular_solve(&right)
                        .write_result_to(NewObject)
                        .err()
                        .unwrap()
                        .kind(),
                    ErrorKind::Domain
                );
                operator.write_native_element(1, 2, value(0.)).unwrap();
                let _ = (&operator)
                    .lower_triangular_solve(&right)
                    .write_result_to(NewObject)
                    .unwrap();
                operator.write_native_element(2, 2, value(0.)).unwrap();
                assert_eq!(
                    (&operator)
                        .lower_triangular_solve(&right)
                        .write_result_to(NewObject)
                        .err()
                        .unwrap()
                        .kind(),
                    ErrorKind::Domain
                );
                operator
                    .write_native_values(&[value(4.), value(1.), value(1.), value(3.)])
                    .unwrap();
                let _ = (&operator)
                    .positive_definite_solve(&right)
                    .with_dense_workspace()
                    .write_result_to(NewObject)
                    .unwrap();
                operator.write_native_element(1, 2, value(2.)).unwrap();
                assert_eq!(
                    (&operator)
                        .positive_definite_solve(&right)
                        .with_dense_workspace()
                        .write_result_to(NewObject)
                        .err()
                        .unwrap()
                        .kind(),
                    ErrorKind::Domain
                );
                operator
                    .write_native_values(&[value(4.), value(1.), value(1.), value(3.)])
                    .unwrap();
                let _ = (&operator)
                    .positive_definite_solve(&right)
                    .with_dense_workspace()
                    .write_result_to(NewObject)
                    .unwrap();
            }
        }};
    }
    check!(f32, |n| n as f32);
    check!(f64, |n| n);
    check!(ComplexValue<f32>, |n| ComplexValue::new(n as f32, 0.));
    check!(ComplexValue<f64>, |n| ComplexValue::new(n, 0.));
}

#[test]
fn numerical_owner_facts_are_invalidated_by_every_native_write_path() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let axes = [
                Axis::with_length(2).unwrap().with_name("row").unwrap(),
                Axis::with_length(8)
                    .unwrap()
                    .with_name("component")
                    .unwrap(),
            ];
            let mut source = Tensor::declare(axes.clone())
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
            source.with_initializer(vec![2.0 as $r; 16]).unwrap();
            let mut source = source
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let norms = |source: &staged_math::tensor::TensorState| {
                source
                    .axis_euclidean_norms("component")
                    .write_result_to(NewObject.codomain::<staged_math::domain::Real>())
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_values::<$r>()
                    .unwrap()
                    .to_vec()
            };
            assert!(norms(&source).iter().all(|value| *value > 1.0 as $r));
            let tiny = <$r>::MIN_POSITIVE;
            let expected = tiny * (8.0 as $r).sqrt();
            source.write_native_values(&[tiny; 16]).unwrap();
            for actual in norms(&source) {
                assert!(((actual - expected) / expected).abs() < 16.0 as $r * <$r>::EPSILON);
            }
            source.write_native_values(&[2.0 as $r; 16]).unwrap();
            let _ = norms(&source);
            for row in 1..=2 {
                for component in 1..=8 {
                    source
                        .write_native_element(
                            [("row", row.into()), ("component", component.into())],
                            tiny,
                        )
                        .unwrap();
                }
            }
            for actual in norms(&source) {
                assert!(((actual - expected) / expected).abs() < 16.0 as $r * <$r>::EPSILON);
            }
            source.write_native_values(&[2.0 as $r; 16]).unwrap();
            let _ = norms(&source);
            let mut incoming = Tensor::declare(axes.clone())
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
            incoming.with_initializer(vec![tiny; 16]).unwrap();
            let incoming = incoming
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut zero = Tensor::declare(axes)
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
            zero.with_initializer(vec![0.0 as $r; 16]).unwrap();
            let zero = zero
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            (&incoming)
                .tensor_addition(&zero)
                .write_result_to(&mut source)
                .unwrap();
            let before = norms(&source);
            assert!(source.write_native_values(&[<$r>::NAN; 16]).is_err());
            assert_eq!(norms(&source), before);
            for actual in before {
                assert!(((actual - expected) / expected).abs() < 16.0 as $r * <$r>::EPSILON);
            }
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn real_batch_errors_keep_the_first_mathematical_index_and_destination() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($kind:ty) => {{
            let axis = Axis::with_integer_indices(-2..=1)
                .unwrap()
                .with_name("sample")
                .unwrap();
            let mut source = Tensor::declare([axis.clone()])
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            source
                .with_initializer(vec![1 as $kind, 2 as $kind, 3 as $kind, 4 as $kind])
                .unwrap();
            let source = source
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut divisor = Tensor::declare([axis.clone()])
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            divisor
                .with_initializer(vec![1 as $kind, 0 as $kind, 0 as $kind, 2 as $kind])
                .unwrap();
            let divisor = divisor
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut destination = Tensor::declare([axis])
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            destination.with_initializer(vec![7 as $kind; 4]).unwrap();
            let mut destination = destination
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let error = (&source)
                .entrywise_division(&divisor)
                .write_result_to(&mut destination)
                .err()
                .unwrap();
            assert_eq!(error.kind(), ErrorKind::Domain);
            assert!(error.to_string().contains("sample"), "{error}");
            assert_eq!(
                destination
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[7 as $kind; 4]
            );
            let mut negative = Tensor::declare([Axis::with_length(4).unwrap()])
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            negative
                .with_initializer(vec![1 as $kind, 4 as $kind, -1 as $kind, -4 as $kind])
                .unwrap();
            let negative = negative
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            assert_eq!(
                (&negative)
                    .square_root()
                    .write_result_to(NewObject)
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Domain
            );
            let mut extreme = Tensor::declare([Axis::with_length(2).unwrap()])
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            extreme
                .with_initializer(vec![<$kind>::MAX, 1 as $kind])
                .unwrap();
            let extreme = extreme
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            assert_eq!(
                (&extreme)
                    .hadamard_product(&extreme)
                    .write_result_to(NewObject)
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Overflow
            );
        }};
    }
    check!(f32);
    check!(f64);
}

#[cfg(feature = "sparse")]
#[test]
fn sparse_streams_and_matrix_products_preserve_zero_signs_and_ordered_cancellation() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($kind:ty) => {{
            let axis = Axis::with_length(4).unwrap();
            let mut source = Tensor::declare([axis.clone()])
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            source
                .with_initializer(vec![0 as $kind, -0.0 as $kind, 2 as $kind, 0 as $kind])
                .unwrap();
            let source = source
                .with_storage(Storage::Sparse)
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let copied = (&source)
                .independent_copy()
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(
                copied
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                vec![
                    (0 as $kind).to_bits(),
                    (-0.0 as $kind).to_bits(),
                    (2 as $kind).to_bits(),
                    (0 as $kind).to_bits()
                ]
            );
            let negated = (&source).negation().write_result_to(NewObject).unwrap();
            assert_eq!(
                negated
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                vec![
                    (-0.0 as $kind).to_bits(),
                    (0 as $kind).to_bits(),
                    (-2 as $kind).to_bits(),
                    (-0.0 as $kind).to_bits()
                ]
            );
            let mut source_values = vec![0 as $kind; 16];
            source_values[0] = 8 as $kind;
            source_values[1] = -8 as $kind;
            source_values[2] = 1 as $kind;
            source_values[5] = 2 as $kind;
            source_values[10] = 4 as $kind;
            source_values[15] = 8 as $kind;
            let mut coefficients = Matrix::declare(axis.clone(), axis.clone())
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            coefficients.with_initializer(source_values).unwrap();
            let coefficients = coefficients
                .with_storage(Storage::Sparse)
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut vector = Vector::declare(axis.clone())
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            vector.with_initializer(vec![1 as $kind; 4]).unwrap();
            let vector = vector
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let result = (&coefficients)
                .matrix_vector_multiplication(&vector)
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(
                result.observe().unwrap().native_values::<$kind>().unwrap(),
                &[1 as $kind, 2 as $kind, 4 as $kind, 8 as $kind]
            );
            let mut right = Matrix::declare(axis.clone(), axis.clone())
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            right.with_initializer(vec![1 as $kind; 16]).unwrap();
            let right = right
                .with_storage(Storage::Sparse)
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let product = (&coefficients)
                .matrix_multiplication(&right)
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(product.storage(), Storage::Sparse);
            assert_eq!(
                product.observe().unwrap().native_values::<$kind>().unwrap(),
                &[
                    1 as $kind, 1 as $kind, 1 as $kind, 1 as $kind, 2 as $kind, 2 as $kind,
                    2 as $kind, 2 as $kind, 4 as $kind, 4 as $kind, 4 as $kind, 4 as $kind,
                    8 as $kind, 8 as $kind, 8 as $kind, 8 as $kind
                ]
            );
            // CSR prefixes retain empty rows in a rectangular right operand.
            let mut left_rectangular =
                Matrix::declare(Axis::with_length(2).unwrap(), Axis::with_length(5).unwrap())
                    .unwrap()
                    .with_representation::<$kind>()
                    .unwrap();
            left_rectangular
                .with_initializer(vec![
                    1 as $kind,
                    -1 as $kind,
                    2 as $kind,
                    0 as $kind,
                    0 as $kind,
                    0 as $kind,
                    0 as $kind,
                    0 as $kind,
                    0 as $kind,
                    3 as $kind,
                ])
                .unwrap();
            let left_rectangular = left_rectangular
                .with_storage(Storage::Sparse)
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut right_rectangular =
                Matrix::declare(Axis::with_length(5).unwrap(), Axis::with_length(3).unwrap())
                    .unwrap()
                    .with_representation::<$kind>()
                    .unwrap();
            right_rectangular
                .with_initializer(vec![
                    1 as $kind,
                    0 as $kind,
                    -0.0 as $kind,
                    0 as $kind,
                    0 as $kind,
                    0 as $kind,
                    2 as $kind,
                    0 as $kind,
                    4 as $kind,
                    0 as $kind,
                    0 as $kind,
                    0 as $kind,
                    0 as $kind,
                    5 as $kind,
                    0 as $kind,
                ])
                .unwrap();
            let right_rectangular = right_rectangular
                .with_storage(Storage::Sparse)
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let rectangular_product = (&left_rectangular)
                .matrix_multiplication(&right_rectangular)
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(
                rectangular_product
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[
                    5 as $kind,
                    0 as $kind,
                    8 as $kind,
                    0 as $kind,
                    15 as $kind,
                    0 as $kind
                ]
            );
            drop((left_rectangular, right_rectangular, rectangular_product));
            drop((
                source,
                copied,
                negated,
                result,
                coefficients,
                vector,
                right,
                product,
            ));
            assert_eq!(context.resident_bytes(), 0);
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn normal_final_square_sum_cannot_hide_many_underflowing_components() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($kind:ty) => {{
            let large = <$kind>::MIN_POSITIVE.sqrt();
            let ratio = <$kind>::EPSILON.sqrt() / 2 as $kind;
            let small = large * ratio;
            assert_eq!(small * small, 0 as $kind);
            let count = 4096;
            let mut values = vec![small; count];
            values.push(large);
            let mut source = Tensor::declare([Axis::with_length(values.len()).unwrap()])
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            source.with_initializer(values).unwrap();
            let source = source
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let actual = (&source)
                .euclidean_norm()
                .write_result_to(NewObject.codomain::<staged_math::domain::Real>())
                .unwrap()
                .observe()
                .unwrap()
                .native_value::<$kind>()
                .unwrap();
            let expected = large * (1 as $kind + (count as $kind) * ratio * ratio).sqrt();
            assert!(
                (actual / expected - 1 as $kind).abs() < 8 as $kind * <$kind>::EPSILON,
                "actual={actual:?}, expected={expected:?}"
            );
            assert!(actual > large);
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn last_use_recycling_keeps_included_roots_and_independent_launches_unchanged() {
    use staged_math::execution::{CpuResources, ObjectCollection};
    macro_rules! check {
        ($kind:ty) => {{
            let length = 16;
            let context = ExecutionContext::builder()
                .cpu_resources(
                    CpuResources::process()
                        .unwrap()
                        .with_memory_limit(2 * length * std::mem::size_of::<$kind>()),
                )
                .build()
                .unwrap();
            let mut source = Tensor::declare([Axis::with_length(length).unwrap()])
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            source.with_initializer(vec![1 as $kind; length]).unwrap();
            let mut sum = source.clone();
            for _ in 0..64 {
                sum = (&sum)
                    .tensor_addition(&source)
                    .write_result_to(NewObject)
                    .unwrap();
            }
            let prepared = ObjectCollection::new()
                .include(&source)
                .include(&sum)
                .prepare(&context)
                .unwrap();
            for _ in 0..2 {
                let state = prepared.instantiate().unwrap();
                assert_eq!(
                    state
                        .observe(&source)
                        .unwrap()
                        .native_values::<$kind>()
                        .unwrap(),
                    &[1 as $kind; 16]
                );
                assert_eq!(
                    state
                        .observe(&sum)
                        .unwrap()
                        .native_values::<$kind>()
                        .unwrap(),
                    &[65 as $kind; 16]
                );
                assert_eq!(
                    context.resident_bytes(),
                    2 * length * std::mem::size_of::<$kind>()
                );
                drop(state);
                assert_eq!(context.resident_bytes(), 0);
            }
        }};
    }
    check!(f32);
    check!(f64);
}

#[cfg(feature = "sparse")]
#[test]
fn empty_scalar_division_still_requires_a_nonzero_divisor() {
    let context = ExecutionContext::cpu().unwrap();
    let mut zero = staged_math::scalar::Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    zero.with_initializer(0f32).unwrap();
    let zero = zero
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    for storage in [Storage::Dense, Storage::Sparse] {
        let mut empty = Tensor::declare([Axis::with_length(0).unwrap()])
            .unwrap()
            .with_representation::<f32>()
            .unwrap();
        empty.with_initializer(Vec::<f32>::new()).unwrap();
        let empty = empty
            .with_storage(storage)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        assert_eq!(
            (&empty)
                .scalar_division(&zero)
                .write_result_to(NewObject)
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Domain
        );
    }
}

#[cfg(all(feature = "algorithms", feature = "sparse"))]
#[test]
fn rectangular_transposes_preserve_complex_zero_signs_and_independent_owners() {
    use staged_math::scalar::ComplexValue;
    macro_rules! check {
        ($kind:ty) => {{
            let context = ExecutionContext::cpu().unwrap();
            let value = |re, im| ComplexValue::<$kind>::new(re, im);
            let original = vec![
                value(0., 0.),
                value(1., 2.),
                value(-0., 0.),
                value(3., -4.),
                value(0., -0.),
                value(5., 6.),
            ];
            let bits = |values: &[ComplexValue<$kind>]| {
                values
                    .iter()
                    .map(|v| (v.re.to_bits(), v.im.to_bits()))
                    .collect::<Vec<_>>()
            };
            for storage in [Storage::Dense, Storage::Sparse] {
                let mut definition =
                    Matrix::declare(Axis::with_length(2).unwrap(), Axis::with_length(3).unwrap())
                        .unwrap()
                        .with_representation::<ComplexValue<$kind>>()
                        .unwrap();
                definition.with_initializer(original.clone()).unwrap();
                let definition = definition.with_storage(storage).unwrap();
                let source = definition
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let mut transposed = (&source).transpose().write_result_to(NewObject).unwrap();
                let expected = [
                    original[0],
                    original[3],
                    original[1],
                    original[4],
                    original[2],
                    original[5],
                ];
                assert_eq!(
                    bits(
                        transposed
                            .observe()
                            .unwrap()
                            .native_values::<ComplexValue<$kind>>()
                            .unwrap()
                    ),
                    bits(&expected)
                );
                let adjoint = (&source)
                    .hermitian_transpose()
                    .write_result_to(NewObject)
                    .unwrap();
                assert_eq!(
                    bits(
                        adjoint
                            .observe()
                            .unwrap()
                            .native_values::<ComplexValue<$kind>>()
                            .unwrap()
                    ),
                    bits(&expected.map(|v| v.conj()))
                );
                let deferred = (&definition)
                    .hermitian_transpose()
                    .write_result_to(NewObject)
                    .unwrap()
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                assert_eq!(
                    bits(
                        deferred
                            .observe()
                            .unwrap()
                            .native_values::<ComplexValue<$kind>>()
                            .unwrap()
                    ),
                    bits(&expected.map(|v| v.conj()))
                );
                transposed.write_native_values(&[value(7., 8.); 6]).unwrap();
                assert_eq!(
                    bits(
                        source
                            .observe()
                            .unwrap()
                            .native_values::<ComplexValue<$kind>>()
                            .unwrap()
                    ),
                    bits(&original)
                );
            }
            for (rows, columns) in [(usize::MAX, 0), (0, usize::MAX)] {
                let mut source = Matrix::declare(
                    Axis::with_length(rows).unwrap(),
                    Axis::with_length(columns).unwrap(),
                )
                .unwrap()
                .with_representation::<ComplexValue<$kind>>()
                .unwrap();
                source
                    .with_initializer(Vec::<ComplexValue<$kind>>::new())
                    .unwrap();
                let source = source
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let transposed = (&source).transpose().write_result_to(NewObject).unwrap();
                let adjoint = (&source)
                    .hermitian_transpose()
                    .write_result_to(NewObject)
                    .unwrap();
                assert!(
                    transposed
                        .observe()
                        .unwrap()
                        .native_values::<ComplexValue<$kind>>()
                        .unwrap()
                        .is_empty()
                );
                assert!(
                    adjoint
                        .observe()
                        .unwrap()
                        .native_values::<ComplexValue<$kind>>()
                        .unwrap()
                        .is_empty()
                );
            }
            assert_eq!(context.resident_bytes(), 0);
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn zero_filled_allocation_keeps_every_native_representation_and_owner_independent() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($kind:ty,$zero:expr,$one:expr) => {{
            let mut tensor = Tensor::declare([Axis::with_length(3).unwrap()]).unwrap();
            tensor
                .with_initializer(staged_math::initialization::zeros())
                .unwrap();
            let tensor = tensor
                .with_representation::<$kind>()
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut copied = tensor.try_clone().unwrap();
            copied.write_native_values(&[$one, $zero, $zero]).unwrap();
            assert_eq!(
                tensor.observe().unwrap().native_values::<$kind>().unwrap(),
                &[$zero; 3]
            );
            assert_eq!(
                copied.observe().unwrap().native_values::<$kind>().unwrap(),
                &[$one, $zero, $zero]
            );
            let mut diagonal =
                Matrix::declare(Axis::with_length(3).unwrap(), Axis::with_length(3).unwrap())
                    .unwrap();
            diagonal
                .with_initializer(staged_math::initialization::zeros())
                .unwrap();
            let diagonal = diagonal
                .with_storage(Storage::Diagonal)
                .unwrap()
                .with_representation::<$kind>()
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            assert_eq!(
                diagonal
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[$zero; 9]
            );
            let mut zero_copy = diagonal.try_clone().unwrap();
            zero_copy
                .write_native_values(&[
                    $one, $zero, $zero, $zero, $zero, $zero, $zero, $zero, $zero,
                ])
                .unwrap();
            let written_copy = zero_copy.try_clone().unwrap();
            assert_eq!(
                written_copy
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[$one, $zero, $zero, $zero, $zero, $zero, $zero, $zero, $zero]
            );
            assert_eq!(
                diagonal
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[$zero; 9]
            );
            drop((zero_copy, written_copy));
            drop((tensor, copied, diagonal));
            assert_eq!(context.resident_bytes(), 0);
        }};
    }
    macro_rules! integer {($($kind:ty),*)=>{$(check!($kind,0 as $kind,1 as $kind);)*};}
    integer!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    check!(f32, 0f32, 1f32);
    check!(f64, 0f64, 1f64);
    check!(bool, false, true);
    check!(
        staged_math::scalar::ComplexValue<f32>,
        staged_math::scalar::ComplexValue::new(0f32, 0f32),
        staged_math::scalar::ComplexValue::new(1f32, 2f32)
    );
    check!(
        staged_math::scalar::ComplexValue<f64>,
        staged_math::scalar::ComplexValue::new(0f64, 0f64),
        staged_math::scalar::ComplexValue::new(1f64, 2f64)
    );
}

#[test]
fn vector_batches_preserve_ieee_bits_and_fail_atomically_across_chunks_and_tails() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($r:ty) => {{
            for length in [32, 33, 63, 64, 65, 257] {
                let axis = Axis::with_length(length).unwrap();
                let pattern = [
                    0.0 as $r,
                    -0.0 as $r,
                    <$r>::MIN_POSITIVE,
                    <$r>::from_bits(1),
                    1.0 as $r,
                    4.0 as $r,
                    0.25 as $r,
                    16.0 as $r,
                ];
                let values: Vec<$r> = (0..length).map(|i| pattern[i % pattern.len()]).collect();
                let mut source = Tensor::declare([axis.clone()])
                    .unwrap()
                    .with_representation::<$r>()
                    .unwrap();
                source.with_initializer(values.clone()).unwrap();
                let source = source
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let root = (&source).square_root().write_result_to(NewObject).unwrap();
                let negated = (&source).negation().write_result_to(NewObject).unwrap();
                let squared = (&source)
                    .squared_magnitude()
                    .write_result_to(NewObject)
                    .unwrap();
                for (result, reference) in [
                    (&root, values.iter().map(|x| x.sqrt()).collect::<Vec<_>>()),
                    (&negated, values.iter().map(|x| -x).collect::<Vec<_>>()),
                    (&squared, values.iter().map(|x| x * x).collect::<Vec<_>>()),
                ] {
                    assert_eq!(
                        result
                            .observe()
                            .unwrap()
                            .native_values::<$r>()
                            .unwrap()
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                        reference.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }
                let mut divisors = vec![1.0 as $r; length];
                divisors[length - 2] = 0.0;
                divisors[length - 1] = 0.0;
                let mut divisor = Tensor::declare([axis.clone()])
                    .unwrap()
                    .with_representation::<$r>()
                    .unwrap();
                divisor.with_initializer(divisors).unwrap();
                let divisor = divisor
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let mut destination = Tensor::declare([axis.clone()])
                    .unwrap()
                    .with_representation::<$r>()
                    .unwrap();
                destination
                    .with_initializer(vec![7.0 as $r; length])
                    .unwrap();
                let mut destination = destination
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                assert!(
                    (&source)
                        .entrywise_division(&divisor)
                        .write_result_to(&mut destination)
                        .is_err()
                );
                assert_eq!(
                    destination
                        .observe()
                        .unwrap()
                        .native_values::<$r>()
                        .unwrap(),
                    &vec![7.0 as $r; length]
                );
                let mut extreme = vec![1.0 as $r; length];
                extreme[length - 1] = <$r>::MAX;
                let extreme_values = extreme;
                let mut extreme = Tensor::declare([axis])
                    .unwrap()
                    .with_representation::<$r>()
                    .unwrap();
                extreme.with_initializer(extreme_values).unwrap();
                let extreme = extreme
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                assert!(
                    (&extreme)
                        .hadamard_product(&extreme)
                        .write_result_to(NewObject)
                        .is_err()
                );
            }
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn dense_batch_normalization_keeps_native_division_for_non_power_of_two_norms() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let mut values = vec![0.0 as $r; 257];
            values[0] = 3.0;
            values[256] = 4.0;
            let mut source = Vector::declare(Axis::with_length(257).unwrap())
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
            source.with_initializer(values.clone()).unwrap();
            let source = source
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let normalized = (&source)
                .euclidean_normalization()
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(
                normalized
                    .observe()
                    .unwrap()
                    .native_values::<$r>()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                values
                    .iter()
                    .map(|x| (x / 5.0 as $r).to_bits())
                    .collect::<Vec<_>>()
            );
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn tensor_products_preserve_zero_prefix_bits_across_vector_appends() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let pattern = [
                0.0 as $r,
                -0.0 as $r,
                2.0 as $r,
                -2.0 as $r,
                <$r>::MIN_POSITIVE,
                <$r>::from_bits(1),
                0.5 as $r,
                -0.5 as $r,
            ];
            let a: Vec<_> = (0..64).map(|i| pattern[i % 8]).collect();
            let b: Vec<_> = (0..33).map(|i| pattern[(i + 2) % 8]).collect();
            let mut left = Tensor::declare([Axis::with_length(a.len()).unwrap()])
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
            left.with_initializer(a.clone()).unwrap();
            let left = left
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut right = Tensor::declare([Axis::with_length(b.len()).unwrap()])
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
            right.with_initializer(b.clone()).unwrap();
            let right = right
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let result = (&left)
                .tensor_product(&right)
                .write_result_to(NewObject)
                .unwrap();
            let expected: Vec<_> = a
                .iter()
                .flat_map(|a| b.iter().map(move |b| (0.0 as $r + a * b).to_bits()))
                .collect();
            assert_eq!(
                result
                    .observe()
                    .unwrap()
                    .native_values::<$r>()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected
            );
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn leading_axis_reduction_replays_the_first_failing_mathematical_vector() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let mut source = Tensor::declare([
                Axis::with_length(4).unwrap().with_name("row").unwrap(),
                Axis::with_length(2).unwrap().with_name("column").unwrap(),
            ])
            .unwrap()
            .with_representation::<$r>()
            .unwrap();
            source
                .with_initializer(vec![
                    0.0 as $r,
                    <$r>::MAX,
                    0.0 as $r,
                    <$r>::MAX,
                    <$r>::MAX,
                    0.0 as $r,
                    <$r>::MAX,
                    0.0 as $r,
                ])
                .unwrap();
            let source = source
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let error = (&source)
                .axis_summation(["row"])
                .write_result_to(NewObject)
                .err()
                .unwrap();
            assert_eq!(error.kind(), ErrorKind::Overflow);
            let message = error.to_string();
            assert!(message.contains("row=4, column=1"), "{message}");
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn empty_broadcast_does_not_multiply_unused_enormous_dimensions() {
    let context = ExecutionContext::cpu().unwrap();
    let mut scalar = Tensor::declare([])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    scalar.with_initializer(vec![1.0_f32]).unwrap();
    let scalar = scalar
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let axes = [
        Axis::with_length(usize::MAX).unwrap(),
        Axis::with_length(2).unwrap(),
        Axis::with_length(0).unwrap(),
    ];
    let result = (&scalar)
        .broadcasting(axes, [] as [&str; 0])
        .write_result_to(NewObject)
        .unwrap();
    assert!(
        result
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap()
            .is_empty()
    );
}

#[cfg(all(feature = "algorithms", feature = "serde"))]
#[test]
fn hermitian_packing_preserves_the_exact_serialized_source_zero_signs() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let original = vec![4.0 as $r, 0.0 as $r, -0.0 as $r, 9.0 as $r];
            let mut matrix =
                Matrix::declare(Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap())
                    .unwrap()
                    .with_representation::<$r>()
                    .unwrap();
            matrix.with_initializer(original.clone()).unwrap();
            let matrix = matrix
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let factor = (&matrix)
                .cholesky_factorization()
                .write_result_to(NewObject)
                .unwrap();
            let mut bytes = Vec::new();
            factor
                .prepare_serialization_to(staged_math::serialization::writer(&mut bytes))
                .unwrap()
                .execute()
                .unwrap();
            let expected: Vec<u8> = original.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert!(bytes.ends_with(&expected));
        }};
    }
    check!(f32);
    check!(f64);
}

#[cfg(feature = "sparse")]
#[test]
fn small_sparse_products_keep_exact_size_heap_fallback_under_tight_admission() {
    macro_rules! check {
        ($r:ty) => {{
            let context = ExecutionContext::builder()
                .cpu_resources(
                    staged_math::execution::CpuResources::process()
                        .unwrap()
                        .with_memory_limit(512),
                )
                .build()
                .unwrap();
            let mut matrix =
                Matrix::declare(Axis::with_length(3).unwrap(), Axis::with_length(3).unwrap())
                    .unwrap()
                    .with_representation::<$r>()
                    .unwrap();
            matrix
                .with_initializer(vec![
                    2.0 as $r, 0.0 as $r, 0.0 as $r, 0.0 as $r, 3.0 as $r, 0.0 as $r, 0.0 as $r,
                    0.0 as $r, 4.0 as $r,
                ])
                .unwrap();
            let matrix = matrix
                .with_storage(Storage::Sparse)
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let product = (&matrix)
                .matrix_multiplication(&matrix)
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(product.storage(), Storage::Sparse);
            assert_eq!(
                product.observe().unwrap().native_values::<$r>().unwrap(),
                &[
                    4.0 as $r, 0.0 as $r, 0.0 as $r, 0.0 as $r, 9.0 as $r, 0.0 as $r, 0.0 as $r,
                    0.0 as $r, 16.0 as $r
                ]
            );
            assert!(context.resident_bytes() <= 512);
            drop((matrix, product));
            assert_eq!(context.resident_bytes(), 0);
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn long_f32_scaled_norms_do_not_stall_at_the_mantissa_count_limit() {
    let context = ExecutionContext::cpu().unwrap();
    let length = (1usize << 24) + (1usize << 16);
    let mut source = Tensor::declare([
        Axis::with_length(1).unwrap().with_name("row").unwrap(),
        Axis::with_length(length)
            .unwrap()
            .with_name("component")
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    source
        .with_initializer(vec![f32::MIN_POSITIVE; length])
        .unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let expected = (f32::MIN_POSITIVE as f64 * (length as f64).sqrt()) as f32;
    let norm = (&source)
        .euclidean_norm()
        .write_result_to(NewObject.codomain::<staged_math::domain::Real>())
        .unwrap()
        .observe()
        .unwrap()
        .native_value::<f32>()
        .unwrap();
    assert!(((norm - expected) / expected).abs() < 32.0 * f32::EPSILON);
    let norms = (&source)
        .axis_euclidean_norms("component")
        .write_result_to(NewObject.codomain::<staged_math::domain::Real>())
        .unwrap();
    let norm = norms.observe().unwrap().native_values::<f32>().unwrap()[0];
    assert!(((norm - expected) / expected).abs() < 32.0 * f32::EPSILON);
    drop(norms);
    let normalized = (&source)
        .axis_euclidean_normalization("component")
        .write_result_to(NewObject)
        .unwrap();
    let expected = (1.0_f64 / (length as f64).sqrt()) as f32;
    let last = normalized
        .observe_element([
            ("row", staged_math::tensor::Index::Integer(1)),
            (
                "component",
                staged_math::tensor::Index::Integer(length as i128),
            ),
        ])
        .unwrap()
        .native_value::<f32>()
        .unwrap();
    assert!(((last - expected) / expected).abs() < 32.0 * f32::EPSILON);
    drop((source, normalized));
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "sparse")]
#[test]
fn empty_sparse_owners_short_circuit_unused_dimension_products() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([
        Axis::with_length(usize::MAX).unwrap(),
        Axis::with_length(2).unwrap(),
        Axis::with_length(0).unwrap(),
    ])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    source.with_initializer(Vec::<f32>::new()).unwrap();
    let source = source
        .with_storage(Storage::Sparse)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let copied = source.try_clone().unwrap();
    assert!(
        copied
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap()
            .is_empty()
    );
    let sum = (&source).summation().write_result_to(NewObject).unwrap();
    assert_eq!(sum.observe().unwrap().native_value::<f32>().unwrap(), 0.0);
    drop((source, copied, sum));
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn rectangular_diagonal_owners_report_the_index_set_requirement() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($r:ty) => {{
            for (rows, columns) in [(5usize, 3usize), (3, 5), (0, 3), (3, 0)] {
                let mut source = Tensor::declare([
                    Axis::with_length(rows).unwrap(),
                    Axis::with_length(columns).unwrap(),
                ])
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
                source
                    .with_initializer(vec![0.0 as $r; rows * columns])
                    .unwrap();
                let declaration = source.with_storage(Storage::Diagonal).unwrap();
                let error = declaration.prepare(&context).err().unwrap();
                assert_eq!(error.kind(), ErrorKind::Indices);
                assert!(
                    error
                        .to_string()
                        .contains("row and column index sets must agree")
                );
            }
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn initialization_square_proofs_never_survive_native_writes() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($representation:ty) => {{
            let mut values = Tensor::declare([Axis::with_length(65).unwrap()])
                .unwrap()
                .with_representation::<$representation>()
                .unwrap();
            values
                .with_initializer(vec![2 as $representation; 65])
                .unwrap();
            let mut values = values
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let squares = (&values)
                .squared_magnitude()
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(
                squares
                    .observe()
                    .unwrap()
                    .native_values::<$representation>()
                    .unwrap(),
                &[4 as $representation; 65]
            );
            values
                .write_native_values(&[<$representation>::MAX; 65])
                .unwrap();
            let error = (&values)
                .squared_magnitude()
                .write_result_to(NewObject)
                .err()
                .expect("overflow must not be hidden by an initialization proof");
            assert_eq!(error.kind(), ErrorKind::Overflow);
            assert_eq!(
                values
                    .observe()
                    .unwrap()
                    .native_values::<$representation>()
                    .unwrap(),
                &[<$representation>::MAX; 65]
            );
            values
                .write_native_values(&[<$representation>::from_bits(1); 65])
                .unwrap();
            let tiny = (&values)
                .squared_magnitude()
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(
                tiny.observe()
                    .unwrap()
                    .native_values::<$representation>()
                    .unwrap(),
                &[0 as $representation; 65]
            );
        }};
    }
    check!(f32);
    check!(f64);
}
