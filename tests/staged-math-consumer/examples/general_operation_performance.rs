//! General index contractions and interleaved layouts, independently checked.
#[path = "support/context.rs"]
mod benchmark_context;
#[path = "support/measurement.rs"]
mod measurement;
use measurement::paired;
use staged_math::{
    MathematicalOperations, NewObject,
    tensor::{Axis, Storage, Tensor},
};
use std::hint::black_box;
fn axis(length: usize, name: &str) -> Axis {
    Axis::with_length(length).unwrap().with_name(name).unwrap()
}
macro_rules! profile {
    ($r:ty, $rows:expr) => {{
        let rows = $rows;
        let context = benchmark_context::benchmark_context();
        let values = (0..rows * 32)
            .map(|i| (i % 7) as $r / 4.0 as $r)
            .collect::<Vec<_>>();
        let right_values = (0..96)
            .map(|i| (i % 5) as $r / 8.0 as $r)
            .collect::<Vec<_>>();
        let mut source =
            Tensor::declare([axis(rows, "sample"), axis(4, "first"), axis(8, "second")])
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
        source.with_initializer(values.clone()).unwrap();
        let source = source
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let mut right = Tensor::declare([
            axis(4, "contract_first"),
            axis(8, "contract_second"),
            axis(3, "column"),
        ])
        .unwrap()
        .with_representation::<$r>()
        .unwrap();
        right.with_initializer(right_values.clone()).unwrap();
        let right = right
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let expected = || {
            let a = black_box(&values);
            let b = black_box(&right_values);
            let mut result = Vec::with_capacity(rows * 3);
            for row in 0..rows {
                for column in 0..3 {
                    let mut sum = 0.0 as $r;
                    for term in 0..32 {
                        sum += a[row * 32 + term] * b[term * 3 + column];
                    }
                    result.push(sum);
                }
            }
            result
        };
        let actual = (&source)
            .contraction(
                &right,
                [("first", "contract_first"), ("second", "contract_second")],
            )
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(
            actual.observe().unwrap().native_values::<$r>().unwrap(),
            expected()
        );
        paired(
            "multiple_axis_contraction",
            stringify!($r),
            rows,
            Storage::Dense,
            || {
                black_box(
                    (&source)
                        .contraction(
                            &right,
                            [("first", "contract_first"), ("second", "contract_second")],
                        )
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                black_box(expected());
            },
        );
        let batch_values = (0..rows * 24)
            .map(|i| (i % 5) as $r / 8.0 as $r)
            .collect::<Vec<_>>();
        let mut batch_right =
            Tensor::declare([axis(rows, "batch"), axis(8, "contract"), axis(3, "column")])
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
        batch_right.with_initializer(batch_values.clone()).unwrap();
        let batch_right = batch_right
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let expected = || {
            let a = black_box(&values);
            let b = black_box(&batch_values);
            let mut result = Vec::with_capacity(rows * 12);
            for batch in 0..rows {
                for row in 0..4 {
                    for column in 0..3 {
                        let mut sum = 0.0 as $r;
                        for term in 0..8 {
                            sum +=
                                a[batch * 32 + row * 8 + term] * b[batch * 24 + term * 3 + column];
                        }
                        result.push(sum);
                    }
                }
            }
            result
        };
        let actual = (&source)
            .batched_contraction(
                &batch_right,
                [("second", "contract")],
                [("sample", "batch")],
            )
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(
            actual.observe().unwrap().native_values::<$r>().unwrap(),
            expected()
        );
        paired(
            "batched_contraction",
            stringify!($r),
            rows,
            Storage::Dense,
            || {
                black_box(
                    (&source)
                        .batched_contraction(
                            &batch_right,
                            [("second", "contract")],
                            [("sample", "batch")],
                        )
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                black_box(expected());
            },
        );

        let expected = || {
            let a = black_box(&values);
            let b = black_box(&batch_values);
            let mut result = Vec::with_capacity(12);
            for first in 0..4 {
                for column in 0..3 {
                    let mut sum = 0.0 as $r;
                    for batch in 0..rows {
                        for term in 0..8 {
                            sum += a[(batch * 4 + first) * 8 + term]
                                * b[(batch * 8 + term) * 3 + column];
                        }
                    }
                    result.push(sum);
                }
            }
            result
        };
        let actual = (&source)
            .contraction(&batch_right, [("sample", "batch"), ("second", "contract")])
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(
            actual.observe().unwrap().native_values::<$r>().unwrap(),
            expected()
        );
        paired(
            "contraction_nonconsecutive",
            stringify!($r),
            rows,
            Storage::Dense,
            || {
                black_box(
                    (&source)
                        .contraction(&batch_right, [("sample", "batch"), ("second", "contract")])
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                black_box(expected());
            },
        );
        let expected = || {
            let a = black_box(&values);
            let mut result = Vec::with_capacity(4);
            for first in 0..4 {
                let mut sum = 0.0 as $r;
                for batch in 0..rows {
                    for term in 0..8 {
                        sum += a[(batch * 4 + first) * 8 + term];
                    }
                }
                result.push(sum);
            }
            result
        };
        let actual = (&source)
            .axis_summation(["sample", "second"])
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(
            actual.observe().unwrap().native_values::<$r>().unwrap(),
            expected()
        );
        paired(
            "axis_summation_nonconsecutive",
            stringify!($r),
            rows,
            Storage::Dense,
            || {
                black_box(
                    (&source)
                        .axis_summation(["sample", "second"])
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                black_box(expected());
            },
        );
        let expected = || {
            let a = black_box(&values);
            let mut result = Vec::with_capacity(rows * 8);
            for row in 0..rows {
                for component in 0..8 {
                    let mut sum = 0.0 as $r;
                    for term in 0..4 {
                        sum += a[row * 32 + term * 8 + component];
                    }
                    result.push(sum);
                }
            }
            result
        };
        let actual = (&source)
            .axis_summation(["first"])
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(
            actual.observe().unwrap().native_values::<$r>().unwrap(),
            expected()
        );
        paired(
            "interleaved_axis_summation",
            stringify!($r),
            rows,
            Storage::Dense,
            || {
                black_box(
                    (&source)
                        .axis_summation(["first"])
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                black_box(expected());
            },
        );
        let expected = || {
            let a = black_box(&values);
            let mut result = Vec::with_capacity(rows * 32);
            for first in 0..4 {
                for row in 0..rows {
                    result.extend_from_slice(&a[row * 32 + first * 8..row * 32 + first * 8 + 8]);
                }
            }
            result
        };
        let actual = (&source)
            .axis_permutation(["first", "sample", "second"])
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(
            actual.observe().unwrap().native_values::<$r>().unwrap(),
            expected()
        );
        paired(
            "three_axis_permutation",
            stringify!($r),
            rows,
            Storage::Dense,
            || {
                black_box(
                    (&source)
                        .axis_permutation(["first", "sample", "second"])
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                black_box(expected());
            },
        );
    }};
}

macro_rules! triangular {
    ($r:ty, $dimension:expr) => {{
        use staged_math::tensor::{Matrix, Vector};
        let dimension = $dimension;
        let context = benchmark_context::benchmark_context();
        let indices = Axis::with_length(dimension).unwrap();
        let rhs = vec![1.0 as $r; dimension];
        let mut right = Vector::declare(indices.clone())
            .unwrap()
            .with_representation::<$r>()
            .unwrap();
        right.with_initializer(rhs.clone()).unwrap();
        let right = right
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let native_rhs = nalgebra::DVector::<$r>::from_vec(rhs);
        for upper in [false, true] {
            let coefficients = (0..dimension * dimension)
                .map(|i| {
                    let row = i / dimension;
                    let column = i % dimension;
                    if row == column {
                        2.0 as $r
                    } else if (upper && column == row + 1) || (!upper && row == column + 1) {
                        0.25 as $r
                    } else {
                        0.0 as $r
                    }
                })
                .collect::<Vec<_>>();
            let native =
                nalgebra::DMatrix::<$r>::from_row_slice(dimension, dimension, &coefficients);
            for storage in [Storage::Dense, Storage::Sparse] {
                let mut source = Matrix::declare(indices.clone(), indices.clone()).unwrap();
                source.with_initializer(coefficients.clone()).unwrap();
                let source = source
                    .with_storage(storage)
                    .unwrap()
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let compute = || {
                    if upper {
                        (&source)
                            .upper_triangular_solve(&right)
                            .write_result_to(NewObject)
                            .unwrap()
                    } else {
                        (&source)
                            .lower_triangular_solve(&right)
                            .write_result_to(NewObject)
                            .unwrap()
                    }
                };
                let reference = || {
                    if upper {
                        black_box(&native)
                            .solve_upper_triangular(black_box(&native_rhs))
                            .unwrap()
                    } else {
                        black_box(&native)
                            .solve_lower_triangular(black_box(&native_rhs))
                            .unwrap()
                    }
                };
                let result = compute();
                let expected = reference();
                for (actual, expected) in result
                    .observe()
                    .unwrap()
                    .native_values::<$r>()
                    .unwrap()
                    .iter()
                    .zip(expected.iter())
                {
                    assert!((*actual - *expected).abs() < 64.0 as $r * <$r>::EPSILON);
                }
                paired(
                    if upper {
                        "upper_triangular_solve"
                    } else {
                        "lower_triangular_solve"
                    },
                    stringify!($r),
                    dimension,
                    storage,
                    || {
                        black_box(compute());
                    },
                    || {
                        black_box(reference());
                    },
                );
            }
        }
    }};
}
macro_rules! coordinates {
    ($r:ty,$dimension:expr) => {{
        use staged_math::{structure::CoordinateSpace, tensor::Matrix};
        let dimension = $dimension;
        let context = benchmark_context::benchmark_context();
        let from = CoordinateSpace::declare(axis(dimension, "coefficients"));
        let to = CoordinateSpace::declare(axis(dimension, "coordinates"));
        let values = (0..dimension * dimension)
            .map(|i| {
                if i / dimension == i % dimension {
                    4.0 as $r
                } else if (i / dimension).abs_diff(i % dimension) == 1 {
                    0.25 as $r
                } else {
                    0.0 as $r
                }
            })
            .collect::<Vec<_>>();
        let mut matrix =
            Matrix::declare(to.coordinate_axis().clone(), from.coordinate_axis().clone())
                .unwrap()
                .with_representation::<$r>()
                .unwrap();
        matrix.with_initializer(values.clone()).unwrap();
        let map = {
            let mut coordinate_map =
                staged_math::algorithm::coordinates::LinearMap::declare(from.clone(), to.clone())
                    .unwrap();
            coordinate_map.with_initializer(&matrix).unwrap();
            coordinate_map
        };
        let basis = (|| -> staged_math::Result<staged_math::algorithm::coordinates::Basis> {
            let map = &map;
            let mut result = staged_math::algorithm::coordinates::Basis::declare(
                map.source_space().clone(),
                map.target_space().clone(),
            )?;
            result.with_initializer(map.coefficients())?;
            Ok(result)
        })()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
        let map = map
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let mut coefficients = staged_math::tensor::Vector::declare(from.coordinate_axis().clone())
            .unwrap()
            .with_representation::<$r>()
            .unwrap();
        coefficients
            .with_initializer(vec![1.0 as $r; dimension])
            .unwrap();
        let coefficients = coefficients
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let native = nalgebra::DMatrix::<$r>::from_row_slice(dimension, dimension, &values);
        let native_vector = nalgebra::DVector::<$r>::from_element(dimension, 1.0 as $r);
        let physical = (&map)
            .linear_transformation(&coefficients)
            .write_result_to(NewObject)
            .unwrap();
        let expected = &native * &native_vector;
        for (actual, expected) in physical
            .observe()
            .unwrap()
            .native_values::<$r>()
            .unwrap()
            .iter()
            .zip(expected.iter())
        {
            assert!((*actual - *expected).abs() < 64.0 as $r * <$r>::EPSILON);
        }
        paired(
            "linear_transformation",
            stringify!($r),
            dimension,
            Storage::Dense,
            || {
                black_box(
                    (&map)
                        .linear_transformation(&coefficients)
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                black_box(black_box(&native) * black_box(&native_vector));
            },
        );
        paired(
            "basis_linear_combination",
            stringify!($r),
            dimension,
            Storage::Dense,
            || {
                black_box(
                    (&basis)
                        .linear_combination(&coefficients)
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                black_box(black_box(&native) * black_box(&native_vector));
            },
        );
        let factors = native.clone().col_piv_qr();
        let recovered = (&basis)
            .coordinates_in_basis(&physical)
            .write_result_to(NewObject)
            .unwrap();
        for actual in recovered.observe().unwrap().native_values::<$r>().unwrap() {
            assert!((*actual - 1.0 as $r).abs() < 128.0 as $r * <$r>::EPSILON);
        }
        paired(
            "coordinates_in_basis",
            stringify!($r),
            dimension,
            Storage::Dense,
            || {
                black_box(
                    (&basis)
                        .coordinates_in_basis(&physical)
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                black_box(factors.solve(black_box(&expected)).unwrap());
            },
        );
    }};
}

macro_rules! complex_transforms {
    ($r:ty,$length:expr) => {{
        use staged_math::{algorithm::fourier::FourierNormalization, scalar::ComplexValue};
        let length = $length;
        let context = benchmark_context::benchmark_context();
        let indices = axis(length, "sample");
        let values = (0..length)
            .map(|i| ComplexValue::new((i % 7) as $r / 4.0 as $r, (i % 5) as $r / 8.0 as $r))
            .collect::<Vec<_>>();
        let mut source = Tensor::declare([indices.clone()])
            .unwrap()
            .with_representation::<staged_math::scalar::ComplexValue<$r>>()
            .unwrap();
        source.with_initializer(values.clone()).unwrap();
        let source = source
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        for inverse in [false, true] {
            let compute = || {
                if inverse {
                    (&source)
                        .inverse_discrete_fourier_transform(
                            "sample",
                            indices.clone(),
                            FourierNormalization::Unnormalized,
                        )
                        .write_result_to(NewObject)
                        .unwrap()
                } else {
                    (&source)
                        .discrete_fourier_transform(
                            "sample",
                            indices.clone(),
                            FourierNormalization::Unnormalized,
                        )
                        .write_result_to(NewObject)
                        .unwrap()
                }
            };
            let reference = || {
                let mut planner = rustfft::FftPlanner::<$r>::new();
                let plan = if inverse {
                    planner.plan_fft_inverse(length)
                } else {
                    planner.plan_fft_forward(length)
                };
                let mut output = black_box(&values).clone();
                let mut scratch =
                    vec![ComplexValue::new(0.0 as $r, 0.0 as $r); plan.get_inplace_scratch_len()];
                plan.process_with_scratch(&mut output, &mut scratch);
                output
            };
            let expected = reference();
            let actual = compute();
            for (actual, expected) in actual
                .observe()
                .unwrap()
                .native_values::<ComplexValue<$r>>()
                .unwrap()
                .iter()
                .zip(expected)
            {
                assert!((*actual - expected).norm() < 128.0 as $r * <$r>::EPSILON * length as $r);
            }
            paired(
                if inverse {
                    "full_complex_inverse_fourier_transform"
                } else {
                    "full_complex_fourier_transform"
                },
                stringify!($r),
                length,
                Storage::Dense,
                || {
                    black_box(compute());
                },
                || {
                    black_box(reference());
                },
            );
        }
    }};
}
fn main() {
    for rows in [2, 128, 2048] {
        profile!(f32, rows);
        profile!(f64, rows);
    }
    for dimension in [4, 32, 96] {
        triangular!(f32, dimension);
        triangular!(f64, dimension);
        coordinates!(f32, dimension);
        coordinates!(f64, dimension);
    }
    for length in [16, 257, 4096] {
        complex_transforms!(f32, length);
        complex_transforms!(f64, length);
    }
}
