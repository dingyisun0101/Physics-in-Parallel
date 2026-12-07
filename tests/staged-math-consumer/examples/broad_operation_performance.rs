//! Matched complete-call costs for the mathematical operations absent from the older ledgers.
use physics_in_parallel::math::{Backend as PipBackend, Tensor as PipTensor};
use staged_math::{
    MathematicalOperations, NewObject,
    domain::Real,
    execution::ExecutionContext,
    scalar::Scalar,
    tensor::{Axis, Matrix, Storage, Tensor, Vector},
};
use std::hint::black_box;
#[path = "support/context.rs"]
mod benchmark_context;
fn environment() -> ExecutionContext {
    benchmark_context::benchmark_context()
}
#[path = "support/measurement.rs"]
mod measurement;
use measurement::paired;
macro_rules! vectors {
    ($kind:ty) => {{
        let context = environment();
        for entries in [16_usize, 4096, 65536] {
            let raw = vec![2 as $kind; entries];
            let other = vec![1 as $kind; entries];
            for storage in [Storage::Dense, Storage::Sparse] {
                let mut definition = Tensor::declare([Axis::with_length(entries).unwrap()])
                    .unwrap()
                    .with_representation::<$kind>()
                    .unwrap();
                definition.with_initializer(raw.clone()).unwrap();
                let definition = definition.with_storage(storage).unwrap();
                let source = definition
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let mut right = Tensor::declare(definition.axes().to_vec())
                    .unwrap()
                    .with_representation::<$kind>()
                    .unwrap();
                right.with_initializer(other.clone()).unwrap();
                let right = right
                    .with_storage(storage)
                    .unwrap()
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let backend = if storage == Storage::Sparse {
                    PipBackend::Sparse
                } else {
                    PipBackend::Dense
                };
                let pip_source =
                    PipTensor::<$kind>::from_values(&[entries], backend, raw.clone()).unwrap();
                let pip_right =
                    PipTensor::<$kind>::from_values(&[entries], backend, other.clone()).unwrap();
                let mut scalar = Scalar::declare()
                    .unwrap()
                    .with_representation::<$kind>()
                    .unwrap();
                scalar.with_initializer(2 as $kind).unwrap();
                let scalar = scalar
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                macro_rules! unary {
                    ($name:ident,$reference:expr) => {{
                        let result = (&source)
                            .$name()
                            .write_result_to(NewObject)
                            .unwrap()
                            .observe()
                            .unwrap();
                        let expected = raw.iter().copied().map($reference).collect::<Vec<_>>();
                        assert_eq!(result.native_values::<$kind>().unwrap(), expected);
                        paired(
                            stringify!($name),
                            stringify!($kind),
                            entries,
                            storage,
                            || {
                                black_box((&source).$name().write_result_to(NewObject).unwrap());
                            },
                            || {
                                black_box(black_box(&pip_source).map($reference));
                            },
                        );
                    }};
                }
                unary!(negation, |value: $kind| -value);
                unary!(conjugation, |value: $kind| value);
                unary!(absolute_value, |value: $kind| value.abs());
                unary!(squared_magnitude, |value: $kind| value * value);
                unary!(square_root, |value: $kind| value.sqrt());
                unary!(floor, |value: $kind| value.floor());
                unary!(ceiling, |value: $kind| value.ceil());
                unary!(truncation, |value: $kind| value.trunc());
                unary!(nearest_integer, |value: $kind| value.round_ties_even());
                macro_rules! binary {
                    ($name:ident,$pip:ident,$reference:expr) => {{
                        let result = (&source)
                            .$name(&right)
                            .write_result_to(NewObject)
                            .unwrap()
                            .observe()
                            .unwrap();
                        let expected = raw.iter().zip(&other).map($reference).collect::<Vec<_>>();
                        assert_eq!(result.native_values::<$kind>().unwrap(), expected);
                        paired(
                            stringify!($name),
                            stringify!($kind),
                            entries,
                            storage,
                            || {
                                black_box(
                                    (&source).$name(&right).write_result_to(NewObject).unwrap(),
                                );
                            },
                            || {
                                black_box(
                                    black_box(&pip_source).$pip(black_box(&pip_right)).unwrap(),
                                );
                            },
                        );
                    }};
                }
                binary!(tensor_addition, add, |(&left, &right)| left + right);
                binary!(tensor_subtraction, subtract, |(&left, &right)| left - right);
                binary!(hadamard_product, multiply, |(&left, &right)| left * right);
                binary!(entrywise_division, divide, |(&left, &right)| left / right);
                paired(
                    "scalar_multiplication",
                    stringify!($kind),
                    entries,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .scalar_multiplication(&scalar)
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(black_box(&pip_source).scale(2 as $kind));
                    },
                );
                paired(
                    "scalar_addition",
                    stringify!($kind),
                    entries,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .scalar_addition(&scalar)
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(black_box(&pip_source).map(|value| value + 2 as $kind));
                    },
                );
                paired(
                    "scalar_division",
                    stringify!($kind),
                    entries,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .scalar_division(&scalar)
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(black_box(&pip_source).map(|value| value / 2 as $kind));
                    },
                );
                paired(
                    "summation",
                    stringify!($kind),
                    entries,
                    storage,
                    || {
                        black_box((&source).summation().write_result_to(NewObject).unwrap());
                    },
                    || {
                        black_box(black_box(&pip_source).sum());
                    },
                );
                paired(
                    "bilinear_inner_product",
                    stringify!($kind),
                    entries,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .bilinear_inner_product(&right)
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(black_box(&pip_source).dot(black_box(&pip_right)).unwrap());
                    },
                );
                paired(
                    "hermitian_inner_product",
                    stringify!($kind),
                    entries,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .hermitian_inner_product(&right)
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(black_box(&pip_source).dot(black_box(&pip_right)).unwrap());
                    },
                );
                paired(
                    "euclidean_norm",
                    stringify!($kind),
                    entries,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .euclidean_norm()
                                .write_result_to(NewObject.codomain::<Real>())
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(black_box(&pip_source).norm());
                    },
                );
                paired(
                    "squared_euclidean_norm",
                    stringify!($kind),
                    entries,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .squared_euclidean_norm()
                                .write_result_to(NewObject.codomain::<Real>())
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(black_box(&pip_source).norm_squared_real());
                    },
                );
                paired(
                    "maximum_absolute_magnitude",
                    stringify!($kind),
                    entries,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .maximum_absolute_magnitude()
                                .write_result_to(NewObject.codomain::<Real>())
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(
                            black_box(&pip_source)
                                .values()
                                .fold(0 as $kind, |largest, value| largest.max(value.abs())),
                        );
                    },
                );
                paired(
                    "euclidean_normalization",
                    stringify!($kind),
                    entries,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .euclidean_normalization()
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        let norm = black_box(&pip_source).norm();
                        black_box(black_box(&pip_source).scale(1 as $kind / norm));
                    },
                );
                paired(
                    "independent_copy",
                    stringify!($kind),
                    entries,
                    storage,
                    || {
                        black_box(source.try_clone().unwrap());
                    },
                    || {
                        black_box(black_box(&pip_source).clone());
                    },
                );
                // PiP uses the same source/result storage; raw vectors only validate values.
            }
        }
    }};
}
macro_rules! matrices {
    ($kind:ty) => {{
        let context = environment();
        for dimension in [4_usize, 32, 96] {
            let coefficients = (0..dimension * dimension)
                .map(|entry| {
                    if entry / dimension == entry % dimension {
                        4 as $kind
                    } else if (entry / dimension).abs_diff(entry % dimension) == 1 {
                        0.25 as $kind
                    } else {
                        0 as $kind
                    }
                })
                .collect::<Vec<_>>();
            let native =
                nalgebra::DMatrix::<$kind>::from_row_slice(dimension, dimension, &coefficients);
            for storage in [Storage::Dense, Storage::Sparse] {
                let mut source = Matrix::declare(
                    Axis::with_length(dimension).unwrap(),
                    Axis::with_length(dimension).unwrap(),
                )
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
                source.with_initializer(coefficients.clone()).unwrap();
                let source = source
                    .with_storage(storage)
                    .unwrap()
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let mut vector = Vector::declare(Axis::with_length(dimension).unwrap())
                    .unwrap()
                    .with_representation::<$kind>()
                    .unwrap();
                vector
                    .with_initializer(vec![1 as $kind; dimension])
                    .unwrap();
                let vector = vector
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let native_vector = nalgebra::DVector::<$kind>::from_element(dimension, 1 as $kind);
                paired(
                    "matrix_multiplication",
                    stringify!($kind),
                    dimension,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .matrix_multiplication(&source)
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(black_box(&native) * black_box(&native));
                    },
                );
                paired(
                    "matrix_vector_multiplication",
                    stringify!($kind),
                    dimension,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .matrix_vector_multiplication(&vector)
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(black_box(&native) * black_box(&native_vector));
                    },
                );
                paired(
                    "transpose",
                    stringify!($kind),
                    dimension,
                    storage,
                    || {
                        black_box((&source).transpose().write_result_to(NewObject).unwrap());
                    },
                    || {
                        black_box(black_box(&native).transpose());
                    },
                );
                paired(
                    "hermitian_transpose",
                    stringify!($kind),
                    dimension,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .hermitian_transpose()
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(black_box(&native).adjoint());
                    },
                );
                macro_rules! factor {
                    ($name:ident,$reference:expr) => {{
                        let factors = (&source)
                            .$name()
                            .with_dense_workspace()
                            .write_result_to(NewObject)
                            .unwrap();
                        assert_eq!(factors.representation_name(), stringify!($kind));
                        paired(
                            stringify!($name),
                            stringify!($kind),
                            dimension,
                            storage,
                            || {
                                black_box(
                                    (&source)
                                        .$name()
                                        .with_dense_workspace()
                                        .write_result_to(NewObject)
                                        .unwrap(),
                                );
                            },
                            || {
                                black_box(($reference)(black_box(&native).clone()));
                            },
                        );
                    }};
                }
                factor!(lu_factorization, |values: nalgebra::DMatrix<$kind>| values
                    .full_piv_lu());
                factor!(qr_factorization, |values: nalgebra::DMatrix<$kind>| values
                    .col_piv_qr());
                factor!(cholesky_factorization, |values: nalgebra::DMatrix<
                    $kind,
                >| values
                    .cholesky()
                    .unwrap());
                factor!(singular_value_decomposition, |values: nalgebra::DMatrix<
                    $kind,
                >| {
                    nalgebra::linalg::SVD::try_new(values, true, true, <$kind>::EPSILON, 10000)
                        .unwrap()
                });
                factor!(hermitian_eigendecomposition, |values: nalgebra::DMatrix<
                    $kind,
                >| {
                    nalgebra::linalg::SymmetricEigen::try_new(values, <$kind>::EPSILON, 10000)
                        .unwrap()
                });
                factor!(schur_decomposition, |values: nalgebra::DMatrix<$kind>| {
                    nalgebra::linalg::Schur::try_new(values, <$kind>::EPSILON, 10000).unwrap()
                });
                let factors = (&source)
                    .lu_factorization()
                    .with_dense_workspace()
                    .write_result_to(NewObject)
                    .unwrap();
                let native_factors = native.clone().full_piv_lu();
                paired(
                    "retained_linear_solve",
                    stringify!($kind),
                    dimension,
                    storage,
                    || {
                        black_box(
                            (&factors)
                                .linear_solve(&vector)
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(native_factors.solve(black_box(&native_vector)).unwrap());
                    },
                );
                paired(
                    "linear_solve",
                    stringify!($kind),
                    dimension,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .linear_solve(&vector)
                                .with_dense_workspace()
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(
                            black_box(&native)
                                .clone()
                                .full_piv_lu()
                                .solve(black_box(&native_vector))
                                .unwrap(),
                        );
                    },
                );
                paired(
                    "positive_definite_solve",
                    stringify!($kind),
                    dimension,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .positive_definite_solve(&vector)
                                .with_dense_workspace()
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(
                            black_box(&native)
                                .clone()
                                .cholesky()
                                .unwrap()
                                .solve(black_box(&native_vector)),
                        );
                    },
                );
                paired(
                    "least_squares",
                    stringify!($kind),
                    dimension,
                    storage,
                    || {
                        black_box(
                            (&source)
                                .least_squares(&vector)
                                .with_dense_workspace()
                                .write_result_to(NewObject)
                                .unwrap(),
                        );
                    },
                    || {
                        black_box(
                            black_box(&native)
                                .clone()
                                .svd(true, true)
                                .solve(
                                    black_box(&native_vector),
                                    <$kind>::EPSILON * dimension as $kind * 4 as $kind,
                                )
                                .unwrap(),
                        );
                    },
                );
            }
        }
    }};
}
/// Real Fourier calls include the same planning/allocation responsibility in each ready API.
macro_rules! transforms {
    ($kind:ty) => {{
        use staged_math::{
            algorithm::fourier::{FourierNormalization as Normalization, NativeRealFourierPlan},
            domain::Complex,
        };
        let context = environment();
        for entries in [16_usize, 257, 4096] {
            let samples = Axis::with_length(entries)
                .unwrap()
                .with_name("sample")
                .unwrap();
            let frequencies = Axis::with_length(entries / 2 + 1)
                .unwrap()
                .with_name("frequency")
                .unwrap();
            let values = (0..entries)
                .map(|sample| (sample % 8) as $kind / 8 as $kind)
                .collect::<Vec<_>>();
            let mut source = Vector::declare(samples.clone())
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            source.with_initializer(values.clone()).unwrap();
            let source = source
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            for normalization in [
                Normalization::Unnormalized,
                Normalization::Inverse,
                Normalization::Unitary,
            ] {
                let spectrum = (&source)
                    .discrete_fourier_transform("sample", frequencies.clone(), normalization)
                    .write_result_to(NewObject.codomain::<Complex>())
                    .unwrap();
                let native_spectrum = spectrum
                    .observe()
                    .unwrap()
                    .native_values::<staged_math::scalar::ComplexValue<$kind>>()
                    .unwrap()
                    .to_vec();
                let title = format!("discrete_fourier_transform:{normalization:?}");
                paired(
                    &title,
                    stringify!($kind),
                    entries,
                    Storage::Dense,
                    || {
                        black_box(
                            (&source)
                                .discrete_fourier_transform(
                                    "sample",
                                    frequencies.clone(),
                                    normalization,
                                )
                                .write_result_to(NewObject.codomain::<Complex>())
                                .unwrap(),
                        );
                    },
                    || {
                        let plan = NativeRealFourierPlan::<$kind>::new(entries).unwrap();
                        let mut input = values.clone();
                        let mut output = plan.zeroed_spectrum();
                        let mut scratch = plan.forward_scratch();
                        plan.real_to_complex_workspace(&mut input, &mut output, &mut scratch)
                            .discrete_fourier_transform(normalization)
                            .unwrap();
                        black_box(output);
                    },
                );
                let title = format!("inverse_discrete_fourier_transform:{normalization:?}");
                paired(
                    &title,
                    stringify!($kind),
                    entries,
                    Storage::Dense,
                    || {
                        black_box(
                            (&spectrum)
                                .inverse_discrete_fourier_transform(
                                    "frequency",
                                    samples.clone(),
                                    normalization,
                                )
                                .write_result_to(NewObject.codomain::<Real>())
                                .unwrap(),
                        );
                    },
                    || {
                        let plan = NativeRealFourierPlan::<$kind>::new(entries).unwrap();
                        let mut input = native_spectrum.clone();
                        let mut output = plan.zeroed_signal();
                        let mut scratch = plan.inverse_scratch();
                        plan.complex_to_real_workspace(&mut input, &mut output, &mut scratch)
                            .inverse_discrete_fourier_transform(normalization)
                            .unwrap();
                        black_box(output);
                    },
                );
            }
        }
    }};
}
fn distributions() {
    use staged_math::{
        ThisObject,
        algorithm::{
            random::{IndexedRng, ResolvedRng, RngMethod},
            sampling::{NativeWeightedIndex, SamplingCoordinates},
        },
        scalar::IntegerBounds,
    };
    let context = environment();
    let random = IndexedRng::new(ResolvedRng::new(5431, RngMethod::IndexedSplitMix64)).unwrap();
    for items in [16_usize, 4096, 65536] {
        let weights = vec![2u32; items];
        let mut source = Vector::declare(Axis::with_length(items).unwrap())
            .unwrap()
            .with_representation::<u32>()
            .unwrap();
        source.with_initializer(weights.clone()).unwrap();
        let recipe =
            (|| -> staged_math::Result<staged_math::algorithm::sampling::WeightedDistribution> {
                let weights = &source;
                let mut result = staged_math::algorithm::sampling::WeightedDistribution::declare(
                    weights.component_axis().clone(),
                )?;
                result.with_initializer(weights)?;
                Ok(result)
            })()
            .unwrap()
            .with_total_bounds(IntegerBounds::inclusive(0u32..=4 * items as u32).unwrap())
            .unwrap();
        let mut distribution = recipe
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let mut native = NativeWeightedIndex::new(&weights).unwrap();
        let mut one = Scalar::declare()
            .unwrap()
            .with_representation::<u32>()
            .unwrap();
        one.with_initializer(1u32).unwrap();
        let one = one
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let mut two = Scalar::declare()
            .unwrap()
            .with_representation::<u32>()
            .unwrap();
        two.with_initializer(2u32).unwrap();
        let two = two
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let coordinates = SamplingCoordinates {
            iteration: 7,
            stream: 91,
            item: 3,
            component: 0,
        };
        assert_eq!(
            (&distribution)
                .weighted_sampling(&random, coordinates)
                .write_result_to(NewObject)
                .unwrap(),
            staged_math::domain::Index::Integer(
                i128::try_from(native.weighted_sampling(&random, coordinates).unwrap() + 1)
                    .unwrap()
            )
        );
        paired(
            "weighted_sampling",
            "u32",
            items,
            Storage::Dense,
            || {
                black_box(
                    (&distribution)
                        .weighted_sampling(&random, coordinates)
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                black_box(native.weighted_sampling(&random, coordinates).unwrap());
            },
        );
        paired(
            "weighted_sampling_excluding",
            "u32",
            items,
            Storage::Dense,
            || {
                black_box(
                    (&distribution)
                        .weighted_sampling_excluding(&random, coordinates, 1)
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                black_box(
                    native
                        .weighted_sampling_excluding(&random, coordinates, 0)
                        .unwrap(),
                );
            },
        );
        let mut direction = true;
        let mut native_direction = true;
        paired(
            "weight_transfer",
            "u32",
            items,
            Storage::Dense,
            || {
                let (from, to) = if direction { (1, 2) } else { (2, 1) };
                direction = !direction;
                (&mut distribution)
                    .weight_transfer(from, to, &one)
                    .write_result_to(ThisObject)
                    .unwrap();
            },
            || {
                let (from, to) = if native_direction { (0, 1) } else { (1, 0) };
                native_direction = !native_direction;
                native.transfer_weight(from, to, 1).unwrap();
            },
        );
        let mut direction = true;
        let mut native_direction = true;
        paired(
            "weight_replacement",
            "u32",
            items,
            Storage::Dense,
            || {
                direction = !direction;
                (&mut distribution)
                    .weight_replacement(1, if direction { &two } else { &one })
                    .write_result_to(ThisObject)
                    .unwrap();
            },
            || {
                native_direction = !native_direction;
                native
                    .set_weight(0, if native_direction { 2 } else { 1 })
                    .unwrap();
            },
        );
        paired(
            "distribution_independent_copy",
            "u32",
            items,
            Storage::Dense,
            || {
                black_box(distribution.try_clone().unwrap());
            },
            || {
                black_box(native.clone());
            },
        );
    }
}
fn main() {
    physics_in_parallel::threading::set_max_threads(Some(1)).unwrap();
    vectors!(f32);
    vectors!(f64);
    matrices!(f32);
    matrices!(f64);
    transforms!(f32);
    transforms!(f64);
    distributions();
}
