//! Complete-call coverage for general tensor layouts beyond matrix-shaped kernels.
#[path = "support/context.rs"]
mod benchmark_context;
#[path = "support/measurement.rs"]
mod measurement;
use measurement::paired;
use staged_math::{
    MathematicalOperations, NewObject,
    domain::Real,
    tensor::{Axis, Matrix, Storage, Tensor, Vector},
};
use std::hint::black_box;
fn axis(length: usize, name: &str) -> Axis {
    Axis::with_length(length).unwrap().with_name(name).unwrap()
}
macro_rules! profile {
    ($r:ty,$length:expr) => {{
        let length = $length;
        let context = benchmark_context::benchmark_context();
        let row = axis(length, "sample");
        let component = axis(8, "component");
        let left_values = vec![2.0 as $r; length];
        let right_values = vec![4.0 as $r; 8];
        let mut left = Tensor::declare([row.clone()])
            .unwrap()
            .with_representation::<$r>()
            .unwrap();
        left.with_initializer(left_values.clone()).unwrap();
        let left = left
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let mut right = Tensor::declare([component.clone()])
            .unwrap()
            .with_representation::<$r>()
            .unwrap();
        right.with_initializer(right_values.clone()).unwrap();
        let right = right
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let values = vec![2.0 as $r; length * 8];
        let mut source = Tensor::declare([row.clone(), component.clone()])
            .unwrap()
            .with_representation::<$r>()
            .unwrap();
        source.with_initializer(values.clone()).unwrap();
        let source = source
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let actual = (&left)
            .tensor_product(&right)
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(
            actual.observe().unwrap().native_values::<$r>().unwrap(),
            &vec![8.0 as $r; length * 8]
        );
        drop(actual);
        paired(
            "tensor_product",
            stringify!($r),
            length,
            Storage::Dense,
            || {
                black_box(
                    (&left)
                        .tensor_product(&right)
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                let a = black_box(&left_values);
                let b = black_box(&right_values);
                black_box(
                    a.iter()
                        .flat_map(|a| b.iter().map(move |b| 0.0 as $r + a * b))
                        .collect::<Vec<_>>(),
                );
            },
        );
        let broadcast_axes = [component.clone(), row.clone()];
        let actual = (&left)
            .broadcasting(broadcast_axes.clone(), ["sample"])
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(
            actual.observe().unwrap().native_values::<$r>().unwrap(),
            &vec![2.0 as $r; length * 8]
        );
        drop(actual);
        paired(
            "broadcasting_prefix",
            stringify!($r),
            length,
            Storage::Dense,
            || {
                black_box(
                    (&left)
                        .broadcasting(broadcast_axes.clone(), ["sample"])
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                let a = black_box(&left_values);
                let mut out = Vec::with_capacity(a.len() * 8);
                for _ in 0..8 {
                    out.extend_from_slice(a);
                }
                black_box(out);
            },
        );
        let broadcast_axes = [row.clone(), component.clone()];
        paired(
            "broadcasting_suffix",
            stringify!($r),
            length,
            Storage::Dense,
            || {
                black_box(
                    (&left)
                        .broadcasting(broadcast_axes.clone(), ["sample"])
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                let a = black_box(&left_values);
                black_box(
                    a.iter()
                        .flat_map(|value| std::iter::repeat_n(*value, 8))
                        .collect::<Vec<_>>(),
                );
            },
        );
        let sum = (&source)
            .axis_summation(["component"])
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(
            sum.observe().unwrap().native_values::<$r>().unwrap(),
            &vec![16.0 as $r; length]
        );
        drop(sum);
        paired(
            "axis_summation_trailing",
            stringify!($r),
            length,
            Storage::Dense,
            || {
                black_box(
                    (&source)
                        .axis_summation(["component"])
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                black_box(
                    black_box(&values)
                        .chunks_exact(8)
                        .map(|row| row.iter().fold(0.0 as $r, |sum, value| sum + value))
                        .collect::<Vec<_>>(),
                );
            },
        );
        let sum = (&source)
            .axis_summation(["sample"])
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(
            sum.observe().unwrap().native_values::<$r>().unwrap(),
            &vec![2.0 as $r * length as $r; 8]
        );
        drop(sum);
        paired(
            "axis_summation_leading",
            stringify!($r),
            length,
            Storage::Dense,
            || {
                black_box(
                    (&source)
                        .axis_summation(["sample"])
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                let a = black_box(&values);
                black_box(
                    (0..8)
                        .map(|column| {
                            (0..length).fold(0.0 as $r, |sum, row| sum + a[row * 8 + column])
                        })
                        .collect::<Vec<_>>(),
                );
            },
        );
        let norms = (&source)
            .axis_euclidean_norms("component")
            .write_result_to(NewObject.codomain::<Real>())
            .unwrap();
        assert!(
            norms
                .observe()
                .unwrap()
                .native_values::<$r>()
                .unwrap()
                .iter()
                .all(|value| (*value - (32.0 as $r).sqrt()).abs() < 16.0 as $r * <$r>::EPSILON)
        );
        drop(norms);
        paired(
            "axis_euclidean_norms",
            stringify!($r),
            length,
            Storage::Dense,
            || {
                black_box(
                    (&source)
                        .axis_euclidean_norms("component")
                        .write_result_to(NewObject.codomain::<Real>())
                        .unwrap(),
                );
            },
            || {
                black_box(
                    black_box(&values)
                        .chunks_exact(8)
                        .map(|row| {
                            row.iter()
                                .fold(0.0 as $r, |sum, value| sum + value * value)
                                .sqrt()
                        })
                        .collect::<Vec<_>>(),
                );
            },
        );
        let normalized = (&source)
            .axis_euclidean_normalization("component")
            .write_result_to(NewObject)
            .unwrap();
        let expected = 2.0 as $r / (32.0 as $r).sqrt();
        assert!(
            normalized
                .observe()
                .unwrap()
                .native_values::<$r>()
                .unwrap()
                .iter()
                .all(|v| (*v - expected).abs() < 16.0 as $r * <$r>::EPSILON)
        );
        drop(normalized);
        paired(
            "axis_euclidean_normalization",
            stringify!($r),
            length,
            Storage::Dense,
            || {
                black_box(
                    (&source)
                        .axis_euclidean_normalization("component")
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                let a = black_box(&values);
                let mut out = Vec::with_capacity(a.len());
                for row in a.chunks_exact(8) {
                    let norm = row
                        .iter()
                        .fold(0.0 as $r, |sum, value| sum + value * value)
                        .sqrt();
                    out.extend(row.iter().map(|value| value / norm));
                }
                black_box(out);
            },
        );
        paired(
            "axis_permutation",
            stringify!($r),
            length,
            Storage::Dense,
            || {
                black_box(
                    (&source)
                        .axis_permutation(["component", "sample"])
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                let a = black_box(&values);
                let mut out = Vec::with_capacity(a.len());
                for column in 0..8 {
                    for row in 0..length {
                        out.push(a[row * 8 + column]);
                    }
                }
                black_box(out);
            },
        );
    }};
}
macro_rules! small {
    ($r:ty,$n:expr) => {{
        let n = $n;
        let context = benchmark_context::benchmark_context();
        let values = vec![2.0 as $r; n * n];
        let mut matrix = Matrix::declare(axis(n, "row"), axis(n, "column"))
            .unwrap()
            .with_representation::<$r>()
            .unwrap();
        matrix.with_initializer(values.clone()).unwrap();
        let matrix = matrix
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        paired(
            "trace",
            stringify!($r),
            n,
            Storage::Dense,
            || {
                black_box((&matrix).trace().write_result_to(NewObject).unwrap());
            },
            || {
                let a = black_box(&values);
                black_box((0..n).fold(0.0 as $r, |sum, i| sum + a[i * n + i]));
            },
        );
        let a = vec![2.0 as $r; n];
        let b = vec![4.0 as $r; n];
        let mut left = Vector::declare(axis(n, "component"))
            .unwrap()
            .with_representation::<$r>()
            .unwrap();
        left.with_initializer(a.clone()).unwrap();
        let left = left
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let mut right = Vector::declare(axis(n, "component"))
            .unwrap()
            .with_representation::<$r>()
            .unwrap();
        right.with_initializer(b.clone()).unwrap();
        let right = right
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        paired(
            "exterior_product",
            stringify!($r),
            n,
            Storage::Dense,
            || {
                black_box(
                    (&left)
                        .exterior_product(&right)
                        .write_result_to(NewObject)
                        .unwrap(),
                );
            },
            || {
                let a = black_box(&a);
                let b = black_box(&b);
                let mut out = Vec::with_capacity(n * n);
                for i in 0..n {
                    for j in 0..n {
                        out.push(a[i] * b[j] - a[j] * b[i]);
                    }
                }
                black_box(out);
            },
        );
    }};
}
fn main() {
    for length in [16, 4096, 65536] {
        profile!(f32, length);
        profile!(f64, length);
    }
    for n in [3, 32, 96] {
        small!(f32, n);
        small!(f64, n);
    }
}
