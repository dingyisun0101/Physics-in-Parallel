//! Real-device transform checks compare the established CPU provider and round trips.
use crate::{
    domain::Axis, input, preparation::test_initialize_device as device, scalar::ComplexValue,
};
use staged_compute::{ExecutionContext, ExecutionMode};
fn axis(length: usize) -> Axis {
    Axis::with_length(length).unwrap()
}
#[cfg(feature = "transforms")]
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn batched_real_and_complex_fourier_transforms_use_native_plans() {
    use crate::{
        NewObject, WriteResultTo, algorithm::fourier::FourierNormalization as Normalization,
        tensor::Tensor,
    };
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($r:ty) => {{
            for length in [1usize, 2, 3, 4, 5, 8, 11, 16] {
                for axis_slot in [0usize, 1] {
                    let axes = if axis_slot == 0 {
                        vec![axis(length), axis(2)]
                    } else {
                        vec![axis(2), axis(length)]
                    };
                    let values = (0..2 * length)
                        .map(|i| (i % 7) as $r / 4 as $r)
                        .collect::<Vec<_>>();
                    let source = Tensor::from_initializer(
                        axes.clone(),
                        input::fixed_width_values(values.clone()),
                    )
                    .unwrap();
                    for full in [false, true] {
                        let spectrum = (&source)
                            .write_result_to(NewObject.codomain::<crate::domain::Complex>())
                            .discrete_fourier_transform(
                                axis_slot + 1,
                                axis(if full { length } else { length / 2 + 1 }),
                                Normalization::Inverse,
                            )
                            .unwrap();
                        let state = device(spectrum.definition.clone(), &context).unwrap();
                        let observed = state.observe().unwrap();
                        let actual = observed.values.native_values::<ComplexValue<$r>>().unwrap();
                        let cpu = spectrum
                            .prepare(&ExecutionContext::cpu().unwrap())
                            .and_then(|prepared| prepared.instantiate())
                            .unwrap()
                            .observe()
                            .unwrap();
                        for (&a, &b) in actual
                            .iter()
                            .zip(cpu.native_values::<ComplexValue<$r>>().unwrap())
                        {
                            let tolerance = 128 as $r * <$r>::EPSILON * length as $r;
                            assert!(
                                (a.re - b.re).abs() <= tolerance
                                    && (a.im - b.im).abs() <= tolerance,
                                "N={length},axis={axis_slot}: {a:?} vs {b:?}"
                            );
                        }
                        drop(observed);
                        drop(state);
                        if !full {
                            let restored = (&spectrum)
                                .write_result_to(NewObject.codomain::<crate::domain::Real>())
                                .inverse_discrete_fourier_transform(
                                    axis_slot + 1,
                                    axis(length),
                                    Normalization::Inverse,
                                )
                                .unwrap();
                            let state = device(restored.definition, &context).unwrap();
                            let observed = state.observe().unwrap();
                            for (&a, &b) in observed
                                .values
                                .native_values::<$r>()
                                .unwrap()
                                .iter()
                                .zip(&values)
                            {
                                assert!(
                                    (a - b).abs() <= 128 as $r * <$r>::EPSILON * length as $r,
                                    "N={length}: {a} vs {b}"
                                );
                            }
                        }
                    }
                }
            }
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
#[cfg(feature = "transforms")]
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn complex_fourier_transforms_cover_both_directions_and_all_normalizations() {
    use crate::{
        NewObject, WriteResultTo, algorithm::fourier::FourierNormalization as Normalization,
        tensor::Tensor,
    };
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    let cpu = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($r:ty) => {{
            for length in [1usize, 2, 3, 5, 8, 11, 16] {
                let values = (0..length)
                    .map(|i| ComplexValue::new((i % 7) as $r / 4 as $r, (i % 3) as $r / 3 as $r))
                    .collect::<Vec<_>>();
                let source = Tensor::from_initializer(
                    [axis(length)],
                    input::fixed_width_values(values.clone()),
                )
                .unwrap();
                for normalization in [
                    Normalization::Unnormalized,
                    Normalization::Inverse,
                    Normalization::Unitary,
                ] {
                    let spectrum = (&source)
                        .write_result_to(NewObject)
                        .discrete_fourier_transform(1, axis(length), normalization)
                        .unwrap();
                    let state = device(spectrum.definition.clone(), &context).unwrap();
                    let actual = state.observe().unwrap();
                    let expected = spectrum
                        .prepare(&cpu)
                        .and_then(|prepared| prepared.instantiate())
                        .unwrap()
                        .observe()
                        .unwrap();
                    let tolerance = 256 as $r * <$r>::EPSILON * length as $r;
                    for (&a, &b) in actual
                        .values
                        .native_values::<ComplexValue<$r>>()
                        .unwrap()
                        .iter()
                        .zip(expected.native_values::<ComplexValue<$r>>().unwrap())
                    {
                        assert!(
                            (a.re - b.re).abs() <= tolerance && (a.im - b.im).abs() <= tolerance,
                            "N={length}: {a:?} vs {b:?}"
                        );
                    }
                    drop(actual);
                    drop(state);
                    let inverse = (&spectrum)
                        .write_result_to(NewObject)
                        .inverse_discrete_fourier_transform(1, axis(length), normalization)
                        .unwrap();
                    let state = device(inverse.definition, &context).unwrap();
                    let observed = state.observe().unwrap();
                    let scale = if normalization == Normalization::Unnormalized {
                        length as $r
                    } else {
                        1 as $r
                    };
                    for (&a, &b) in observed
                        .values
                        .native_values::<ComplexValue<$r>>()
                        .unwrap()
                        .iter()
                        .zip(&values)
                    {
                        assert!(
                            (a.re - b.re * scale).abs() <= tolerance
                                && (a.im - b.im * scale).abs() <= tolerance
                        );
                    }
                }
            }
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
