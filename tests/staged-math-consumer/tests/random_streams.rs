#![cfg(all(feature = "random-streams", feature = "performance"))]
//! Stateful algorithms are compared with unchanged PiP, not a generated expectation.
use physics_in_parallel::math::{Backend, RandType, Tensor, TensorRandFiller};
use staged_math::algorithm::random::{
    NativeDistribution as Distribution, NativeRandomStream, RandomStreamLayout, ResolvedRng,
    RngMethod,
};
const METHODS: [RngMethod; 6] = [
    RngMethod::SmallRng,
    RngMethod::Pcg64,
    RngMethod::Pcg64Mcg,
    RngMethod::ChaCha8,
    RngMethod::ChaCha12,
    RngMethod::ChaCha20,
];
fn old_rng(method: RngMethod) -> physics_in_parallel::rng::ResolvedRng {
    physics_in_parallel::rng::ResolvedRng::new(
        78123,
        physics_in_parallel::rng::RngMethod::from_name(method.name()).unwrap(),
    )
}

#[test]
fn every_stateful_method_preserves_native_field_samples_lanes_and_refresh_order() {
    macro_rules! check {($($native:ty),*)=>{$(
        for method in METHODS {
            let cases=[(Distribution::Uniform{minimum:-2 as $native,maximum:3 as $native},RandType::Uniform{low:-2.,high:3.}),
                (Distribution::Normal{mean:2 as $native,standard_deviation:0.5 as $native},RandType::Normal{mean:2.,std:0.5}),
                (Distribution::Bernoulli{probability:0.37},RandType::Bernoulli{p:0.37})];
            for (distribution,legacy) in cases {
                let mut current=NativeRandomStream::new(ResolvedRng::new(78123,method),distribution,RandomStreamLayout::PipVersion1).unwrap();
                let mut reference=TensorRandFiller::new(legacy,old_rng(method)).unwrap();
                for length in [1,17,33,100,3,513] {
                    let mut expected=Tensor::<$native>::zeros(&[length],Backend::Dense).unwrap();reference.fill(&mut expected).unwrap();
                    let mut actual=vec![0 as $native;length];current.fill_slice(&mut actual).unwrap();
                    assert_eq!(actual,expected.values().collect::<Vec<_>>(),"{} / N={length}",method.name());
                }
            }
        }
    )*};}
    check!(f32, f64);
}

#[test]
fn all_integer_widths_support_exact_native_uniform_ranges_and_bernoulli() {
    macro_rules! check {($($native:ty),*)=>{$(
        for method in METHODS {
            let cases=[(Distribution::UniformInteger{minimum:0 as $native,maximum:127 as $native},RandType::UniformInt{low:0,high:127}),
                (Distribution::Bernoulli{probability:0.37},RandType::Bernoulli{p:0.37})];
            for (distribution,legacy) in cases {
                let mut current=NativeRandomStream::new(ResolvedRng::new(78123,method),distribution,RandomStreamLayout::PipVersion1).unwrap();
                let mut reference=TensorRandFiller::new(legacy,old_rng(method)).unwrap();
                for length in [1,17,33,100,3] {
                    let mut expected=Tensor::<$native>::zeros(&[length],Backend::Dense).unwrap();reference.fill(&mut expected).unwrap();
                    let mut actual=vec![0 as $native;length];current.fill_slice(&mut actual).unwrap();assert_eq!(actual,expected.values().collect::<Vec<_>>());
                }
            }
            let mut wide=NativeRandomStream::new(ResolvedRng::new(78123,method),Distribution::UniformInteger{minimum:<$native>::MIN,maximum:<$native>::MAX},RandomStreamLayout::PipVersion1).unwrap();
            wide.fill_slice(&mut [0 as $native;33]).unwrap();
        }
    )*};}
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
}

#[test]
fn distribution_errors_preserve_both_destination_and_stream_and_validate_empty_outputs() {
    let identity = ResolvedRng::new(78123, RngMethod::Pcg64);
    let valid = Distribution::Uniform {
        minimum: 0f32,
        maximum: 1.,
    };
    let mut stream =
        NativeRandomStream::new(identity, valid, RandomStreamLayout::PipVersion1).unwrap();
    let mut reference = stream.clone();
    assert!(
        stream
            .set_distribution(Distribution::Uniform {
                minimum: 1.,
                maximum: 0.
            })
            .is_err()
    );
    assert_eq!(stream.distribution(), valid);
    stream
        .set_distribution(Distribution::Normal {
            mean: f32::MAX,
            standard_deviation: f32::MAX,
        })
        .unwrap();
    let mut destination = [7.; 128];
    assert!(stream.fill_slice(&mut destination).is_err());
    assert_eq!(destination, [7.; 128]);
    stream.set_distribution(valid).unwrap();
    let mut expected = [0.; 128];
    reference.fill_slice(&mut expected).unwrap();
    stream.fill_slice(&mut destination).unwrap();
    assert_eq!(destination, expected);
    assert!(
        NativeRandomStream::<i8>::new(
            identity,
            Distribution::UniformInteger {
                minimum: 2,
                maximum: 1
            },
            RandomStreamLayout::PipVersion1
        )
        .is_err()
    );
    assert!(
        NativeRandomStream::<f32>::new(
            identity,
            Distribution::Bernoulli {
                probability: f64::NAN
            },
            RandomStreamLayout::PipVersion1
        )
        .is_err()
    );
    let mut bools = NativeRandomStream::<bool>::new(
        identity,
        Distribution::Bernoulli { probability: 1. },
        RandomStreamLayout::PipVersion1,
    )
    .unwrap();
    let mut outcomes = [false; 5];
    bools.fill_slice(&mut outcomes).unwrap();
    assert_eq!(outcomes, [true; 5]);
}

#[cfg(feature = "cpu")]
#[test]
fn seeded_mathematical_recipes_bind_once_and_initialize_fresh_lanes() {
    use staged_math::{
        algorithm::random::{
            seeded_bernoulli, seeded_normal, seeded_uniform, seeded_uniform_integer,
        },
        execution::ExecutionContext,
        integer, real,
        tensor::{Axis, Tensor},
    };
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(33)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap();
    let identity = ResolvedRng::new(78123, RngMethod::ChaCha12);
    let mut definition = Tensor::declare([axis.clone()]).unwrap();
    definition
        .with_initializer(
            seeded_uniform(identity)
                .minimum(real!(-2))
                .maximum(real!(3)),
        )
        .unwrap();
    let prepared = definition.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let mut stream = NativeRandomStream::<f32>::new(
        identity,
        Distribution::Uniform {
            minimum: -2.,
            maximum: 3.,
        },
        RandomStreamLayout::PipVersion1,
    )
    .unwrap();
    let mut expected = vec![0.; 33];
    stream.fill_slice(&mut expected).unwrap();
    for _ in 0..2 {
        assert_eq!(
            prepared
                .instantiate()
                .unwrap()
                .observe()
                .unwrap()
                .native_values::<f32>()
                .unwrap(),
            expected
        );
    }
    let double = definition
        .with_representation::<f64>()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(double.representation_name(), "f64");
    let mut normal = Tensor::declare([axis.clone()]).unwrap();
    normal
        .with_initializer(
            seeded_normal(identity)
                .mean(real!(2))
                .standard_deviation(real!(0.5)),
        )
        .unwrap();
    let mut stream = NativeRandomStream::<f32>::new(
        identity,
        Distribution::Normal {
            mean: 2.,
            standard_deviation: 0.5,
        },
        RandomStreamLayout::PipVersion1,
    )
    .unwrap();
    stream.fill_slice(&mut expected).unwrap();
    assert_eq!(
        normal
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        expected
    );
    let mut integers = Tensor::declare([axis.clone()]).unwrap();
    integers
        .with_initializer(
            seeded_uniform_integer(identity)
                .minimum(integer!(0))
                .maximum(integer!(65535)),
        )
        .unwrap();
    let integers = integers
        .with_integer_bounds(staged_math::scalar::IntegerBounds::inclusive(0..=65535u32).unwrap())
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(integers.representation_name(), "u16");
    let mut wide = Tensor::declare([axis.clone()]).unwrap();
    wide.with_initializer(
        seeded_uniform_integer(identity)
            .minimum(integer!(0))
            .maximum(integer!(340282366920938463463374607431768211455)),
    )
    .unwrap();
    let wide = wide
        .with_integer_bounds(staged_math::scalar::IntegerBounds::inclusive(0..=u128::MAX).unwrap())
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(wide.representation_name(), "u128");
    let mut bools = Tensor::declare([axis.clone()]).unwrap();
    bools
        .with_initializer(seeded_bernoulli(identity).probability(real!(1)))
        .unwrap();
    let bools = bools
        .with_domain::<staged_math::domain::Boolean>()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        bools
            .observe()
            .unwrap()
            .native_values::<bool>()
            .unwrap()
            .iter()
            .all(|&value| value)
    );
    let empty = Axis::with_length(0)
        .and_then(|declared_axis| declared_axis.with_name("empty"))
        .unwrap();
    let mut invalid = Tensor::declare([empty]).unwrap();
    invalid
        .with_initializer(seeded_uniform(identity).minimum(real!(2)).maximum(real!(1)))
        .unwrap();
    assert!(
        invalid
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
}

#[test]
fn complex_bernoulli_uses_pip_zero_one_draws_with_zero_imaginary_components() {
    use staged_math::scalar::ComplexValue;
    macro_rules! check {($($native:ty),*)=>{$(
        for method in METHODS {
            let mut stream=NativeRandomStream::<ComplexValue<$native>>::new(ResolvedRng::new(78123,method),Distribution::Bernoulli{probability:0.37},RandomStreamLayout::PipVersion1).unwrap();let mut reference=TensorRandFiller::new(RandType::Bernoulli{p:0.37},old_rng(method)).unwrap();
            for length in [1,17,33,100,3] {let mut expected=Tensor::<u8>::zeros(&[length],Backend::Dense).unwrap();reference.fill(&mut expected).unwrap();let mut actual=vec![ComplexValue::new(0 as $native,0 as $native);length];stream.fill_slice(&mut actual).unwrap();assert_eq!(actual,expected.values().map(|value|ComplexValue::new(value as $native,0 as $native)).collect::<Vec<_>>());}
        }
    )*};}
    check!(f32, f64);
}
