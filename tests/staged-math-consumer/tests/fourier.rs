#![cfg(all(feature = "transforms", feature = "cpu"))]
//! Direct O(N²) Fourier oracles and independent normalization/ownership checks.
use staged_math::{
    MathematicalOperations, NewObject,
    algorithm::fourier::{FourierNormalization as Normalization, NativeRealFourierPlan},
    domain::{Complex, Real},
    execution::ExecutionContext,
    initialization,
    scalar::ComplexValue,
    tensor::{Axis, Storage, Tensor},
};
fn axis(name: &str, length: usize) -> Axis {
    Axis::with_length(length)
        .and_then(|declared_axis| declared_axis.with_name(name))
        .unwrap()
}

#[test]
fn native_real_transforms_match_direct_dft_and_all_normalizations_in_both_precisions() {
    macro_rules! check {($($native:ty),*)=>{$(
        for length in [1usize,2,3,4,5,6,7,8,11,16,25,30,64] {
            let plan=NativeRealFourierPlan::<$native>::new(length).unwrap();
            let signal=(0..length).map(|sample|((sample*7%13) as $native-6 as $native)/7 as $native).collect::<Vec<_>>();
            for normalization in [Normalization::Unnormalized,Normalization::Inverse,Normalization::Unitary] {
                let mut input=signal.clone();let mut output=plan.zeroed_spectrum();let mut scratch=plan.forward_scratch();
                plan.real_to_complex_workspace(&mut input, &mut output,&mut scratch).discrete_fourier_transform(normalization).unwrap();
                let scale=if normalization==Normalization::Unitary {1f64/(length as f64).sqrt()}else{1.};
                for (frequency,actual) in output.iter().enumerate() {
                    let expected=signal.iter().enumerate().fold(ComplexValue::new(0f64,0.),|sum,(sample,&value)| {
                        let angle=-2.*std::f64::consts::PI*(sample*frequency) as f64/length as f64;
                        sum+ComplexValue::new(angle.cos(),angle.sin())*(value as f64)*scale
                    });
                    let tolerance=64.*<$native>::EPSILON as f64*length as f64;
                    assert!((actual.re as f64-expected.re).abs()<=tolerance,"N={length},k={frequency}");
                    assert!((actual.im as f64-expected.im).abs()<=tolerance);
                }
                let mut inverse=plan.zeroed_signal();let mut scratch=plan.inverse_scratch();
                plan.complex_to_real_workspace(&mut output,&mut inverse,&mut scratch).inverse_discrete_fourier_transform(normalization).unwrap();
                let scale=if normalization==Normalization::Unnormalized {length as $native}else{1 as $native};
                for (&actual,&original) in inverse.iter().zip(&signal) {assert!((actual-original*scale).abs()<=128 as $native*<$native>::EPSILON*length as $native);}
            }
        }
    )*};}
    check!(f32, f64);
}

#[test]
fn native_shape_hermitian_and_nonfinite_errors_precede_writes() {
    let plan = NativeRealFourierPlan::<f32>::new(4).unwrap();
    let mut output = [ComplexValue::new(7., 8.); 3];
    let original = output;
    let mut scratch = plan.forward_scratch();
    assert!(
        plan.real_to_complex_workspace(&mut [1., 2.], &mut output, &mut scratch)
            .discrete_fourier_transform(Normalization::Inverse)
            .is_err()
    );
    assert_eq!(output, original);
    assert!(
        plan.real_to_complex_workspace(&mut [1., 2., f32::NAN, 4.], &mut output, &mut scratch)
            .discrete_fourier_transform(Normalization::Inverse)
            .is_err()
    );
    assert_eq!(output, original);
    let mut real = [7.; 4];
    let mut scratch = plan.inverse_scratch();
    assert!(
        plan.complex_to_real_workspace(&mut output, &mut real, &mut scratch)
            .inverse_discrete_fourier_transform(Normalization::Inverse)
            .is_err()
    );
    assert_eq!(real, [7.; 4]);
    assert!(NativeRealFourierPlan::<f64>::new(0).is_err());
}

#[test]
fn deferred_transforms_preserve_axis_labels_precision_borrowing_and_sparse_storage() {
    let context = ExecutionContext::cpu().unwrap();
    let samples = Axis::with_integer_indices(-2..=2)
        .and_then(|declared_axis| declared_axis.with_name("time"))
        .unwrap();
    let frequency = Axis::with_integer_indices(0..=2)
        .and_then(|declared_axis| declared_axis.with_name("frequency"))
        .unwrap();
    let mut signal = Tensor::declare([samples.clone()])
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    signal.with_initializer(vec![1f64, 2., 3., 4., 5.]).unwrap();
    let spectrum = (&signal)
        .discrete_fourier_transform("time", frequency.clone(), Normalization::Inverse)
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap();
    let restored = (&spectrum)
        .inverse_discrete_fourier_transform("frequency", samples.clone(), Normalization::Inverse)
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap();
    let prepared = restored.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let values = prepared
        .instantiate()
        .unwrap()
        .observe()
        .unwrap()
        .native_values::<f64>()
        .unwrap()
        .to_vec();
    for (&actual, expected) in values.iter().zip([1., 2., 3., 4., 5.]) {
        assert!((actual - expected).abs() < 1e-13);
    }
    assert!(
        restored
            .clone()
            .with_representation::<f32>()
            .unwrap()
            .prepare(&context)
            .is_err()
    );
    let ready = signal
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let spectrum_ready = (&ready)
        .discrete_fourier_transform("time", frequency.clone(), Normalization::Inverse)
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap();
    assert_eq!(
        spectrum
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f64>>()
            .unwrap(),
        spectrum_ready
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f64>>()
            .unwrap()
    );
    assert_eq!(
        ready.observe().unwrap().native_values::<f64>().unwrap(),
        [1., 2., 3., 4., 5.]
    );
    let mut destination = Tensor::declare([samples.clone()]).unwrap();
    destination
        .with_initializer(initialization::zeros())
        .unwrap();
    let mut destination = destination
        .with_representation::<f64>()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&spectrum_ready)
        .inverse_discrete_fourier_transform("frequency", samples.clone(), Normalization::Inverse)
        .write_result_to(&mut destination)
        .unwrap();
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        values
    );
    #[cfg(feature = "sparse")]
    {
        let sparse = spectrum
            .clone()
            .with_storage(Storage::Sparse)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        assert_eq!(sparse.storage(), Storage::Sparse);
        assert_eq!(
            sparse
                .observe()
                .unwrap()
                .native_values::<ComplexValue<f64>>()
                .unwrap(),
            spectrum_ready
                .observe()
                .unwrap()
                .native_values::<ComplexValue<f64>>()
                .unwrap()
        );
    }
    assert!(
        (&signal)
            .discrete_fourier_transform("missing", frequency.clone(), Normalization::Inverse)
            .write_result_to(NewObject.codomain::<Complex>())
            .is_err()
    );
    assert!(
        (&signal)
            .discrete_fourier_transform("time", axis("wrong", 4), Normalization::Inverse)
            .write_result_to(NewObject.codomain::<Complex>())
            .is_err()
    );
}

#[test]
fn middle_axis_batches_follow_each_declared_lane_and_fail_transactionally() {
    let context = ExecutionContext::cpu().unwrap();
    let samples = axis("sample", 5);
    let frequencies = axis("frequency", 3);
    let values = (0..30)
        .map(|ordinal| ordinal as f32 - 15.)
        .collect::<Vec<_>>();
    let mut signal = Tensor::declare([axis("batch", 2), samples.clone(), axis("component", 3)])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    signal.with_initializer(values.clone()).unwrap();
    let spectrum = (&signal)
        .discrete_fourier_transform("sample", frequencies.clone(), Normalization::Inverse)
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap();
    let restored = (&spectrum)
        .inverse_discrete_fourier_transform("frequency", samples, Normalization::Inverse)
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap();
    for (actual, expected) in restored
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap()
        .native_values::<f32>()
        .unwrap()
        .iter()
        .zip(&values)
    {
        assert!((actual - expected).abs() < 2e-5);
    }
    let mut invalid = Tensor::declare([frequencies])
        .unwrap()
        .with_representation::<staged_math::scalar::ComplexValue<f32>>()
        .unwrap();
    invalid
        .with_initializer(vec![
            ComplexValue::new(1f32, 1.),
            ComplexValue::new(0., 0.),
            ComplexValue::new(0., 0.),
        ])
        .unwrap();
    let invalid = invalid
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let samples = axis("sample", 5);
    let mut destination = Tensor::declare([samples.clone()])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    destination.with_initializer(vec![7f32; 5]).unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        (&invalid)
            .inverse_discrete_fourier_transform("frequency", samples, Normalization::Inverse)
            .write_result_to(&mut destination)
            .is_err()
    );
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [7.; 5]
    );
}

#[test]
fn prepared_transforms_reuse_only_immutable_plans_and_release_the_cache_with_the_plan() {
    let context = ExecutionContext::cpu().unwrap();
    let mut signal = Tensor::declare([axis("sample", 5)])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    signal.with_initializer(vec![1f32, 2., 3., 4., 5.]).unwrap();
    let spectrum = (&signal)
        .discrete_fourier_transform("sample", axis("frequency", 3), Normalization::Inverse)
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap();
    let prepared = spectrum.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let first = prepared.instantiate().unwrap();
    let occupied = context.resident_bytes();
    let values = first
        .observe()
        .unwrap()
        .native_values::<ComplexValue<f32>>()
        .unwrap()
        .to_vec();
    drop(first);
    let cached = context.resident_bytes();
    assert!(cached > 0 && cached < occupied);
    let second = prepared.instantiate().unwrap();
    assert_eq!(context.resident_bytes(), occupied);
    assert_eq!(
        second
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f32>>()
            .unwrap(),
        values
    );
    drop(second);
    assert_eq!(context.resident_bytes(), cached);
    drop(prepared);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn consuming_fourier_failure_returns_the_original_domain_and_impossible_lengths_error() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([axis("time", 4)])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    source.with_initializer(vec![1f32, 2., 3., 4.]).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let failure = source
        .discrete_fourier_transform("time", axis("frequency", 5), Normalization::Inverse)
        .write_result_to(NewObject.codomain::<Complex>())
        .err()
        .unwrap();
    let original = failure.into_source();
    assert_eq!(
        original.observe().unwrap().native_values::<f32>().unwrap(),
        [1., 2., 3., 4.]
    );
    let spectrum = original
        .discrete_fourier_transform("time", axis("frequency", 3), Normalization::Inverse)
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap();
    let restored = spectrum
        .inverse_discrete_fourier_transform("frequency", axis("time", 4), Normalization::Inverse)
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap();
    assert_eq!(
        restored.observe().unwrap().native_values::<f32>().unwrap(),
        [1., 2., 3., 4.]
    );
    assert!(NativeRealFourierPlan::<f32>::new(usize::MAX).is_err());
    assert!(NativeRealFourierPlan::<f64>::new(usize::MAX).is_err());
}
