//! Full spectra use independent DFT oracles, explicit effects and fixed precision.
#![cfg(all(feature = "transforms", feature = "cpu"))]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    algorithm::fourier::FourierNormalization as Normalization,
    domain::{Axis, Complex},
    execution::{CpuResources, ExecutionContext},
    initialization,
    scalar::ComplexValue,
    tensor::{Storage, Tensor},
};

fn direct(
    values: &[ComplexValue<f64>],
    inverse: bool,
    normalization: Normalization,
) -> Vec<ComplexValue<f64>> {
    let length = values.len();
    let scale = match normalization {
        Normalization::Unnormalized => 1.,
        Normalization::Inverse if inverse => 1. / length as f64,
        Normalization::Inverse => 1.,
        Normalization::Unitary => 1. / (length as f64).sqrt(),
    };
    (0..length)
        .map(|frequency| {
            values
                .iter()
                .enumerate()
                .fold(ComplexValue::new(0., 0.), |sum, (sample, &value)| {
                    let angle = if inverse { 1. } else { -1. }
                        * 2.
                        * std::f64::consts::PI
                        * (sample * frequency) as f64
                        / length as f64;
                    sum + value * ComplexValue::new(angle.cos(), angle.sin()) * scale
                })
        })
        .collect()
}

#[test]
fn full_complex_transforms_match_direct_dft_in_both_precisions_and_storage_formats() {
    let context = ExecutionContext::cpu().unwrap();
    let storages = [
        Storage::Dense,
        #[cfg(feature = "sparse")]
        Storage::Sparse,
    ];
    macro_rules! check {($($native:ty),*)=>{$(
        for length in [1usize,2,3,4,5,8,11,16,31,64] {
            let values=(0..length).map(|sample|ComplexValue::new(
                (sample*7%13) as $native/7 as $native-0.5 as $native,
                (sample*3%11) as $native/5 as $native-0.25 as $native)).collect::<Vec<_>>();
            let reference=values.iter().map(|value|ComplexValue::new(value.re as f64,value.im as f64)).collect::<Vec<_>>();
            let tolerance=128.*<$native>::EPSILON as f64*length as f64;
            for storage in storages {
                let mut signal = Tensor::declare([Axis::with_length(length).unwrap()]).unwrap().with_representation::<ComplexValue<$native>>().unwrap();
                signal.with_initializer(values.clone()).unwrap();
                let signal = signal.with_storage(storage).unwrap();
                for normalization in [Normalization::Unnormalized,Normalization::Inverse,Normalization::Unitary] {
                    let spectrum=(&signal)
                        .discrete_fourier_transform(1,Axis::with_length(length).unwrap(),normalization)
                        .write_result_to(NewObject).unwrap().with_storage(storage).unwrap();
                    let observed=spectrum.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap();
                    for (actual,expected) in observed.native_values::<ComplexValue<$native>>().unwrap().iter()
                        .zip(direct(&reference,false,normalization)) {
                        assert!((actual.re as f64-expected.re).abs()<=tolerance,"forward N={length}");
                        assert!((actual.im as f64-expected.im).abs()<=tolerance);
                    }
                    let inverse=(&spectrum)
                        .inverse_discrete_fourier_transform(1,Axis::with_length(length).unwrap(),normalization)
                        .write_result_to(NewObject.codomain::<Complex>()).unwrap();
                    let observed=inverse.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap();
                    let scale=if normalization==Normalization::Unnormalized {length as $native}else{1 as $native};
                    for (actual,expected) in observed.native_values::<ComplexValue<$native>>().unwrap().iter().zip(&values) {
                        assert!((actual.re-expected.re*scale).abs() as f64<=tolerance,"inverse N={length}");
                        assert!((actual.im-expected.im*scale).abs() as f64<=tolerance);
                    }
                    let ready=signal.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
                    let spectrum=(&ready)
                        .discrete_fourier_transform(1,Axis::with_length(length).unwrap(),normalization)
                        .write_result_to(NewObject).unwrap();
                    for (actual,expected) in spectrum.observe().unwrap().native_values::<ComplexValue<$native>>().unwrap().iter()
                        .zip(direct(&reference,false,normalization)) {
                        assert!((actual.re as f64-expected.re).abs()<=tolerance);
                        assert!((actual.im as f64-expected.im).abs()<=tolerance);
                    }
                    let mut independent=(&ready)
                        .discrete_fourier_transform(1,Axis::with_length(length).unwrap(),normalization)
                        .write_result_to(NewObject).unwrap();
                    independent.write_native_values(&vec![ComplexValue::new(0 as $native,0 as $native);length]).unwrap();
                    assert_eq!(ready.observe().unwrap().native_values::<ComplexValue<$native>>().unwrap(),values);
                }
            }
        }
    )*};}
    check!(f32, f64);
}

#[test]
fn real_full_spectra_preserve_half_spectrum_bits_and_hermitian_symmetry() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {($($native:ty),*)=>{$(
        for length in [1usize,2,3,4,5,8,11,16] {
            let values=(0..length).map(|sample|(sample*7%13) as $native/7 as $native-0.5 as $native).collect::<Vec<_>>();
            let mut signal = Tensor::declare([Axis::with_length(length).unwrap()]).unwrap().with_representation::<$native>().unwrap();
            signal.with_initializer(values.clone()).unwrap();
            let reference=values.iter().map(|&value|ComplexValue::new(value as f64,0.)).collect::<Vec<_>>();
            for normalization in [Normalization::Unnormalized,Normalization::Inverse,Normalization::Unitary] {
                let full=(&signal)
                    .discrete_fourier_transform(1,Axis::with_length(length).unwrap(),normalization)
                    .write_result_to(NewObject.codomain::<Complex>()).unwrap()
                    .prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap();
                let half=(&signal)
                    .discrete_fourier_transform(1,Axis::with_length(length/2+1).unwrap(),normalization)
                    .write_result_to(NewObject.codomain::<Complex>()).unwrap()
                    .prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap();
                let full=full.native_values::<ComplexValue<$native>>().unwrap();
                let half=half.native_values::<ComplexValue<$native>>().unwrap();
                for (actual,expected) in full.iter().zip(half) {
                    assert_eq!(actual.re.to_bits(),expected.re.to_bits());
                    assert_eq!(actual.im.to_bits(),expected.im.to_bits());
                }
                for frequency in 1..half.len() {
                    if frequency*2!=length {
                        assert_eq!(full[length-frequency].re.to_bits(),full[frequency].re.to_bits());
                        assert_eq!(full[length-frequency].im.to_bits(),(-full[frequency].im).to_bits());
                    }
                }
                for (actual,expected) in full.iter().zip(direct(&reference,false,normalization)) {
                    let tolerance=128.*<$native>::EPSILON as f64*length as f64;
                    assert!((actual.re as f64-expected.re).abs()<=tolerance);
                    assert!((actual.im as f64-expected.im).abs()<=tolerance);
                }
            }
        }
    )*};}
    check!(f32, f64);
}

#[test]
fn middle_argument_batches_follow_mathematical_order_and_write_sparse_destinations() {
    let context = ExecutionContext::cpu().unwrap();
    let axes = [
        Axis::with_length(2).unwrap(),
        Axis::with_length(3).unwrap(),
        Axis::with_length(2).unwrap(),
    ];
    let values = (0..12)
        .map(|sample| ComplexValue::new(sample as f64 / 3., 1. - sample as f64 / 7.))
        .collect::<Vec<_>>();
    let mut signal = Tensor::declare(axes.clone())
        .unwrap()
        .with_representation::<ComplexValue<f64>>()
        .unwrap();
    signal.with_initializer(values.clone()).unwrap();
    let signal = signal
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    #[cfg(feature = "sparse")]
    let destination_storage = Storage::Sparse;
    #[cfg(not(feature = "sparse"))]
    let destination_storage = Storage::Dense;
    let mut destination = Tensor::declare(axes.clone())
        .unwrap()
        .with_representation::<staged_math::scalar::ComplexValue<f64>>()
        .unwrap();
    destination
        .with_initializer(vec![ComplexValue::new(0_f64, 0.); 12])
        .unwrap();
    let mut destination = destination
        .with_storage(destination_storage)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&signal)
        .discrete_fourier_transform(2, axes[1].clone(), Normalization::Inverse)
        .write_result_to(&mut destination)
        .unwrap();
    let observed = destination.observe().unwrap();
    let actual = observed.native_values::<ComplexValue<f64>>().unwrap();
    for batch in 0..2 {
        for lane in 0..2 {
            let source = (0..3)
                .map(|sample| values[(batch * 3 + sample) * 2 + lane])
                .collect::<Vec<_>>();
            for (sample, expected) in direct(&source, false, Normalization::Inverse)
                .iter()
                .enumerate()
            {
                assert!((actual[(batch * 3 + sample) * 2 + lane] - expected).norm() < 1e-12);
            }
        }
    }
    assert_eq!(
        signal
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f64>>()
            .unwrap(),
        values
    );
}

#[test]
fn full_complex_transforms_support_in_place_retained_and_consuming_effects() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(4).unwrap();
    let original = vec![
        ComplexValue::new(1_f32, 2.),
        ComplexValue::new(-3., 0.5),
        ComplexValue::new(2., -1.),
        ComplexValue::new(0., 3.),
    ];
    let mut signal = Tensor::declare([axis.clone()])
        .unwrap()
        .with_representation::<staged_math::scalar::ComplexValue<f32>>()
        .unwrap();
    signal.with_initializer(original.clone()).unwrap();
    let mut signal = signal
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&mut signal)
        .discrete_fourier_transform(1, axis.clone(), Normalization::Inverse)
        .write_result_to(ThisObject)
        .unwrap();
    (&mut signal)
        .inverse_discrete_fourier_transform(1, axis.clone(), Normalization::Inverse)
        .write_result_to(ThisObject)
        .unwrap();
    for (actual, expected) in signal
        .observe()
        .unwrap()
        .native_values::<ComplexValue<f32>>()
        .unwrap()
        .iter()
        .zip(&original)
    {
        assert!((*actual - *expected).norm() < 1e-5);
    }
    let failure = signal
        .discrete_fourier_transform(2, axis.clone(), Normalization::Inverse)
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Indices);
    let signal = failure.into_source();
    let transformed = signal
        .discrete_fourier_transform(1, axis.clone(), Normalization::Inverse)
        .write_result_to(NewObject)
        .unwrap();
    let restored = transformed
        .inverse_discrete_fourier_transform(1, axis.clone(), Normalization::Inverse)
        .write_result_to(NewObject)
        .unwrap();
    for (actual, expected) in restored
        .observe()
        .unwrap()
        .native_values::<ComplexValue<f32>>()
        .unwrap()
        .iter()
        .zip(&original)
    {
        assert!((*actual - *expected).norm() < 1e-5);
    }
    let mut declaration = Tensor::declare([axis.clone()])
        .unwrap()
        .with_representation::<staged_math::scalar::ComplexValue<f32>>()
        .unwrap();
    declaration.with_initializer(original.clone()).unwrap();
    let update = (&mut declaration)
        .discrete_fourier_transform(1, axis, Normalization::Inverse)
        .write_result_to(ThisObject)
        .unwrap();
    let mut run = update
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        run.observe()
            .unwrap()
            .native_values::<ComplexValue<f32>>()
            .unwrap(),
        original
    );
    run.execute().unwrap();
    assert_eq!(run.completed_steps(), 1);
}

#[test]
fn supplied_polymorphic_inverse_destination_infers_complex_domain_from_full_shape() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(4).unwrap();
    let values = vec![
        ComplexValue::new(1_f64, 2.),
        ComplexValue::new(-3., 0.5),
        ComplexValue::new(2., -1.),
        ComplexValue::new(0., 3.),
    ];
    let mut spectrum = Tensor::declare([axis.clone()])
        .unwrap()
        .with_representation::<ComplexValue<f64>>()
        .unwrap();
    spectrum.with_initializer(values.clone()).unwrap();
    let mut destination = Tensor::declare([axis.clone()]).unwrap();
    destination
        .with_initializer(initialization::zeros())
        .unwrap();
    let update = (&spectrum)
        .inverse_discrete_fourier_transform(1, axis, Normalization::Inverse)
        .write_result_to(&mut destination)
        .unwrap();
    let mut run = update
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    let actual = run.observe().unwrap();
    for (actual, expected) in actual
        .native_values::<ComplexValue<f64>>()
        .unwrap()
        .iter()
        .zip(direct(&values, true, Normalization::Inverse))
    {
        assert!((*actual - expected).norm() < 1e-12);
    }
}

#[test]
fn unsupported_domains_shapes_and_widths_fail_without_modifying_destinations() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(3).unwrap()])
        .unwrap()
        .with_representation::<staged_math::scalar::ComplexValue<f64>>()
        .unwrap();
    source
        .with_initializer(vec![ComplexValue::new(1_f64, 2.); 3])
        .unwrap();
    assert!(
        (&source)
            .discrete_fourier_transform(1, Axis::with_length(2).unwrap(), Normalization::Inverse)
            .write_result_to(NewObject)
            .is_err()
    );
    let truncated = (&source)
        .discrete_fourier_transform(1, Axis::with_length(2).unwrap(), Normalization::Inverse)
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap();
    assert_eq!(
        truncated.prepare(&context).err().unwrap().kind(),
        ErrorKind::Domain
    );
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut destination = Tensor::declare(source.axes().to_vec())
        .unwrap()
        .with_representation::<staged_math::scalar::ComplexValue<f32>>()
        .unwrap();
    destination
        .with_initializer(vec![ComplexValue::new(7_f32, 8.); 3])
        .unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let resident_before = context.resident_bytes();
    assert_eq!(
        (&source)
            .discrete_fourier_transform(1, source.axes()[0].clone(), Normalization::Inverse)
            .write_result_to(&mut destination)
            .unwrap_err()
            .kind(),
        ErrorKind::Representation
    );
    assert_eq!(context.resident_bytes(), resident_before);
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f32>>()
            .unwrap(),
        [ComplexValue::new(7., 8.); 3]
    );
    for definition in [
        Tensor::declare([Axis::with_length(0).unwrap(), Axis::with_length(3).unwrap()])
            .and_then(|mut declaration| {
                declaration.with_initializer(Vec::<bool>::new())?;
                Ok(declaration)
            })
            .unwrap(),
        Tensor::declare([Axis::with_length(0).unwrap(), Axis::with_length(3).unwrap()])
            .and_then(|mut declaration| {
                declaration.with_initializer(Vec::<i8>::new())?;
                Ok(declaration)
            })
            .unwrap(),
    ] {
        let invalid = (&definition)
            .discrete_fourier_transform(2, Axis::with_length(3).unwrap(), Normalization::Inverse)
            .write_result_to(NewObject.codomain::<Complex>())
            .unwrap();
        assert_eq!(
            invalid.prepare(&context).err().unwrap().kind(),
            ErrorKind::Domain
        );
    }
}

#[test]
fn empty_batches_skip_unused_strides_plans_and_workspaces() {
    let context = ExecutionContext::builder()
        .cpu_resources(CpuResources::process().unwrap().with_memory_limit(1024))
        .build()
        .unwrap();
    let axes = [
        Axis::with_length(usize::MAX).unwrap(),
        Axis::with_length(usize::MAX).unwrap(),
        Axis::with_length(0).unwrap(),
        Axis::with_length(257).unwrap(),
    ];
    for definition in [
        Tensor::declare(axes.clone())
            .and_then(|mut declaration| {
                declaration.with_initializer(Vec::<f32>::new())?;
                Ok(declaration)
            })
            .unwrap(),
        Tensor::declare(axes)
            .and_then(|mut declaration| {
                declaration.with_initializer(Vec::<ComplexValue<f32>>::new())?;
                Ok(declaration)
            })
            .unwrap(),
    ] {
        let spectrum = (&definition)
            .discrete_fourier_transform(4, Axis::with_length(257).unwrap(), Normalization::Unitary)
            .write_result_to(NewObject.codomain::<Complex>())
            .unwrap();
        let run = spectrum
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        assert!(
            run.observe()
                .unwrap()
                .native_values::<ComplexValue<f32>>()
                .unwrap()
                .is_empty()
        );
        assert_eq!(context.resident_bytes(), 0);
    }
}

#[test]
fn ranked_transforms_preserve_vector_and_matrix_roles_with_the_same_destination_grammar() {
    use staged_math::{
        domain::Real,
        tensor::{Matrix, Vector},
    };
    let context = ExecutionContext::cpu().unwrap();
    let component = Axis::with_length(4).unwrap();
    let mut vector = Vector::declare(component.clone())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    vector.with_initializer(vec![1_f32, 2., 3., 4.]).unwrap();
    let spectrum = (&vector)
        .discrete_fourier_transform(1, Axis::with_length(3).unwrap(), Normalization::Inverse)
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap();
    let restored = spectrum
        .inverse_discrete_fourier_transform(1, component, Normalization::Inverse)
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        restored.observe().unwrap().native_values::<f32>().unwrap(),
        [1., 2., 3., 4.]
    );

    let row = Axis::with_labels(["first", "second"])
        .unwrap()
        .with_name("batch")
        .unwrap();
    let column = Axis::with_length(3)
        .unwrap()
        .with_name("component")
        .unwrap();
    let frequency = Axis::with_integer_indices(-1..=1)
        .unwrap()
        .with_name("frequency")
        .unwrap();
    let values = (0..6)
        .map(|sample| ComplexValue::new(sample as f64, 1. - sample as f64 / 3.))
        .collect::<Vec<_>>();
    let mut definition = Matrix::declare(row.clone(), column.clone())
        .unwrap()
        .with_representation::<ComplexValue<f64>>()
        .unwrap();
    definition.with_initializer(values.clone()).unwrap();
    let transformed = (&definition)
        .discrete_fourier_transform("component", frequency.clone(), Normalization::Inverse)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(transformed.row_axis(), &row);
    assert_eq!(transformed.column_axis(), &frequency);
    let source = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut destination = Matrix::declare(row, frequency.clone())
        .unwrap()
        .with_representation::<staged_math::scalar::ComplexValue<f64>>()
        .unwrap();
    destination
        .with_initializer(vec![ComplexValue::new(0_f64, 0.); 6])
        .unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&source)
        .discrete_fourier_transform("component", frequency, Normalization::Inverse)
        .write_result_to(&mut destination)
        .unwrap();
    let actual = destination.observe().unwrap();
    let actual = actual.native_values::<ComplexValue<f64>>().unwrap();
    for batch in 0..2 {
        for (sample, expected) in direct(
            &values[batch * 3..(batch + 1) * 3],
            false,
            Normalization::Inverse,
        )
        .iter()
        .enumerate()
        {
            assert!((actual[batch * 3 + sample] - expected).norm() < 1e-12);
        }
    }
    let mut source = source;
    (&mut source)
        .discrete_fourier_transform(2, column.clone(), Normalization::Inverse)
        .write_result_to(ThisObject)
        .unwrap();
    (&mut source)
        .inverse_discrete_fourier_transform(2, column, Normalization::Inverse)
        .write_result_to(ThisObject)
        .unwrap();
    for (actual, expected) in source
        .observe()
        .unwrap()
        .native_values::<ComplexValue<f64>>()
        .unwrap()
        .iter()
        .zip(&values)
    {
        assert!((*actual - *expected).norm() < 1e-12);
    }
}

#[test]
fn numerical_failure_recovers_consumed_source_and_releases_partial_transform_storage() {
    let context = ExecutionContext::cpu().unwrap();
    let original = vec![ComplexValue::new(f32::MAX, 0.); 4];
    let mut source = Tensor::declare([Axis::with_length(4).unwrap()])
        .unwrap()
        .with_representation::<staged_math::scalar::ComplexValue<f32>>()
        .unwrap();
    source.with_initializer(original.clone()).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let resident_before = context.resident_bytes();
    let failure = source
        .discrete_fourier_transform(
            1,
            Axis::with_length(4).unwrap(),
            Normalization::Unnormalized,
        )
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Overflow);
    let source = failure.into_source();
    assert_eq!(
        source
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f32>>()
            .unwrap(),
        original
    );
    assert_eq!(context.resident_bytes(), resident_before);
    drop(source);
    let mut invalid = Tensor::declare([Axis::with_length(2).unwrap()])
        .unwrap()
        .with_representation::<staged_math::scalar::ComplexValue<f32>>()
        .unwrap();
    invalid
        .with_initializer(vec![
            ComplexValue::new(1_f32, 0.),
            ComplexValue::new(f32::NAN, 0.),
        ])
        .unwrap();
    let transform = (&invalid)
        .discrete_fourier_transform(1, Axis::with_length(2).unwrap(), Normalization::Inverse)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        transform
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::NonFinite
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn ambiguous_short_inverse_shapes_preserve_complex_unless_real_is_required() {
    let context = ExecutionContext::cpu().unwrap();
    for length in [1, 2] {
        let axis = Axis::with_length(length).unwrap();
        let values = (0..length)
            .map(|sample| ComplexValue::new(1_f32 + sample as f32, 1. - 3. * sample as f32))
            .collect::<Vec<_>>();
        let mut source = Tensor::declare([axis.clone()])
            .unwrap()
            .with_representation::<ComplexValue<f32>>()
            .unwrap();
        source.with_initializer(values.clone()).unwrap();
        let mut destination = Tensor::declare([axis.clone()]).unwrap();
        destination
            .with_initializer(initialization::zeros())
            .unwrap();
        let update = (&source)
            .inverse_discrete_fourier_transform(1, axis.clone(), Normalization::Inverse)
            .write_result_to(&mut destination)
            .unwrap();
        let mut run = update
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        run.execute().unwrap();
        let observed = run.observe().unwrap();
        let reference = values
            .iter()
            .map(|value| ComplexValue::new(value.re as f64, value.im as f64))
            .collect::<Vec<_>>();
        for (actual, expected) in observed
            .native_values::<ComplexValue<f32>>()
            .unwrap()
            .iter()
            .zip(direct(&reference, true, Normalization::Inverse))
        {
            assert!((actual.re as f64 - expected.re).abs() < 1e-6);
            assert!((actual.im as f64 - expected.im).abs() < 1e-6);
        }
        let mut real_spectrum = Tensor::declare([axis.clone()])
            .unwrap()
            .with_representation::<staged_math::scalar::ComplexValue<f32>>()
            .unwrap();
        real_spectrum
            .with_initializer(
                (0..length)
                    .map(|sample| ComplexValue::new(1_f32 + sample as f32, 0.))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut real_destination = Tensor::declare([axis.clone()]).unwrap();
        real_destination
            .with_initializer(initialization::constant(staged_math::real!(0)))
            .unwrap();
        let update = (&real_spectrum)
            .inverse_discrete_fourier_transform(1, axis, Normalization::Inverse)
            .write_result_to(&mut real_destination)
            .unwrap();
        let mut run = update
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        run.execute().unwrap();
        assert!(run.observe().unwrap().native_values::<f32>().is_ok());
    }
}
