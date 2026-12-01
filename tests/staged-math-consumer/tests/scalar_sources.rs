#![cfg(feature = "scalar-cpu")]
use staged_math::{
    ErrorKind, NewObject, WriteResultTo,
    domain::{Complex, Integer, Real},
    execution::{ExecutionContext, ObjectCollection},
    input,
    scalar::{ComplexValue, IntegerBounds, Scalar, ScalarState},
};

#[test]
fn decimal_sources_retain_exact_tokens_and_bind_directly_to_the_selected_precision() {
    let context = ExecutionContext::cpu().unwrap();
    let source = Scalar::<Real>::from_decimal(String::from("-0.0")).unwrap();
    assert_eq!(source.literal_descriptor().unwrap().token(), "-0.0");
    let single = source.clone().initialize(&context).unwrap();
    assert_eq!(single.representation_name(), "f32");
    assert_eq!(
        single
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap()
            .to_bits(),
        (-0_f32).to_bits()
    );
    let double = source
        .with_representation::<f64>()
        .unwrap()
        .initialize(&context)
        .unwrap();
    assert_eq!(
        double
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap()
            .to_bits(),
        (-0_f64).to_bits()
    );
    let tiny = Scalar::<Real>::from_decimal("1e-100").unwrap();
    assert_eq!(
        tiny.clone()
            .initialize(&context)
            .unwrap()
            .representation_name(),
        "f64"
    );
    assert!(
        tiny.with_representation::<f32>()
            .unwrap()
            .prepare(&context)
            .is_err()
    );
    let largest = Scalar::<Integer>::from_decimal(u128::MAX.to_string())
        .unwrap()
        .with_integer_bounds(IntegerBounds::inclusive(0..=u128::MAX).unwrap())
        .unwrap();
    assert_eq!(
        largest
            .initialize(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<u128>()
            .unwrap(),
        u128::MAX
    );
    for invalid in ["", "NaN", "inf", "1f32", "1e", "1 2", "0x12"] {
        assert_eq!(
            Scalar::<Real>::from_decimal(invalid).unwrap_err().kind(),
            ErrorKind::Domain
        );
    }
    assert!(Scalar::<Integer>::from_decimal("1.5").is_err());
    assert!(Scalar::<Integer>::from_decimal("1e2").is_err());
}

#[test]
fn cartesian_sources_manifest_all_components_together_and_preserve_both_signed_zeros() {
    let context = ExecutionContext::cpu().unwrap();
    let real = Scalar::<Real>::from_decimal("-0.0").unwrap();
    let imaginary = Scalar::<Real>::from_decimal("-0.0").unwrap();
    let complex = Scalar::<Complex>::from_cartesian(&real, &imaginary)
        .unwrap()
        .with_representation::<ComplexValue<f64>>()
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&real)
        .include(&imaginary)
        .include(&complex)
        .prepare(&context)
        .unwrap();
    assert_eq!(prepared.representation_of(&real).unwrap(), "f64");
    assert_eq!(prepared.representation_of(&imaginary).unwrap(), "f64");
    let value = prepared
        .initialize()
        .unwrap()
        .observe(&complex)
        .unwrap()
        .native_value::<ComplexValue<f64>>()
        .unwrap();
    assert_eq!(value.re.to_bits(), (-0_f64).to_bits());
    assert_eq!(value.im.to_bits(), (-0_f64).to_bits());
    let real = real.initialize(&context).unwrap();
    let imaginary = imaginary.initialize(&context).unwrap();
    let value = ScalarState::<Complex>::from_cartesian(&real, &imaginary)
        .unwrap()
        .observe()
        .unwrap()
        .native_value::<ComplexValue<f32>>()
        .unwrap();
    assert_eq!(value.re.to_bits(), (-0_f32).to_bits());
    assert_eq!(value.im.to_bits(), (-0_f32).to_bits());
    let narrow = Scalar::from_initializer(input::native_value(1_f32)).unwrap();
    let wide = Scalar::from_initializer(input::native_value(2_f64)).unwrap();
    assert!(
        Scalar::<Complex>::from_cartesian(&narrow, &wide)
            .unwrap()
            .prepare(&context)
            .is_err()
    );
    assert!(
        ScalarState::<Complex>::from_cartesian(
            &narrow.initialize(&context).unwrap(),
            &wide.initialize(&context).unwrap()
        )
        .is_err()
    );
}

#[test]
fn imaginary_units_and_cartesian_branch_cuts_require_no_early_component_type_choice() {
    let context = ExecutionContext::cpu().unwrap();
    let unit = Scalar::<Complex>::imaginary_unit();
    assert_eq!(
        unit.clone()
            .initialize(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<ComplexValue<f32>>()
            .unwrap(),
        ComplexValue::new(0., 1.)
    );
    let unit = unit
        .with_representation::<ComplexValue<f64>>()
        .unwrap()
        .initialize(&context)
        .unwrap();
    assert_eq!(
        unit.observe()
            .unwrap()
            .native_value::<ComplexValue<f64>>()
            .unwrap(),
        ComplexValue::new(0., 1.)
    );
    let real = Scalar::<Real>::from_decimal("-4").unwrap();
    let negative_zero = Scalar::<Real>::from_decimal("-0.0").unwrap();
    let value = Scalar::<Complex>::from_cartesian(&real, &negative_zero).unwrap();
    let root = (&value)
        .write_result_to(NewObject)
        .square_root()
        .unwrap()
        .initialize(&context)
        .unwrap()
        .observe()
        .unwrap()
        .native_value::<ComplexValue<f32>>()
        .unwrap();
    assert_eq!(root, ComplexValue::new(0., -2.));
    let small = Scalar::<Real>::from_decimal("1e-100").unwrap();
    let propagated = Scalar::<Complex>::from_cartesian(&real, &small)
        .unwrap()
        .initialize(&context)
        .unwrap();
    assert!(
        propagated
            .observe()
            .unwrap()
            .native_value::<ComplexValue<f64>>()
            .unwrap()
            .im
            > 0.
    );
}

#[test]
fn scalar_only_supplied_real_metrics_bind_to_the_existing_destination_precision() {
    let context = ExecutionContext::cpu().unwrap();
    let source = Scalar::from_initializer(input::native_value(u128::MAX))
        .unwrap()
        .initialize(&context)
        .unwrap();
    let mut destination = Scalar::from_initializer(input::native_value(0_f64))
        .unwrap()
        .initialize(&context)
        .unwrap();
    (&source)
        .write_result_to(&mut destination)
        .absolute_value()
        .unwrap();
    assert_eq!(source.representation_name(), "u128");
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        u128::MAX as f64
    );
}
