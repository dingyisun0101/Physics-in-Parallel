#![cfg(feature = "scalar-cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    execution::{ExecutionContext, ObjectCollection},
    scalar::{ComplexValue, IntegerBounds, Scalar, ScalarState},
};

#[test]
fn scalar_expression_recipes_support_late_input_and_independent_owners() {
    let context = ExecutionContext::cpu().unwrap();
    let declaration = Scalar::declare().unwrap();
    let mut measured_distance = staged_math::scalar::Scalar::declare().unwrap();
    measured_distance
        .with_initializer(staged_math::real!(12.5))
        .unwrap();
    let mut calibration_offset = staged_math::scalar::Scalar::declare().unwrap();
    calibration_offset
        .with_initializer(staged_math::real!(0.25))
        .unwrap();
    let corrected_distance = (&measured_distance)
        .scalar_addition(&calibration_offset)
        .write_result_to(NewObject)
        .unwrap();
    let prepared = declaration
        .prepare_from(&corrected_distance, &context)
        .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let mut first_owner = prepared.instantiate().unwrap();
    let second_owner = prepared.instantiate().unwrap();
    first_owner.write_native_value(99_f32).unwrap();
    assert_eq!(
        second_owner
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        12.75_f32
    );
    let owned_recipe = declaration
        .prepare_from(corrected_distance, &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        owned_recipe
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        12.75_f32
    );
}

#[test]
fn scalar_expression_recipes_preserve_precision_and_signed_zero_without_silent_casts() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    source.with_initializer(-0_f64).unwrap();
    let declaration = Scalar::declare().unwrap();
    let ready = declaration
        .prepare_from(&source, &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(ready.representation_name(), "f64");
    assert_eq!(
        ready
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap()
            .to_bits(),
        (-0_f64).to_bits()
    );
    let narrow = declaration.with_representation::<f32>().unwrap();
    assert_eq!(
        narrow.prepare_from(source, &context).err().unwrap().kind(),
        ErrorKind::Representation
    );
}

#[test]
fn decimal_sources_retain_exact_tokens_and_bind_directly_to_the_selected_precision() {
    let context = ExecutionContext::cpu().unwrap();
    let source_initializer =
        staged_math::initialization::Initializer::from_real_decimal(String::from("-0.0")).unwrap();
    assert_eq!(
        source_initializer.literal_descriptor().unwrap().token(),
        "-0.0"
    );
    let mut source = Scalar::declare().unwrap();
    source.with_initializer(source_initializer).unwrap();
    let single = source
        .clone()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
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
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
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
    let mut tiny = Scalar::declare().unwrap();
    tiny.with_initializer(
        staged_math::initialization::Initializer::from_real_decimal("1e-100").unwrap(),
    )
    .unwrap();
    assert_eq!(
        tiny.clone()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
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
    let mut largest = Scalar::declare()
        .unwrap()
        .with_representation::<u128>()
        .unwrap();
    largest
        .with_initializer(
            staged_math::initialization::Initializer::from_integer_decimal(u128::MAX.to_string())
                .unwrap(),
        )
        .unwrap();
    let largest = largest
        .with_integer_bounds(IntegerBounds::inclusive(0..=u128::MAX).unwrap())
        .unwrap();
    assert_eq!(
        largest
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<u128>()
            .unwrap(),
        u128::MAX
    );
    for invalid in ["", "NaN", "inf", "1f32", "1e", "1 2", "0x12"] {
        assert_eq!(
            staged_math::initialization::Initializer::from_real_decimal(invalid)
                .unwrap_err()
                .kind(),
            ErrorKind::Domain
        );
    }
    assert!(staged_math::initialization::Initializer::from_integer_decimal("1.5").is_err());
    assert!(staged_math::initialization::Initializer::from_integer_decimal("1e2").is_err());
}

#[test]
fn cartesian_sources_manifest_all_components_together_and_preserve_both_signed_zeros() {
    let context = ExecutionContext::cpu().unwrap();
    let mut real = Scalar::declare().unwrap();
    real.with_initializer(
        staged_math::initialization::Initializer::from_real_decimal("-0.0").unwrap(),
    )
    .unwrap();
    let mut imaginary = Scalar::declare().unwrap();
    imaginary
        .with_initializer(
            staged_math::initialization::Initializer::from_real_decimal("-0.0").unwrap(),
        )
        .unwrap();
    let complex = Scalar::from_cartesian(&real, &imaginary)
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
        .instantiate()
        .unwrap()
        .observe(&complex)
        .unwrap()
        .native_value::<ComplexValue<f64>>()
        .unwrap();
    assert_eq!(value.re.to_bits(), (-0_f64).to_bits());
    assert_eq!(value.im.to_bits(), (-0_f64).to_bits());
    let real = real
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let imaginary = imaginary
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let value = ScalarState::from_cartesian(&real, &imaginary)
        .unwrap()
        .observe()
        .unwrap()
        .native_value::<ComplexValue<f32>>()
        .unwrap();
    assert_eq!(value.re.to_bits(), (-0_f32).to_bits());
    assert_eq!(value.im.to_bits(), (-0_f32).to_bits());
    let mut narrow = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    narrow.with_initializer(1_f32).unwrap();
    let mut wide = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    wide.with_initializer(2_f64).unwrap();
    assert!(
        Scalar::from_cartesian(&narrow, &wide)
            .unwrap()
            .prepare(&context)
            .is_err()
    );
    assert!(
        ScalarState::from_cartesian(
            &narrow
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap(),
            &wide
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap()
        )
        .is_err()
    );
}

#[test]
fn imaginary_units_and_cartesian_branch_cuts_require_no_early_component_type_choice() {
    let context = ExecutionContext::cpu().unwrap();
    let unit = Scalar::imaginary_unit();
    assert_eq!(
        unit.clone()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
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
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        unit.observe()
            .unwrap()
            .native_value::<ComplexValue<f64>>()
            .unwrap(),
        ComplexValue::new(0., 1.)
    );
    let real = staged_math::initialization::Initializer::from_real_decimal("-4").unwrap();
    let negative_zero =
        staged_math::initialization::Initializer::from_real_decimal("-0.0").unwrap();
    let value = Scalar::from_cartesian(&real, &negative_zero).unwrap();
    let root = (&value)
        .square_root()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap()
        .native_value::<ComplexValue<f32>>()
        .unwrap();
    assert_eq!(root, ComplexValue::new(0., -2.));
    let small = staged_math::initialization::Initializer::from_real_decimal("1e-100").unwrap();
    let propagated = Scalar::from_cartesian(&real, &small)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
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
    let mut source = Scalar::declare()
        .unwrap()
        .with_representation::<u128>()
        .unwrap();
    source.with_initializer(u128::MAX).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut destination = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    destination.with_initializer(0_f64).unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&source)
        .absolute_value()
        .write_result_to(&mut destination)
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
