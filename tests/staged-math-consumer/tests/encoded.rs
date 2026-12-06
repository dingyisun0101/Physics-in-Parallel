#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind,
    execution::ExecutionContext,
    input,
    scalar::{ComplexValue, Scalar},
    tensor::{Axis, Tensor},
};

#[test]
fn decoding_is_deferred_and_never_hides_a_source_type_conversion() {
    let context = ExecutionContext::cpu().unwrap();
    let invalid = input::encoded_values::<bool>(vec![2]).unwrap();
    let mut boolean = Scalar::declare().unwrap();
    boolean.with_initializer(invalid).unwrap();
    let plan = boolean.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(plan.instantiate().err().unwrap().kind(), ErrorKind::Domain);
    assert_eq!(context.resident_bytes(), 0);
    let bytes = 0.1_f64.to_le_bytes().to_vec();
    let source = input::encoded_values::<f64>(bytes.clone()).unwrap();
    assert_eq!(source.len(), 1);
    let mut scalar = Scalar::declare().unwrap();
    scalar.with_initializer(source.clone()).unwrap();
    let scalar = scalar.with_representation::<f32>().unwrap();
    assert_eq!(
        scalar.prepare(&context).err().unwrap().kind(),
        ErrorKind::Representation
    );
    let mut exact = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    exact
        .with_initializer(source.clone().convert_exact_as::<f32>())
        .unwrap();
    let exact = exact.prepare(&context).unwrap();
    assert_eq!(
        exact.instantiate().err().unwrap().kind(),
        ErrorKind::Inexact
    );
    let mut rounded = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    rounded
        .with_initializer(source.convert_as::<f32>())
        .unwrap();
    let rounded = rounded
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        rounded.observe().unwrap().native_value::<f32>().unwrap(),
        0.1_f32
    );
    assert!(input::encoded_values::<f64>(vec![0; 7]).is_err());
}

#[test]
fn encoded_wide_integers_complex_components_and_independent_launches_are_preserved() {
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Tensor::declare([Axis::with_integer_indices(-1..=0)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<u128>()
    .unwrap();
    definition
        .with_initializer(
            input::encoded_values::<u128>(
                [u128::MAX.to_le_bytes(), (u128::MAX - 1).to_le_bytes()].concat(),
            )
            .unwrap(),
        )
        .unwrap();
    let plan = definition.prepare(&context).unwrap();
    let mut first = plan.instantiate().unwrap();
    let second = plan.instantiate().unwrap();
    first.write_native_values(&[1_u128, 2]).unwrap();
    assert_eq!(
        second.observe().unwrap().native_values::<u128>().unwrap(),
        &[u128::MAX, u128::MAX - 1]
    );
    let source = input::encoded_values::<ComplexValue<f32>>(
        [(-0_f32).to_le_bytes(), f32::from_bits(1).to_le_bytes()].concat(),
    )
    .unwrap();
    let mut scalar = Scalar::declare()
        .unwrap()
        .with_representation::<ComplexValue<f32>>()
        .unwrap();
    scalar.with_initializer(source).unwrap();
    let scalar = scalar
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let value = scalar
        .observe()
        .unwrap()
        .native_value::<ComplexValue<f32>>()
        .unwrap();
    assert_eq!(value.re.to_bits(), (-0_f32).to_bits());
    assert_eq!(value.im.to_bits(), 1);
}
