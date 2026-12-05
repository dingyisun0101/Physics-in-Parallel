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
    let boolean = Scalar::declare(Some((invalid).into())).unwrap();
    let plan = boolean.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(plan.materialize().err().unwrap().kind(), ErrorKind::Domain);
    assert_eq!(context.resident_bytes(), 0);
    let bytes = 0.1_f64.to_le_bytes().to_vec();
    let source = input::encoded_values::<f64>(bytes.clone()).unwrap();
    assert_eq!(source.len(), 1);
    let scalar = Scalar::declare(Some((source.clone()).into()))
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    assert_eq!(
        scalar.prepare(&context).err().unwrap().kind(),
        ErrorKind::Representation
    );
    let exact = Scalar::declare(Some(source.clone().convert_exact_as::<f32>()))
        .unwrap()
        .prepare(&context)
        .unwrap();
    assert_eq!(
        exact.materialize().err().unwrap().kind(),
        ErrorKind::Inexact
    );
    let rounded = Scalar::declare(Some(source.convert_as::<f32>()))
        .unwrap()
        .materialize(&context)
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
    let definition = Tensor::declare(
        [Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap()],
        Some(
            (input::encoded_values::<u128>(
                [u128::MAX.to_le_bytes(), (u128::MAX - 1).to_le_bytes()].concat(),
            )
            .unwrap())
            .into(),
        ),
    )
    .unwrap();
    let plan = definition.prepare(&context).unwrap();
    let mut first = plan.materialize().unwrap();
    let second = plan.materialize().unwrap();
    first.write_native_values(&[1_u128, 2]).unwrap();
    assert_eq!(
        second.observe().unwrap().native_values::<u128>().unwrap(),
        &[u128::MAX, u128::MAX - 1]
    );
    let source = input::encoded_values::<ComplexValue<f32>>(
        [(-0_f32).to_le_bytes(), f32::from_bits(1).to_le_bytes()].concat(),
    )
    .unwrap();
    let scalar = Scalar::declare(Some((source).into()))
        .unwrap()
        .materialize(&context)
        .unwrap();
    let value = scalar
        .observe()
        .unwrap()
        .native_value::<ComplexValue<f32>>()
        .unwrap();
    assert_eq!(value.re.to_bits(), (-0_f32).to_bits());
    assert_eq!(value.im.to_bits(), 1);
}
