#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind,
    domain::{Boolean, Complex, Integer, Real},
    execution::ExecutionContext,
    input::{self, ByteOrder},
    scalar::{ComplexValue, Scalar},
    tensor::{Axis, Tensor},
};

#[test]
fn decoding_is_deferred_and_never_hides_a_source_type_conversion() {
    let context = ExecutionContext::cpu().unwrap();
    let invalid = input::encoded_values::<bool>(vec![2], ByteOrder::LittleEndian).unwrap();
    let boolean = Scalar::<Boolean>::from_initializer(invalid).unwrap();
    let plan = boolean.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(plan.initialize().err().unwrap().kind(), ErrorKind::Domain);
    assert_eq!(context.resident_bytes(), 0);
    let bytes = 0.1_f64.to_be_bytes().to_vec();
    let source = input::encoded_values::<f64>(bytes.clone(), ByteOrder::BigEndian).unwrap();
    assert_eq!(source.len(), 1);
    let scalar = Scalar::<Real>::from_initializer(source.clone())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    assert_eq!(
        scalar.prepare(&context).err().unwrap().kind(),
        ErrorKind::Representation
    );
    let exact = Scalar::<Real>::from_initializer(source.clone().convert_exact_as::<f32>())
        .unwrap()
        .prepare(&context)
        .unwrap();
    assert_eq!(exact.initialize().err().unwrap().kind(), ErrorKind::Inexact);
    let rounded = Scalar::<Real>::from_initializer(source.convert_as::<f32>())
        .unwrap()
        .initialize(&context)
        .unwrap();
    assert_eq!(
        rounded.observe().unwrap().native_value::<f32>().unwrap(),
        0.1_f32
    );
    assert!(input::encoded_values::<f64>(vec![0; 7], ByteOrder::LittleEndian).is_err());
}

#[test]
fn encoded_wide_integers_complex_components_and_independent_launches_are_preserved() {
    let context = ExecutionContext::cpu().unwrap();
    let definition = Tensor::<Integer>::from_initializer(
        [Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap()],
        input::encoded_values::<u128>(
            [u128::MAX.to_le_bytes(), (u128::MAX - 1).to_le_bytes()].concat(),
            ByteOrder::LittleEndian,
        )
        .unwrap(),
    )
    .unwrap();
    let plan = definition.prepare(&context).unwrap();
    let mut first = plan.initialize().unwrap();
    let second = plan.initialize().unwrap();
    first.write_native_values(&[1_u128, 2]).unwrap();
    assert_eq!(
        second.observe().unwrap().native_values::<u128>().unwrap(),
        &[u128::MAX, u128::MAX - 1]
    );
    let source = input::encoded_values::<ComplexValue<f32>>(
        [(-0_f32).to_be_bytes(), f32::from_bits(1).to_be_bytes()].concat(),
        ByteOrder::BigEndian,
    )
    .unwrap();
    let scalar = Scalar::<Complex>::from_initializer(source)
        .unwrap()
        .initialize(&context)
        .unwrap();
    let value = scalar
        .observe()
        .unwrap()
        .native_value::<ComplexValue<f32>>()
        .unwrap();
    assert_eq!(value.re.to_bits(), (-0_f32).to_bits());
    assert_eq!(value.im.to_bits(), 1);
}
